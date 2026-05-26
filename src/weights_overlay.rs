//! LoRA-aware overlay backend for mmap'd safetensors.
//!
//! Eagerly merges a LoRA delta into a small set of target weights while
//! leaving every other weight mmap'd from the base checkpoint. This is
//! the only way to apply the avatar-v1.5 DMD LoRA without losing the
//! mmap on the ~30 GB base DiT.
//!
//! ## How it works
//!
//! 1. `MmapedSafetensors::multi` is opened over the base-model shards.
//! 2. The LoRA file is parsed via [`crate::modules::lora::load_lora`].
//! 3. For each LoRA target module, the base `<module>.weight` is
//!    materialized via `MmapedSafetensors::load(name, &Device::Cpu)`,
//!    the rank-`r` delta is computed in the base weight's dtype, and the
//!    merged tensor is stored in an in-memory HashMap.
//! 4. An [`OverlayBackend`] wraps the mmap and the HashMap. On `get`,
//!    the HashMap is consulted first; non-LoRA tensors fall through to
//!    the mmap (still zero-copy).
//!
//! ## Memory cost
//!
//! For avatar-v1.5 DMD: 336 LoRA targets × O(16 MB) each ≈ 5 GB of
//! extra resident memory beyond the mmap. Acceptable on a single
//! 128 GB Grace machine; the alternative (pre-merging to disk) would
//! double the on-disk footprint of the avatar checkpoint.

use std::collections::HashMap;
use std::path::Path;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Result, Shape, Tensor};
use candle_nn::var_builder::SimpleBackend;
use candle_nn::{Init, VarBuilder};

use crate::modules::lora::{load_lora, LoraEntry};
use crate::weights::list_safetensor_shards;

/// `SimpleBackend` impl that overlays a HashMap of materialized tensors
/// on top of an mmap'd safetensors backend.
pub struct OverlayBackend {
    /// Keyed by full tensor name (e.g. `blocks.0.attn.qkv.weight`).
    overrides: HashMap<String, Tensor>,
    base: MmapedSafetensors,
}

impl OverlayBackend {
    pub fn new(overrides: HashMap<String, Tensor>, base: MmapedSafetensors) -> Self {
        Self { overrides, base }
    }

    /// Number of overrides (useful for sanity logging).
    pub fn override_count(&self) -> usize {
        self.overrides.len()
    }
}

impl SimpleBackend for OverlayBackend {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _init: Init,
        dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        if let Some(t) = self.overrides.get(name) {
            let t = t.to_device(dev)?.to_dtype(dtype)?;
            if t.shape() != &s {
                return Err(candle_core::Error::UnexpectedShape {
                    msg: format!("shape mismatch for overridden {name}"),
                    expected: s,
                    got: t.shape().clone(),
                });
            }
            return Ok(t);
        }
        let tensor = self.base.load(name, dev)?.to_dtype(dtype)?;
        if tensor.shape() != &s {
            return Err(candle_core::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: s,
                got: tensor.shape().clone(),
            });
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.overrides.get(name) {
            return t.to_device(dev)?.to_dtype(dtype);
        }
        self.base.load(name, dev)?.to_dtype(dtype)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.overrides.contains_key(name) || self.base.get(name).is_ok()
    }
}

/// Result of a LoRA overlay open — exposes the merge stats so callers
/// can sanity-check that the LoRA actually attached to the base.
pub struct LoraOverlayStats {
    /// Number of LoRA modules that found a matching base weight.
    pub merged: usize,
    /// LoRA module paths whose `<module>.weight` was not present in the
    /// base checkpoint. Empty == perfect coverage.
    pub skipped: Vec<String>,
}

/// Cheap coverage check: open the mmap for `dir`, load the LoRA file at
/// `lora_path`, and report which targets match a real base weight
/// without materializing any merged tensors.
///
/// Useful for fast smoke tests that just want to verify the LoRA
/// schema matches the shipped DiT layout.
pub fn lora_coverage_check<P, L>(dir: P, lora_path: L) -> Result<LoraOverlayStats>
where
    P: AsRef<Path>,
    L: AsRef<Path>,
{
    let shards = list_safetensor_shards(dir.as_ref())?;
    let base = unsafe { MmapedSafetensors::multi(&shards)? };
    let lora = load_lora(lora_path.as_ref())
        .map_err(|e| candle_core::Error::Msg(format!("load_lora: {e}")))?;
    let mut merged = 0;
    let mut skipped = Vec::new();
    let mut paths: Vec<&String> = lora.keys().collect();
    paths.sort();
    for module_path in paths {
        let weight_key = format!("{module_path}.weight");
        if base.get(&weight_key).is_ok() {
            merged += 1;
        } else {
            skipped.push(module_path.clone());
        }
    }
    Ok(LoraOverlayStats { merged, skipped })
}

/// Open a sharded safetensors checkpoint with a LoRA pre-merged into the
/// affected weights. Non-LoRA tensors remain mmap'd.
///
/// `multiplier` scales the LoRA delta (Python default = 1.0).
/// `merge_dtype` is the precision used for the `base + delta` arithmetic —
/// pass `DType::F32` for max numerical fidelity, `DType::BF16` to match
/// the base weight dtype (smaller resident overlay).
///
/// # Safety
///
/// Wraps `MmapedSafetensors::multi`; the mmap aliasing safety contract
/// of [`crate::weights::open_sharded_safetensors`] applies.
pub unsafe fn open_sharded_safetensors_with_lora<P, L>(
    dir: P,
    lora_path: L,
    multiplier: f32,
    dtype: DType,
    merge_dtype: DType,
    device: &Device,
) -> Result<(VarBuilder<'static>, LoraOverlayStats)>
where
    P: AsRef<Path>,
    L: AsRef<Path>,
{
    let dir = dir.as_ref();
    let shards = list_safetensor_shards(dir)?;
    tracing::info!(
        "opening {} safetensor shards from {} (with LoRA overlay from {})",
        shards.len(),
        dir.display(),
        lora_path.as_ref().display()
    );
    let base = unsafe { MmapedSafetensors::multi(&shards)? };

    let lora = load_lora(lora_path.as_ref())
        .map_err(|e| candle_core::Error::Msg(format!("load_lora: {e}")))?;

    let (overrides, stats) = build_overrides(&base, &lora, multiplier, merge_dtype, device)?;
    tracing::info!(
        "LoRA overlay: merged {} of {} modules ({} skipped)",
        stats.merged,
        lora.len(),
        stats.skipped.len()
    );

    let backend = OverlayBackend::new(overrides, base);
    let vb = VarBuilder::from_backend(Box::new(backend), dtype, device.clone());
    Ok((vb, stats))
}

fn build_overrides(
    base: &MmapedSafetensors,
    lora: &HashMap<String, LoraEntry>,
    multiplier: f32,
    merge_dtype: DType,
    merge_device: &Device,
) -> Result<(HashMap<String, Tensor>, LoraOverlayStats)> {
    let mut overrides = HashMap::with_capacity(lora.len());
    let mut skipped = Vec::new();
    // Deterministic order for any error messages and skipped logs.
    let mut paths: Vec<&String> = lora.keys().collect();
    paths.sort();
    for module_path in paths {
        let weight_key = format!("{module_path}.weight");
        // `base.get(name)` succeeds iff the tensor exists in any shard.
        if base.get(&weight_key).is_err() {
            skipped.push(module_path.clone());
            continue;
        }
        // Materialize the base weight on the merge device and merge dtype.
        let base_w = base
            .load(&weight_key, merge_device)?
            .to_dtype(merge_dtype)?;
        let delta = lora[module_path].delta(multiplier, merge_dtype, merge_device)?;
        if delta.dims() != base_w.dims() {
            return Err(candle_core::Error::Msg(format!(
                "LoRA {module_path}: delta shape {:?} != base weight shape {:?}",
                delta.dims(),
                base_w.dims()
            )));
        }
        let merged = (base_w + delta)?;
        overrides.insert(weight_key, merged);
    }
    let merged = overrides.len();
    Ok((overrides, LoraOverlayStats { merged, skipped }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::lora::LoraEntry;
    use safetensors::tensor::TensorView;
    use std::collections::BTreeMap;

    fn write_tiny_safetensors(path: &std::path::Path) {
        // Two tensors: blocks.0.attn.proj.weight (4,4) and other.weight (2,2).
        let proj = Tensor::ones((4, 4), DType::F32, &Device::Cpu).unwrap();
        let other = Tensor::ones((2, 2), DType::F32, &Device::Cpu).unwrap();
        let proj_v: Vec<f32> = proj.flatten_all().unwrap().to_vec1().unwrap();
        let other_v: Vec<f32> = other.flatten_all().unwrap().to_vec1().unwrap();
        let proj_bytes: Vec<u8> = proj_v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let other_bytes: Vec<u8> = other_v.iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut tensors: BTreeMap<&str, TensorView> = BTreeMap::new();
        tensors.insert(
            "blocks.0.attn.proj.weight",
            TensorView::new(safetensors::Dtype::F32, vec![4, 4], &proj_bytes).unwrap(),
        );
        tensors.insert(
            "other.weight",
            TensorView::new(safetensors::Dtype::F32, vec![2, 2], &other_bytes).unwrap(),
        );
        safetensors::serialize_to_file(&tensors, None, path).unwrap();
    }

    #[test]
    fn overlay_returns_merged_for_targets_and_mmap_for_rest() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        write_tiny_safetensors(&path);

        let dev = Device::Cpu;
        let base = unsafe { MmapedSafetensors::new(&path).unwrap() };

        // Build a LoRA entry that adds 4.0 to every element of the proj weight.
        let down = Tensor::ones((2, 4), DType::F32, &dev).unwrap();
        let up = Tensor::ones((4, 2), DType::F32, &dev).unwrap();
        let mut lora = HashMap::new();
        lora.insert(
            "blocks.0.attn.proj".to_string(),
            LoraEntry {
                lora_down: down,
                lora_up: vec![up],
                alpha_scale: 1.0,
            },
        );

        let (overrides, stats) =
            build_overrides(&base, &lora, 1.0, DType::F32, &dev).unwrap();
        assert_eq!(stats.merged, 1);
        assert!(stats.skipped.is_empty());

        let backend = OverlayBackend::new(overrides, base);

        // Override path: proj weight = ones(4,4) + matmul(ones(4,2), ones(2,4)) = ones + 2 = 3.
        let merged = backend
            .get(
                Shape::from((4, 4)),
                "blocks.0.attn.proj.weight",
                Init::Const(0.0),
                DType::F32,
                &dev,
            )
            .unwrap();
        let vals: Vec<f32> = merged.flatten_all().unwrap().to_vec1().unwrap();
        assert!(vals.iter().all(|&v| (v - 3.0).abs() < 1e-5), "vals={vals:?}");

        // Fall-through path: other.weight returns the mmap'd ones tensor unchanged.
        let other = backend
            .get(
                Shape::from((2, 2)),
                "other.weight",
                Init::Const(0.0),
                DType::F32,
                &dev,
            )
            .unwrap();
        let other_vals: Vec<f32> = other.flatten_all().unwrap().to_vec1().unwrap();
        assert!(other_vals.iter().all(|&v| (v - 1.0).abs() < 1e-5));
    }

    #[test]
    fn overlay_skips_missing_targets() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        write_tiny_safetensors(&path);

        let dev = Device::Cpu;
        let base = unsafe { MmapedSafetensors::new(&path).unwrap() };

        let down = Tensor::ones((2, 4), DType::F32, &dev).unwrap();
        let up = Tensor::ones((4, 2), DType::F32, &dev).unwrap();
        let mut lora = HashMap::new();
        lora.insert(
            "blocks.999.attn.proj".to_string(),
            LoraEntry {
                lora_down: down,
                lora_up: vec![up],
                alpha_scale: 1.0,
            },
        );

        let (overrides, stats) =
            build_overrides(&base, &lora, 1.0, DType::F32, &dev).unwrap();
        assert_eq!(stats.merged, 0);
        assert_eq!(stats.skipped, vec!["blocks.999.attn.proj".to_string()]);
        assert!(overrides.is_empty());
    }
}
