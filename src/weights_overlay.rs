//! Overlay backend for mmap'd safetensors.
//!
//! Eagerly materializes a small set of derived tensors (LoRA-merged or
//! INT8-dequant) while leaving every other weight mmap'd from the base
//! checkpoint. This is the only way to apply the avatar-v1.5 DMD LoRA
//! without losing the mmap on the ~30 GB base DiT, and the only way to
//! consume the `base_model_int8` shards on a candle 0.10 build that has
//! no native I8 dtype.
//!
//! ## How it works
//!
//! 1. `MmapedSafetensors::multi` is opened over the base shards.
//! 2. Either a LoRA file is parsed (`load_lora`) and merged delta-by-delta,
//!    or each `*.weight_int8`/`*.weight_scale` pair is dequantized to the
//!    target dtype. In both cases the result lives in an in-memory HashMap
//!    keyed by `<module>.weight`.
//! 3. An [`OverlayBackend`] wraps the mmap and the HashMap. On `get`, the
//!    HashMap is consulted first; non-overridden tensors fall through to
//!    the mmap (still zero-copy).
//!
//! ## Memory cost
//!
//! - **LoRA (avatar-v1.5 DMD):** 336 targets × O(16 MB) ≈ 5 GB extra
//!   resident.
//! - **INT8 dequant:** 633 modules dequant'd to BF16, ~12.5 GB resident.
//!   The base mmap (12.5 GB INT8) stays around too, so peak ~25 GB —
//!   still fits on the GB10's 128 GB unified memory.
//!
//! Acceptable on a single Grace machine; pre-materializing to disk would
//! double the on-disk footprint of the checkpoint.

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
    build_lora_overrides_from(
        lora,
        multiplier,
        merge_dtype,
        merge_device,
        None,
        |name| {
            if base.get(name).is_err() {
                Ok(None)
            } else {
                Ok(Some(base.load(name, merge_device)?))
            }
        },
    )
}

/// Build LoRA merged overrides from a custom base-weight provider.
///
/// The provider closure returns `Ok(Some(base_weight))` if the LoRA
/// module's `<module>.weight` exists in the source, `Ok(None)` if the
/// module is absent (added to `skipped`), or `Err(_)` on a real I/O
/// failure. This abstraction lets us compose LoRA on top of either a
/// plain mmap'd safetensors checkpoint or an INT8-dequantized base.
///
/// `final_dtype` controls the dtype stored in the returned overrides
/// map. When `Some(d)`, each merged tensor is cast to `d` immediately
/// after the merge so the f32 intermediate is freed inside the loop —
/// critical for the INT8+LoRA path where 336 f32 accumulators would
/// blow the GPU budget on a full DiT. When `None`, the merge output is
/// kept at `merge_dtype` (preserves legacy behavior).
fn build_lora_overrides_from<F>(
    lora: &HashMap<String, LoraEntry>,
    multiplier: f32,
    merge_dtype: DType,
    merge_device: &Device,
    final_dtype: Option<DType>,
    mut load_base_weight: F,
) -> Result<(HashMap<String, Tensor>, LoraOverlayStats)>
where
    F: FnMut(&str) -> Result<Option<Tensor>>,
{
    let mut overrides = HashMap::with_capacity(lora.len());
    let mut skipped = Vec::new();
    // Deterministic order for any error messages and skipped logs.
    let mut paths: Vec<&String> = lora.keys().collect();
    paths.sort();
    for module_path in paths {
        let weight_key = format!("{module_path}.weight");
        let base_w = match load_base_weight(&weight_key)? {
            Some(t) => t,
            None => {
                skipped.push(module_path.clone());
                continue;
            }
        };
        // Materialize the base weight on the merge device and merge dtype.
        let base_w = base_w.to_device(merge_device)?.to_dtype(merge_dtype)?;
        let delta = lora[module_path].delta(multiplier, merge_dtype, merge_device)?;
        if delta.dims() != base_w.dims() {
            return Err(candle_core::Error::Msg(format!(
                "LoRA {module_path}: delta shape {:?} != base weight shape {:?}",
                delta.dims(),
                base_w.dims()
            )));
        }
        let merged = (base_w + delta)?;
        let merged = match final_dtype {
            Some(d) if d != merge_dtype => merged.to_dtype(d)?,
            _ => merged,
        };
        overrides.insert(weight_key, merged);
    }
    let merged = overrides.len();
    Ok((overrides, LoraOverlayStats { merged, skipped }))
}

/// Stats from an INT8 dequant overlay open.
#[derive(Debug, Clone)]
pub struct Int8DequantStats {
    /// Number of `*.weight_int8` / `*.weight_scale` pairs successfully
    /// dequantized into `*.weight` overrides.
    pub modules: usize,
}

/// Open a sharded INT8-quantized safetensors checkpoint and return a
/// `VarBuilder` whose `*.weight` reads serve dequantized tensors at the
/// target `dtype`, while all other tensors (biases, non-quant weights
/// like `final_layer.linear.weight`) remain mmap'd zero-copy.
///
/// Quantization scheme (from `base_model_int8/quantization_config.json`):
/// per-channel symmetric INT8 weight-only quant. Each Linear's weight is
/// stored as:
///
/// - `<module>.weight_int8`: rank-2 I8 tensor `(out, in)` with values in
///   [-127, 127].
/// - `<module>.weight_scale`: rank-1 F32 tensor `(out,)` holding the
///   per-output-channel scale.
///
/// Dequant: `weight[i, j] = scale[i] * int8[i, j]`.
///
/// Because candle 0.10 has no native I8 dtype, this routine reads the
/// raw bytes from the mmap'd shard, reinterprets each byte as a signed
/// `i8`, casts to f32, broadcast-multiplies by the scale, and casts to
/// `dtype` for storage in the overlay.
///
/// # Safety
///
/// Wraps `MmapedSafetensors::multi`; the mmap aliasing safety contract
/// of [`crate::weights::open_sharded_safetensors`] applies.
pub unsafe fn open_sharded_safetensors_int8<P>(
    dir: P,
    dtype: DType,
    device: &Device,
) -> Result<(VarBuilder<'static>, Int8DequantStats)>
where
    P: AsRef<Path>,
{
    let dir = dir.as_ref();
    let shards = list_safetensor_shards(dir)?;
    tracing::info!(
        "opening {} INT8 safetensor shards from {}",
        shards.len(),
        dir.display()
    );
    let base = unsafe { MmapedSafetensors::multi(&shards)? };

    let overrides = build_int8_overrides(&base, dtype, device)?;
    let stats = Int8DequantStats {
        modules: overrides.len(),
    };
    tracing::info!("INT8 dequant: materialized {} modules", stats.modules);

    let backend = OverlayBackend::new(overrides, base);
    let vb = VarBuilder::from_backend(Box::new(backend), dtype, device.clone());
    Ok((vb, stats))
}

/// Open a sharded INT8-quantized safetensors checkpoint AND pre-merge a
/// LoRA on top of the dequantized weights. For modules covered by both
/// the INT8 quant and a LoRA, the final override is
/// `dequant(int8) + multiplier * lora_up @ lora_down`. Non-LoRA INT8
/// modules pass through their dequantized weight; non-quantized non-LoRA
/// tensors (biases, RmsNorm weights, the final-layer linear) remain
/// mmap'd zero-copy.
///
/// Returns the `VarBuilder` plus two stats blobs so callers can sanity
/// check that the dequant + merge both attached cleanly.
///
/// # Safety
///
/// Wraps `MmapedSafetensors::multi`; the mmap aliasing safety contract
/// of [`crate::weights::open_sharded_safetensors`] applies.
pub unsafe fn open_sharded_safetensors_int8_with_lora<P, L>(
    dir: P,
    lora_path: L,
    multiplier: f32,
    dtype: DType,
    merge_dtype: DType,
    device: &Device,
) -> Result<(VarBuilder<'static>, Int8DequantStats, LoraOverlayStats)>
where
    P: AsRef<Path>,
    L: AsRef<Path>,
{
    let dir = dir.as_ref();
    let shards = list_safetensor_shards(dir)?;
    tracing::info!(
        "opening {} INT8 safetensor shards from {} (with LoRA overlay from {})",
        shards.len(),
        dir.display(),
        lora_path.as_ref().display()
    );
    let base = unsafe { MmapedSafetensors::multi(&shards)? };

    // Phase 1: INT8 dequant. Store at the final overlay dtype.
    let mut int8_overrides = build_int8_overrides(&base, dtype, device)?;
    let int8_stats = Int8DequantStats {
        modules: int8_overrides.len(),
    };
    tracing::info!(
        "INT8 dequant: materialized {} modules",
        int8_stats.modules
    );

    // Phase 2: build LoRA overrides with a provider that REMOVES the
    // matching entry from `int8_overrides` (taking ownership). This
    // keeps net resident GPU memory at one-DiT-worth — each LoRA-merged
    // tensor replaces the int8 dequant tensor it shadows, rather than
    // doubling up. Non-quantized LoRA-attached modules (final_layer.linear
    // et al.) still pick up the LoRA via the base-mmap fallback. The
    // `RefCell` is a single-thread mutability shim so the closure can
    // mutate the map while we keep ownership of it in this scope; the
    // closure runs sequentially inside `build_lora_overrides_from`.
    let lora = load_lora(lora_path.as_ref())
        .map_err(|e| candle_core::Error::Msg(format!("load_lora: {e}")))?;
    let int8_cell = std::cell::RefCell::new(&mut int8_overrides);
    let (lora_overrides, lora_stats) = build_lora_overrides_from(
        &lora,
        multiplier,
        merge_dtype,
        device,
        // Per-iter cast back to `dtype` so the merge intermediates are
        // freed per iteration. With `merge_dtype == dtype` this is a noop.
        Some(dtype),
        |name| {
            // Pop the int8 dequant if present, releasing its slot so the
            // upcoming LoRA-merged tensor doesn't double-occupy memory.
            if let Some(t) = int8_cell.borrow_mut().remove(name) {
                return Ok(Some(t));
            }
            if base.get(name).is_err() {
                return Ok(None);
            }
            Ok(Some(base.load(name, device)?))
        },
    )?;
    drop(int8_cell);
    tracing::info!(
        "LoRA overlay (INT8 base): merged {} of {} modules ({} skipped, {} int8-only modules kept)",
        lora_stats.merged,
        lora.len(),
        lora_stats.skipped.len(),
        int8_overrides.len(),
    );

    // Phase 3: union. `int8_overrides` now holds only the entries LoRA
    // did NOT consume (i.e. INT8-only modules). `lora_overrides` holds
    // the merged entries at `dtype`. They are disjoint by construction.
    let mut final_overrides = int8_overrides;
    for (k, v) in lora_overrides {
        final_overrides.insert(k, v);
    }

    let backend = OverlayBackend::new(final_overrides, base);
    let vb = VarBuilder::from_backend(Box::new(backend), dtype, device.clone());
    Ok((vb, int8_stats, lora_stats))
}

fn build_int8_overrides(
    base: &MmapedSafetensors,
    dtype: DType,
    device: &Device,
) -> Result<HashMap<String, Tensor>> {
    // Collect (module_path, weight_int8_name) pairs deterministically.
    let mut quant_names: Vec<String> = base
        .tensors()
        .into_iter()
        .map(|(n, _)| n)
        .filter(|n| n.ends_with(".weight_int8"))
        .collect();
    quant_names.sort();

    let mut overrides = HashMap::with_capacity(quant_names.len());
    for q_name in &quant_names {
        let weight_key = q_name
            .strip_suffix("_int8")
            .ok_or_else(|| {
                candle_core::Error::Msg(format!(
                    "internal: {q_name} missing _int8 suffix after filter"
                ))
            })?
            .to_string();
        let scale_key = format!("{weight_key}_scale");

        let q_view = base.get(q_name)?;
        if q_view.dtype() != safetensors::Dtype::I8 {
            return Err(candle_core::Error::Msg(format!(
                "{q_name}: expected I8 dtype, got {:?}",
                q_view.dtype()
            )));
        }
        let shape = q_view.shape();
        if shape.len() != 2 {
            return Err(candle_core::Error::Msg(format!(
                "{q_name}: expected rank-2 weight, got shape {shape:?}"
            )));
        }
        let (out_features, in_features) = (shape[0], shape[1]);
        let bytes = q_view.data();
        let expected = out_features * in_features;
        if bytes.len() != expected {
            return Err(candle_core::Error::Msg(format!(
                "{q_name}: byte length {} != out*in = {}*{} = {}",
                bytes.len(),
                out_features,
                in_features,
                expected
            )));
        }

        // Reinterpret raw bytes as signed i8, cast to f32. `b as i8` on a u8
        // produces the right two's-complement value; the explicit cast through
        // i8 is what gives us the sign.
        let mut f32_buf: Vec<f32> = Vec::with_capacity(bytes.len());
        for &b in bytes {
            f32_buf.push((b as i8) as f32);
        }
        let q_tensor =
            Tensor::from_vec(f32_buf, (out_features, in_features), device)?;

        // Per-channel scale: F32 (out,). Broadcast over the in_features axis.
        let scale = base.load(&scale_key, device)?.to_dtype(DType::F32)?;
        if scale.dims() != [out_features] {
            return Err(candle_core::Error::Msg(format!(
                "{scale_key}: shape {:?} != ({},)",
                scale.dims(),
                out_features
            )));
        }
        let scale = scale.unsqueeze(1)?;
        let dequant = q_tensor.broadcast_mul(&scale)?.to_dtype(dtype)?;
        overrides.insert(weight_key, dequant);
    }
    Ok(overrides)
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

    /// Build a tiny safetensors with one quantized linear plus a non-quant
    /// bias and a non-quant fall-through weight. Returns the expected
    /// dequantized values for the quant module.
    fn write_int8_tiny(path: &std::path::Path) -> Vec<f32> {
        // Quantized: linear.weight_int8 shape (3, 4) with hand-picked
        // signed values, linear.weight_scale shape (3,), linear.bias (3,).
        // Also: other.weight (2, 2) F32 ones, unrelated.
        let int8_vals: Vec<i8> = vec![
            1, -2, 3, -4, // row 0
            5, -6, 7, -8, // row 1
            -1, 2, -3, 4, // row 2
        ];
        let scales: Vec<f32> = vec![0.5, 0.25, 1.0];
        let expected: Vec<f32> = int8_vals
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f32) * scales[i / 4])
            .collect();

        // i8 bytes are bit-identical to u8 bytes under two's complement.
        let int8_bytes: Vec<u8> = int8_vals.iter().map(|&v| v as u8).collect();
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|f| f.to_le_bytes()).collect();
        let bias_vals: Vec<f32> = vec![0.1, 0.2, 0.3];
        let bias_bytes: Vec<u8> =
            bias_vals.iter().flat_map(|f| f.to_le_bytes()).collect();

        let other_vals: Vec<f32> = vec![1.0; 4];
        let other_bytes: Vec<u8> =
            other_vals.iter().flat_map(|f| f.to_le_bytes()).collect();

        let mut tensors: BTreeMap<&str, TensorView> = BTreeMap::new();
        tensors.insert(
            "linear.weight_int8",
            TensorView::new(safetensors::Dtype::I8, vec![3, 4], &int8_bytes).unwrap(),
        );
        tensors.insert(
            "linear.weight_scale",
            TensorView::new(safetensors::Dtype::F32, vec![3], &scale_bytes).unwrap(),
        );
        tensors.insert(
            "linear.bias",
            TensorView::new(safetensors::Dtype::F32, vec![3], &bias_bytes).unwrap(),
        );
        tensors.insert(
            "other.weight",
            TensorView::new(safetensors::Dtype::F32, vec![2, 2], &other_bytes).unwrap(),
        );
        safetensors::serialize_to_file(&tensors, None, path).unwrap();
        expected
    }

    #[test]
    fn int8_overlay_dequants_and_passes_through_non_quant() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let expected = write_int8_tiny(&path);

        let dev = Device::Cpu;
        let base = unsafe { MmapedSafetensors::new(&path).unwrap() };

        let overrides = build_int8_overrides(&base, DType::F32, &dev).unwrap();
        assert_eq!(overrides.len(), 1);
        let dequant = overrides.get("linear.weight").expect("linear.weight override");
        let dequant_vals: Vec<f32> = dequant.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(dequant_vals.len(), expected.len());
        for (g, e) in dequant_vals.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-6, "got {g} expected {e}");
        }

        // OverlayBackend resolves linear.weight via the override and
        // linear.bias / other.weight via the mmap fall-through.
        let backend = OverlayBackend::new(overrides, base);

        let w = backend
            .get(
                Shape::from((3, 4)),
                "linear.weight",
                Init::Const(0.0),
                DType::F32,
                &dev,
            )
            .unwrap();
        let w_vals: Vec<f32> = w.flatten_all().unwrap().to_vec1().unwrap();
        for (g, e) in w_vals.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-6);
        }

        let b = backend
            .get(
                Shape::from((3,)),
                "linear.bias",
                Init::Const(0.0),
                DType::F32,
                &dev,
            )
            .unwrap();
        let b_vals: Vec<f32> = b.flatten_all().unwrap().to_vec1().unwrap();
        for (g, e) in b_vals.iter().zip([0.1, 0.2, 0.3].iter()) {
            assert!((g - e).abs() < 1e-6);
        }

        let o = backend
            .get(
                Shape::from((2, 2)),
                "other.weight",
                Init::Const(0.0),
                DType::F32,
                &dev,
            )
            .unwrap();
        let o_vals: Vec<f32> = o.flatten_all().unwrap().to_vec1().unwrap();
        assert!(o_vals.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn int8_plus_lora_composes_dequant_then_delta() {
        // Composed path: INT8 dequant produces `linear.weight`, then LoRA
        // adds `multiplier * lora_up @ lora_down` on top.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let dequant_expected = write_int8_tiny(&path);

        let dev = Device::Cpu;
        let base = unsafe { MmapedSafetensors::new(&path).unwrap() };

        // INT8 dequant for the quantized linear, materialized at F32.
        let int8_overrides = build_int8_overrides(&base, DType::F32, &dev).unwrap();
        assert!(int8_overrides.contains_key("linear.weight"));

        // LoRA: rank-1 down (1,4) and up (3,1), both ones → delta = ones(3,4).
        let down = Tensor::ones((1, 4), DType::F32, &dev).unwrap();
        let up = Tensor::ones((3, 1), DType::F32, &dev).unwrap();
        let mut lora = HashMap::new();
        lora.insert(
            "linear".to_string(),
            LoraEntry {
                lora_down: down,
                lora_up: vec![up],
                alpha_scale: 1.0,
            },
        );

        // Compose: provider checks INT8 overrides first, falls back to mmap.
        let (lora_overrides, lora_stats) = build_lora_overrides_from(
            &lora,
            1.0,
            DType::F32,
            &dev,
            None,
            |name| {
                if let Some(t) = int8_overrides.get(name) {
                    return Ok(Some(t.clone()));
                }
                if base.get(name).is_err() {
                    return Ok(None);
                }
                Ok(Some(base.load(name, &dev).unwrap()))
            },
        )
        .unwrap();
        assert_eq!(lora_stats.merged, 1);
        assert!(lora_stats.skipped.is_empty());

        // Final overlay: LoRA-merged values for `linear.weight`.
        let merged = lora_overrides.get("linear.weight").unwrap();
        let merged_vals: Vec<f32> = merged.flatten_all().unwrap().to_vec1().unwrap();
        for (g, dq) in merged_vals.iter().zip(dequant_expected.iter()) {
            // delta = 1.0 → merged should be dequant + 1.0.
            assert!(
                (g - (dq + 1.0)).abs() < 1e-5,
                "got {g}, expected dequant({dq}) + 1.0"
            );
        }
    }

    #[test]
    fn int8_overlay_supports_bf16_target_dtype() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let expected = write_int8_tiny(&path);

        let dev = Device::Cpu;
        let base = unsafe { MmapedSafetensors::new(&path).unwrap() };
        let overrides = build_int8_overrides(&base, DType::BF16, &dev).unwrap();
        let dequant = overrides.get("linear.weight").unwrap();
        assert_eq!(dequant.dtype(), DType::BF16);
        // Round-trip through f32 and check approx equality. BF16 has ~7 bit
        // mantissa precision, so our small values should land within 1/128.
        let dequant_f32 = dequant.to_dtype(DType::F32).unwrap();
        let vals: Vec<f32> = dequant_f32.flatten_all().unwrap().to_vec1().unwrap();
        for (g, e) in vals.iter().zip(expected.iter()) {
            assert!(
                (g - e).abs() < 0.05,
                "bf16 dequant mismatch: got {g}, expected {e}"
            );
        }
    }
}
