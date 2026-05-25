//! LoRA delta-merge support.
//!
//! Mirrors `lora_utils.py` + the `load_lora` / `enable_loras` flow on
//! `LongCatVideoTransformer3DModel`. We do **eager merge**: at load
//! time, read the LoRA safetensors file, compute the rank-`r` delta for
//! each target Linear, and add it to the base weight tensor before the
//! VarBuilder consumes it. The user gets a single static set of merged
//! weights — no runtime LoRA on/off toggle.
//!
//! Eager merge is the right default for our use case (Avatar DMD LoRA
//! shipped with the avatar-1.5 checkpoint, applied once and never
//! re-toggled). Runtime hot-swap would require either patching every
//! `Linear::forward` in the DiT or carrying a parallel LoRA module list
//! through the call graph — both heavier than the use case justifies.
//!
//! ## Naming convention
//!
//! The Python `LoRANetwork` uses `lora___lorahyphen___` as a path
//! escape because dots aren't allowed in `nn.Module.add_module` names.
//! `lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___attn___lorahyphen___qkv`
//! ↔ `blocks.0.attn.qkv`.
//!
//! Per Linear we get:
//!   `<lora_name>.alpha_scale`            scalar f32 = alpha / lora_dim
//!   `<lora_name>.lora_down.weight`       (n_seperate * lora_dim, in_dim)
//!   `<lora_name>.lora_up.weight`         (out_dim, lora_dim)         if n_seperate=1
//!   `<lora_name>.lora_up.blocks.i.weight` (out_dim / n_seperate, lora_dim) per i
//!
//! ## `n_seperate` handling
//!
//! Some LoRAs split the up-projection across "groups" — used for
//! concatenated projections like `qkv` (3 groups: Q, K, V) and
//! `kv_linear` (2 groups). The Python `LoRAUPParallel` forward chunks
//! `lora_down(x)` into N pieces along the last dim, runs each through
//! its own `lora_up.blocks.i`, and concatenates back. The weight-space
//! equivalent we want is:
//!
//!   delta_i = lora_up.blocks.i @ lora_down_chunk_i      # (out/N, in)
//!   delta   = cat(delta_i, dim=0)                       # (out, in)
//!
//! That delta gets added to the base weight (also `(out, in)`),
//! scaled by `alpha_scale * multiplier`.

use std::collections::HashMap;
use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use safetensors::SafeTensors;

/// Decode the `___lorahyphen___` escape back to dotted module path.
fn decode_module_path(name: &str) -> String {
    name.replace("lora___lorahyphen___", "")
        .replace("___lorahyphen___", ".")
}

/// Parsed LoRA module ready to apply as a weight-space delta.
#[derive(Debug)]
pub struct LoraEntry {
    /// `(n_seperate * lora_dim, in_dim)`
    pub lora_down: Tensor,
    /// One per group; each `(out_dim / n_seperate, lora_dim)`.
    /// For `n_seperate == 1` this is a single tensor.
    pub lora_up: Vec<Tensor>,
    /// `alpha / lora_dim` — scalar applied to the delta before adding.
    pub alpha_scale: f32,
}

impl LoraEntry {
    /// Compute the full weight delta (out_dim, in_dim) on `device` at `dtype`.
    /// Multiplier is multiplied through `alpha_scale` — defaults to `1.0`.
    pub fn delta(&self, multiplier: f32, dtype: DType, device: &Device) -> Result<Tensor> {
        let scale = (self.alpha_scale * multiplier) as f64;
        let lora_down = self.lora_down.to_device(device)?.to_dtype(dtype)?;

        // Single-group fast path.
        if self.lora_up.len() == 1 {
            let lora_up = self.lora_up[0].to_device(device)?.to_dtype(dtype)?;
            let delta = lora_up.matmul(&lora_down)?;
            return delta.affine(scale, 0.0);
        }

        // Multi-group: split lora_down rows into N chunks along dim 0,
        // multiply per-group, then concat along dim 0.
        //
        // lora_down: (N * r, in)  -> N chunks of (r, in)
        // lora_up.i: (out/N, r)
        // delta_i:   (out/N, in)
        // delta:     cat dim 0  → (out, in)
        let n_groups = self.lora_up.len();
        let (rows, _in_dim) = lora_down.dims2()?;
        debug_assert_eq!(
            rows % n_groups,
            0,
            "lora_down rows {} not divisible by n_seperate {}",
            rows,
            n_groups
        );
        let r = rows / n_groups;
        let mut parts = Vec::with_capacity(n_groups);
        for (i, up) in self.lora_up.iter().enumerate() {
            let down_chunk = lora_down.narrow(0, i * r, r)?;
            let up = up.to_device(device)?.to_dtype(dtype)?;
            let part = up.matmul(&down_chunk)?;
            parts.push(part);
        }
        let cat = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)?;
        cat.affine(scale, 0.0)
    }
}

/// Load a LoRA safetensors file into `{ module_path: LoraEntry }`.
/// `module_path` is the dotted Linear name (e.g. `blocks.0.attn.qkv`) —
/// the merge step appends `.weight` to look the target up in the
/// base-model state dict.
pub fn load_lora(path: impl AsRef<Path>) -> anyhow::Result<HashMap<String, LoraEntry>> {
    let bytes = std::fs::read(path.as_ref())?;
    let st = SafeTensors::deserialize(&bytes)?;
    // Group keys by their LoRA module prefix.
    let mut groups: HashMap<String, LoraGroup> = HashMap::new();
    for (name, _) in st.tensors() {
        // Determine which LoRA module this tensor belongs to.
        let (lora_name, kind) = if let Some(rest) = name.strip_suffix(".lora_down.weight") {
            (rest.to_string(), TensorKind::Down)
        } else if let Some(rest) = name.strip_suffix(".lora_up.weight") {
            (rest.to_string(), TensorKind::Up(0))
        } else if let Some(rest) = name.strip_suffix(".alpha_scale") {
            (rest.to_string(), TensorKind::Alpha)
        } else if let Some(idx_str) = name.rsplit(".lora_up.blocks.").nth(0) {
            // e.g. ".../lora_up.blocks.2.weight" → idx_str = "2.weight"
            let idx = idx_str
                .split('.')
                .next()
                .and_then(|s| s.parse::<usize>().ok());
            let lora_name = name
                .split(".lora_up.blocks.")
                .next()
                .map(str::to_string);
            match (idx, lora_name) {
                (Some(i), Some(n)) => (n, TensorKind::Up(i)),
                _ => continue,
            }
        } else {
            continue;
        };
        let entry = groups.entry(lora_name).or_default();
        entry.add(kind, &st, &name)?;
    }

    // Convert raw groups to LoraEntry's keyed by the dotted module path.
    let mut out = HashMap::with_capacity(groups.len());
    for (lora_name, g) in groups {
        let entry = g.finalize(&lora_name)?;
        let module_path = decode_module_path(&lora_name);
        out.insert(module_path, entry);
    }
    Ok(out)
}

enum TensorKind {
    Down,
    Up(usize),
    Alpha,
}

#[derive(Default)]
struct LoraGroup {
    down: Option<Tensor>,
    up_blocks: Vec<Option<Tensor>>,
    up_single: Option<Tensor>,
    alpha_scale: Option<f32>,
}

impl LoraGroup {
    fn add(&mut self, kind: TensorKind, st: &SafeTensors<'_>, name: &str) -> anyhow::Result<()> {
        let view = st.tensor(name)?;
        match kind {
            TensorKind::Alpha => {
                // `alpha_scale` is a 0-D f32 scalar.
                let v = bytes_to_f32_scalar(view.data())?;
                self.alpha_scale = Some(v);
            }
            TensorKind::Down => {
                self.down = Some(tensor_from_view(view, &Device::Cpu)?);
            }
            TensorKind::Up(i) => {
                if let TensorKind::Up(_) = kind {
                    // Single-block (i==0 with no further blocks) and
                    // multi-block (i==0..N) are disambiguated at
                    // finalize time. Resize the vec lazily.
                    if self.up_blocks.len() <= i {
                        self.up_blocks.resize_with(i + 1, || None);
                    }
                    let t = tensor_from_view(view, &Device::Cpu)?;
                    // The single-block name has no `blocks.` segment;
                    // distinguish by storing in `up_single` if no `blocks.`
                    // pattern fired here. We detect that by checking the
                    // original name.
                    if name.contains(".lora_up.blocks.") {
                        self.up_blocks[i] = Some(t);
                    } else {
                        self.up_single = Some(t);
                    }
                }
            }
        }
        Ok(())
    }

    fn finalize(self, lora_name: &str) -> anyhow::Result<LoraEntry> {
        let down = self
            .down
            .ok_or_else(|| anyhow::anyhow!("LoRA {lora_name}: missing lora_down.weight"))?;
        let alpha_scale = self
            .alpha_scale
            .ok_or_else(|| anyhow::anyhow!("LoRA {lora_name}: missing alpha_scale"))?;
        let lora_up = if let Some(single) = self.up_single {
            anyhow::ensure!(
                self.up_blocks.iter().all(|b| b.is_none()),
                "LoRA {lora_name}: both single lora_up.weight and lora_up.blocks.* present"
            );
            vec![single]
        } else {
            let blocks: Vec<Tensor> = self
                .up_blocks
                .into_iter()
                .enumerate()
                .map(|(i, t)| {
                    t.ok_or_else(|| anyhow::anyhow!("LoRA {lora_name}: missing lora_up.blocks.{i}"))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            anyhow::ensure!(
                !blocks.is_empty(),
                "LoRA {lora_name}: no lora_up tensors"
            );
            blocks
        };
        Ok(LoraEntry {
            lora_down: down,
            lora_up,
            alpha_scale,
        })
    }
}

/// Apply a loaded LoRA to a state-dict map in place.
/// `weights` keys are dotted weight names (e.g. `blocks.0.attn.qkv.weight`).
/// `multiplier` is the per-network multiplier; pass `1.0` for default.
///
/// LoRA modules whose target `<module>.weight` isn't present in
/// `weights` are silently skipped (the Python `enable_loras` does the
/// same via `_get_module_by_name` try/except). Skipped modules are
/// reported in the returned `Vec<String>` so callers can sanity-check
/// coverage if they care.
pub fn merge_lora_into_weights(
    weights: &mut HashMap<String, Tensor>,
    lora: &HashMap<String, LoraEntry>,
    multiplier: f32,
) -> Result<Vec<String>> {
    let mut skipped = Vec::new();
    // Stable iteration so any error messages name modules deterministically.
    let mut module_paths: Vec<&String> = lora.keys().collect();
    module_paths.sort();
    for module_path in module_paths {
        let entry = &lora[module_path];
        let weight_key = format!("{module_path}.weight");
        let Some(base) = weights.get(&weight_key) else {
            skipped.push(module_path.clone());
            continue;
        };
        let delta = entry.delta(multiplier, base.dtype(), base.device())?;
        // Shape sanity: delta must match base.
        if delta.dims() != base.dims() {
            return Err(candle_core::Error::Msg(format!(
                "LoRA {module_path}: delta shape {:?} != base weight shape {:?}",
                delta.dims(),
                base.dims()
            )));
        }
        let merged = (base + delta)?;
        weights.insert(weight_key, merged);
    }
    Ok(skipped)
}

/// Materialize a safetensors `TensorView` into a candle `Tensor`.
/// LoRA tensors are small (rank-128 deltas), so the dtype-aware copy is
/// fine on CPU; callers can `to_device(...)` afterwards.
fn tensor_from_view(view: safetensors::tensor::TensorView<'_>, device: &Device) -> Result<Tensor> {
    let shape = view.shape();
    let dtype = match view.dtype() {
        safetensors::Dtype::F32 => DType::F32,
        safetensors::Dtype::F16 => DType::F16,
        safetensors::Dtype::BF16 => DType::BF16,
        safetensors::Dtype::F64 => DType::F64,
        safetensors::Dtype::I64 => DType::I64,
        safetensors::Dtype::I32 => DType::I64, // promote — candle has no I32
        other => {
            return Err(candle_core::Error::Msg(format!(
                "unsupported LoRA tensor dtype: {other:?}"
            )));
        }
    };
    Tensor::from_raw_buffer(view.data(), dtype, shape, device)
}

fn bytes_to_f32_scalar(bytes: &[u8]) -> anyhow::Result<f32> {
    anyhow::ensure!(bytes.len() == 4, "alpha_scale must be a 0-D f32 (4 bytes)");
    Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    fn decode_module_path_basic() {
        assert_eq!(
            decode_module_path(
                "lora___lorahyphen___blocks___lorahyphen___0___lorahyphen___attn___lorahyphen___qkv"
            ),
            "blocks.0.attn.qkv"
        );
        assert_eq!(
            decode_module_path("lora___lorahyphen___final___lorahyphen___head"),
            "final.head"
        );
    }

    #[test]
    fn single_group_delta_matches_matmul() {
        let dev = Device::Cpu;
        let down = Tensor::randn(0.0_f32, 1.0, &[4, 8], &dev).unwrap();
        let up = Tensor::randn(0.0_f32, 1.0, &[8, 4], &dev).unwrap();
        let entry = LoraEntry {
            lora_down: down.clone(),
            lora_up: vec![up.clone()],
            alpha_scale: 0.5,
        };
        let delta = entry.delta(2.0, DType::F32, &dev).unwrap();
        // Expected: 2.0 * 0.5 * (up @ down) = up @ down  (8x8)
        let expected = up.matmul(&down).unwrap();
        let diff = (&delta - &expected).unwrap().abs().unwrap();
        let max: f32 = diff.flatten_all().unwrap().max(0).unwrap().to_scalar().unwrap();
        assert!(max < 1e-5, "diff {max}");
    }

    #[test]
    fn multi_group_delta_matches_perchunk_concat() {
        let dev = Device::Cpu;
        // 3-group, in=8, lora_dim=2, out=12 (4 per group)
        let n_seperate = 3usize;
        let r = 2usize;
        let in_dim = 8usize;
        let out_per = 4usize;
        let down = Tensor::randn(0.0_f32, 1.0, &[n_seperate * r, in_dim], &dev).unwrap();
        let ups: Vec<Tensor> = (0..n_seperate)
            .map(|_| Tensor::randn(0.0_f32, 1.0, &[out_per, r], &dev).unwrap())
            .collect();
        let entry = LoraEntry {
            lora_down: down.clone(),
            lora_up: ups.clone(),
            alpha_scale: 1.0,
        };
        let delta = entry.delta(1.0, DType::F32, &dev).unwrap();
        assert_eq!(delta.dims(), &[n_seperate * out_per, in_dim]);
        // Manual: split down rows, matmul per group, cat dim 0.
        let mut parts = Vec::new();
        for i in 0..n_seperate {
            let chunk = down.narrow(0, i * r, r).unwrap();
            parts.push(ups[i].matmul(&chunk).unwrap());
        }
        let expected = Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0).unwrap();
        let diff = (&delta - &expected).unwrap().abs().unwrap();
        let max: f32 = diff.flatten_all().unwrap().max(0).unwrap().to_scalar().unwrap();
        assert!(max < 1e-5, "diff {max}");
    }

    #[test]
    fn merge_adds_delta_to_base_weight() {
        let dev = Device::Cpu;
        let base = Tensor::ones((8, 8), DType::F32, &dev).unwrap();
        let mut weights = HashMap::new();
        weights.insert("blocks.0.attn.proj.weight".to_string(), base.clone());

        let down = Tensor::ones((4, 8), DType::F32, &dev).unwrap();
        let up = Tensor::ones((8, 4), DType::F32, &dev).unwrap();
        let entry = LoraEntry {
            lora_down: down,
            lora_up: vec![up],
            alpha_scale: 1.0,
        };
        let mut lora = HashMap::new();
        lora.insert("blocks.0.attn.proj".to_string(), entry);

        let skipped = merge_lora_into_weights(&mut weights, &lora, 1.0).unwrap();
        assert!(skipped.is_empty());
        // up @ down = ones(8,4) @ ones(4,8) → matrix of 4s. + base ones → 5s.
        let merged = &weights["blocks.0.attn.proj.weight"];
        let vals: Vec<f32> = merged.flatten_all().unwrap().to_vec1().unwrap();
        assert!(vals.iter().all(|&v| (v - 5.0).abs() < 1e-5), "vals: {vals:?}");
    }

    #[test]
    fn merge_skips_missing_targets() {
        let dev = Device::Cpu;
        let mut weights: HashMap<String, Tensor> = HashMap::new();
        weights.insert(
            "blocks.0.attn.proj.weight".to_string(),
            Tensor::zeros((4, 4), DType::F32, &dev).unwrap(),
        );

        let down = Tensor::ones((2, 4), DType::F32, &dev).unwrap();
        let up = Tensor::ones((4, 2), DType::F32, &dev).unwrap();
        let entry = LoraEntry {
            lora_down: down,
            lora_up: vec![up],
            alpha_scale: 1.0,
        };
        let mut lora = HashMap::new();
        lora.insert("blocks.99.attn.proj".to_string(), entry);

        let skipped = merge_lora_into_weights(&mut weights, &lora, 1.0).unwrap();
        assert_eq!(skipped, vec!["blocks.99.attn.proj".to_string()]);
    }
}
