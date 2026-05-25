//! Loading sharded safetensors checkpoints into a `candle_nn::VarBuilder`.
//!
//! HuggingFace-style diffusion checkpoints split the model state-dict
//! across `*-NNNNN-of-NNNNN.safetensors` shards alongside an
//! `*.index.json` mapping each tensor name to its shard. candle's
//! `MmapedSafetensors::multi` already indexes a slice of shard files by
//! tensor name internally, so the only piece we need on top is the glob
//! that finds the shards.
//!
//! ```no_run
//! use caaaat_rs::weights::open_sharded_safetensors;
//! use candle_core::Device;
//! let vb = unsafe {
//!     open_sharded_safetensors("tmp/LongCat-Video-Avatar-1.5/base_model", &Device::Cpu)?
//! };
//! # Ok::<(), candle_core::Error>(())
//! ```

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Result};
use candle_nn::VarBuilder;

/// Find every `*.safetensors` file in `dir` and return them sorted by
/// filename — for HF sharding the filenames sort lexicographically the
/// same as their shard index. Helps make multi-shard loads deterministic.
pub fn list_safetensor_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir)
        .map_err(|e| candle_core::Error::Msg(format!("read_dir {}: {e}", dir.display())))?
    {
        let entry = entry
            .map_err(|e| candle_core::Error::Msg(format!("read_dir entry: {e}")))?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            paths.push(path);
        }
    }
    if paths.is_empty() {
        return Err(candle_core::Error::Msg(format!(
            "no .safetensors files found in {}",
            dir.display()
        )));
    }
    paths.sort();
    Ok(paths)
}

/// Open a sharded safetensors checkpoint directory and return a
/// `VarBuilder` reading from all shards. Tensors load as fp32 by default;
/// pass a different `dtype` for half-precision inference.
///
/// **Safety:** wraps `candle_nn::VarBuilder::from_mmaped_safetensors`,
/// which is unsafe because the underlying mmap reads from disk in-place —
/// modifying the files while the VarBuilder is live is undefined
/// behavior. In practice this is fine for read-only inference.
///
/// # Errors
/// - The directory doesn't exist or contains no `*.safetensors` files.
/// - mmap of any shard fails (typically: file too large for address
///   space, or the file is corrupt).
pub unsafe fn open_sharded_safetensors<P: AsRef<Path>>(
    dir: P,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    unsafe { open_sharded_safetensors_with_dtype(dir, DType::F32, device) }
}

/// Same as [`open_sharded_safetensors`] but explicit about the target dtype
/// (useful when loading bf16 weights at native precision).
pub unsafe fn open_sharded_safetensors_with_dtype<P: AsRef<Path>>(
    dir: P,
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    let dir = dir.as_ref();
    let shards = list_safetensor_shards(dir)?;
    tracing::info!(
        "opening {} safetensor shards from {}",
        shards.len(),
        dir.display()
    );
    unsafe { VarBuilder::from_mmaped_safetensors(&shards, dtype, device) }
}
