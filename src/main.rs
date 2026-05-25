//! caaaat-rs CLI — for now, a smoke driver that confirms the runtime
//! and weight loader work against a real checkpoint.
//!
//! Usage:
//!   cargo run --release -- <path/to/checkpoint-dir>
//!
//! Where `<checkpoint-dir>` contains the `*-NNNNN-of-NNNNN.safetensors`
//! shards (e.g. `tmp/LongCat-Video-Avatar-1.5/base_model`).

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use caaaat_rs::weights::{list_safetensor_shards, open_sharded_safetensors};
use candle_core::Device;
use tracing::info;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("tmp/LongCat-Video-Avatar-1.5/base_model")
        });

    if !dir.exists() {
        bail!(
            "checkpoint directory {} not found.\n\
             Pass the path as the first argument or symlink the LongCat-Video-Avatar-1.5 \
             weights under tmp/.",
            dir.display()
        );
    }

    let device = Device::Cpu;
    info!(
        device = ?device,
        path = %dir.display(),
        "caaaat-rs: opening sharded checkpoint"
    );

    let shards = list_safetensor_shards(&dir).context("listing shards")?;
    info!("found {} shards", shards.len());
    for s in &shards {
        let bytes = std::fs::metadata(s)
            .map(|m| m.len())
            .unwrap_or(0);
        info!(
            "  {} ({:.2} GB)",
            s.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
            bytes as f64 / 1.0e9
        );
    }

    let vb = unsafe { open_sharded_safetensors(&dir, &device) }
        .context("opening sharded safetensors")?;

    // Sanity probe: the patch embedder weight is in every variant of the DiT.
    let probe = vb.pp("x_embedder").pp("proj").get_unchecked("weight")?;
    info!(
        "loaded x_embedder.proj.weight: shape {:?}, dtype {:?}",
        probe.dims(),
        probe.dtype()
    );

    info!(
        "all good. To run actual inference you also need: VAE port, text encoder, \
         and (for the local avatar checkpoint) the avatar DiT variant. See tmp/handover1.md."
    );
    Ok(())
}
