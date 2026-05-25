//! Smoke test for the sharded safetensors loader.
//!
//! Looks for the real LongCat-Video-Avatar-1.5 base_model checkpoint
//! under `tmp/`; if absent, the test logs a skip rather than failing
//! (CI without the 14 GB checkpoint shouldn't be a hard failure).

use std::path::PathBuf;

use caaaat_rs::weights::open_sharded_safetensors;
use candle_core::Device;

#[test]
fn smoke_open_avatar_base_model() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tmp")
        .join("LongCat-Video-Avatar-1.5")
        .join("base_model");
    if !dir.exists() {
        eprintln!("skipping: {} not present (real checkpoint required)", dir.display());
        return;
    }

    let vb = unsafe { open_sharded_safetensors(&dir, &Device::Cpu).expect("open shards") };

    // The first weight in the index — exists in every variant of the DiT.
    // We don't construct the whole model (would take 14 GB of mmap-resident
    // address space and the avatar variant isn't ported yet); just verify a
    // single known tensor reads at the right shape.
    //
    // From `diffusion_pytorch_model.safetensors.index.json`:
    //   x_embedder.proj.weight  → Conv3d(in_chans=16, embed_dim=4096,
    //                              kernel=patch_size=(1,2,2))
    //   shape: (4096, 16, 1, 2, 2)
    let w = vb
        .pp("x_embedder")
        .pp("proj")
        .get((4096, 16, 1, 2, 2), "weight")
        .expect("x_embedder.proj.weight");
    assert_eq!(w.dims(), &[4096, 16, 1, 2, 2]);
}
