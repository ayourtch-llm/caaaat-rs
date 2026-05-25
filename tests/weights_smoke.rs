//! Smoke test for the sharded safetensors loader, plus a structural
//! smoke test that the full avatar transformer loads weights cleanly.
//!
//! Looks for the real LongCat-Video-Avatar-1.5 base_model checkpoint
//! under `tmp/`; if absent, the test logs a skip rather than failing
//! (CI without the 14 GB checkpoint shouldn't be a hard failure).

use std::path::PathBuf;

use caaaat_rs::modules::avatar::dit::{
    LongCatAvatarDitConfig, LongCatVideoAvatarTransformer3D,
};
use caaaat_rs::weights::open_sharded_safetensors;
use candle_core::Device;

fn avatar_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tmp")
        .join("LongCat-Video-Avatar-1.5")
        .join("base_model");
    if dir.exists() { Some(dir) } else { None }
}

#[test]
fn smoke_open_avatar_base_model() {
    let Some(dir) = avatar_dir() else {
        eprintln!("skipping: avatar base_model not present (14 GB checkpoint required)");
        return;
    };
    let vb = unsafe { open_sharded_safetensors(&dir, &Device::Cpu).expect("open shards") };
    let w = vb
        .pp("x_embedder")
        .pp("proj")
        .get((4096, 16, 1, 2, 2), "weight")
        .expect("x_embedder.proj.weight");
    assert_eq!(w.dims(), &[4096, 16, 1, 2, 2]);
}

/// Construct the full avatar DiT against the real checkpoint. This
/// exercises every state-dict key path the avatar module names — if any
/// prefix in our port is wrong, the loader will bail with a missing-
/// tensor error. Doesn't run a forward (would need ~14 GB of activations
/// plus the audio preprocessing chain), just structural state-dict parity.
#[test]
fn smoke_load_avatar_full() {
    let Some(dir) = avatar_dir() else {
        eprintln!("skipping: avatar base_model not present (14 GB checkpoint required)");
        return;
    };
    let vb = unsafe { open_sharded_safetensors(&dir, &Device::Cpu).expect("open shards") };
    let cfg = LongCatAvatarDitConfig::defaults_avatar_1_5();
    let model = LongCatVideoAvatarTransformer3D::new(cfg, vb);
    match model {
        Ok(_) => {} // every weight was found
        Err(e) => panic!("avatar DiT load failed against real checkpoint: {e}"),
    }
}
