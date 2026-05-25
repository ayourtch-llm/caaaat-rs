//! Real-file smoke test for the LoRA loader, against
//! `tmp/LongCat-Video-Avatar-1.5/lora/dmd_lora.safetensors` (the
//! 8-step distill LoRA shipped with the Avatar-1.5 checkpoint).
//!
//! Skips cleanly if the file isn't present. Only asserts structure:
//! correct parse count, alpha_scale value, and a handful of expected
//! module-name → n_seperate mappings. We don't compare deltas
//! numerically here — the per-tensor matmul is unit-tested in
//! `src/modules/lora.rs` and the file-format checks would catch any
//! parser drift.

use std::path::PathBuf;

use caaaat_rs::modules::lora::load_lora;

fn lora_path() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tmp");
    p.push("LongCat-Video-Avatar-1.5");
    p.push("lora");
    p.push("dmd_lora.safetensors");
    p
}

#[test]
fn loads_dmd_lora_with_expected_structure() {
    let path = lora_path();
    if !path.exists() {
        eprintln!("skipping LoRA smoke: {} not present", path.display());
        return;
    }

    let lora = load_lora(&path).expect("load dmd_lora.safetensors");

    // 336 LoRA modules per the Python LoRANetwork.
    assert_eq!(
        lora.len(),
        336,
        "expected 336 LoRA modules (12 per block × 28 blocks for avatar)"
    );

    // Pick a representative qkv module (n_seperate=3).
    let qkv = lora
        .get("blocks.0.attn.qkv")
        .expect("blocks.0.attn.qkv parsed");
    assert_eq!(qkv.lora_up.len(), 3, "qkv n_seperate should be 3");
    assert_eq!(qkv.lora_down.dims(), &[3 * 128, 4096]);
    for up in &qkv.lora_up {
        assert_eq!(up.dims(), &[4096, 128]);
    }
    // alpha=64 / dim=128 = 0.5.
    assert!((qkv.alpha_scale - 0.5).abs() < 1e-6);

    // kv_linear (cross_attn): n_seperate=2.
    let kv = lora
        .get("blocks.0.cross_attn.kv_linear")
        .expect("kv_linear parsed");
    assert_eq!(kv.lora_up.len(), 2);
    assert_eq!(kv.lora_down.dims(), &[2 * 128, 4096]);

    // Single-group module (proj).
    let proj = lora
        .get("blocks.0.attn.proj")
        .expect("blocks.0.attn.proj parsed");
    assert_eq!(proj.lora_up.len(), 1);
    assert_eq!(proj.lora_down.dims(), &[128, 4096]);
    assert_eq!(proj.lora_up[0].dims(), &[4096, 128]);
}
