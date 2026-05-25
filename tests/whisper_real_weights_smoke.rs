//! Smoke test that loads the real Whisper-Large v3 checkpoint shipped
//! with LongCat-Avatar-1.5 and runs the encoder on a synthetic 30 s
//! mel input. If the test passes, every state-dict key our port names
//! exists in the checkpoint — the architecture matches.
//!
//! Skips with a log line when the checkpoint directory is not present
//! (CI without the ~3 GB Whisper weights shouldn't be a hard failure).

use std::path::PathBuf;

use caaaat_rs::modules::whisper::{WhisperEncoder, WhisperEncoderConfig};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

fn whisper_path() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tmp")
        .join("LongCat-Video-Avatar-1.5")
        .join("whisper-large-v3")
        .join("model.safetensors");
    if p.exists() { Some(p) } else { None }
}

#[test]
fn smoke_load_whisper_large_v3() {
    let Some(path) = whisper_path() else {
        eprintln!("skipping: whisper-large-v3/model.safetensors not present");
        return;
    };
    let device = Device::Cpu;
    // SAFETY: read-only mmap of a file we don't modify for the test's duration.
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &device)
            .expect("open whisper-large-v3/model.safetensors")
    };
    // The HF state-dict prefixes every encoder key with `model.encoder.`.
    let encoder_vb = vb.pp("model").pp("encoder");

    let cfg = WhisperEncoderConfig::large_v3();
    let encoder = WhisperEncoder::new(cfg, encoder_vb).expect("WhisperEncoder::new (large v3)");

    // 30 s of zero-padded mel: (1, 128, 3000). T_mel must equal
    // 2 * max_source_positions; HF asserts that explicitly.
    let t_mel = 2 * cfg.max_source_positions;
    let mel = Tensor::zeros(
        (1, cfg.num_mel_bins, t_mel),
        DType::F32,
        &device,
    )
    .expect("alloc mel");

    let out = encoder.forward(&mel).expect("encoder.forward");
    let (b, t_enc, d) = out.dims3().expect("dims3");
    assert_eq!(b, 1);
    assert_eq!(t_enc, cfg.max_source_positions);
    assert_eq!(d, cfg.d_model);
}
