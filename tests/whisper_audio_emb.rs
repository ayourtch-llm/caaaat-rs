//! Fixture-driven parity test for the LongCat audio_emb extraction:
//! given 33 fake hidden_states (matching Whisper-v3's
//! `encoder_layers + 1` count), bucket-mean to 5 channels, linearly
//! interpolate from ENC_FPS=50 to the target video fps, stack to
//! `(B, T_video, 5, d)`. The Python reference uses
//! `F.interpolate(..., mode="linear", align_corners=False)`; the Rust
//! port reimplements that with `index_select`-style lo/hi gather.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::whisper::layer_bucket_and_interpolate;
use candle_core::Tensor;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    whisper_audio_emb` from the project root";

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let video_length = read_scalar(&fix["meta_video_length"]);
    let target_fps = read_scalar(&fix["meta_target_fps"]);
    let hiddens = collect_hiddens(&fix, 33);

    let got = layer_bucket_and_interpolate(&hiddens, video_length, target_fps)
        .expect("layer_bucket_and_interpolate");
    // Interpolation + bucket-mean accumulates a couple of fp32 ulps on
    // larger tensors; 5e-5 is comfortably above the worst observed
    // delta (~1.6e-5 on the b2_te80 case).
    assert_allclose(&got, &fix["out_audio_emb"], 5e-5, 5e-5, rel);
}

fn collect_hiddens(fix: &HashMap<String, Tensor>, count: usize) -> Vec<Tensor> {
    (0..count)
        .map(|i| {
            fix.get(&format!("in_hidden_{i}"))
                .unwrap_or_else(|| panic!("missing in_hidden_{i}"))
                .clone()
        })
        .collect()
}

#[test]
fn b1_te100_d16_v50_fps25() {
    check("whisper_audio_emb/b1_te100_d16_v50_fps25");
}

#[test]
fn b2_te80_d24_v40_fps25() {
    check("whisper_audio_emb/b2_te80_d24_v40_fps25");
}
