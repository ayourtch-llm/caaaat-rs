//! Parity test for the ITU-R BS.1770-4 loudness normalizer port.
//! Validates both the integrated_loudness measurement and the
//! `_loudness_norm` (skip-if-|L|>100, else scale to -23 LUFS) wrapper.

mod common;

use caaaat_rs::audio_preprocess::{integrated_loudness, loudness_norm};
use candle_core::{Device, Tensor};
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    loudness_norm` from the project root";

fn read_scalar_i64(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let rate = read_scalar_i64(&fix["meta_rate"]);
    let wav: Vec<f32> = fix["in_wav"].to_vec1::<f32>().expect("wav vec");

    // 1. integrated_loudness: should match pyloudnorm at ~1e-6 in fp64.
    let want_loudness = fix["out_loudness"].to_vec1::<f64>().expect("loudness vec")[0];
    let got_loudness = integrated_loudness(&wav, rate);
    let abs_err = (got_loudness - want_loudness).abs();
    assert!(
        abs_err < 1e-6,
        "[{rel}] integrated_loudness mismatch: got {got_loudness}, want {want_loudness} (abs_err {abs_err})"
    );

    // 2. loudness_norm output. The gain itself is fp64 → cast to fp32
    //    for the multiply, so the per-sample atol is ~1 ulp of the
    //    scaled audio.
    let got = loudness_norm(&wav, rate);
    let got_tensor = Tensor::from_vec(got, wav.len(), &Device::Cpu).expect("from_vec");
    assert_allclose(&got_tensor, &fix["out_normalized"], 1e-6, 1e-6, rel);
}

#[test]
fn d2s_seed9000() {
    check("loudness_norm/d2s_seed9000");
}

#[test]
fn d5s_seed9001() {
    check("loudness_norm/d5s_seed9001");
}

#[test]
fn d10s_seed9002() {
    check("loudness_norm/d10s_seed9002");
}
