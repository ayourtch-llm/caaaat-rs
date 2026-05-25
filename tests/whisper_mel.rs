//! Parity test for the Whisper feature extractor: mel filterbank
//! constructor + the end-to-end wav → log-mel chain HF's
//! `WhisperFeatureExtractor` implements.

mod common;

use caaaat_rs::modules::whisper::{mel_filter_bank_slaney, WhisperFeatureExtractor};
use candle_core::{Device, Tensor};
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    whisper_mel` from the project root";

#[test]
fn filter_bank_slaney_201_128_0_8000_16000() {
    let rel = "whisper_mel/filter_bank_slaney_201_128_0_8000_16000";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let fb_vec = mel_filter_bank_slaney(201, 128, 0.0, 8000.0, 16000);
    let got = Tensor::from_vec(fb_vec, (201, 128), &Device::Cpu).expect("from_vec");
    // Filterbank uses analytic formulas; bit-exact in f32 is reasonable.
    assert_allclose(&got, &fix["out_mel_filters"], 1e-6, 1e-6, rel);
}

fn check_extract(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let fe = WhisperFeatureExtractor::whisper_large_v3();
    let wav: Vec<f32> = fix["in_wav"].to_vec1::<f32>().expect("wav vec");
    let got = fe.extract(&wav, &Device::Cpu).expect("extract");
    // STFT + mel + log10 accumulates ~1e-4 vs HF's float64 internals;
    // HF's _np_extract_fbank_features doc itself notes "1e-5 tolerance"
    // vs Whisper's torch reference. 2e-4 leaves headroom on the
    // longest 5-s case without hiding implementation drift.
    assert_allclose(&got, &fix["out_features"], 2e-4, 2e-4, rel);
}

#[test]
fn extract_wav1s_seed7000() {
    check_extract("whisper_mel/extract_wav1s_seed7000");
}

#[test]
fn extract_wav5s_seed7001() {
    check_extract("whisper_mel/extract_wav5s_seed7001");
}
