//! Parity test for the avatar audio-windowing helper, the bridge
//! between `layer_bucket_and_interpolate`'s `(T_full, 5, D)` output and
//! the avatar DiT's `(B, T_audio, 5, 5, D)` input.

mod common;

use caaaat_rs::modules::whisper::window_audio_emb;
use candle_core::Tensor;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    whisper_audio_window` from the project root";

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let num_frames = read_scalar(&fix["meta_num_frames"]);
    let audio_stride = read_scalar(&fix["meta_audio_stride"]);

    let got =
        window_audio_emb(&fix["in_full_audio_emb"], num_frames, audio_stride).expect("window_audio_emb");
    assert_allclose(&got, &fix["out_audio_emb"], 0.0, 0.0, rel);
}

#[test]
fn b1_tf60_d16_nf25_st1() {
    check("whisper_audio_window/b1_tf60_d16_nf25_st1");
}

#[test]
fn b1_tf40_d24_nf25_st2() {
    check("whisper_audio_window/b1_tf40_d24_nf25_st2");
}

#[test]
fn b2_tf60_d16_nf12_st1() {
    check("whisper_audio_window/b2_tf60_d16_nf12_st1");
}
