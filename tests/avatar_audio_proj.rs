//! Fixture-driven parity test for AudioProjModel.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::avatar::blocks::AudioProjModel;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    avatar_audio_proj` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let sl = read_scalar(&fix["meta_seq_len"]);
    let slvf = read_scalar(&fix["meta_seq_len_vf"]);
    let blk = read_scalar(&fix["meta_blocks"]);
    let ch = read_scalar(&fix["meta_channels"]);
    let itd = read_scalar(&fix["meta_intermediate"]);
    let od = read_scalar(&fix["meta_output_dim"]);
    let ctk = read_scalar(&fix["meta_context_tokens"]);

    let mod_ = AudioProjModel::new(
        sl, slvf, blk, ch, itd, od, ctk,
        true, // norm_output_audio
        vb_from(&fix),
    )
    .expect("AudioProjModel::new");

    let got = mod_
        .forward(&fix["in_audio"], &fix["in_audio_vf"])
        .expect("AudioProjModel forward");
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn forward_sl5_slvf8_b5_c16() {
    check("avatar_audio_proj/forward_sl5_slvf8_b5_c16_b1_f2_3");
}

#[test]
fn forward_sl3_slvf6_b4_c12() {
    check("avatar_audio_proj/forward_sl3_slvf6_b4_c12_b2_f1_2");
}
