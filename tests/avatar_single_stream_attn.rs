//! Fixture-driven parity tests for the avatar SingleStreamAttention port,
//! text-to-video path (num_cond_latents=0, no multitalk).

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::avatar::attention::SingleStreamAttention;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    avatar_single_stream_attn` from the project root";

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
    let dim = read_scalar(&fix["meta_dim"]);
    let enc_dim = read_scalar(&fix["meta_enc_dim"]);
    let num_heads = read_scalar(&fix["meta_num_heads"]);
    let n_t = read_scalar(&fix["meta_n_t"]);

    let attn = SingleStreamAttention::new(
        dim, enc_dim, num_heads,
        true,  // qkv_bias
        true,  // qk_norm
        24, 4, // class_range, class_interval — unused on this path
        vb_from(&fix),
    )
    .expect("SingleStreamAttention::new");

    let got = attn
        .forward_t2v(&fix["in_x"], &fix["in_cond"], n_t)
        .expect("SingleStreamAttention forward_t2v");
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn t2v_d32_enc16_h2_b1_t2_s6_m4() {
    check("avatar_single_stream_attn/t2v_d32_enc16_h2_b1_t2_s6_m4");
}

#[test]
fn t2v_d64_enc24_h4_b2_t3_s5_m8() {
    check("avatar_single_stream_attn/t2v_d64_enc24_h4_b2_t3_s5_m8");
}

#[test]
fn t2v_d128_enc32_h8_b1_t2_s8_m6() {
    check("avatar_single_stream_attn/t2v_d128_enc32_h8_b1_t2_s8_m6");
}
