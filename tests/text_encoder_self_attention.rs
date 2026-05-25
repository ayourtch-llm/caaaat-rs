//! Fixture-driven parity test for UMT5 encoder self-attention.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::text_encoder::umt5_attention::Umt5SelfAttention;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    text_encoder_self_attention` from the project root";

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
    let d_model = read_scalar(&fix["meta_d_model"]);
    let n_heads = read_scalar(&fix["meta_n_heads"]);
    let d_kv = read_scalar(&fix["meta_d_kv"]);
    let num_buckets = read_scalar(&fix["meta_num_buckets"]);
    let max_distance = read_scalar(&fix["meta_max_distance"]);

    let attn = Umt5SelfAttention::new(
        d_model,
        n_heads,
        d_kv,
        num_buckets,
        max_distance,
        vb_from(&fix),
    )
    .expect("Umt5SelfAttention::new");

    let mask = fix.get("in_attn_mask");
    let out = attn
        .forward(&fix["in_hidden"], mask)
        .expect("attention forward");
    // The test fixture is fp32; a tiny tolerance comes from the
    // matmul-then-softmax order. 5e-5 is plenty.
    assert_allclose(&out, &fix["out_attn"], 5e-5, 5e-5, rel);
}

#[test]
fn b1_t8_d32_h4_kv8() {
    check("text_encoder_self_attention/b1_t8_d32_h4_kv8");
}

#[test]
fn b2_t6_d24_h3_kv8_m() {
    check("text_encoder_self_attention/b2_t6_d24_h3_kv8_m");
}

#[test]
fn b1_t12_d64_h8_kv8_m() {
    check("text_encoder_self_attention/b1_t12_d64_h8_kv8_m");
}
