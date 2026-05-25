//! Fixture-driven parity test for a full UMT5 encoder block
//! (`UMT5Block` with `is_decoder=False`): LN+SelfAttn+residual, then
//! LN+gated-GELU FF+residual.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::text_encoder::umt5_block::Umt5EncoderBlock;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    text_encoder_block` from the project root";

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
    let d_ff = read_scalar(&fix["meta_d_ff"]);
    let num_buckets = read_scalar(&fix["meta_num_buckets"]);
    let max_distance = read_scalar(&fix["meta_max_distance"]);

    let block = Umt5EncoderBlock::new(
        d_model,
        d_ff,
        n_heads,
        d_kv,
        num_buckets,
        max_distance,
        1e-6,
        vb_from(&fix),
    )
    .expect("Umt5EncoderBlock::new");

    let mask = fix.get("in_attn_mask");
    let out = block
        .forward(&fix["in_hidden"], mask)
        .expect("block forward");
    assert_allclose(&out, &fix["out_hidden"], 5e-5, 5e-5, rel);
}

#[test]
fn b1_t8_d32_h4_kv8_ff64() {
    check("text_encoder_block/b1_t8_d32_h4_kv8_ff64");
}

#[test]
fn b2_t12_d48_h6_kv8_ff128_m() {
    check("text_encoder_block/b2_t12_d48_h6_kv8_ff128_m");
}

#[test]
fn b1_t16_d64_h8_kv8_ff256_m() {
    check("text_encoder_block/b1_t16_d64_h8_kv8_ff256_m");
}
