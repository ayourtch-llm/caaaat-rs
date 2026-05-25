//! Fixture-driven parity tests for self- and cross-attention.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::attention::{Attention, MultiHeadCrossAttention};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py attention` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_grid(t: &Tensor) -> (usize, usize, usize) {
    let v = t.to_vec1::<i64>().expect("meta_grid i64[3]");
    (v[0] as usize, v[1] as usize, v[2] as usize)
}

fn read_i64_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check_self(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_i64_scalar(&fix["meta_dim"]);
    let num_heads = read_i64_scalar(&fix["meta_num_heads"]);
    let grid = read_grid(&fix["meta_grid"]);
    let attn = Attention::new(dim, num_heads, vb_from(&fix)).expect("Attention::new");
    let got = attn.forward(&fix["in_x"], grid).expect("attn fwd");
    // Self-attention chains many ops in fp32; widen tolerance modestly.
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn self_d64_h4_t2_y4_x4() {
    check_self("attention/self_d64_h4_t2_y4_x4");
}
#[test]
fn self_d96_h6_t3_y4_x4() {
    check_self("attention/self_d96_h6_t3_y4_x4");
}

fn check_cross(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_i64_scalar(&fix["meta_dim"]);
    let num_heads = read_i64_scalar(&fix["meta_num_heads"]);
    let cattn =
        MultiHeadCrossAttention::new(dim, num_heads, vb_from(&fix)).expect("CrossAttn::new");
    let got = cattn
        .forward(&fix["in_x"], &fix["in_cond"])
        .expect("cattn fwd");
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn cross_d64_h4_b2_n16_m32() {
    check_cross("attention/cross_d64_h4_b2_n16_m32");
}
#[test]
fn cross_d96_h6_b1_n24_m12() {
    check_cross("attention/cross_d96_h6_b1_n24_m12");
}
