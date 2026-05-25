//! Parity test: the avatar `Attention` class's text-to-video path
//! (no multitalk, no BSA, no kv_cache, no reference image, no CP) is
//! numerically identical to the base `attention::Attention` already
//! ported. This fixture pins that down so we can reuse the base struct
//! for avatar checkpoints instead of duplicating an avatar-specific one.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::attention::Attention;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    avatar_attention` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}
fn read_grid(t: &Tensor) -> (usize, usize, usize) {
    let v = t.to_vec1::<i64>().expect("meta_grid i64[3]");
    (v[0] as usize, v[1] as usize, v[2] as usize)
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_scalar(&fix["meta_dim"]);
    let num_heads = read_scalar(&fix["meta_num_heads"]);
    let grid = read_grid(&fix["meta_grid"]);
    let attn = Attention::new(dim, num_heads, vb_from(&fix)).expect("base Attention::new");
    let got = attn.forward(&fix["in_x"], grid).expect("base Attention forward");
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn t2v_d64_h4_t2_y4_x4() {
    check("avatar_attention/t2v_d64_h4_t2_y4_x4");
}

#[test]
fn t2v_d128_h8_t2_y4_x4() {
    check("avatar_attention/t2v_d128_h8_t2_y4_x4");
}
