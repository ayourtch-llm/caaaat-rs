//! Fixture-driven parity tests for the UMT5 feed-forward layer
//! (`UMT5LayerFF` with `UMT5DenseGatedActDense` / gated-GELU).

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::text_encoder::umt5_blocks::Umt5LayerFF;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    text_encoder_layer_ff` from the project root";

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
    let d_ff = read_scalar(&fix["meta_d_ff"]);
    let ff = Umt5LayerFF::new(d_model, d_ff, 1e-6, vb_from(&fix)).expect("Umt5LayerFF::new");
    let got = ff.forward(&fix["in_x"]).expect("ff forward");
    // gelu_new is a tanh-approximation so the error compounds slightly;
    // the f32 reference is still well within 5e-5.
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn b1_t4_d16_ff64() {
    check("text_encoder_layer_ff/b1_t4_d16_ff64");
}

#[test]
fn b2_t8_d32_ff128() {
    check("text_encoder_layer_ff/b2_t8_d32_ff128");
}

#[test]
fn b1_t6_d64_ff256() {
    check("text_encoder_layer_ff/b1_t6_d64_ff256");
}
