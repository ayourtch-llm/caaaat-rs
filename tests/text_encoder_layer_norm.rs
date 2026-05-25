//! Fixture-driven parity tests for the UMT5 LayerNorm (RMSNorm) port.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::text_encoder::umt5_blocks::Umt5LayerNorm;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    text_encoder_layer_norm` from the project root";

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
    let d = read_scalar(&fix["meta_d"]);
    let ln = Umt5LayerNorm::new(d, 1e-6, vb_from(&fix)).expect("Umt5LayerNorm::new");
    let got = ln.forward(&fix["in_x"]).expect("layer-norm forward");
    assert_allclose(&got, &fix["out_y"], 5e-6, 5e-6, rel);
}

#[test]
fn b1_t4_d16() {
    check("text_encoder_layer_norm/b1_t4_d16");
}

#[test]
fn b2_t8_d64() {
    check("text_encoder_layer_norm/b2_t8_d64");
}
