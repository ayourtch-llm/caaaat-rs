//! Fixture-driven parity test for the full UMT5 encoder stack
//! (embed_tokens + N blocks + final_layer_norm).

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::text_encoder::umt5::{Umt5EncoderConfig, Umt5EncoderStack};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    text_encoder_stack` from the project root";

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
    let cfg = Umt5EncoderConfig {
        vocab_size: read_scalar(&fix["meta_vocab"]),
        d_model: read_scalar(&fix["meta_d_model"]),
        d_kv: read_scalar(&fix["meta_d_kv"]),
        n_heads: read_scalar(&fix["meta_n_heads"]),
        d_ff: read_scalar(&fix["meta_d_ff"]),
        num_layers: read_scalar(&fix["meta_num_layers"]),
        num_buckets: 32,
        max_distance: 128,
        layer_norm_eps: 1e-6,
    };
    let stack = Umt5EncoderStack::new(&cfg, vb_from(&fix)).expect("Umt5EncoderStack::new");

    let mask = fix.get("in_attn_mask");
    let out = stack
        .forward(&fix["in_input_ids"], mask)
        .expect("encoder forward");
    // Multi-block error accumulates; 5e-5 is comfortable.
    assert_allclose(&out, &fix["out_last_hidden"], 5e-5, 5e-5, rel);
}

#[test]
fn b1_t6_v100_d32_l2() {
    check("text_encoder_stack/b1_t6_v100_d32_l2");
}

#[test]
fn b2_t10_v200_d48_l3_m() {
    check("text_encoder_stack/b2_t10_v200_d48_l3_m");
}
