//! Fixture-driven parity tests for the UMT5 relative-position bucket
//! function and the `compute_bias` step that feeds the encoder's
//! self-attention.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::text_encoder::umt5_attention::{
    RelativeBias, relative_position_bucket_bidirectional,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    text_encoder_relbias` from the project root";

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
    let q_len = read_scalar(&fix["meta_q_len"]);
    let k_len = read_scalar(&fix["meta_k_len"]);
    let num_buckets = read_scalar(&fix["meta_num_buckets"]);
    let max_distance = read_scalar(&fix["meta_max_distance"]);
    let n_heads = read_scalar(&fix["meta_n_heads"]);

    // 1) Bucket map parity (pure function).
    let buckets = relative_position_bucket_bidirectional(q_len, k_len, num_buckets, max_distance);
    let expected_buckets = fix["out_buckets"]
        .to_vec2::<i64>()
        .expect("buckets i64 (Q,K)");
    for (i, (q_row, exp_row)) in (0..q_len).zip(expected_buckets.iter()).enumerate() {
        for (k, &exp) in exp_row.iter().enumerate() {
            let got = buckets[q_row * k_len + k];
            assert_eq!(
                got, exp,
                "[{rel}] bucket mismatch at (q={i}, k={k}): got {got} expected {exp}"
            );
        }
    }

    // 2) Full additive bias parity (Embedding lookup + permute).
    let rel_bias = RelativeBias::new(num_buckets, max_distance, n_heads, vb_from(&fix))
        .expect("RelativeBias::new");
    let got_bias = rel_bias
        .compute_bias(q_len, k_len, &Device::Cpu)
        .expect("compute_bias");
    assert_allclose(&got_bias, &fix["out_bias"], 5e-6, 5e-6, rel);
}

#[test]
fn q8_k8_b32_d128_h6() {
    check("text_encoder_relbias/q8_k8_b32_d128_h6");
}

#[test]
fn q16_k24_b32_d128_h8() {
    check("text_encoder_relbias/q16_k24_b32_d128_h8");
}

#[test]
fn q32_k32_b64_d256_h4() {
    check("text_encoder_relbias/q32_k32_b64_d256_h4");
}

#[test]
fn q1_k8_b32_d128_h2() {
    check("text_encoder_relbias/q1_k8_b32_d128_h2");
}
