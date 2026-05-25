//! Fixture-driven parity tests for the `blocks` port.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::blocks::{
    FeedForwardSwiGLU, LayerNormFp32, RmsNormFp32, TimestepEmbedder, modulate_layernorm,
    sinusoidal_timestep_embedding,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py blocks` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_i64_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

// ---------- RMSNorm ----------

fn check_rmsnorm(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_i64_scalar(&fix["meta_dim"]);
    let norm = RmsNormFp32::new(dim, 1e-6, vb_from(&fix)).expect("RmsNormFp32::new");
    let got = norm.forward(&fix["in_x"]).expect("forward");
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

#[test]
fn rmsnorm_d64() {
    check_rmsnorm("blocks/rmsnorm_d64_2x4");
}
#[test]
fn rmsnorm_d128() {
    check_rmsnorm("blocks/rmsnorm_d128_1x8x16");
}

// ---------- SwiGLU FFN ----------

fn check_swiglu(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_i64_scalar(&fix["meta_dim"]);
    let hidden = read_i64_scalar(&fix["meta_hidden_dim"]);
    let ffn = FeedForwardSwiGLU::new(dim, hidden, vb_from(&fix)).expect("FFN");
    let got = ffn.forward(&fix["in_x"]).expect("ffn fwd");
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

#[test]
fn swiglu_64_128() {
    check_swiglu("blocks/swiglu_d64_h128");
}
#[test]
fn swiglu_256_768() {
    check_swiglu("blocks/swiglu_d256_h768");
}

// ---------- LayerNormFp32 ----------

fn check_layernorm(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_i64_scalar(&fix["meta_dim"]);
    let affine = read_i64_scalar(&fix["meta_affine"]) != 0;
    let ln = LayerNormFp32::new(dim, 1e-6, affine, vb_from(&fix)).expect("ln");
    let got = ln.forward(&fix["in_x"]).expect("ln fwd");
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

#[test]
fn layernorm_affine() {
    check_layernorm("blocks/layernorm_d64_affine1");
}
#[test]
fn layernorm_no_affine() {
    check_layernorm("blocks/layernorm_d96_affine0");
}

// ---------- modulate_fp32 ----------

#[test]
fn modulate_d64() {
    let rel = "blocks/modulate_d64";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_i64_scalar(&fix["meta_dim"]);
    let norm = LayerNormFp32::no_affine(dim, 1e-6);
    let got = modulate_layernorm(&norm, &fix["in_x"], &fix["in_shift"], &fix["in_scale"])
        .expect("modulate");
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

// ---------- TimestepEmbedder ----------

fn check_te(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let t_embed = read_i64_scalar(&fix["meta_t_embed_dim"]);
    let freq_size = read_i64_scalar(&fix["meta_freq_size"]);
    let te = TimestepEmbedder::new(t_embed, freq_size, vb_from(&fix)).expect("TE");
    let got = te.forward(&fix["in_t"], DType::F32).expect("te fwd");
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

#[test]
fn timestep_embedder_d64_f256() {
    check_te("blocks/timestep_embedder_d64_f256");
}
#[test]
fn timestep_embedder_d128_f64() {
    check_te("blocks/timestep_embedder_d128_f64");
}
#[test]
fn timestep_embedder_d96_f65_odd() {
    check_te("blocks/timestep_embedder_d96_f65");
}

// Sanity check: sinusoidal_timestep_embedding standalone matches the Python
// math for a degenerate empty timestep vector returns shape (0, dim).
#[test]
fn sinusoidal_empty_is_clean() {
    let t = Tensor::from_vec(Vec::<f32>::new(), &[0], &Device::Cpu).unwrap();
    let emb = sinusoidal_timestep_embedding(&t, 8, 10_000.0).unwrap();
    assert_eq!(emb.dims(), &[0, 8]);
}
