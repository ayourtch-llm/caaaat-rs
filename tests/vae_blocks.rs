//! Fixture-driven parity tests for the Wan VAE mid-level blocks.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::vae::blocks::{
    WanAttentionBlock, WanResample, WanResampleMode, WanResidualBlock,
};
use caaaat_rs::modules::vae::feat_cache::FeatCache;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py vae_blocks` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_pair(t: &Tensor) -> (usize, usize) {
    let v = t.to_vec1::<i64>().expect("i64[2]");
    (v[0] as usize, v[1] as usize)
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

// ---------- WanResidualBlock ----------

fn check_residual(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_d, out_d) = read_pair(&fix["meta_in_out"]);
    let res = WanResidualBlock::new(in_d, out_d, vb_from(&fix)).expect("WanResidualBlock");
    let got = res.forward(&fix["in_x"], None).expect("res fwd");
    // Two convs + two norms; modest tolerance.
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn residual_identity_shortcut() {
    check_residual("vae_blocks/residual_i8_o8_b1_t4_y6_x6");
}
#[test]
fn residual_conv_shortcut() {
    check_residual("vae_blocks/residual_i8_o16_b1_t3_y4_x4");
}

// ---------- WanAttentionBlock ----------

fn check_attention(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_scalar(&fix["meta_dim"]);
    let att = WanAttentionBlock::new(dim, vb_from(&fix)).expect("WanAttentionBlock");
    let got = att.forward(&fix["in_x"]).expect("att fwd");
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn vae_attention_d8() {
    check_attention("vae_blocks/attention_d8_b1_t2_y5_x5");
}
#[test]
fn vae_attention_d16() {
    check_attention("vae_blocks/attention_d16_b2_t1_y4_x4");
}

// ---------- WanResample 2D modes (no cache) ----------

fn check_resample_2d(rel: &str, mode: WanResampleMode) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_scalar(&fix["meta_dim"]);
    let rs = WanResample::new(dim, mode, None, vb_from(&fix)).expect("WanResample::new");
    let got = rs.forward(&fix["in_x"], None).expect("resample fwd");
    assert_allclose(&got, &fix["out_y"], 5e-5, 5e-5, rel);
}

#[test]
fn resample_upsample2d() {
    check_resample_2d(
        "vae_blocks/resample_upsample2d_d8",
        WanResampleMode::Upsample2D,
    );
}
#[test]
fn resample_downsample2d() {
    check_resample_2d(
        "vae_blocks/resample_downsample2d_d8",
        WanResampleMode::Downsample2D,
    );
}

// ---------- WanResample 3D modes (multi-chunk + cache) ----------

fn check_resample_3d(rel: &str, mode: WanResampleMode) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_scalar(&fix["meta_dim"]);
    let n_chunks = read_scalar(&fix["meta_n_chunks"]);
    let n_slots = read_scalar(&fix["meta_n_slots"]);
    let rs = WanResample::new(dim, mode, None, vb_from(&fix)).expect("WanResample::new");

    let mut cache = FeatCache::new(n_slots);
    for i in 0..n_chunks {
        cache.reset_idx();
        let xi = &fix[&format!("in_chunk{i}")];
        let want = &fix[&format!("out_chunk{i}")];
        let got = rs.forward(xi, Some(&mut cache)).expect("resample fwd 3d");
        assert_allclose(&got, want, 5e-5, 5e-5, &format!("{rel}/chunk{i}"));
    }
}

#[test]
fn resample_upsample3d_chunks() {
    check_resample_3d(
        "vae_blocks/resample_upsample3d_d8_chunks",
        WanResampleMode::Upsample3D,
    );
}
#[test]
fn resample_downsample3d_chunks() {
    check_resample_3d(
        "vae_blocks/resample_downsample3d_d8_chunks",
        WanResampleMode::Downsample3D,
    );
}
