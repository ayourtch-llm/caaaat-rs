//! Fixture-driven parity tests for the Wan VAE encoder and decoder.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::vae::encoder_decoder::{VaeConfig, WanDecoder3d, WanEncoder3d};
use caaaat_rs::modules::vae::feat_cache::FeatCache;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py vae_pipeline` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn encoder_cfg(is_residual: bool) -> VaeConfig {
    VaeConfig {
        in_channels: 3,
        out_channels: 3,
        dim: 16,
        z_dim: 4,
        dim_mult: vec![1, 2, 2],
        num_res_blocks: 1,
        attn_scales: vec![],
        temperal_downsample: vec![true, false],
        temperal_upsample: vec![false, true],
        is_residual,
    }
}

fn decoder_cfg(is_residual: bool) -> VaeConfig {
    VaeConfig {
        in_channels: 3,
        out_channels: 3,
        dim: 16,
        z_dim: 4,
        dim_mult: vec![1, 2, 2],
        num_res_blocks: 1,
        attn_scales: vec![],
        temperal_downsample: vec![true, false],
        temperal_upsample: vec![false, true],
        is_residual,
    }
}

fn check_encoder(rel: &str, is_residual: bool) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let cfg = encoder_cfg(is_residual);
    let enc = WanEncoder3d::new(cfg, vb_from(&fix)).expect("WanEncoder3d::new");
    let n_chunks = read_scalar(&fix["meta_n_chunks"]);
    let n_slots = read_scalar(&fix["meta_n_slots"]);
    let mut cache = FeatCache::new(n_slots);
    for i in 0..n_chunks {
        cache.reset_idx();
        let xi = &fix[&format!("in_chunk{i}")];
        let want = &fix[&format!("out_chunk{i}")];
        let got = enc.forward(xi, Some(&mut cache)).expect("enc fwd");
        assert_allclose(&got, want, 5e-4, 5e-4, &format!("{rel}/chunk{i}"));
    }
}

fn check_decoder(rel: &str, is_residual: bool) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let cfg = decoder_cfg(is_residual);
    let dec = WanDecoder3d::new(cfg, vb_from(&fix)).expect("WanDecoder3d::new");
    let n_chunks = read_scalar(&fix["meta_n_chunks"]);
    let n_slots = read_scalar(&fix["meta_n_slots"]);
    let mut cache = FeatCache::new(n_slots);
    for i in 0..n_chunks {
        cache.reset_idx();
        let xi = &fix[&format!("in_chunk{i}")];
        let want = &fix[&format!("out_chunk{i}")];
        let got = dec
            .forward(xi, Some(&mut cache), i == 0)
            .expect("dec fwd");
        assert_allclose(&got, want, 5e-4, 5e-4, &format!("{rel}/chunk{i}"));
    }
}

#[test]
fn encoder_vanilla() {
    check_encoder("vae_pipeline/encoder_vanilla", false);
}
#[test]
fn encoder_residual() {
    check_encoder("vae_pipeline/encoder_residual", true);
}
#[test]
fn decoder_vanilla() {
    check_decoder("vae_pipeline/decoder_vanilla", false);
}
#[test]
fn decoder_residual() {
    check_decoder("vae_pipeline/decoder_residual", true);
}
