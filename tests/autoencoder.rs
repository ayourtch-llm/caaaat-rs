//! End-to-end fixture parity for AutoencoderKLWan (encode + decode).

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::vae::encoder_decoder::{AutoencoderKLWan, AutoencoderKLWanConfig};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py autoencoder` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check_roundtrip(rel: &str, is_residual: bool) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let cfg = AutoencoderKLWanConfig {
        base_dim: 16,
        decoder_base_dim: Some(16),
        z_dim: read_scalar(&fix["meta_z_dim"]),
        dim_mult: vec![1, 2, 2],
        num_res_blocks: 1,
        attn_scales: vec![],
        temperal_downsample: vec![true, false],
        in_channels: 3,
        out_channels: 3,
        patch_size: None,
        is_residual,
    };

    let vae = AutoencoderKLWan::new(cfg, vb_from(&fix)).expect("AutoencoderKLWan::new");

    // encode parity.
    let got_post = vae.encode(&fix["in_x"]).expect("vae.encode");
    assert_allclose(&got_post, &fix["out_posterior"], 5e-4, 5e-4, &format!("{rel}/encode"));

    // decode parity.
    let got_recon = vae.decode(&fix["in_z"]).expect("vae.decode");
    assert_allclose(&got_recon, &fix["out_recon"], 5e-4, 5e-4, &format!("{rel}/decode"));
}

#[test]
fn vae_roundtrip_vanilla() {
    check_roundtrip("autoencoder/roundtrip_vanilla", false);
}

#[test]
fn vae_roundtrip_residual() {
    check_roundtrip("autoencoder/roundtrip_residual", true);
}
