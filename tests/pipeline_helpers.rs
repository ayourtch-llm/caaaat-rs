//! Fixture-driven tests for the pure t2v pipeline helpers.

mod common;

use caaaat_rs::pipeline::text_to_video::{
    latent_shape, optimized_scale, prepare_t2v_latents, t2v_sigmas_linspace,
};
use candle_core::{Device, Tensor};
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    pipeline_helpers` from the project root";

fn check_scale(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let got = optimized_scale(&fix["in_positive"], &fix["in_negative"]).expect("optimized_scale");
    assert_allclose(&got, &fix["out_st_star"], 5e-6, 5e-6, rel);
}

#[test]
fn optimized_scale_b1_c4_t2_h8_w8() {
    check_scale("pipeline_helpers/optimized_scale_b1_c4_t2_h8_w8");
}

#[test]
fn optimized_scale_b2_c4_t2_h8_w8() {
    check_scale("pipeline_helpers/optimized_scale_b2_c4_t2_h8_w8");
}

#[test]
fn optimized_scale_b3_c16_t3_h4_w4() {
    check_scale("pipeline_helpers/optimized_scale_b3_c16_t3_h4_w4");
}

fn check_sigmas(rel: &str, steps: usize) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let got_vec = t2v_sigmas_linspace(steps);
    let got = Tensor::from_vec(got_vec, (steps,), &Device::Cpu).expect("from_vec");
    assert_allclose(&got, &fix["out_sigmas"], 5e-7, 5e-7, rel);
}

#[test]
fn t2v_sigmas_n1() {
    check_sigmas("pipeline_helpers/t2v_sigmas_n1", 1);
}

#[test]
fn t2v_sigmas_n4() {
    check_sigmas("pipeline_helpers/t2v_sigmas_n4", 4);
}

#[test]
fn t2v_sigmas_n50() {
    check_sigmas("pipeline_helpers/t2v_sigmas_n50", 50);
}

#[test]
fn latent_shape_default_t2v() {
    // The defaults from generate_t2v: 480x832, 93 frames, 16 channels,
    // VAE temporal=4, spatial=8.
    let shape = latent_shape(1, 16, 480, 832, 93, 4, 8);
    assert_eq!(shape, (1, 16, 24, 60, 104));
}

#[test]
fn prepare_t2v_latents_shape() {
    // candle's CPU device doesn't honor set_seed (only CUDA/Metal do).
    // For determinism, the caller seeds via Device. Here we only check
    // that the shape calculation is correct.
    let dev = Device::Cpu;
    let lat = prepare_t2v_latents(2, 16, 64, 128, 9, 4, 8, &dev).expect("prepare_t2v_latents");
    // (B=2, C=16, T=(9-1)/4+1=3, H=64/8=8, W=128/8=16)
    assert_eq!(lat.dims(), &[2, 16, 3, 8, 16]);
}
