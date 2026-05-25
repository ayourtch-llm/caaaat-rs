//! Fixture-driven parity test for the DiagonalGaussianDistribution helper.

mod common;

use caaaat_rs::modules::vae::gaussian::{
    DiagonalGaussianDistribution, denormalize_latents, normalize_latents,
};
use candle_core::{Device, Tensor};
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py diagonal_gaussian` from the project root";

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dist = DiagonalGaussianDistribution::from_parameters(&fix["in_parameters"])
        .expect("DiagonalGaussianDistribution::from_parameters");

    assert_allclose(dist.mode(), &fix["out_mean"], 1e-7, 0.0, &format!("{rel}::mode"));
    assert_allclose(
        dist.logvar_ref(),
        &fix["out_logvar_clamped"],
        1e-7,
        0.0,
        &format!("{rel}::logvar_clamped"),
    );
    let std = dist.std().expect("std()");
    assert_allclose(&std, &fix["out_std"], 1e-6, 1e-6, &format!("{rel}::std"));

    // Sample shape parity — value parity not possible across RNGs.
    let s = dist.sample().expect("sample()");
    assert_eq!(s.dims(), dist.mode().dims());
}

#[test]
fn params_b1_z4_t2_h4_w4() {
    check("diagonal_gaussian/params_b1_z4_t2_h4_w4");
}

#[test]
fn params_b2_z8_t3_h3_w3() {
    check("diagonal_gaussian/params_b2_z8_t3_h3_w3");
}

#[test]
fn normalize_then_denormalize_is_identity() {
    // Round-trip: (latents - mean)/std then *std + mean should reconstruct.
    let device = Device::Cpu;
    // (B=1, z=4, T=2, H=3, W=3)
    let latents = Tensor::randn(0.0_f32, 1.0_f32, (1, 4, 2, 3, 3), &device).unwrap();
    let mean = vec![0.1_f32, -0.2, 0.3, -0.4];
    let std = vec![1.5_f32, 0.9, 2.0, 0.7];

    let normed = normalize_latents(&latents, &mean, &std).unwrap();
    let recovered = denormalize_latents(&normed, &mean, &std).unwrap();
    assert_allclose(&recovered, &latents, 1e-5, 1e-5, "normalize roundtrip");
}

#[test]
fn normalize_matches_python_formula() {
    // Compute the same math in plain Rust and compare against the
    // tensor implementation. The Python formula is
    //   normed[i, c, ...] = (latents[i, c, ...] - mean[c]) / std[c]
    let device = Device::Cpu;
    let z = 3usize;
    let shape: (usize, usize, usize, usize, usize) = (1, z, 1, 2, 2);
    let raw: Vec<f32> = (0..(z * 4)).map(|i| (i as f32) * 0.1 - 0.5).collect();
    let latents = Tensor::from_slice(&raw, shape, &device).unwrap();
    let mean = vec![0.1_f32, -0.2, 0.5];
    let std = vec![2.0_f32, 0.5, 1.0];

    let got = normalize_latents(&latents, &mean, &std).unwrap();
    // Expected: same shape, manual compute.
    let mut expected: Vec<f32> = Vec::with_capacity(z * 4);
    for c in 0..z {
        for k in 0..4 {
            let i = c * 4 + k;
            expected.push((raw[i] - mean[c]) / std[c]);
        }
    }
    let expected_t = Tensor::from_slice(&expected, shape, &device).unwrap();
    assert_allclose(&got, &expected_t, 1e-6, 1e-6, "normalize formula");
}
