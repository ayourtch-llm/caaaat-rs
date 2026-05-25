//! Fixture-driven parity tests for the 3D rotary embedding port.
//!
//! Each test loads inputs and expected outputs that were produced by the
//! original PyTorch implementation (see `tmp/LongCat-Video/extract_fixtures.py`)
//! and asserts the candle port matches numerically.

mod common;

use caaaat_rs::modules::rope_3d::{RotaryPositionalEmbedding3D, rotate_half};
use candle_core::Device;
use common::{assert_allclose, load_fixture};

const FIXTURE_HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py rope_3d` from the project root";

fn read_grid(t: &candle_core::Tensor) -> (usize, usize, usize) {
    let v = t.to_vec1::<i64>().expect("meta_grid is i64[3]");
    assert_eq!(v.len(), 3, "meta_grid must be length 3");
    (v[0] as usize, v[1] as usize, v[2] as usize)
}

fn read_scalar(t: &candle_core::Tensor) -> usize {
    let v = t.to_vec1::<i64>().expect("meta scalar is i64[1]");
    v[0] as usize
}

#[test]
fn rotate_half_small() {
    let Some(fix) = load_fixture("rope_3d/rotate_half_small") else {
        eprintln!("skipping: fixture missing — {FIXTURE_HINT}");
        return;
    };
    let x = &fix["in_x"];
    let expected = &fix["out_y"];
    let actual = rotate_half(x).expect("rotate_half");
    // rotate_half is bit-exact (sign flips + permutation): tolerate only fp noise.
    assert_allclose(&actual, expected, 1e-7, 0.0, "rotate_half_small");
}

fn check_freqs(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {FIXTURE_HINT}");
        return;
    };
    let grid = read_grid(&fix["meta_grid"]);
    let head_dim = read_scalar(&fix["meta_head_dim"]);
    let expected = &fix["out_freqs"];

    let rope = RotaryPositionalEmbedding3D::new(head_dim).expect("RotaryPositionalEmbedding3D");
    let actual = rope
        .precompute_freqs_cis(grid, &Device::Cpu)
        .expect("precompute_freqs_cis");
    assert_allclose(&actual, expected, 1e-6, 1e-6, rel);
}

#[test]
fn freqs_d64_t2_h4_w4() {
    check_freqs("rope_3d/freqs_d64_t2_h4_w4");
}
#[test]
fn freqs_d96_t3_h6_w5() {
    check_freqs("rope_3d/freqs_d96_t3_h6_w5");
}
#[test]
fn freqs_d128_t4_h8_w8() {
    check_freqs("rope_3d/freqs_d128_t4_h8_w8");
}
#[test]
fn freqs_d128_t1_h16_w16() {
    check_freqs("rope_3d/freqs_d128_t1_h16_w16");
}

fn check_forward(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {FIXTURE_HINT}");
        return;
    };
    let grid = read_grid(&fix["meta_grid"]);
    let head_dim = read_scalar(&fix["meta_head_dim"]);
    let q = &fix["in_q"];
    let k = &fix["in_k"];
    let expected_q = &fix["out_q"];
    let expected_k = &fix["out_k"];

    let rope = RotaryPositionalEmbedding3D::new(head_dim).expect("RotaryPositionalEmbedding3D");
    let (got_q, got_k) = rope.forward(q, k, grid).expect("rope_3d::forward");
    // forward involves cos/sin + multiplies; widen tolerance slightly.
    assert_allclose(&got_q, expected_q, 1e-5, 1e-5, &format!("{rel}/q"));
    assert_allclose(&got_k, expected_k, 1e-5, 1e-5, &format!("{rel}/k"));
}

#[test]
fn forward_b1_h2_d64_t2_y4_x4() {
    check_forward("rope_3d/forward_b1_h2_d64_t2_y4_x4");
}
#[test]
fn forward_b2_h4_d96_t3_y6_x5() {
    check_forward("rope_3d/forward_b2_h4_d96_t3_y6_x5");
}
#[test]
fn forward_b1_h8_d128_t2_y8_x8() {
    check_forward("rope_3d/forward_b1_h8_d128_t2_y8_x8");
}
