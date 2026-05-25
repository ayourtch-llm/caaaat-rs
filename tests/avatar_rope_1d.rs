//! Fixture-driven parity tests for the avatar 1D rotary embedding port.

mod common;

use caaaat_rs::modules::avatar::rope_3d::RotaryPositionalEmbedding1D;
use common::{assert_allclose, load_fixture};

const FIXTURE_HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py avatar_rope_1d` from the project root";

fn read_scalar(t: &candle_core::Tensor) -> usize {
    let v = t.to_vec1::<i64>().expect("meta scalar is i64[1]");
    v[0] as usize
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {FIXTURE_HINT}");
        return;
    };
    let head_dim = read_scalar(&fix["meta_head_dim"]);
    let x = &fix["in_x"];
    let pos = &fix["in_pos"];
    let expected = &fix["out_y"];

    let rope = RotaryPositionalEmbedding1D::new(head_dim).expect("RotaryPositionalEmbedding1D");
    let actual = rope.forward(x, pos).expect("rope1d forward");
    assert_allclose(&actual, expected, 5e-5, 5e-5, rel);
}

#[test]
fn forward_d32_b1_h2_s6() {
    check("avatar_rope_1d/forward_d32_b1_h2_s6");
}

#[test]
fn forward_d64_b2_h4_s10() {
    check("avatar_rope_1d/forward_d64_b2_h4_s10");
}

#[test]
fn forward_d128_b1_h8_s8() {
    check("avatar_rope_1d/forward_d128_b1_h8_s8");
}
