//! Parity test for `blend_v` / `blend_h_overlap` (the spatial-tile
//! blend helpers used by `tiled_encode` / `tiled_decode`). Fixtures
//! produced by `python/extract_fixtures.py vae_blend`.

mod common;

use caaaat_rs::modules::vae::encoder_decoder::{blend_h_overlap, blend_v};

fn run(rel: &str, axis: &str) {
    let fx = common::load_fixture(rel).expect(&format!("fixture {rel} missing"));
    let a = fx.get("in_a").expect("in_a");
    let b = fx.get("in_b").expect("in_b");
    let expected = fx.get("out_blended").expect("out_blended");
    let be = fx.get("meta_blend_extent").expect("meta_blend_extent");
    let be: i64 = be
        .flatten_all()
        .unwrap()
        .to_vec1::<i64>()
        .unwrap()[0];
    let be = be as usize;

    let actual = match axis {
        "v" => blend_v(a, b, be).expect("blend_v"),
        "h" => blend_h_overlap(a, b, be).expect("blend_h"),
        _ => unreachable!(),
    };
    common::assert_allclose(&actual, expected, 1e-5, 1e-5, rel);
}

#[test]
fn blend_v_small() {
    run("vae_blend/v_b1_c4_t2_h8_w8_be3", "v");
}

#[test]
fn blend_h_small() {
    run("vae_blend/h_b1_c4_t2_h8_w8_be3", "h");
}

#[test]
fn blend_v_medium() {
    run("vae_blend/v_b2_c6_t3_h12_w16_be4", "v");
}

#[test]
fn blend_h_medium() {
    run("vae_blend/h_b2_c6_t3_h12_w16_be4", "h");
}

#[test]
fn blend_v_full_overlap() {
    run("vae_blend/v_b1_c2_t1_h4_w4_be4", "v");
}

#[test]
fn blend_h_extent_larger_than_dim_clamps() {
    run("vae_blend/h_b1_c2_t1_h4_w4_be8", "h");
}
