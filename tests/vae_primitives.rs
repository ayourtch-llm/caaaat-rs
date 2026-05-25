//! Fixture-driven parity tests for the Wan VAE leaf primitives.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::vae::primitives::{
    AvgDown3D, DupUp3D, WanCausalConv3d, WanRMSNorm, upsample_nearest_exact_2d_2x,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py vae_primitives` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_pair(t: &Tensor) -> (usize, usize) {
    let v = t.to_vec1::<i64>().expect("i64[2]");
    (v[0] as usize, v[1] as usize)
}

fn read_triple(t: &Tensor) -> (usize, usize, usize) {
    let v = t.to_vec1::<i64>().expect("i64[3]");
    (v[0] as usize, v[1] as usize, v[2] as usize)
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

// ---------- WanRMSNorm ----------

fn check_rmsnorm(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_scalar(&fix["meta_dim"]);
    let norm =
        WanRMSNorm::new(dim, true, false, true, vb_from(&fix)).expect("WanRMSNorm::new");
    let got = norm.forward(&fix["in_x"]).expect("rmsnorm fwd");
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

#[test]
fn wan_rmsnorm_d8() {
    check_rmsnorm("vae_primitives/rmsnorm_d8_b2_t3_y4_x4");
}
#[test]
fn wan_rmsnorm_d16() {
    check_rmsnorm("vae_primitives/rmsnorm_d16_b1_t2_y8_x8");
}

// ---------- WanCausalConv3d ----------

fn check_causal_conv(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_c, out_c) = read_pair(&fix["meta_in_out"]);
    let kernel = read_triple(&fix["meta_kernel"]);
    let stride = read_triple(&fix["meta_stride"]);
    let padding = read_triple(&fix["meta_padding"]);
    let conv =
        WanCausalConv3d::new(in_c, out_c, kernel, stride, padding, vb_from(&fix))
            .expect("WanCausalConv3d");
    let got = conv.forward(&fix["in_x"]).expect("causal_conv fwd");
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

#[test]
fn causal_conv_k311_p100() {
    check_causal_conv("vae_primitives/causal_conv3d_i4_o8_k311_s111_p100");
}
#[test]
fn causal_conv_k333_p111() {
    check_causal_conv("vae_primitives/causal_conv3d_i8_o8_k333_s111_p111");
}
#[test]
fn causal_conv_k311_s2_p0() {
    check_causal_conv("vae_primitives/causal_conv3d_i4_o4_k311_s211_p000");
}

// ---------- AvgDown3D ----------

fn check_avg_down(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_c, out_c) = read_pair(&fix["meta_in_out"]);
    let factors = fix["meta_factors"].to_vec1::<i64>().expect("i64[2]");
    let mod_ =
        AvgDown3D::new(in_c, out_c, factors[0] as usize, factors[1] as usize).expect("avg down");
    let got = mod_.forward(&fix["in_x"]).expect("avg_down fwd");
    assert_allclose(&got, &fix["out_y"], 1e-6, 1e-6, rel);
}

#[test]
fn avg_down_ft2_fs2() {
    check_avg_down("vae_primitives/avg_down3d_i4_o4_ft2_fs2_b1_t4_y6_x6");
}
#[test]
fn avg_down_ft1_fs2() {
    check_avg_down("vae_primitives/avg_down3d_i8_o16_ft1_fs2_b2_t3_y4_x4");
}

// ---------- DupUp3D ----------

fn check_dup_up(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_c, out_c) = read_pair(&fix["meta_in_out"]);
    let factors = fix["meta_factors"].to_vec1::<i64>().expect("i64[2]");
    let first_chunk = read_scalar(&fix["meta_first_chunk"]) != 0;
    let mod_ = DupUp3D::new(in_c, out_c, factors[0] as usize, factors[1] as usize)
        .expect("dup up");
    let got = mod_.forward(&fix["in_x"], first_chunk).expect("dup_up fwd");
    assert_allclose(&got, &fix["out_y"], 1e-6, 1e-6, rel);
}

#[test]
fn dup_up_ft2_fs2_nofirst() {
    check_dup_up("vae_primitives/dup_up3d_i8_o4_ft2_fs2_b1_t2_y3_x3_fc0");
}
#[test]
fn dup_up_ft1_fs2() {
    check_dup_up("vae_primitives/dup_up3d_i16_o4_ft1_fs2_b2_t3_y2_x2_fc0");
}
#[test]
fn dup_up_ft2_fs2_firstchunk() {
    check_dup_up("vae_primitives/dup_up3d_i8_o4_ft2_fs2_b1_t2_y3_x3_fc1");
}

// ---------- WanUpsample (nearest-exact 2D, scale=2) ----------

fn check_upsample(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let got = upsample_nearest_exact_2d_2x(&fix["in_x"]).expect("upsample");
    // Bit-exact: each input value is duplicated 2x along both spatial dims.
    assert_allclose(&got, &fix["out_y"], 0.0, 0.0, rel);
}

#[test]
fn upsample_5x5() {
    check_upsample("vae_primitives/upsample_nearest_exact_c4_b2_h5_w5");
}
#[test]
fn upsample_3x7() {
    check_upsample("vae_primitives/upsample_nearest_exact_c8_b1_h3_w7");
}
