//! Fixture-driven parity test for the generic Conv3d helper.
//!
//! Each fixture stores a PyTorch `nn.Conv3d(in_c, out_c, k, stride=s,
//! padding=p, bias=b)` with random weights, plus a random input and the
//! expected output. The Rust port must match every case.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::conv3d::{Conv3d, Conv3dConfig};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py conv3d` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_triple(t: &Tensor) -> (usize, usize, usize) {
    let v = t.to_vec1::<i64>().expect("i64[3]");
    (v[0] as usize, v[1] as usize, v[2] as usize)
}

fn read_pair(t: &Tensor) -> (usize, usize) {
    let v = t.to_vec1::<i64>().expect("i64[2]");
    (v[0] as usize, v[1] as usize)
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check_conv3d(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_c, out_c) = read_pair(&fix["meta_in_out"]);
    let kernel = read_triple(&fix["meta_kernel"]);
    let stride = read_triple(&fix["meta_stride"]);
    let padding = read_triple(&fix["meta_padding"]);
    let with_bias = read_scalar(&fix["meta_bias"]) != 0;

    let cfg = Conv3dConfig { stride, padding };
    // Bare nn.Conv3d stores weight/bias under its own root; the fixture's
    // _save_state_dict prefixes those with "weight.", so VarBuilder.pp("weight")
    // is enough — no additional "conv" prefix.
    let conv = if with_bias {
        Conv3d::new(in_c, out_c, kernel, cfg, vb_from(&fix)).expect("Conv3d::new")
    } else {
        Conv3d::new_no_bias(in_c, out_c, kernel, cfg, vb_from(&fix))
            .expect("Conv3d::new_no_bias")
    };
    let got = conv.forward(&fix["in_x"]).expect("conv fwd");
    // Conv3d is a single matmul over the unfolded patches; one fp32 op,
    // small tolerance is enough.
    assert_allclose(&got, &fix["out_y"], 1e-5, 1e-5, rel);
}

#[test]
fn conv3d_k333_s111_p111() {
    check_conv3d("conv3d/i4_o8_k333_s111_p111_b1");
}
#[test]
fn conv3d_k333_s222_p111_stride2() {
    check_conv3d("conv3d/i8_o16_k333_s222_p111_b1");
}
#[test]
fn conv3d_k311_s111_p100_temporal() {
    check_conv3d("conv3d/i3_o4_k311_s111_p100_b1");
}
#[test]
fn conv3d_k133_s111_p011_no_bias() {
    check_conv3d("conv3d/i4_o4_k133_s111_p011_b0");
}
#[test]
fn conv3d_asymmetric_stride() {
    check_conv3d("conv3d/i4_o8_k333_s122_p111_b1");
}
