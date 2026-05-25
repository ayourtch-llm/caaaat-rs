//! Fixture-driven parity tests for the Wan VAE structural blocks.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::vae::feat_cache::FeatCache;
use caaaat_rs::modules::vae::structural::{
    WanMidBlock, WanResidualDownBlock, WanResidualUpBlock, WanUpBlock,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py vae_structural` from the project root";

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

fn run_chunks<F: Fn(usize, &Tensor, Option<&mut FeatCache>) -> candle_core::Result<Tensor>>(
    rel: &str,
    fix: &HashMap<String, Tensor>,
    forward: F,
) {
    let n_chunks = read_scalar(&fix["meta_n_chunks"]);
    let n_slots = read_scalar(&fix["meta_n_slots"]);
    let mut cache = FeatCache::new(n_slots);
    for i in 0..n_chunks {
        cache.reset_idx();
        let xi = &fix[&format!("in_chunk{i}")];
        let want = &fix[&format!("out_chunk{i}")];
        let got = forward(i, xi, Some(&mut cache)).expect("forward");
        assert_allclose(&got, want, 1e-4, 1e-4, &format!("{rel}/chunk{i}"));
    }
}

// ---------- WanMidBlock ----------

fn check_midblock(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dim = read_scalar(&fix["meta_dim"]);
    // The midblock fixtures all use num_layers=1.
    let mb = WanMidBlock::new(dim, 1, vb_from(&fix)).expect("WanMidBlock::new");
    run_chunks(rel, &fix, |_i, x, c| mb.forward(x, c));
}

#[test]
fn midblock_d8() {
    check_midblock("vae_structural/midblock_d8_layers1");
}
#[test]
fn midblock_d16() {
    check_midblock("vae_structural/midblock_d16_layers1");
}

// ---------- WanResidualDownBlock ----------

fn check_resdown(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_d, out_d) = read_pair(&fix["meta_in_out"]);
    let num_res = read_scalar(&fix["meta_num_res"]);
    let flags = fix["meta_flags"].to_vec1::<i64>().expect("i64[2]");
    let (td, df) = (flags[0] != 0, flags[1] != 0);
    let rdb = WanResidualDownBlock::new(in_d, out_d, num_res, td, df, vb_from(&fix))
        .expect("WanResidualDownBlock::new");
    run_chunks(rel, &fix, |_i, x, c| rdb.forward(x, c));
}

#[test]
fn resdown_full_path() {
    check_resdown("vae_structural/resdown_i4_o8_r2_td1_d1");
}
#[test]
fn resdown_no_downsample() {
    check_resdown("vae_structural/resdown_i8_o8_r1_td0_d0");
}

// ---------- WanResidualUpBlock ----------

fn check_resup(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_d, out_d) = read_pair(&fix["meta_in_out"]);
    let num_res = read_scalar(&fix["meta_num_res"]);
    let flags = fix["meta_flags"].to_vec1::<i64>().expect("i64[2]");
    let (tu, uf) = (flags[0] != 0, flags[1] != 0);
    let rub = WanResidualUpBlock::new(in_d, out_d, num_res, tu, uf, vb_from(&fix))
        .expect("WanResidualUpBlock::new");
    run_chunks(rel, &fix, |i, x, c| rub.forward(x, c, i == 0));
}

#[test]
fn resup_full_path() {
    check_resup("vae_structural/resup_i8_o4_r2_tu1_u1");
}
#[test]
fn resup_no_upsample() {
    check_resup("vae_structural/resup_i8_o8_r1_tu0_u0");
}

// ---------- WanUpBlock ----------

fn check_upblock(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let (in_d, out_d) = read_pair(&fix["meta_in_out"]);
    let num_res = read_scalar(&fix["meta_num_res"]);
    let mode_int = read_scalar(&fix["meta_mode"]);
    let mode: Option<&str> = match mode_int {
        0 => None,
        1 => Some("upsample2d"),
        2 => Some("upsample3d"),
        _ => panic!("bad meta_mode"),
    };
    let ub = WanUpBlock::new(in_d, out_d, num_res, mode, vb_from(&fix))
        .expect("WanUpBlock::new");
    run_chunks(rel, &fix, |_i, x, c| ub.forward(x, c));
}

#[test]
fn upblock_upsample3d() {
    check_upblock("vae_structural/upblock_i8_o8_r2_mupsample3d");
}
#[test]
fn upblock_upsample2d() {
    check_upblock("vae_structural/upblock_i8_o4_r1_mupsample2d");
}
#[test]
fn upblock_no_upsample() {
    check_upblock("vae_structural/upblock_i8_o8_r1_mnone");
}
