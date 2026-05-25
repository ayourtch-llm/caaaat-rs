//! Fixture-driven parity test for LongCatAvatarSingleStreamBlock (the
//! audio-conditioned DiT block), text-to-video path.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::avatar::dit_block::LongCatAvatarSingleStreamBlock;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    avatar_dit_block` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}
fn read_4(t: &Tensor) -> (usize, usize, usize, usize) {
    let v = t.to_vec1::<i64>().expect("i64[4]");
    (v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize)
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let hidden = read_scalar(&fix["meta_hidden"]);
    let num_heads = read_scalar(&fix["meta_num_heads"]);
    let mlp_ratio = read_scalar(&fix["meta_mlp_ratio"]);
    let adaln_dim = read_scalar(&fix["meta_adaln_dim"]);
    let output_dim = read_scalar(&fix["meta_output_dim"]);
    let (_b, t_dim, h, w) = read_4(&fix["meta_b_t_h_w"]);

    let block = LongCatAvatarSingleStreamBlock::new(
        hidden, num_heads, mlp_ratio, adaln_dim, output_dim,
        false, // audio_prenorm — checkpoint config
        24, 4, // class_range / class_interval (unused on t2v path)
        vb_from(&fix),
    )
    .expect("LongCatAvatarSingleStreamBlock::new");

    let got = block
        .forward(
            &fix["in_x"], &fix["in_y"], &fix["in_t"], &fix["in_audio"],
            (t_dim, h, w),
        )
        .expect("avatar block forward");
    // The block stacks several SDPA + AdaLN passes in fp32 — same tolerance
    // ceiling as the base block fixture.
    assert_allclose(&got, &fix["out_y"], 1e-4, 1e-4, rel);
}

#[test]
fn t2v_h32_nh2_b1_t2_y4_x4() {
    check("avatar_dit_block/t2v_h32_nh2_b1_t2_y4_x4");
}

#[test]
fn t2v_h64_nh4_b2_t2_y3_x3() {
    check("avatar_dit_block/t2v_h64_nh4_b2_t2_y3_x3");
}
