//! Fixture-driven parity test for the DiT block.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::dit_block::LongCatSingleStreamBlock;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py dit_block` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_dims(t: &Tensor) -> Vec<usize> {
    t.to_vec1::<i64>()
        .expect("meta i64[N]")
        .into_iter()
        .map(|v| v as usize)
        .collect()
}

fn check_block(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let dims = read_dims(&fix["meta_dims"]);
    let shape = read_dims(&fix["meta_shape"]);
    let (hidden_size, num_heads, mlp_ratio, adaln_dim) = (dims[0], dims[1], dims[2], dims[3]);
    let (b, t, h, w, m) = (shape[0], shape[1], shape[2], shape[3], shape[4]);

    let block =
        LongCatSingleStreamBlock::new(hidden_size, num_heads, mlp_ratio, adaln_dim, vb_from(&fix))
            .expect("LongCatSingleStreamBlock::new");

    let x = &fix["in_x"]; // (B, T*H*W, C)
    // Python passes y as (1, B*M, C); reshape to (B, M, C) since this port
    // assumes uniform conditioning length per batch element.
    let y_flat = &fix["in_y"];
    let y = y_flat.reshape((b, m, hidden_size)).expect("y reshape");
    let t_emb = &fix["in_t"];

    let got = block.forward(x, &y, t_emb, (t, h, w)).expect("block fwd");
    // Block chains 1 attn, 1 cross-attn, 1 FFN, all with fp32 internals;
    // accumulated f32 noise dictates a slightly wider tolerance than a
    // single layer.
    assert_allclose(&got, &fix["out"], 1e-4, 1e-4, rel);
}

#[test]
fn block_d64_h4_b1() {
    check_block("dit_block/d64_h4_m4_a32_b1_t2_y4_x4_M8");
}

#[test]
fn block_d96_h6_b2() {
    check_block("dit_block/d96_h6_m4_a48_b2_t2_y4_x4_M12");
}
