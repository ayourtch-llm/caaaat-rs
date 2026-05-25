//! Fixture-driven end-to-end parity test for the LongCat DiT backbone
//! at a tiny config.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::dit::{LongCatDitConfig, LongCatVideoTransformer3D};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py dit` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_meta(t: &Tensor) -> Vec<usize> {
    t.to_vec1::<i64>()
        .expect("meta i64[N]")
        .into_iter()
        .map(|v| v as usize)
        .collect()
}

#[test]
fn dit_tiny() {
    let rel = "dit/tiny";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let cfg_vals = read_meta(&fix["meta_cfg"]);
    let cfg = LongCatDitConfig {
        in_channels: cfg_vals[0],
        out_channels: cfg_vals[1],
        hidden_size: cfg_vals[2],
        depth: cfg_vals[3],
        num_heads: cfg_vals[4],
        caption_channels: cfg_vals[5],
        mlp_ratio: cfg_vals[6],
        adaln_tembed_dim: cfg_vals[7],
        frequency_embedding_size: cfg_vals[8],
        patch_size: (cfg_vals[9], cfg_vals[10], cfg_vals[11]),
    };

    let model = LongCatVideoTransformer3D::new(cfg, vb_from(&fix)).expect("DiT::new");
    let got = model
        .forward(
            &fix["in_hidden"],
            &fix["in_timestep"],
            &fix["in_encoder"],
            None,
            false,
        )
        .expect("DiT forward");

    // 2 blocks × (self-attn + cross-attn + FFN), plus patchify and final
    // layer — a lot of accumulated fp32 noise. atol/rtol widened
    // accordingly. The hidden_size=64 tiny config means each layer is well
    // within numerical precision; if this fails at >5e-4 there's a real bug.
    assert_allclose(&got, &fix["out"], 5e-4, 5e-4, rel);
}
