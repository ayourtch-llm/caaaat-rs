//! Fixture-driven parity test for LongCatVideoAvatarTransformer3D's
//! text-to-video forward, using pre-prepared audio_hidden_states.
//!
//! This pins the block-stack composition (x_embedder → t_embedder →
//! y_embedder → 2 avatar blocks → final_layer → unpatchify); the audio
//! preprocessing pipeline (`audio_embs` → `audio_proj`) is covered in a
//! follow-up.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::avatar::dit::{
    LongCatAvatarDitConfig, LongCatVideoAvatarTransformer3D,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py avatar_dit` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

#[test]
fn t2v_h32_d2_b1_t2_y4_x4() {
    let rel = "avatar_dit/t2v_h32_d2_b1_t2_y4_x4";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let cfg = LongCatAvatarDitConfig {
        in_channels: 16,
        out_channels: 16,
        hidden_size: read_scalar(&fix["meta_hidden"]),
        depth: read_scalar(&fix["meta_depth"]),
        num_heads: read_scalar(&fix["meta_num_heads"]),
        caption_channels: read_scalar(&fix["meta_caption_ch"]),
        mlp_ratio: read_scalar(&fix["meta_mlp_ratio"]),
        adaln_tembed_dim: read_scalar(&fix["meta_adaln_dim"]),
        frequency_embedding_size: 128,
        patch_size: (1, 2, 2),
        audio_window: 5,
        audio_block: 5,
        audio_channel: 8,
        intermediate_dim: 8,
        output_dim: read_scalar(&fix["meta_output_dim"]),
        context_tokens: read_scalar(&fix["meta_m_audio"]),
        vae_scale: read_scalar(&fix["meta_vae_scale"]),
        audio_prenorm: false,
        class_range: 24,
        class_interval: 4,
        text_tokens_zero_pad: true,
    };
    let model = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");
    let got = model
        .forward_with_audio_hidden_states(
            &fix["in_x"], &fix["in_timestep"], &fix["in_enc"], None, &fix["in_audio_hidden"],
        )
        .expect("avatar dit forward");
    // Two full avatar blocks + final layer adds up to ~2k fp32 ops per
    // element. Empirically observed drift sits below 1e-4 on this scale;
    // matches the per-block tolerance.
    assert_allclose(&got, &fix["out_y"], 2e-4, 2e-4, rel);
}
