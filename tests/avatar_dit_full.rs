//! End-to-end parity test: avatar DiT including the audio_embs
//! preprocessing pipeline.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::avatar::dit::{
    LongCatAvatarDitConfig, LongCatVideoAvatarTransformer3D,
};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    avatar_dit_full` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

#[test]
fn t2v_h32_d2_b1_t2_y4_x4_taudio5() {
    let rel = "avatar_dit_full/t2v_h32_d2_b1_t2_y4_x4_taudio5";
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
        audio_window: read_scalar(&fix["meta_audio_window"]),
        audio_block: read_scalar(&fix["meta_audio_block"]),
        audio_channel: read_scalar(&fix["meta_audio_channel"]),
        intermediate_dim: read_scalar(&fix["meta_intermediate_dim"]),
        output_dim: read_scalar(&fix["meta_output_dim"]),
        context_tokens: read_scalar(&fix["meta_context_tokens"]),
        vae_scale: read_scalar(&fix["meta_vae_scale"]),
        audio_prenorm: false,
        class_range: 24,
        class_interval: 4,
    };
    let model = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");
    let got = model
        .forward(
            &fix["in_x"], &fix["in_timestep"], &fix["in_enc"], &fix["in_audio_embs"],
        )
        .expect("avatar dit full forward");
    assert_allclose(&got, &fix["out_y"], 2e-4, 2e-4, rel);
}
