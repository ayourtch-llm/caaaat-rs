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
        text_tokens_zero_pad: true,
    };
    let model = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");
    let got = model
        .forward(
            &fix["in_x"], &fix["in_timestep"], &fix["in_enc"], None, &fix["in_audio_embs"],
        )
        .expect("avatar dit full forward");
    assert_allclose(&got, &fix["out_y"], 2e-4, 2e-4, rel);
}

#[test]
fn t2v_h32_d2_b1_t2_y4_x4_taudio5_mask_all_ones_no_op() {
    // text_tokens_zero_pad path is a no-op when every mask position is
    // valid (sum == M). Forward(mask=None) == Forward(mask=ones).
    let rel = "avatar_dit_full/t2v_h32_d2_b1_t2_y4_x4_taudio5";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let device = Device::Cpu;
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
        text_tokens_zero_pad: true,
    };
    let model = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");
    let m = fix["in_enc"].dim(2).expect("dim(2)");
    let b = fix["in_enc"].dim(0).expect("dim(0)");
    let mask = Tensor::ones((b, m), DType::F32, &device).expect("ones mask");
    let got_none = model
        .forward(
            &fix["in_x"], &fix["in_timestep"], &fix["in_enc"], None, &fix["in_audio_embs"],
        )
        .expect("forward(mask=None)");
    let got_mask = model
        .forward(
            &fix["in_x"], &fix["in_timestep"], &fix["in_enc"], Some(&mask), &fix["in_audio_embs"],
        )
        .expect("forward(mask=ones)");
    // Exact equality — the all-ones path bypasses the zero-pad branch.
    assert_allclose(&got_none, &got_mask, 0.0, 0.0, "mask=None vs mask=ones");
}

#[test]
fn t2v_h32_d2_b1_t2_y4_x4_taudio5_mask_zero_pad_equivalence() {
    // text_tokens_zero_pad path with some 0s in the mask must equal
    // calling forward with a hand-zeroed `encoder_hidden_states` and
    // mask=None. This is the load-bearing equivalence — confirms the
    // zero-pad-by-multiplication code path is correctly wired and
    // matches the upstream semantics.
    let rel = "avatar_dit_full/t2v_h32_d2_b1_t2_y4_x4_taudio5";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let device = Device::Cpu;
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
        text_tokens_zero_pad: true,
    };
    let model = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");
    let m = fix["in_enc"].dim(2).expect("dim(2)");
    let b = fix["in_enc"].dim(0).expect("dim(0)");
    // mask = [1, 1, 1, 0, 0] for M=5 (B=1).
    assert!(m >= 3, "fixture must have M >= 3 to exercise zero-pad path; got M={m}");
    let mut mask_host: Vec<f32> = vec![0.0; b * m];
    for bi in 0..b {
        for j in 0..(m - 2) {
            mask_host[bi * m + j] = 1.0;
        }
    }
    let mask = Tensor::from_vec(mask_host, (b, m), &device).expect("mask tensor");
    // Apply the mask manually: zero out the last 2 positions in in_enc.
    let mask_b1m1 = mask.unsqueeze(1).expect("unsq").unsqueeze(3).expect("unsq2");
    let enc_zeroed = fix["in_enc"]
        .broadcast_mul(&mask_b1m1)
        .expect("manually zero pad");

    let got_via_mask = model
        .forward(
            &fix["in_x"], &fix["in_timestep"], &fix["in_enc"], Some(&mask), &fix["in_audio_embs"],
        )
        .expect("forward(mask=partial)");
    let got_via_manual = model
        .forward(
            &fix["in_x"], &fix["in_timestep"], &enc_zeroed, None, &fix["in_audio_embs"],
        )
        .expect("forward(manually zeroed enc)");
    // Mask-path multiplies in fp32 then casts back to enc dtype; manual
    // path stays in fix dtype throughout. Should still match exactly
    // since fix is fp32 here.
    assert_allclose(
        &got_via_mask,
        &got_via_manual,
        2e-5,
        2e-5,
        "mask-path vs manual zero-pad",
    );
}
