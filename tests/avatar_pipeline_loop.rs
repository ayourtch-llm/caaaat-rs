//! Smoke test for the avatar (`generate_at2v`) inner denoise loop.
//!
//! Reuses the tiny avatar DiT from `avatar_dit_full/` (random init,
//! 2 layers, hidden=32) as a black-box generator, runs 3 dual-CFG
//! denoise steps via `denoise_at2v`, and asserts:
//!   * Output preserves the input latent shape.
//!   * No NaNs or +/- inf in the trajectory.
//!
//! Not a numerical-parity test — the Python avatar pipeline contains
//! VAE encode/decode + audio feature extraction, and we're testing the
//! loop in isolation. The point is to validate the dual-CFG mix runs
//! without shape/dtype errors against a real (tiny) avatar model.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::avatar::dit::{
    LongCatAvatarDitConfig, LongCatVideoAvatarTransformer3D,
};
use caaaat_rs::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use caaaat_rs::pipeline::audio_to_video::{denoise_ai2v, denoise_at2v};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::load_fixture;

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    avatar_dit_full` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn tensor_has_nan_or_inf(t: &Tensor) -> bool {
    let flat = t
        .to_dtype(DType::F32)
        .expect("to_f32")
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec1");
    flat.iter().any(|x| !x.is_finite())
}

#[test]
fn denoise_at2v_3_steps_smoke() {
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
    let dit = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");

    // Reuse fixture inputs (single-batch, tiny shapes) for the loop's
    // boundary tensors. The same in_enc serves as both positive and
    // negative prompt embeds; the audio_embs is reused for the
    // cond branch, with a zeros_like for the fully-uncond branch.
    let pos_embeds = &fix["in_enc"];
    let neg_embeds = &fix["in_enc"];
    let prompt_embeds_cat = Tensor::cat(&[neg_embeds, pos_embeds], 0).expect("cat embeds");

    let audio_embs = &fix["in_audio_embs"];
    let audio_embs_cat = Tensor::cat(&[audio_embs, audio_embs], 0).expect("cat audio");
    let audio_uncond = audio_embs.zeros_like().expect("zeros audio");

    let initial_latents = fix["in_x"].clone();
    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(7.0, 1000, &device).expect("scheduler::new");
    scheduler
        .set_timesteps(3, None, &device)
        .expect("set_timesteps");

    let out = denoise_at2v(
        &dit,
        &mut scheduler,
        &initial_latents,
        &prompt_embeds_cat,
        neg_embeds,
        None,
        None,
        &audio_embs_cat,
        &audio_uncond,
        4.0,
        4.0,
        DType::F32,
    )
    .expect("denoise_at2v");

    assert_eq!(out.dims(), initial_latents.dims());
    assert!(
        !tensor_has_nan_or_inf(&out),
        "denoise_at2v produced NaN/Inf"
    );
}

#[test]
fn denoise_ai2v_3_steps_smoke() {
    // Same fixture, same tiny avatar DiT — `denoise_ai2v` differs only
    // in the zero-first-timestep + slice-step pattern. We pre-set the
    // first latent frame to a known "conditioning" value, then assert:
    //   * output shape preserved
    //   * no NaN/Inf
    //   * first latent frame is unchanged (the scheduler step only
    //     touches the trailing portion)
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
    let dit = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");

    let pos_embeds = &fix["in_enc"];
    let neg_embeds = &fix["in_enc"];
    let prompt_embeds_cat = Tensor::cat(&[neg_embeds, pos_embeds], 0).expect("cat embeds");
    let audio_embs = &fix["in_audio_embs"];
    let audio_embs_cat = Tensor::cat(&[audio_embs, audio_embs], 0).expect("cat audio");
    let audio_uncond = audio_embs.zeros_like().expect("zeros audio");

    let initial_latents = fix["in_x"].clone();
    // Snapshot the conditioning latent frame so we can assert it
    // survives the denoise loop unchanged.
    let cond_frame_before = initial_latents
        .narrow(2, 0, 1)
        .expect("narrow cond frame")
        .to_dtype(DType::F32)
        .expect("to_f32 before")
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec1");

    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(7.0, 1000, &device).expect("scheduler::new");
    scheduler
        .set_timesteps(3, None, &device)
        .expect("set_timesteps");

    let out = denoise_ai2v(
        &dit,
        &mut scheduler,
        &initial_latents,
        &prompt_embeds_cat,
        neg_embeds,
        None,
        None,
        &audio_embs_cat,
        &audio_uncond,
        4.0,
        4.0,
        DType::F32,
        1, // num_cond_latents
    )
    .expect("denoise_ai2v");

    assert_eq!(out.dims(), initial_latents.dims());
    assert!(
        !tensor_has_nan_or_inf(&out),
        "denoise_ai2v produced NaN/Inf"
    );
    let cond_frame_after = out
        .narrow(2, 0, 1)
        .expect("narrow cond frame after")
        .to_dtype(DType::F32)
        .expect("to_f32 after")
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec1");
    assert_eq!(cond_frame_before.len(), cond_frame_after.len());
    for (i, (&a, &b)) in cond_frame_before.iter().zip(cond_frame_after.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "conditioning latent frame mutated at idx {i}: {a} -> {b}"
        );
    }
}

#[test]
fn denoise_avc_3_steps_smoke_two_cond_latents() {
    // avc is denoise_ai2v with num_cond_latents > 1. The fixture-shipped
    // in_x has only 2 latent frames (T_lat=2), so synthesize a 4-frame
    // latent + matching 13-frame audio_embs (vae_scale=4 → t_audio >=
    // 1 + (n_t-1)*4 = 13 for n_t=4). Reuses the avatar DiT weights from
    // the fixture; the input tensors are synthetic but shapes match what
    // the DiT expects.
    //
    // Verifies the first `num_cond_latents=2` latent frames stay byte-
    // identical after the loop (the scheduler step only updates the
    // trailing slice).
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
    let dit = LongCatVideoAvatarTransformer3D::new(cfg, vb_from(&fix))
        .expect("LongCatVideoAvatarTransformer3D::new");

    // Synthesize larger inputs. Use the small-but-deterministic
    // `rand`-free approach: cycle the existing fixture in_x along T to
    // 4 frames; same for audio_embs.
    let in_x_2 = &fix["in_x"]; // (1, 16, 2, 4, 4)
    let initial_latents = Tensor::cat(&[in_x_2, in_x_2], 2).expect("cat in_x along T → 4 frames");
    let (_, _, n_t, _, _) = initial_latents.dims5().expect("dims5");
    assert_eq!(n_t, 4);

    let in_audio_5 = &fix["in_audio_embs"]; // (1, 5, 5, 5, 8)
    // Need t_audio >= 1 + (4-1)*vae_scale = 13. Cycle to 13.
    let mut chunks: Vec<&Tensor> = Vec::with_capacity(3);
    for _ in 0..3 {
        chunks.push(in_audio_5);
    }
    let audio_15 = Tensor::cat(&chunks, 1).expect("cat audio_embs"); // (1, 15, 5, 5, 8)
    let audio_embs = audio_15.narrow(1, 0, 13).expect("narrow to 13");

    let pos_embeds = &fix["in_enc"];
    let neg_embeds = &fix["in_enc"];
    let prompt_embeds_cat = Tensor::cat(&[neg_embeds, pos_embeds], 0).expect("cat embeds");
    let audio_embs_cat = Tensor::cat(&[&audio_embs, &audio_embs], 0).expect("cat audio");
    let audio_uncond = audio_embs.zeros_like().expect("zeros audio");

    let num_cond_latents = 2;
    // Snapshot the conditioning latent frames so we can assert they
    // survive the denoise loop unchanged.
    let cond_before = initial_latents
        .narrow(2, 0, num_cond_latents)
        .expect("narrow cond")
        .to_dtype(DType::F32)
        .expect("to_f32")
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec1");

    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(7.0, 1000, &device).expect("scheduler::new");
    scheduler
        .set_timesteps(3, None, &device)
        .expect("set_timesteps");

    let out = denoise_ai2v(
        &dit,
        &mut scheduler,
        &initial_latents,
        &prompt_embeds_cat,
        neg_embeds,
        None,
        None,
        &audio_embs_cat,
        &audio_uncond,
        4.0,
        4.0,
        DType::F32,
        num_cond_latents,
    )
    .expect("denoise_ai2v num_cond_latents=2");

    assert_eq!(out.dims(), initial_latents.dims());
    assert!(
        !tensor_has_nan_or_inf(&out),
        "denoise_ai2v(num_cond_latents=2) produced NaN/Inf"
    );
    let cond_after = out
        .narrow(2, 0, num_cond_latents)
        .expect("narrow cond after")
        .to_dtype(DType::F32)
        .expect("to_f32 after")
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec1");
    assert_eq!(cond_before.len(), cond_after.len());
    for (i, (&a, &b)) in cond_before.iter().zip(cond_after.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-6,
            "conditioning latent frame mutated at idx {i}: {a} -> {b}"
        );
    }
}

