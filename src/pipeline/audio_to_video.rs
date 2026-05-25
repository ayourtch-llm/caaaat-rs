//! Avatar (audio-driven) text-to-video orchestrator.
//!
//! Mirrors `LongCatVideoAvatarPipeline.generate_at2v` in
//! `pipeline_longcat_video_avatar.py:640-868`, minus context-parallel
//! plumbing (single-GPU) and the audio-feature-extraction front end
//! (callers compute Whisper hidden_states + `layer_bucket_and_
//! interpolate` + `window_audio_emb` separately and pass the
//! `audio_embs` tensor here).
//!
//! **Scope:** this is the `at2v` (audio-driven *text*-to-video) path
//! specifically. The companion `ai2v` (audio-driven image-to-video,
//! lines 870-1150) and `avc` (audio-driven video continuation, lines
//! 1152+) paths add `num_cond_latents` handling — they pin the first
//! frame(s) of the latent volume, zero those timesteps, and only step
//! the trailing portion. Those land as separate orchestrators when
//! needed.
//!
//! Per-step schedule (the part that differs from t2v):
//!
//!   # First pass: doubled-batch (uncond_text, cond) with audio conditioning
//!   noise_2b = dit(cat([z, z]), t, cat([neg_emb, pos_emb]),
//!                  audio_embs=cat([audio_cond, audio_cond]))
//!   n_uncond_text, n_cond = chunk(noise_2b, 2)
//!
//!   # Second pass: single-batch fully unconditional (negative + zero audio)
//!   n_uncond = dit(z, t, neg_emb, audio_embs=zeros_like(audio_cond))
//!
//!   noise_pred = n_uncond
//!              + text_guidance_scale * (n_cond - n_uncond_text)
//!              + audio_guidance_scale * (n_uncond_text - n_uncond)
//!   noise_pred = -noise_pred
//!   z_{t-1} = scheduler.step(noise_pred, t, z)
//!
//! Two model forwards per step (vs. one for t2v), but uses a flat CFG
//! mix rather than CFG-Zero's optimized_scale.
//!
//! **Known scope gap (mirrors the existing avatar DiT limitation):**
//! `LongCatVideoAvatarTransformer3D::forward` currently ignores
//! encoder attention masks (`src/modules/avatar/dit.rs:331` — "matches
//! base DiT's strict-mode assumption"). The orchestrator accepts mask
//! params for forward compatibility but cannot yet thread them through
//! the DiT. Same gap as the t2v path had until the encoder_attention_
//! mask plumbing landed there.

use candle_core::{DType, Device, Result, Tensor};
use tracing::{debug, info_span};

use crate::modules::avatar::dit::LongCatVideoAvatarTransformer3D;
use crate::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use crate::modules::vae::encoder_decoder::AutoencoderKLWan;
use crate::pipeline::text_to_video::{
    decode_video, prepare_t2v_latents, t2v_sigmas_linspace, T2VConfig,
};

/// End-to-end `generate_at2v` driver with already-encoded text + audio
/// embeddings. The caller is responsible for:
///   1. Tokenizing + UMT5-encoding the positive and negative prompts.
///   2. Running Whisper on the audio waveform and producing the final
///      `(B, T_audio, audio_window, audio_block, audio_channel)`
///      `audio_embs` tensor (use `whisper::layer_bucket_and_interpolate`
///      → `whisper::window_audio_emb`).
///
/// `audio_embs` must be in `(B, T_audio, 5, 5, 1280)` shape for the
/// shipped avatar-v1.5 checkpoint. The first dim must equal
/// `prompt_embeds.dim(0)` (= B*num_videos_per_prompt).
#[allow(clippy::too_many_arguments)]
pub fn generate_at2v_with_embeds(
    dit: &LongCatVideoAvatarTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    // Reserved for the eventual avatar-DiT mask plumbing — see module
    // docstring. The orchestrator accepts the masks (so call sites are
    // future-proof) but currently asserts that callers pass `None` if
    // the DiT doesn't consume them, to avoid silently dropping a mask
    // the caller expected to take effect.
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    cfg: &T2VConfig,
    device: &Device,
    initial_latents: Option<&Tensor>,
    dit_dtype: DType,
    vae_dtype: DType,
) -> Result<Tensor> {
    let batch_size = prompt_embeds.dim(0)?;
    if negative_prompt_embeds.dim(0)? != batch_size {
        candle_core::bail!(
            "negative_prompt_embeds batch ({}) must match prompt_embeds batch ({})",
            negative_prompt_embeds.dim(0)?,
            batch_size
        );
    }
    if audio_embs.dim(0)? != batch_size {
        candle_core::bail!(
            "audio_embs batch ({}) must match prompt_embeds batch ({})",
            audio_embs.dim(0)?,
            batch_size
        );
    }
    // Until the avatar DiT grows mask support, refuse to silently drop
    // a mask a caller asked us to apply. Allowing both to be None keeps
    // the public API forward-compatible with the t2v signature.
    if prompt_attention_mask.is_some() || negative_prompt_attention_mask.is_some() {
        candle_core::bail!(
            "generate_at2v_with_embeds: prompt_attention_mask / \
             negative_prompt_attention_mask not yet threaded through \
             LongCatVideoAvatarTransformer3D (see module docstring). \
             Pass None for now."
        );
    }

    // Scheduler timesteps — same linspace as t2v.
    let sigmas = t2v_sigmas_linspace(num_inference_steps);
    scheduler.set_timesteps(num_inference_steps, Some(&sigmas), device)?;

    // Initial latents.
    let latents = match initial_latents {
        Some(l) => l.clone(),
        None => prepare_t2v_latents(
            batch_size,
            cfg.num_channels_latents,
            height,
            width,
            num_frames,
            cfg.vae_scale_temporal,
            cfg.vae_scale_spatial,
            device,
        )?,
    };

    // Pre-build the doubled prompt embeds (uncond_text, cond) and the
    // doubled audio_embs (the avatar pipeline uses the same audio for
    // both branches of the doubled forward).
    let prompt_embeds_cat = Tensor::cat(&[negative_prompt_embeds, prompt_embeds], 0)?
        .to_dtype(dit_dtype)?;
    let audio_embs_cat = Tensor::cat(&[audio_embs, audio_embs], 0)?.to_dtype(dit_dtype)?;
    let neg_prompt_embeds_dit = negative_prompt_embeds.to_dtype(dit_dtype)?;
    let audio_uncond = audio_embs.zeros_like()?.to_dtype(dit_dtype)?;

    let final_latents =
        denoise_at2v(
            dit,
            scheduler,
            &latents,
            &prompt_embeds_cat,
            &neg_prompt_embeds_dit,
            &audio_embs_cat,
            &audio_uncond,
            text_guidance_scale,
            audio_guidance_scale,
            dit_dtype,
        )?;

    decode_video(vae, &final_latents, &cfg.latents_mean, &cfg.latents_std, vae_dtype)
}

/// Inner denoise loop for `generate_at2v`: two model calls per step
/// (cond+uncond_text doubled, then fully-uncond single) with a flat
/// dual-CFG mix.
///
/// Returns the final-step latents (fp32). The trajectory is not
/// recorded — the avatar pipeline never asks for it.
pub fn denoise_at2v(
    dit: &LongCatVideoAvatarTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    prompt_embeds_cat: &Tensor,
    negative_prompt_embeds: &Tensor,
    audio_embs_cat: &Tensor,
    audio_uncond: &Tensor,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    dit_dtype: DType,
) -> Result<Tensor> {
    let timesteps_host: Vec<f32> = scheduler.timesteps.to_vec1::<f32>()?;
    let num_steps = timesteps_host.len();
    let span = info_span!(
        "denoise_at2v",
        num_steps,
        text_guidance_scale,
        audio_guidance_scale
    );
    let _enter = span.enter();

    let b = initial_latents.dim(0)?;
    if prompt_embeds_cat.dim(0)? != 2 * b {
        candle_core::bail!(
            "prompt_embeds_cat batch must be 2*B={} but got {}",
            2 * b,
            prompt_embeds_cat.dim(0)?
        );
    }
    if audio_embs_cat.dim(0)? != 2 * b {
        candle_core::bail!(
            "audio_embs_cat batch must be 2*B={} but got {}",
            2 * b,
            audio_embs_cat.dim(0)?
        );
    }
    if negative_prompt_embeds.dim(0)? != b || audio_uncond.dim(0)? != b {
        candle_core::bail!(
            "negative_prompt_embeds / audio_uncond must have batch B={}",
            b
        );
    }

    let mut latents = initial_latents.clone();

    for (i, &t) in timesteps_host.iter().enumerate() {
        debug!(step = i, t = t, "denoise_at2v step");

        // First pass: doubled (uncond_text, cond) with audio conditioning.
        let latent_2b = Tensor::cat(&[&latents, &latents], 0)?.to_dtype(dit_dtype)?;
        let t_2b =
            Tensor::from_vec(vec![t; 2 * b], (2 * b,), latents.device())?.to_dtype(dit_dtype)?;
        let noise_2b = dit.forward(&latent_2b, &t_2b, prompt_embeds_cat, audio_embs_cat)?;
        let n_uncond_text = noise_2b.narrow(0, 0, b)?.to_dtype(DType::F32)?;
        let n_cond = noise_2b.narrow(0, b, b)?.to_dtype(DType::F32)?;

        // Second pass: single fully-unconditional (neg prompt + zero audio).
        let latent_b = latents.to_dtype(dit_dtype)?;
        let t_b = Tensor::from_vec(vec![t; b], (b,), latents.device())?.to_dtype(dit_dtype)?;
        let n_uncond = dit
            .forward(&latent_b, &t_b, negative_prompt_embeds, audio_uncond)?
            .to_dtype(DType::F32)?;

        // Dual-CFG mix:
        //   n_pred = n_uncond
        //          + text_gs * (n_cond - n_uncond_text)
        //          + audio_gs * (n_uncond_text - n_uncond)
        let text_term = ((n_cond - &n_uncond_text)? * text_guidance_scale)?;
        let audio_term = ((n_uncond_text - &n_uncond)? * audio_guidance_scale)?;
        let n_pred = ((n_uncond + text_term)? + audio_term)?;
        let neg_noise = n_pred.neg()?;

        latents = scheduler.step(&neg_noise, t, &latents)?;
    }
    Ok(latents)
}
