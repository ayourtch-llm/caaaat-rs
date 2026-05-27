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
//! **Encoder-attention-mask plumbing:** the avatar DiT now consumes
//! `encoder_attention_mask` with the same `text_tokens_zero_pad`
//! semantics as the base DiT (see `src/modules/avatar/dit.rs`). The
//! at2v/ai2v/avc orchestrators thread the per-batch (B, M) masks
//! through to both branches of the dual-CFG pair (positive masks ride
//! with positive prompt, negative masks with negative prompt). Pass
//! `None` for both to fall back to "all-tokens-valid" behavior.

use candle_core::{DType, Device, Result, Tensor};
use tracing::{debug, info_span};

use crate::modules::avatar::dit::LongCatVideoAvatarTransformer3D;
use crate::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use crate::modules::vae::encoder_decoder::AutoencoderKLWan;
use crate::modules::vae::gaussian::{normalize_latents, DiagonalGaussianDistribution};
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
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    // When true, applies the upstream `enhance_hf` schedule augmentation
    // after `set_timesteps`: keep timesteps > 500, then append a 10-step
    // uniform tail from 500 down to (just before) 0. Python default is
    // True for at2v/ai2v/avc. Set false for tiny smoke tests.
    enhance_hf: bool,
    // When true, use the avatar-v1.5 distillation sigma schedule (DMD2
    // 8-step) instead of the standard linspace. The avatar-1.5 README
    // says "--use_distill is required" with this checkpoint; the
    // accompanying DMD LoRA weights still need separate loading via
    // `merge_lora_into_weights` (not done by this orchestrator).
    // Mutually exclusive with enhance_hf.
    use_distill: bool,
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
    // Both masks must be either both-Some or both-None; mixed isn't
    // meaningful (the dual-CFG forward concatenates them along batch).
    if prompt_attention_mask.is_some() != negative_prompt_attention_mask.is_some() {
        candle_core::bail!(
            "generate_at2v_with_embeds: prompt_attention_mask and \
             negative_prompt_attention_mask must both be Some or both None"
        );
    }
    if use_distill && enhance_hf {
        candle_core::bail!(
            "generate_at2v_with_embeds: use_distill and enhance_hf are mutually exclusive \
             (matches upstream assertion pipeline_longcat_video_avatar.py:1243)"
        );
    }

    // Scheduler timesteps — distill (avatar-v1.5 DMD2) or standard
    // linspace, optionally enhanced with the Python-default `enhance_hf`
    // low-noise tail.
    let sigmas = if use_distill {
        crate::pipeline::text_to_video::avatar_v15_distill_sigmas(
            num_inference_steps,
            num_inference_steps, // for v1.5 the demo sets K = num_inference_steps = 8
            scheduler.num_train_timesteps,
        )
    } else {
        t2v_sigmas_linspace(num_inference_steps)
    };
    scheduler.set_timesteps(num_inference_steps, Some(&sigmas), device)?;
    if enhance_hf {
        scheduler.enhance_hf(500.0, 0.0, 10, device)?;
    }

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

    // Doubled mask cat([neg, pos]) for the dual-batch DiT call; the
    // unconditional second pass uses the negative mask alone.
    let prompt_attention_mask_cat = match (prompt_attention_mask, negative_prompt_attention_mask) {
        (Some(pos), Some(neg)) => Some(Tensor::cat(&[neg, pos], 0)?),
        _ => None,
    };

    let final_latents =
        denoise_at2v(
            dit,
            scheduler,
            &latents,
            &prompt_embeds_cat,
            &neg_prompt_embeds_dit,
            prompt_attention_mask_cat.as_ref(),
            negative_prompt_attention_mask,
            &audio_embs_cat,
            &audio_uncond,
            text_guidance_scale,
            audio_guidance_scale,
            dit_dtype,
        )?;

    decode_video(vae, &final_latents, &cfg.latents_mean, &cfg.latents_std, vae_dtype)
}

/// Same as [`generate_at2v_with_embeds`] but also returns the
/// final denoised latent volume (B, C, T_latent, H_lat, W_lat) for the
/// caller to use as a reference anchor in subsequent avc calls. Mirrors
/// the upstream `output_type='both'` (frames + latent) used by
/// `run_demo_avatar_single_audio_to_video.py` to feed
/// `ref_latent = latent[:, :, :1].clone()` to the next segment.
#[allow(clippy::too_many_arguments)]
pub fn generate_at2v_with_embeds_and_latents(
    dit: &LongCatVideoAvatarTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    enhance_hf: bool,
    use_distill: bool,
    cfg: &T2VConfig,
    device: &Device,
    initial_latents: Option<&Tensor>,
    dit_dtype: DType,
    vae_dtype: DType,
) -> Result<(Tensor, Tensor)> {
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
    if prompt_attention_mask.is_some() != negative_prompt_attention_mask.is_some() {
        candle_core::bail!(
            "generate_at2v_with_embeds_and_latents: prompt_attention_mask and \
             negative_prompt_attention_mask must both be Some or both None"
        );
    }
    if use_distill && enhance_hf {
        candle_core::bail!(
            "generate_at2v_with_embeds_and_latents: use_distill and enhance_hf are mutually exclusive"
        );
    }

    let sigmas = if use_distill {
        crate::pipeline::text_to_video::avatar_v15_distill_sigmas(
            num_inference_steps,
            num_inference_steps,
            scheduler.num_train_timesteps,
        )
    } else {
        t2v_sigmas_linspace(num_inference_steps)
    };
    scheduler.set_timesteps(num_inference_steps, Some(&sigmas), device)?;
    if enhance_hf {
        scheduler.enhance_hf(500.0, 0.0, 10, device)?;
    }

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

    let prompt_embeds_cat = Tensor::cat(&[negative_prompt_embeds, prompt_embeds], 0)?
        .to_dtype(dit_dtype)?;
    let audio_embs_cat = Tensor::cat(&[audio_embs, audio_embs], 0)?.to_dtype(dit_dtype)?;
    let neg_prompt_embeds_dit = negative_prompt_embeds.to_dtype(dit_dtype)?;
    let audio_uncond = audio_embs.zeros_like()?.to_dtype(dit_dtype)?;
    let prompt_attention_mask_cat = match (prompt_attention_mask, negative_prompt_attention_mask) {
        (Some(pos), Some(neg)) => Some(Tensor::cat(&[neg, pos], 0)?),
        _ => None,
    };

    let final_latents = denoise_at2v(
        dit,
        scheduler,
        &latents,
        &prompt_embeds_cat,
        &neg_prompt_embeds_dit,
        prompt_attention_mask_cat.as_ref(),
        negative_prompt_attention_mask,
        &audio_embs_cat,
        &audio_uncond,
        text_guidance_scale,
        audio_guidance_scale,
        dit_dtype,
    )?;

    let video = decode_video(vae, &final_latents, &cfg.latents_mean, &cfg.latents_std, vae_dtype)?;
    Ok((video, final_latents))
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
    prompt_attention_mask_cat: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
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
    if let Some(m) = prompt_attention_mask_cat {
        if m.dim(0)? != 2 * b {
            candle_core::bail!(
                "prompt_attention_mask_cat batch must be 2*B={} but got {}",
                2 * b,
                m.dim(0)?
            );
        }
    }
    if let Some(m) = negative_prompt_attention_mask {
        if m.dim(0)? != b {
            candle_core::bail!(
                "negative_prompt_attention_mask batch must be B={} but got {}",
                b,
                m.dim(0)?
            );
        }
    }

    let mut latents = initial_latents.clone();

    for (i, &t) in timesteps_host.iter().enumerate() {
        debug!(step = i, t = t, "denoise_at2v step");

        // First pass: doubled (uncond_text, cond) with audio conditioning.
        let latent_2b = Tensor::cat(&[&latents, &latents], 0)?.to_dtype(dit_dtype)?;
        let t_2b =
            Tensor::from_vec(vec![t; 2 * b], (2 * b,), latents.device())?.to_dtype(dit_dtype)?;
        let noise_2b = dit.forward(
            &latent_2b,
            &t_2b,
            prompt_embeds_cat,
            prompt_attention_mask_cat,
            audio_embs_cat,
        )?;
        let n_uncond_text = noise_2b.narrow(0, 0, b)?.to_dtype(DType::F32)?;
        let n_cond = noise_2b.narrow(0, b, b)?.to_dtype(DType::F32)?;

        // Second pass: single fully-unconditional (neg prompt + zero audio).
        let latent_b = latents.to_dtype(dit_dtype)?;
        let t_b = Tensor::from_vec(vec![t; b], (b,), latents.device())?.to_dtype(dit_dtype)?;
        let n_uncond = dit
            .forward(
                &latent_b,
                &t_b,
                negative_prompt_embeds,
                negative_prompt_attention_mask,
                audio_uncond,
            )?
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

// ---------------------------------------------------------------------------
// generate_ai2v: image + audio + text -> video. Differs from at2v by pinning
// the first latent frame to the VAE-encoded reference image, zeroing that
// frame's timestep slot during the DiT forward, and only stepping the
// trailing portion in the scheduler. Mirrors
// pipeline_longcat_video_avatar.py:870-1150.
// ---------------------------------------------------------------------------

/// End-to-end `generate_ai2v` (audio + image -> video).
///
/// `image_5d`: `(B, C=3, 1, H, W)` preprocessed (normalized to `[-1, 1]`,
/// resized + cropped to the target H/W) — same shape the VAE encoder
/// expects. The caller is responsible for image loading + normalization.
///
/// Other contracts are identical to [`generate_at2v_with_embeds`]:
/// `audio_embs` is the windowed `(B, T_audio, 5, 5, audio_channel)`
/// tensor; text embeddings come pre-encoded.
///
/// Caveat: this skips multitalk-mode CFG (no `ref_target_masks` path).
/// Reasonable scope — the demo's at2v stage is the most common entry
/// point and multitalk lands separately.
#[allow(clippy::too_many_arguments)]
pub fn generate_ai2v_with_embeds(
    dit: &LongCatVideoAvatarTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    image_5d: &Tensor,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    enhance_hf: bool,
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
    if image_5d.dim(0)? != batch_size {
        candle_core::bail!(
            "image_5d batch ({}) must match prompt_embeds batch ({})",
            image_5d.dim(0)?,
            batch_size
        );
    }
    if prompt_attention_mask.is_some() != negative_prompt_attention_mask.is_some() {
        candle_core::bail!(
            "generate_ai2v_with_embeds: prompt_attention_mask and \
             negative_prompt_attention_mask must both be Some or both None"
        );
    }

    // 1. VAE-encode the reference image to a (B, z_dim, 1, H_lat, W_lat)
    //    conditioning latent. The encoder returns `(B, 2*z_dim, T_lat,
    //    H_lat, W_lat)` (mean+logvar); take the deterministic mode —
    //    upstream `pipeline_longcat_video_avatar.py:336` calls
    //    `retrieve_latents(..., sample_mode="argmax")` (= dist.mode()),
    //    NOT sample(). Codex review #bf280ea.
    let img_cast = image_5d.to_dtype(vae_dtype)?;
    let enc_out = vae.encode(&img_cast)?;
    let dist = DiagonalGaussianDistribution::from_parameters(&enc_out)?;
    let cond_latent_raw = dist.mode().clone();
    // Normalize the conditioning latent to DiT's expected scale.
    let cond_latent =
        normalize_latents(&cond_latent_raw, &cfg.latents_mean, &cfg.latents_std)?
            .to_dtype(DType::F32)?;
    let (cb, cc, t_cond, ch, cw) = cond_latent.dims5()?;
    if t_cond != 1 {
        candle_core::bail!(
            "ai2v: expected 1 conditioning latent frame from VAE.encode(image_5d), got {t_cond}"
        );
    }

    // 2. Sample/use initial latents at full target length, then pin the
    //    first latent frame to the conditioning latent.
    let latents_init = match initial_latents {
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
    let (b_lat, c_lat, n_t, h_lat, w_lat) = latents_init.dims5()?;
    if c_lat != cfg.num_channels_latents {
        candle_core::bail!(
            "ai2v: initial_latents channel mismatch — got {c_lat}, expected {}",
            cfg.num_channels_latents
        );
    }
    if n_t < 2 {
        candle_core::bail!(
            "ai2v: need at least 2 latent frames (1 conditioning + 1+ noisy), got {n_t}"
        );
    }
    // The cond_latent (from VAE.encode of the reference image) and the
    // initial noise tensor must align on (B, C, H_lat, W_lat) before we
    // can cat them along the time axis. Failing here is much clearer
    // than the downstream cat error if e.g. image_5d batch != B or the
    // image VAE-encoded to a different spatial size than expected.
    if (cb, cc, ch, cw) != (b_lat, c_lat, h_lat, w_lat) {
        candle_core::bail!(
            "ai2v: cond_latent shape ({cb},{cc},{ch},{cw}) doesn't match \
             initial_latents non-time dims ({b_lat},{c_lat},{h_lat},{w_lat}). \
             Check that image_5d's batch + spatial dims line up with the \
             prompt_embeds batch and the (height, width) args."
        );
    }
    let noise_tail = latents_init.narrow(2, 1, n_t - 1)?;
    let latents = Tensor::cat(&[&cond_latent, &noise_tail], 2)?;

    // 3. Doubled prompt + audio + unconditional pre-built tensors,
    //    identical to at2v.
    let prompt_embeds_cat = Tensor::cat(&[negative_prompt_embeds, prompt_embeds], 0)?
        .to_dtype(dit_dtype)?;
    let audio_embs_cat = Tensor::cat(&[audio_embs, audio_embs], 0)?.to_dtype(dit_dtype)?;
    let neg_prompt_embeds_dit = negative_prompt_embeds.to_dtype(dit_dtype)?;
    let audio_uncond = audio_embs.zeros_like()?.to_dtype(dit_dtype)?;

    // 4. Scheduler timesteps (with optional enhance_hf augmentation).
    let sigmas = t2v_sigmas_linspace(num_inference_steps);
    scheduler.set_timesteps(num_inference_steps, Some(&sigmas), device)?;
    if enhance_hf {
        scheduler.enhance_hf(500.0, 0.0, 10, device)?;
    }

    // Doubled mask for the dual-batch DiT call (same shape contract
    // as at2v).
    let prompt_attention_mask_cat = match (prompt_attention_mask, negative_prompt_attention_mask) {
        (Some(pos), Some(neg)) => Some(Tensor::cat(&[neg, pos], 0)?),
        _ => None,
    };

    let final_latents = denoise_ai2v(
        dit,
        scheduler,
        &latents,
        &prompt_embeds_cat,
        &neg_prompt_embeds_dit,
        prompt_attention_mask_cat.as_ref(),
        negative_prompt_attention_mask,
        &audio_embs_cat,
        &audio_uncond,
        text_guidance_scale,
        audio_guidance_scale,
        dit_dtype,
        1, // num_cond_latents — single first-frame anchor for ai2v
    )?;

    decode_video(vae, &final_latents, &cfg.latents_mean, &cfg.latents_std, vae_dtype)
}

/// Inner denoise loop for `generate_ai2v`: same dual-CFG shape as
/// `denoise_at2v`, but:
///   * Builds a `(2B, N_t)` per-frame timestep with the first
///     `num_cond_latents` columns zeroed (the conditioning frames hold
///     a fixed latent and shouldn't be denoised).
///   * Splits the noise prediction at `num_cond_latents` and only
///     scheduler-steps the trailing latents; the leading conditioning
///     latents pass through untouched.
#[allow(clippy::too_many_arguments)]
pub fn denoise_ai2v(
    dit: &LongCatVideoAvatarTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    prompt_embeds_cat: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask_cat: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs_cat: &Tensor,
    audio_uncond: &Tensor,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    dit_dtype: DType,
    num_cond_latents: usize,
) -> Result<Tensor> {
    denoise_ai2v_with_cond(
        dit,
        scheduler,
        initial_latents,
        prompt_embeds_cat,
        negative_prompt_embeds,
        prompt_attention_mask_cat,
        negative_prompt_attention_mask,
        audio_embs_cat,
        audio_uncond,
        text_guidance_scale,
        audio_guidance_scale,
        dit_dtype,
        num_cond_latents,
        0,
        None,
    )
}

/// Same as [`denoise_ai2v`] but also threads `num_ref_latents` /
/// `ref_img_index` through to the avatar DiT's asymmetric self-attention
/// branches. Mirrors the avc-with-ref_latent path in
/// `pipeline_longcat_video_avatar.py:1383-1496`.
///
/// The DiT call uses `forward_with_cond` so the cond-latent rows
/// participate only in cond→cond self-attention (and ref→ref when
/// `num_ref_latents > 0`), matching the asymmetric attention in
/// avatar/attention.py.
#[allow(clippy::too_many_arguments)]
pub fn denoise_ai2v_with_cond(
    dit: &LongCatVideoAvatarTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    prompt_embeds_cat: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask_cat: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs_cat: &Tensor,
    audio_uncond: &Tensor,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    dit_dtype: DType,
    num_cond_latents: usize,
    num_ref_latents: usize,
    ref_img_index: Option<usize>,
) -> Result<Tensor> {
    denoise_ai2v_with_cond_multitalk(
        dit,
        scheduler,
        initial_latents,
        prompt_embeds_cat,
        negative_prompt_embeds,
        prompt_attention_mask_cat,
        negative_prompt_attention_mask,
        audio_embs_cat,
        audio_uncond,
        text_guidance_scale,
        audio_guidance_scale,
        dit_dtype,
        num_cond_latents,
        num_ref_latents,
        ref_img_index,
        None,
        None,
    )
}

/// Multitalk-mode-aware variant of [`denoise_ai2v_with_cond`].
///
/// When `ref_target_masks` is `Some` and CFG is enabled, the denoise loop
/// switches to the three-call CFG path that Python uses at
/// `pipeline_longcat_video_avatar.py:1407-1435`: one DiT call with
/// uncond text + cond audio, one with cond text + cond audio, one with
/// uncond text + uncond audio. The three predictions are combined into
/// the same `uncond + text*(cond - uncond_text) + audio*(uncond_text -
/// uncond)` mix as the singletalk dual-CFG path.
///
/// Contract for multitalk inputs (B_latent=1 throughout):
/// - `initial_latents`: `(1, C, N_t, H, W)`.
/// - `prompt_embeds_cat`: `(2, 1, M, C)` — `[neg_emb, pos_emb]`.
/// - `audio_embs_cat`: `(2*human_num, T_audio, ...)` — two identical
///   copies of the per-speaker audio.
/// - `audio_uncond`: `(human_num, T_audio, ...)` — zeros.
/// - `ref_target_masks`: `(human_num, H_src, W_src)`.
/// - `human_num`: matches `ref_target_masks.dim(0)`.
///
/// When `ref_target_masks` is `None`, behavior is identical to the
/// singletalk path (uses the batched dual-CFG variant).
#[allow(clippy::too_many_arguments)]
pub fn denoise_ai2v_with_cond_multitalk(
    dit: &LongCatVideoAvatarTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    prompt_embeds_cat: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask_cat: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs_cat: &Tensor,
    audio_uncond: &Tensor,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    dit_dtype: DType,
    num_cond_latents: usize,
    num_ref_latents: usize,
    ref_img_index: Option<usize>,
    ref_target_masks: Option<&Tensor>,
    human_num: Option<usize>,
) -> Result<Tensor> {
    let timesteps_host: Vec<f32> = scheduler.timesteps.to_vec1::<f32>()?;
    let num_steps = timesteps_host.len();
    let span = info_span!(
        "denoise_ai2v",
        num_steps,
        text_guidance_scale,
        audio_guidance_scale,
        num_cond_latents,
    );
    let _enter = span.enter();

    let b = initial_latents.dim(0)?;
    let n_t = initial_latents.dim(2)?;
    if num_cond_latents >= n_t {
        candle_core::bail!(
            "denoise_ai2v: num_cond_latents ({num_cond_latents}) must be < n_t ({n_t})"
        );
    }
    let multitalk = ref_target_masks.is_some();
    if multitalk {
        // Multitalk mode: B_latent=1; audio batch = human_num per call;
        // prompts still come as (neg, pos) pair of 1-batch tensors.
        if b != 1 {
            candle_core::bail!(
                "denoise_ai2v multitalk: latent batch B must be 1, got {b}"
            );
        }
        let hn = human_num.ok_or_else(|| candle_core::Error::Msg(
            "denoise_ai2v multitalk: human_num must be provided alongside ref_target_masks".into(),
        ))?;
        if prompt_embeds_cat.dim(0)? != 2
            || negative_prompt_embeds.dim(0)? != 1
            || audio_embs_cat.dim(0)? != 2 * hn
            || audio_uncond.dim(0)? != hn
        {
            candle_core::bail!(
                "denoise_ai2v multitalk: contract — prompt_embeds_cat=2, negative_prompt_embeds=1, \
                 audio_embs_cat=2*human_num={}, audio_uncond=human_num={}",
                2 * hn, hn
            );
        }
        if ref_target_masks.unwrap().dim(0)? != hn {
            candle_core::bail!(
                "denoise_ai2v multitalk: ref_target_masks.shape[0]={} != human_num={}",
                ref_target_masks.unwrap().dim(0)?, hn
            );
        }
    } else if prompt_embeds_cat.dim(0)? != 2 * b
        || audio_embs_cat.dim(0)? != 2 * b
        || negative_prompt_embeds.dim(0)? != b
        || audio_uncond.dim(0)? != b
    {
        candle_core::bail!(
            "denoise_ai2v: batch dim contract broken (B={b}; cat-embeds need 2B, single-embeds need B)"
        );
    }
    if let Some(m) = prompt_attention_mask_cat {
        if m.dim(0)? != 2 * b {
            candle_core::bail!(
                "denoise_ai2v: prompt_attention_mask_cat batch must be 2*B={} but got {}",
                2 * b,
                m.dim(0)?
            );
        }
    }
    if let Some(m) = negative_prompt_attention_mask {
        if m.dim(0)? != b {
            candle_core::bail!(
                "denoise_ai2v: negative_prompt_attention_mask batch must be B={} but got {}",
                b,
                m.dim(0)?
            );
        }
    }

    // Build the (n_t,) zero-cond mask once: 0 for j < num_cond_latents,
    // 1 elsewhere. Used to construct rank-2 timesteps cheaply.
    let zero_mask_host: Vec<f32> = (0..n_t)
        .map(|j| if j < num_cond_latents { 0.0 } else { 1.0 })
        .collect();
    let zero_mask =
        Tensor::from_vec(zero_mask_host, (1, n_t), initial_latents.device())?.to_dtype(dit_dtype)?;

    let mut latents = initial_latents.clone();

    let dit_args = crate::modules::avatar::dit::DitCondArgs {
        num_cond_latents,
        num_ref_latents,
        ref_img_index,
        mask_frame_range: 0,
        kv_cache_dict: None,
        return_kv: false,
        skip_crs_attn: false,
        ref_target_masks,
        human_num,
    };

    // Pre-slice the (neg, pos) prompt pair once when in multitalk mode.
    // In singletalk mode these slices are unused.
    let (pos_prompt, pos_prompt_mask): (Option<Tensor>, Option<Tensor>) = if multitalk {
        let pos = prompt_embeds_cat.narrow(0, 1, 1)?.contiguous()?;
        let pos_mask = if let Some(m) = prompt_attention_mask_cat {
            Some(m.narrow(0, 1, 1)?.contiguous()?)
        } else {
            None
        };
        (Some(pos), pos_mask)
    } else {
        (None, None)
    };

    for (i, &t) in timesteps_host.iter().enumerate() {
        debug!(step = i, t = t, "denoise_ai2v step");

        let neg_noise = if multitalk {
            // Three-call CFG path: each DiT call runs with B_latent=1 and a
            // human_num-batch audio tensor. Mirrors
            // `pipeline_longcat_video_avatar.py:1407-1435`.
            let hn = human_num.unwrap();
            let latent_1 = latents.to_dtype(dit_dtype)?;
            let t_pf = (Tensor::ones((1, n_t), dit_dtype, latents.device())? * t as f64)?;
            let t_pf = t_pf.broadcast_mul(&zero_mask)?;
            let audio_cond_humans = audio_embs_cat.narrow(0, 0, hn)?.contiguous()?;

            // 1. uncond_text + audio_cond
            let (noise_ut, _) = dit.forward_with_cond(
                &latent_1,
                &t_pf,
                negative_prompt_embeds,
                negative_prompt_attention_mask,
                &audio_cond_humans,
                &dit_args,
            )?;
            // 2. cond_text + audio_cond
            let (noise_cond, _) = dit.forward_with_cond(
                &latent_1,
                &t_pf,
                pos_prompt.as_ref().unwrap(),
                pos_prompt_mask.as_ref(),
                &audio_cond_humans,
                &dit_args,
            )?;
            // 3. uncond_text + audio_uncond (zero audio)
            let (noise_uncond, _) = dit.forward_with_cond(
                &latent_1,
                &t_pf,
                negative_prompt_embeds,
                negative_prompt_attention_mask,
                audio_uncond,
                &dit_args,
            )?;
            let n_ut = noise_ut.to_dtype(DType::F32)?;
            let n_cond = noise_cond.to_dtype(DType::F32)?;
            let n_uncond = noise_uncond.to_dtype(DType::F32)?;
            let text_term = ((n_cond - &n_ut)? * text_guidance_scale)?;
            let audio_term = ((n_ut - &n_uncond)? * audio_guidance_scale)?;
            let n_pred = ((n_uncond + text_term)? + audio_term)?;
            n_pred.neg()?
        } else {
            // First pass: doubled (uncond_text, cond) with audio conditioning.
            let latent_2b = Tensor::cat(&[&latents, &latents], 0)?.to_dtype(dit_dtype)?;
            // Per-frame timestep (2B, N_t), zeroed for the first num_cond_latents columns.
            let t_per_frame_2b = (Tensor::ones((2 * b, n_t), dit_dtype, latents.device())? * t as f64)?;
            let t_per_frame_2b = t_per_frame_2b.broadcast_mul(&zero_mask)?;
            let (noise_2b, _) = dit.forward_with_cond(
                &latent_2b,
                &t_per_frame_2b,
                prompt_embeds_cat,
                prompt_attention_mask_cat,
                audio_embs_cat,
                &dit_args,
            )?;
            let n_uncond_text = noise_2b.narrow(0, 0, b)?.to_dtype(DType::F32)?;
            let n_cond = noise_2b.narrow(0, b, b)?.to_dtype(DType::F32)?;

            // Second pass: single fully-unconditional (neg prompt + zero audio).
            let latent_b = latents.to_dtype(dit_dtype)?;
            let t_per_frame_b = (Tensor::ones((b, n_t), dit_dtype, latents.device())? * t as f64)?;
            let t_per_frame_b = t_per_frame_b.broadcast_mul(&zero_mask)?;
            let (n_uncond, _) = dit.forward_with_cond(
                &latent_b,
                &t_per_frame_b,
                negative_prompt_embeds,
                negative_prompt_attention_mask,
                audio_uncond,
                &dit_args,
            )?;
            let n_uncond = n_uncond.to_dtype(DType::F32)?;

            // Dual-CFG mix (identical to at2v).
            let text_term = ((n_cond - &n_uncond_text)? * text_guidance_scale)?;
            let audio_term = ((n_uncond_text - &n_uncond)? * audio_guidance_scale)?;
            let n_pred = ((n_uncond + text_term)? + audio_term)?;
            n_pred.neg()?
        };

        // Scheduler step only on the trailing (non-conditioning) latents.
        let neg_noise_tail = neg_noise.narrow(2, num_cond_latents, n_t - num_cond_latents)?;
        let latents_tail = latents.narrow(2, num_cond_latents, n_t - num_cond_latents)?;
        let new_tail = scheduler.step(&neg_noise_tail, t, &latents_tail)?;

        // Reassemble: keep the conditioning frames, replace the rest.
        let cond_head = latents.narrow(2, 0, num_cond_latents)?;
        latents = Tensor::cat(&[&cond_head, &new_tail], 2)?;
    }
    Ok(latents)
}

/// KV-cache-accelerated avc denoising. Mirrors the
/// `pipeline_longcat_video_avatar.py:1383-1497` branch where
/// `use_kv_cache=True` is set. Two phases:
///
/// 1. **Cache populate.** Run the DiT once on cond_latents only with
///    `return_kv=true, skip_crs_attn=true`, capturing per-block
///    (k, v) caches. Mirrors `_cache_clean_latents` (line 403).
/// 2. **Denoising loop on noise-only latents.** At each step, the DiT
///    sees only the noise latents (T_noise frames) plus the cached
///    cond K/V from phase 1. Scheduler steps the full noise latents.
///
/// `initial_latents` here is the FULL `[ref?, cond_videos, noise]`
/// volume. After phase 1 it's sliced to noise-only; after the loop
/// the cond/ref prefix is re-prepended for the caller (so the return
/// shape matches the non-cached path).
///
/// `raw_audio_embs` is the windowed `(B, T_total, 5, 5, audio_channel)`
/// tensor — same as the non-cached path. The cache populate step uses
/// a CPU-cheap zero text-embedding (skip_crs_attn=true means text isn't
/// touched), and reuses the same raw audio_embs (the DiT will internally
/// project it to `(B*num_cond_latents, M, C)` audio context for the
/// cond frames; with skip_crs_attn=true the audio cross-attn is also
/// bypassed, so the embeddings are effectively unused).
#[allow(clippy::too_many_arguments)]
pub fn denoise_avc_with_kv_cache(
    dit: &LongCatVideoAvatarTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    raw_audio_embs: &Tensor,
    prompt_embeds_cat: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask_cat: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs_cat: &Tensor,
    audio_uncond: &Tensor,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    dit_dtype: DType,
    num_cond_latents: usize,
    num_ref_latents: usize,
    ref_img_index: Option<usize>,
) -> Result<Tensor> {
    denoise_avc_with_kv_cache_multitalk(
        dit,
        scheduler,
        initial_latents,
        raw_audio_embs,
        prompt_embeds_cat,
        negative_prompt_embeds,
        prompt_attention_mask_cat,
        negative_prompt_attention_mask,
        audio_embs_cat,
        audio_uncond,
        text_guidance_scale,
        audio_guidance_scale,
        dit_dtype,
        num_cond_latents,
        num_ref_latents,
        ref_img_index,
        None,
        None,
    )
}

/// Multitalk-aware variant of [`denoise_avc_with_kv_cache`].
///
/// Same semantics as [`denoise_ai2v_with_cond_multitalk`] for the
/// `ref_target_masks`/`human_num` arguments. The cache-populate step
/// (`skip_crs_attn=true`) doesn't touch the multitalk path — it runs
/// once with singletalk shapes. Only the per-step denoise call uses
/// the three-call CFG split in multitalk mode.
#[allow(clippy::too_many_arguments)]
pub fn denoise_avc_with_kv_cache_multitalk(
    dit: &LongCatVideoAvatarTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    raw_audio_embs: &Tensor,
    prompt_embeds_cat: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask_cat: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs_cat: &Tensor,
    audio_uncond: &Tensor,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    dit_dtype: DType,
    num_cond_latents: usize,
    num_ref_latents: usize,
    ref_img_index: Option<usize>,
    ref_target_masks: Option<&Tensor>,
    human_num: Option<usize>,
) -> Result<Tensor> {
    let timesteps_host: Vec<f32> = scheduler.timesteps.to_vec1::<f32>()?;
    let num_steps = timesteps_host.len();
    let span = info_span!(
        "denoise_avc_with_kv_cache",
        num_steps,
        text_guidance_scale,
        audio_guidance_scale,
        num_cond_latents,
        num_ref_latents,
    );
    let _enter = span.enter();

    let b = initial_latents.dim(0)?;
    let n_t = initial_latents.dim(2)?;
    if num_cond_latents >= n_t {
        candle_core::bail!(
            "denoise_avc_with_kv_cache: num_cond_latents ({num_cond_latents}) must be < n_t ({n_t})"
        );
    }
    let multitalk = ref_target_masks.is_some();
    if multitalk {
        if b != 1 {
            candle_core::bail!(
                "denoise_avc_with_kv_cache multitalk: latent batch B must be 1, got {b}"
            );
        }
        let hn = human_num.ok_or_else(|| candle_core::Error::Msg(
            "denoise_avc_with_kv_cache multitalk: human_num required with ref_target_masks".into(),
        ))?;
        if prompt_embeds_cat.dim(0)? != 2
            || negative_prompt_embeds.dim(0)? != 1
            || audio_embs_cat.dim(0)? != 2 * hn
            || audio_uncond.dim(0)? != hn
        {
            candle_core::bail!(
                "denoise_avc_with_kv_cache multitalk: contract — prompt_embeds_cat=2, \
                 negative_prompt_embeds=1, audio_embs_cat=2*human_num={}, audio_uncond=human_num={}",
                2 * hn, hn
            );
        }
    }

    // --- Phase 1: cache populate -------------------------------------
    // Slice cond_latents = initial_latents[:, :, :num_cond_latents].
    let cond_latents = initial_latents
        .narrow(2, 0, num_cond_latents)?
        .contiguous()?
        .to_dtype(dit_dtype)?;
    // Timestep tensor (B, num_cond_latents) all zeros.
    let timestep_zero =
        Tensor::zeros((b, num_cond_latents), dit_dtype, initial_latents.device())?;
    // Empty text embeds — same shape as positive prompt embeds, all zero.
    // Use negative_prompt_embeds as the shape template (B, 1, M, C).
    let empty_text = negative_prompt_embeds.zeros_like()?.to_dtype(dit_dtype)?;
    // Audio embs is the FULL windowed audio (B, T_total, 5, 5, C). The
    // DiT prepare_audio_hidden_states takes the last N_t entries — for
    // the cache populate with N_t=num_cond_latents that's the front of
    // the audio. With skip_crs_attn=true the audio cross-attn is
    // skipped, so the audio_embs slice content is irrelevant; we just
    // need a tensor with enough temporal extent for prepare_audio_*.
    let cache_args = crate::modules::avatar::dit::DitCondArgs {
        num_cond_latents,
        num_ref_latents,
        ref_img_index,
        mask_frame_range: 0,
        kv_cache_dict: None,
        return_kv: true,
        skip_crs_attn: true,
        // Cache populate doesn't compute the multitalk attn map (skip_crs_attn
        // bypasses the audio cross-attn entirely, and the self-attn cache
        // is per-block (k, v) regardless of multitalk). Stay singletalk
        // here even if the denoise loop is multitalk — the DiT's audio
        // preprocessing then expects audio_embs with batch == latent batch.
        ref_target_masks: None,
        human_num: None,
    };
    // Singletalk-shape audio for the cache populate: the DiT's
    // prepare_audio_hidden_states expects audio.dim(0) == latent.dim(0)
    // in singletalk mode. In multitalk the caller passes raw_audio_embs
    // with batch = human_num; slice one entry so the cache populate sees
    // a B=1 audio tensor. Content is irrelevant because skip_crs_attn=true.
    let raw_audio_for_cache = if multitalk {
        raw_audio_embs.narrow(0, 0, 1)?.contiguous()?
    } else {
        raw_audio_embs.clone()
    };
    let (_, kv_cache_dict) = dit.forward_with_cond(
        &cond_latents,
        &timestep_zero,
        &empty_text,
        None,
        &raw_audio_for_cache,
        &cache_args,
    )?;
    let kv_cache_dict = kv_cache_dict.ok_or_else(|| {
        candle_core::Error::Msg(
            "denoise_avc_with_kv_cache: DiT did not return kv_cache_dict despite return_kv=true".into(),
        )
    })?;

    // --- Phase 2: denoising on noise-only latents --------------------
    // latents starts as the noise portion only.
    let noise_t = n_t - num_cond_latents;
    let mut latents_noise = initial_latents
        .narrow(2, num_cond_latents, noise_t)?
        .contiguous()?;

    let denoise_args = crate::modules::avatar::dit::DitCondArgs {
        num_cond_latents,
        num_ref_latents,
        ref_img_index,
        mask_frame_range: 0,
        kv_cache_dict: Some(&kv_cache_dict),
        return_kv: false,
        skip_crs_attn: false,
        ref_target_masks,
        human_num,
    };

    // Multitalk: pre-slice the (neg, pos) prompt pair.
    let (pos_prompt, pos_prompt_mask): (Option<Tensor>, Option<Tensor>) = if multitalk {
        let pos = prompt_embeds_cat.narrow(0, 1, 1)?.contiguous()?;
        let pos_mask = if let Some(m) = prompt_attention_mask_cat {
            Some(m.narrow(0, 1, 1)?.contiguous()?)
        } else {
            None
        };
        (Some(pos), pos_mask)
    } else {
        (None, None)
    };

    for (i, &t) in timesteps_host.iter().enumerate() {
        debug!(step = i, t = t, "denoise_avc_with_kv_cache step");

        let neg_noise = if multitalk {
            let hn = human_num.unwrap();
            let latent_1 = latents_noise.to_dtype(dit_dtype)?;
            let t_pf =
                (Tensor::ones((1, noise_t), dit_dtype, latents_noise.device())? * t as f64)?;
            let audio_cond_humans = audio_embs_cat.narrow(0, 0, hn)?.contiguous()?;

            let (noise_ut, _) = dit.forward_with_cond(
                &latent_1, &t_pf, negative_prompt_embeds,
                negative_prompt_attention_mask, &audio_cond_humans, &denoise_args,
            )?;
            let (noise_cond, _) = dit.forward_with_cond(
                &latent_1, &t_pf, pos_prompt.as_ref().unwrap(),
                pos_prompt_mask.as_ref(), &audio_cond_humans, &denoise_args,
            )?;
            let (noise_uncond, _) = dit.forward_with_cond(
                &latent_1, &t_pf, negative_prompt_embeds,
                negative_prompt_attention_mask, audio_uncond, &denoise_args,
            )?;
            let n_ut = noise_ut.to_dtype(DType::F32)?;
            let n_cond = noise_cond.to_dtype(DType::F32)?;
            let n_uncond = noise_uncond.to_dtype(DType::F32)?;
            let text_term = ((n_cond - &n_ut)? * text_guidance_scale)?;
            let audio_term = ((n_ut - &n_uncond)? * audio_guidance_scale)?;
            let n_pred = ((n_uncond + text_term)? + audio_term)?;
            n_pred.neg()?
        } else {
            // First pass: doubled batch (uncond_text, cond) with audio.
            let latent_2b =
                Tensor::cat(&[&latents_noise, &latents_noise], 0)?.to_dtype(dit_dtype)?;
            // Per-frame timestep (2B, noise_t) — uniform t across all noise
            // frames (no cond zeroing in the cached path; cond isn't in
            // `latents` anymore).
            let t_per_frame_2b = (Tensor::ones(
                (2 * b, noise_t),
                dit_dtype,
                latents_noise.device(),
            )? * t as f64)?;
            let (noise_2b, _) = dit.forward_with_cond(
                &latent_2b,
                &t_per_frame_2b,
                prompt_embeds_cat,
                prompt_attention_mask_cat,
                audio_embs_cat,
                &denoise_args,
            )?;
            let n_uncond_text = noise_2b.narrow(0, 0, b)?.to_dtype(DType::F32)?;
            let n_cond = noise_2b.narrow(0, b, b)?.to_dtype(DType::F32)?;

            // Second pass: fully-unconditional (neg prompt + zero audio).
            let latent_b = latents_noise.to_dtype(dit_dtype)?;
            let t_per_frame_b = (Tensor::ones(
                (b, noise_t),
                dit_dtype,
                latents_noise.device(),
            )? * t as f64)?;
            let (n_uncond, _) = dit.forward_with_cond(
                &latent_b,
                &t_per_frame_b,
                negative_prompt_embeds,
                negative_prompt_attention_mask,
                audio_uncond,
                &denoise_args,
            )?;
            let n_uncond = n_uncond.to_dtype(DType::F32)?;

            // Dual-CFG mix (same as non-cached path).
            let text_term = ((n_cond - &n_uncond_text)? * text_guidance_scale)?;
            let audio_term = ((n_uncond_text - &n_uncond)? * audio_guidance_scale)?;
            let n_pred = ((n_uncond + text_term)? + audio_term)?;
            n_pred.neg()?
        };

        // Full scheduler step on the noise latents (no cond pinning).
        latents_noise = scheduler.step(&neg_noise, t, &latents_noise)?;
    }

    // Re-prepend the original cond/ref prefix so the returned tensor
    // has the same temporal extent as `initial_latents`. The caller's
    // ref-prefix-trim logic still works downstream.
    let cond_prefix = initial_latents
        .narrow(2, 0, num_cond_latents)?
        .contiguous()?;
    Tensor::cat(&[&cond_prefix, &latents_noise], 2)
}

// ---------------------------------------------------------------------------
// generate_avc: video continuation. The trailing `num_cond_frames` of an
// input video are VAE-encoded into `num_cond_latents` conditioning latent
// frames and pinned at the head of the latent volume; the rest is
// noise-initialized and denoised exactly like ai2v with `num_cond_latents > 1`.
//
// Mirrors `pipeline_longcat_video_avatar.py:1152-1516`. The `use_kv_cache`
// path is in [`denoise_avc_with_kv_cache`].
// ---------------------------------------------------------------------------

/// End-to-end `generate_avc` (audio + prior video frames → continued video).
///
/// `cond_video_5d`: `(B, C=3, num_cond_frames, H, W)` preprocessed (normalized
/// to `[-1, 1]`, resized + cropped to the target H/W). These are the
/// *trailing* frames of the source video — the avc path uses them to
/// anchor the start of the generated continuation. The caller is
/// responsible for loading the source video, taking the last
/// `num_cond_frames` frames, and normalizing.
///
/// `num_cond_frames` must satisfy `(num_cond_frames - 1) % vae_scale_temporal == 0`
/// so it maps cleanly to `num_cond_latents = 1 + (num_cond_frames - 1) / vae_scale_temporal`
/// latent frames after VAE encoding. The orchestrator validates this.
///
/// Other contracts are identical to [`generate_ai2v_with_embeds`]: text
/// embeddings come pre-encoded, `audio_embs` is the windowed
/// `(B, T_audio, 5, 5, audio_channel)` tensor, etc.
///
/// **Scope gap vs. the Python pipeline:** drops `ref_target_masks`
/// (multitalk-mode CFG) and `use_vcond` (the rarely-used "keep random
/// noise in the cond slot" path). `ref_latent` and `use_kv_cache` are
/// supported via [`generate_avc_with_embeds_ref`] and
/// [`generate_avc_with_embeds_full`].
/// **Deprecated thin wrapper** that fixes `use_distill=false` and
/// `ref_latent=None`. New callers should use
/// [`generate_avc_with_embeds_ref`] (no kv-cache) or
/// [`generate_avc_with_embeds_full`] (all knobs exposed) so the avatar
/// v1.5 distillation schedule actually propagates. Kept for source
/// compatibility with handover7-era smoke tests; the CLI long-video
/// loop no longer goes through it. Codex flagged this as a footgun
/// since the silent `use_distill=false` would otherwise lurk if
/// someone reached for the shorter signature.
#[deprecated(
    note = "Use generate_avc_with_embeds_ref or generate_avc_with_embeds_full \
            so the use_distill flag actually propagates."
)]
#[allow(clippy::too_many_arguments)]
pub fn generate_avc_with_embeds(
    dit: &LongCatVideoAvatarTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    cond_video_5d: &Tensor,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_cond_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    enhance_hf: bool,
    cfg: &T2VConfig,
    device: &Device,
    initial_latents: Option<&Tensor>,
    dit_dtype: DType,
    vae_dtype: DType,
) -> Result<Tensor> {
    generate_avc_with_embeds_ref(
        dit,
        vae,
        scheduler,
        cond_video_5d,
        None,
        None,
        prompt_embeds,
        negative_prompt_embeds,
        prompt_attention_mask,
        negative_prompt_attention_mask,
        audio_embs,
        height,
        width,
        num_frames,
        num_cond_frames,
        num_inference_steps,
        text_guidance_scale,
        audio_guidance_scale,
        enhance_hf,
        false, // use_distill
        cfg,
        device,
        initial_latents,
        dit_dtype,
        vae_dtype,
    )
}

/// `generate_avc_with_embeds` extended with the avatar-1.5 long-video
/// reference-frame anchor. `ref_latent` is `(B, C, 1, H_lat, W_lat)` —
/// a single normalized latent frame used as the anchor (typically the
/// first frame of segment 0's output). When provided:
///
/// - `num_cond_latents += 1` (the ref counts as conditioning).
/// - `num_ref_latents = 1`.
/// - The ref latent is prepended at the temporal front of the latent
///   volume, so the layout becomes `[ref, cond_videos..., noise...]`.
/// - The avatar DiT's RoPE remaps the ref frame to temporal position
///   `ref_img_index` (default 10), and the self-attention's asymmetric
///   branch isolates ref → ref / cond → cond / noise → all.
///
/// Mirrors `pipeline_longcat_video_avatar.py:1373-1377` + the ref-latent
/// concat at line 1377.
///
/// `use_kv_cache=true` activates the upstream `use_kv_cache=True` path:
/// the cond+ref latents are pre-encoded once into a per-block
/// `kv_cache_dict` via a `skip_crs_attn=true, return_kv=true` warm-up
/// call, then the denoising loop runs on noise-only latents and
/// supplies the cache. Mirrors `_cache_clean_latents` +
/// `pipeline_longcat_video_avatar.py:1383-1497`.
#[allow(clippy::too_many_arguments)]
pub fn generate_avc_with_embeds_ref(
    dit: &LongCatVideoAvatarTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    cond_video_5d: &Tensor,
    ref_latent: Option<&Tensor>,
    ref_img_index: Option<usize>,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_cond_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    enhance_hf: bool,
    use_distill: bool,
    cfg: &T2VConfig,
    device: &Device,
    initial_latents: Option<&Tensor>,
    dit_dtype: DType,
    vae_dtype: DType,
) -> Result<Tensor> {
    generate_avc_with_embeds_full(
        dit,
        vae,
        scheduler,
        cond_video_5d,
        ref_latent,
        ref_img_index,
        prompt_embeds,
        negative_prompt_embeds,
        prompt_attention_mask,
        negative_prompt_attention_mask,
        audio_embs,
        height,
        width,
        num_frames,
        num_cond_frames,
        num_inference_steps,
        text_guidance_scale,
        audio_guidance_scale,
        enhance_hf,
        use_distill,
        false, // use_kv_cache
        cfg,
        device,
        initial_latents,
        dit_dtype,
        vae_dtype,
    )
}

/// Full `generate_avc` with all knobs exposed, including `use_kv_cache`
/// for the `_cache_clean_latents` fast path.
#[allow(clippy::too_many_arguments)]
pub fn generate_avc_with_embeds_full(
    dit: &LongCatVideoAvatarTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    cond_video_5d: &Tensor,
    ref_latent: Option<&Tensor>,
    ref_img_index: Option<usize>,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_cond_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    enhance_hf: bool,
    use_distill: bool,
    use_kv_cache: bool,
    cfg: &T2VConfig,
    device: &Device,
    initial_latents: Option<&Tensor>,
    dit_dtype: DType,
    vae_dtype: DType,
) -> Result<Tensor> {
    generate_avc_with_embeds_full_multitalk(
        dit,
        vae,
        scheduler,
        cond_video_5d,
        ref_latent,
        ref_img_index,
        prompt_embeds,
        negative_prompt_embeds,
        prompt_attention_mask,
        negative_prompt_attention_mask,
        audio_embs,
        height,
        width,
        num_frames,
        num_cond_frames,
        num_inference_steps,
        text_guidance_scale,
        audio_guidance_scale,
        enhance_hf,
        use_distill,
        use_kv_cache,
        cfg,
        device,
        initial_latents,
        dit_dtype,
        vae_dtype,
        None,
        None,
    )
}

/// Multitalk-aware variant of [`generate_avc_with_embeds_full`].
///
/// When `ref_target_masks` is `Some(masks)`:
/// - `masks` shape: `(human_num, H_src, W_src)`. Source resolution can
///   be anything; the DiT resizes it to the latent grid `(N_h, N_w)`.
/// - `human_num`: if `None`, defaults to `masks.dim(0)`. Must match
///   `masks.dim(0)` when provided.
/// - `audio_embs` must have batch == `human_num` (one per speaker).
/// - `prompt_embeds` / `negative_prompt_embeds` / `cond_video_5d` /
///   `ref_latent` must all be batch=1 — the pipeline enforces single-prompt
///   for multitalk to match Python (which calls dit with `[:1]` slices).
///
/// When `ref_target_masks` is `None`, behavior is identical to
/// [`generate_avc_with_embeds_full`].
#[allow(clippy::too_many_arguments)]
pub fn generate_avc_with_embeds_full_multitalk(
    dit: &LongCatVideoAvatarTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    cond_video_5d: &Tensor,
    ref_latent: Option<&Tensor>,
    ref_img_index: Option<usize>,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    audio_embs: &Tensor,
    height: usize,
    width: usize,
    num_frames: usize,
    num_cond_frames: usize,
    num_inference_steps: usize,
    text_guidance_scale: f64,
    audio_guidance_scale: f64,
    enhance_hf: bool,
    use_distill: bool,
    use_kv_cache: bool,
    cfg: &T2VConfig,
    device: &Device,
    initial_latents: Option<&Tensor>,
    dit_dtype: DType,
    vae_dtype: DType,
    ref_target_masks: Option<&Tensor>,
    human_num: Option<usize>,
) -> Result<Tensor> {
    // Resolve effective human_num and validate the multitalk batch contract
    // before we incur VAE encode cost.
    let multitalk = ref_target_masks.is_some();
    let resolved_human_num = if multitalk {
        let masks = ref_target_masks.unwrap();
        let mask_b = masks.dim(0)?;
        match human_num {
            Some(hn) => {
                if hn != mask_b {
                    candle_core::bail!(
                        "generate_avc_with_embeds_full_multitalk: human_num={hn} != \
                         ref_target_masks.dim(0)={mask_b}"
                    );
                }
                Some(hn)
            }
            None => Some(mask_b),
        }
    } else {
        None
    };
    if multitalk {
        let hn = resolved_human_num.unwrap();
        // prompt + cond_video must be batch=1.
        if prompt_embeds.dim(0)? != 1
            || negative_prompt_embeds.dim(0)? != 1
            || cond_video_5d.dim(0)? != 1
        {
            candle_core::bail!(
                "generate_avc multitalk: prompt_embeds / negative_prompt_embeds / \
                 cond_video_5d batch must all be 1 (got {}/{}/{})",
                prompt_embeds.dim(0)?,
                negative_prompt_embeds.dim(0)?,
                cond_video_5d.dim(0)?
            );
        }
        // audio_embs batch must equal human_num.
        if audio_embs.dim(0)? != hn {
            candle_core::bail!(
                "generate_avc multitalk: audio_embs batch ({}) != human_num ({hn})",
                audio_embs.dim(0)?
            );
        }
        if let Some(rl) = ref_latent {
            if rl.dim(0)? != 1 {
                candle_core::bail!(
                    "generate_avc multitalk: ref_latent batch must be 1, got {}",
                    rl.dim(0)?
                );
            }
        }
    }
    if use_distill && enhance_hf {
        candle_core::bail!(
            "generate_avc_with_embeds_full: use_distill and enhance_hf are mutually exclusive \
             (matches upstream assertion pipeline_longcat_video_avatar.py:1243)"
        );
    }
    let batch_size = prompt_embeds.dim(0)?;
    if negative_prompt_embeds.dim(0)? != batch_size {
        candle_core::bail!(
            "negative_prompt_embeds batch ({}) must match prompt_embeds batch ({})",
            negative_prompt_embeds.dim(0)?,
            batch_size
        );
    }
    if !multitalk && audio_embs.dim(0)? != batch_size {
        // Singletalk: audio batch must equal latent batch. In multitalk
        // audio batch == human_num (validated above).
        candle_core::bail!(
            "audio_embs batch ({}) must match prompt_embeds batch ({})",
            audio_embs.dim(0)?,
            batch_size
        );
    }
    if cond_video_5d.dim(0)? != batch_size {
        candle_core::bail!(
            "cond_video_5d batch ({}) must match prompt_embeds batch ({})",
            cond_video_5d.dim(0)?,
            batch_size
        );
    }
    if cond_video_5d.dim(2)? != num_cond_frames {
        candle_core::bail!(
            "cond_video_5d time dim ({}) must equal num_cond_frames ({})",
            cond_video_5d.dim(2)?,
            num_cond_frames
        );
    }
    if num_cond_frames == 0 {
        candle_core::bail!("avc: num_cond_frames must be >= 1");
    }
    // No `(num_cond_frames - 1) % vae_scale_temporal == 0` check here:
    // Python uses integer division (`num_cond_latents = 1 + (num_cond_frames - 1) //
    // vae_scale_temporal`, see pipeline_longcat_video_avatar.py:321) and does NOT
    // require divisibility. The downstream `t_cond == num_cond_latents` validation
    // below catches genuine mismatches (e.g. the VAE encoder outputting a different
    // latent count than the formula predicts).
    if prompt_attention_mask.is_some() != negative_prompt_attention_mask.is_some() {
        candle_core::bail!(
            "generate_avc_with_embeds: prompt_attention_mask and \
             negative_prompt_attention_mask must both be Some or both None"
        );
    }

    let num_cond_latents = 1 + (num_cond_frames - 1) / cfg.vae_scale_temporal;

    // 1. VAE-encode the trailing source-video frames to conditioning latents.
    //    Same `dist.mode()` / argmax choice as ai2v — upstream uses
    //    `retrieve_latents(..., sample_mode="argmax")`.
    let vid_cast = cond_video_5d.to_dtype(vae_dtype)?;
    let enc_out = vae.encode(&vid_cast)?;
    let dist = DiagonalGaussianDistribution::from_parameters(&enc_out)?;
    let cond_latents_raw = dist.mode().clone();
    let cond_latents =
        normalize_latents(&cond_latents_raw, &cfg.latents_mean, &cfg.latents_std)?
            .to_dtype(DType::F32)?;
    let (cb, cc, t_cond, ch, cw) = cond_latents.dims5()?;
    if t_cond != num_cond_latents {
        candle_core::bail!(
            "avc: VAE.encode produced {t_cond} cond latent frames, expected {num_cond_latents} \
             (num_cond_frames={num_cond_frames}, vae_scale_temporal={})",
            cfg.vae_scale_temporal
        );
    }

    // 2. Sample/use initial latents at full target length, then pin the
    //    leading `num_cond_latents` frames to the conditioning latents.
    let latents_init = match initial_latents {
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
    let (b_lat, c_lat, n_t, h_lat, w_lat) = latents_init.dims5()?;
    if c_lat != cfg.num_channels_latents {
        candle_core::bail!(
            "avc: initial_latents channel mismatch — got {c_lat}, expected {}",
            cfg.num_channels_latents
        );
    }
    if n_t <= num_cond_latents {
        candle_core::bail!(
            "avc: need at least {} latent frames (>{num_cond_latents} cond + 1+ noisy), got {n_t}",
            num_cond_latents + 1
        );
    }
    if (cb, cc, ch, cw) != (b_lat, c_lat, h_lat, w_lat) {
        candle_core::bail!(
            "avc: cond_latents shape ({cb},{cc},{ch},{cw}) doesn't match \
             initial_latents non-time dims ({b_lat},{c_lat},{h_lat},{w_lat}). \
             Check that cond_video_5d's batch + spatial dims line up with \
             prompt_embeds batch and the (height, width) args."
        );
    }
    let noise_tail = latents_init.narrow(2, num_cond_latents, n_t - num_cond_latents)?;
    let latents = Tensor::cat(&[&cond_latents, &noise_tail], 2)?;

    // Optional ref_latent: prepend a 1-frame reference anchor at the
    // temporal front. Mirrors pipeline_longcat_video_avatar.py:1374-1377.
    let (latents, num_cond_latents, num_ref_latents) = if let Some(ref_l) = ref_latent {
        let ref_dims = ref_l.dims();
        if ref_dims.len() != 5 {
            candle_core::bail!(
                "ref_latent must be rank-5 (B, C, 1, H_lat, W_lat); got {:?}",
                ref_dims
            );
        }
        if ref_dims[0] != b_lat
            || ref_dims[1] != c_lat
            || ref_dims[2] != 1
            || ref_dims[3] != h_lat
            || ref_dims[4] != w_lat
        {
            candle_core::bail!(
                "ref_latent shape {:?} != (B={b_lat}, C={c_lat}, 1, H_lat={h_lat}, W_lat={w_lat})",
                ref_dims
            );
        }
        let ref_l = ref_l.to_dtype(DType::F32)?;
        let extended = Tensor::cat(&[&ref_l, &latents], 2)?;
        (extended, num_cond_latents + 1, 1usize)
    } else {
        (latents, num_cond_latents, 0usize)
    };

    let ref_img_idx = if num_ref_latents > 0 { ref_img_index } else { None };

    // 3. Doubled prompt + audio + unconditional pre-built tensors,
    //    identical to ai2v/at2v.
    //
    // In multitalk mode the latent batch is 1 (B=1) so `prompt_embeds_cat`
    // is `(2, 1, M, C)`. The audio batch is `human_num` (not 2*B), and
    // `audio_embs_cat` is `(2*human_num, ...)` — two identical copies of
    // the per-speaker audio, matching the Python
    // `audio_cond_embs = cat([audio_cond, audio_cond])` line 1320.
    let prompt_embeds_cat = Tensor::cat(&[negative_prompt_embeds, prompt_embeds], 0)?
        .to_dtype(dit_dtype)?;
    let audio_embs_cat = Tensor::cat(&[audio_embs, audio_embs], 0)?.to_dtype(dit_dtype)?;
    let neg_prompt_embeds_dit = negative_prompt_embeds.to_dtype(dit_dtype)?;
    let audio_uncond = audio_embs.zeros_like()?.to_dtype(dit_dtype)?;

    // 4. Scheduler timesteps. Distill (avatar-v1.5 DMD2) or linspace,
    //    optionally augmented with the enhance_hf low-noise tail.
    //    Upstream run_demo_avatar_single_audio_to_video.py:336 passes
    //    use_distill on every avc segment; codex review caught us using
    //    linspace unconditionally here (silent divergence from the at2v
    //    segment 0 when --use-distill is set).
    let sigmas = if use_distill {
        crate::pipeline::text_to_video::avatar_v15_distill_sigmas(
            num_inference_steps,
            num_inference_steps,
            scheduler.num_train_timesteps,
        )
    } else {
        t2v_sigmas_linspace(num_inference_steps)
    };
    scheduler.set_timesteps(num_inference_steps, Some(&sigmas), device)?;
    if enhance_hf {
        scheduler.enhance_hf(500.0, 0.0, 10, device)?;
    }

    // Doubled mask for the dual-batch DiT call (same shape contract
    // as at2v/ai2v).
    let prompt_attention_mask_cat = match (prompt_attention_mask, negative_prompt_attention_mask) {
        (Some(pos), Some(neg)) => Some(Tensor::cat(&[neg, pos], 0)?),
        _ => None,
    };

    // 5. Run the denoising loop. With `use_kv_cache=true` we run
    //    `denoise_avc_with_kv_cache` which pre-populates a per-block
    //    KV cache from the cond+ref latents and then loops over noise
    //    only. Otherwise we run `denoise_ai2v_with_cond` which keeps
    //    the cond latents pinned in `latents` and uses the asymmetric
    //    self-attention branches at each step.
    let mut final_latents = if use_kv_cache {
        denoise_avc_with_kv_cache_multitalk(
            dit,
            scheduler,
            &latents,
            audio_embs,
            &prompt_embeds_cat,
            &neg_prompt_embeds_dit,
            prompt_attention_mask_cat.as_ref(),
            negative_prompt_attention_mask,
            &audio_embs_cat,
            &audio_uncond,
            text_guidance_scale,
            audio_guidance_scale,
            dit_dtype,
            num_cond_latents,
            num_ref_latents,
            ref_img_idx,
            ref_target_masks,
            resolved_human_num,
        )?
    } else {
        denoise_ai2v_with_cond_multitalk(
            dit,
            scheduler,
            &latents,
            &prompt_embeds_cat,
            &neg_prompt_embeds_dit,
            prompt_attention_mask_cat.as_ref(),
            negative_prompt_attention_mask,
            &audio_embs_cat,
            &audio_uncond,
            text_guidance_scale,
            audio_guidance_scale,
            dit_dtype,
            num_cond_latents,
            num_ref_latents,
            ref_img_idx,
            ref_target_masks,
            resolved_human_num,
        )?
    };

    // After denoising, drop the ref-frame prefix before VAE decode
    // (pipeline_longcat_video_avatar.py:1493-1495).
    if num_ref_latents > 0 {
        let t_total = final_latents.dim(2)?;
        final_latents =
            final_latents.narrow(2, num_ref_latents, t_total - num_ref_latents)?;
    }

    decode_video(vae, &final_latents, &cfg.latents_mean, &cfg.latents_std, vae_dtype)
}
