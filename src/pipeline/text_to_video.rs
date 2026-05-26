//! Plain denoising loop: scheduler-driven Euler steps that call the DiT
//! once per timestep with a fixed text-conditioning tensor.
//!
//! This is the inner loop of every LongCat pipeline variant. The
//! upstream pipelines wrap it with: optional CFG (run the DiT twice and
//! mix unconditional + conditional), encoder-side preprocessing (VAE
//! encode for image-to-video, audio Wav2Vec2 for the avatar variant),
//! and decoder-side postprocessing (VAE decode → mp4 frames). Those all
//! sit *around* this loop without changing its math, so getting this
//! right first is the right shape.

use candle_core::{DType, Device, Result, Tensor};
use tracing::{debug, info_span};

use crate::modules::dit::LongCatVideoTransformer3D;
use crate::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use crate::modules::text_encoder::umt5::Umt5EncoderStack;
use crate::modules::vae::encoder_decoder::AutoencoderKLWan;
use crate::modules::vae::gaussian::denormalize_latents;
use crate::text_processing::Umt5Tokenizer;

/// Latent tensor shape for a t2v request.
///
/// Mirrors `LongCatVideoPipeline.prepare_latents`:
///   num_latent_frames = (num_frames - 1) // vae_scale_temporal + 1
///   shape = (B, C, num_latent_frames, H // vae_scale_spatial, W // vae_scale_spatial)
///
/// Returns the 5-tuple of dims. Pure function; callers turn it into a
/// `Tensor::randn` themselves.
pub fn latent_shape(
    batch_size: usize,
    num_channels_latents: usize,
    height: usize,
    width: usize,
    num_frames: usize,
    vae_scale_temporal: usize,
    vae_scale_spatial: usize,
) -> (usize, usize, usize, usize, usize) {
    let num_latent_frames = (num_frames - 1) / vae_scale_temporal + 1;
    let h = height / vae_scale_spatial;
    let w = width / vae_scale_spatial;
    (batch_size, num_channels_latents, num_latent_frames, h, w)
}

/// Sigma schedule for non-distill t2v inference. Matches
/// `LongCatVideoPipeline.get_timesteps_sigmas` for `use_distill=False`:
///
///   sigmas = torch.linspace(1, 0.001, sampling_steps)
///
/// Caller passes these to `scheduler.set_timesteps(steps, Some(&sigmas), ..)`.
pub fn t2v_sigmas_linspace(num_inference_steps: usize) -> Vec<f32> {
    if num_inference_steps == 0 {
        return Vec::new();
    }
    if num_inference_steps == 1 {
        return vec![1.0];
    }
    let n = num_inference_steps;
    let step = (0.001 - 1.0) / (n - 1) as f32;
    (0..n).map(|i| 1.0 + step * i as f32).collect()
}

/// Distillation-mode sigma schedule for the avatar-v1.5 path. Matches
/// the upstream `get_timesteps_sigmas(use_distill=True,
/// model_type="avatar-v1.5")` in
/// `pipeline_longcat_video_avatar.py:381-388`:
///
///   distill_indices = arange(1, K+1) * (N // K)            # K = num_distill_sample_steps
///   distill_indices = N - distill_indices                  # = [N-N/K, N-2N/K, ..., 0]
///   sigmas_full = flip(linspace(0, 1, N))                  # [1.0, ..., 0.0]
///   sigmas = flip(sigmas_full[distill_indices])
///
/// For the shipped v1.5 default `K = num_inference_steps = 8` and
/// `N = 1000` this resolves to `[1.0, 0.875, 0.75, 0.625, 0.5, 0.375,
/// 0.25, 0.125]` — 8 evenly-spaced sigmas, the distilled DMD2 schedule.
///
/// `num_distill_sample_steps` is the official K value (8 for v1.5);
/// `num_train_timesteps` is 1000 for the shipped scheduler.
pub fn avatar_v15_distill_sigmas(
    num_inference_steps: usize,
    num_distill_sample_steps: usize,
    num_train_timesteps: usize,
) -> Vec<f32> {
    // For the v1.5 path Python uses num_inference_steps == num_distill_sample_steps,
    // so the `inference_indices` interpolation degenerates to identity. The
    // distill_indices computation is the load-bearing piece.
    let k = num_distill_sample_steps.max(1);
    let n = num_train_timesteps.max(1) as i64;
    let step_n_over_k = n / k as i64;
    // distill_indices = arange(1, K+1) * (N//K), then N - that
    let raw: Vec<i64> = (1..=k as i64).map(|i| n - i * step_n_over_k).collect();
    // sigmas_full = flip(linspace(0, 1, N)) = [1, (N-1)/(N-1), (N-2)/(N-1), ..., 0]
    // sigmas_full[k] = (N - 1 - k) / (N - 1)
    let denom = (n - 1).max(1) as f32;
    let picked: Vec<f32> = raw
        .iter()
        .map(|&idx| ((n - 1 - idx) as f32) / denom)
        .collect();
    // flip
    let mut sigmas: Vec<f32> = picked.into_iter().rev().collect();
    // If the caller asked for a different num_inference_steps than K,
    // resample via the upstream's `inference_indices = np.linspace(0, K,
    // num=sampling_steps, endpoint=False).floor().int64()` and index into
    // distill_indices then flip. For the avatar-v1.5 path the caller
    // typically passes num_inference_steps == K so this branch is a
    // no-op; included for completeness.
    if num_inference_steps != k {
        let mut resampled = Vec::with_capacity(num_inference_steps);
        for i in 0..num_inference_steps {
            let idx = ((i as f64) * k as f64 / num_inference_steps as f64).floor() as usize;
            let idx = idx.min(k - 1);
            resampled.push(sigmas[idx]);
        }
        sigmas = resampled;
    }
    sigmas
}

/// Prepare the initial random latents for t2v. Uses candle's device RNG;
/// for deterministic noise, call `device.set_seed(seed)` before this.
///
/// Returns an fp32 tensor of shape
/// `(batch_size, num_channels_latents, num_latent_frames, H/S, W/S)`.
pub fn prepare_t2v_latents(
    batch_size: usize,
    num_channels_latents: usize,
    height: usize,
    width: usize,
    num_frames: usize,
    vae_scale_temporal: usize,
    vae_scale_spatial: usize,
    device: &Device,
) -> Result<Tensor> {
    let shape = latent_shape(
        batch_size,
        num_channels_latents,
        height,
        width,
        num_frames,
        vae_scale_temporal,
        vae_scale_spatial,
    );
    Tensor::randn(0.0_f32, 1.0_f32, shape, device)
}

/// LongCat-Video t2v pipeline constants. Matches the upstream's
/// `AutoencoderKLWan.config` defaults for `vae_scale_factor_temporal`,
/// `vae_scale_factor_spatial`, `z_dim`, `latents_mean`, `latents_std`.
#[derive(Debug, Clone)]
pub struct T2VConfig {
    pub vae_scale_temporal: usize,
    pub vae_scale_spatial: usize,
    pub num_channels_latents: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
}

impl T2VConfig {
    /// The shipped LongCat-Video VAE config (z_dim=16, temporal=4, spatial=8).
    pub fn longcat_defaults() -> Self {
        Self {
            vae_scale_temporal: 4,
            vae_scale_spatial: 8,
            num_channels_latents: 16,
            latents_mean: vec![
                -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134,
                -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
            ],
            latents_std: vec![
                2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
                2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
            ],
        }
    }
}

/// Output of [`encode_prompt`]: text embeds and attention masks for the
/// positive and (optional) negative prompt, both at the layout the DiT
/// expects.
///
/// `prompt_embeds` is `(B*num_videos_per_prompt, 1, T, d_model)` — the
/// extra `1` is the "context tokens" axis the avatar variant uses for
/// audio tokens and the base variant keeps for shape compatibility.
/// `prompt_attention_mask` is the (B*num_videos_per_prompt, T) padding
/// mask straight from the tokenizer.
#[derive(Debug)]
pub struct EncodedPrompt {
    pub prompt_embeds: Tensor,
    pub prompt_attention_mask: Tensor,
    pub negative_prompt_embeds: Option<Tensor>,
    pub negative_prompt_attention_mask: Option<Tensor>,
}

/// Mirrors `LongCatVideoPipeline.encode_prompt` (which itself wraps
/// `_get_t5_prompt_embeds`):
///
/// 1. `prompt_clean` each input.
/// 2. Tokenize with `padding="max_length"`, `truncation=True`,
///    `add_special_tokens=True` to (B, T).
/// 3. UMT5 encoder forward → `(B, T, d_model)`.
/// 4. Cast to target `dtype`, reshape to `(B, 1, T, d_model)`.
/// 5. Repeat across `num_videos_per_prompt` (NB: matches the
///    `prompt_embeds.repeat(1, num_videos_per_prompt, 1)` then
///    `view(B * NVP, 1, T, d)` Python flow).
/// 6. If `negative_prompt` is supplied (or CFG is enabled with an empty
///    default), repeat for the negative branch. The Python default
///    negative is `""`; here the caller passes `Some("")` explicitly
///    if they want that behavior.
///
/// `tokenizer` is `&mut` because `tokenize_padded` reconfigures
/// per-call padding/truncation on the inner HF tokenizer.
///
/// `prompts` and `negative_prompts` are slices to match Python's
/// `Union[str, List[str]]` — pass a single-element slice for the
/// single-prompt case. If `negative_prompts` is `Some`, it must have
/// the same length as `prompts`.
pub fn encode_prompt(
    tokenizer: &mut Umt5Tokenizer,
    text_encoder: &Umt5EncoderStack,
    prompts: &[&str],
    negative_prompts: Option<&[&str]>,
    num_videos_per_prompt: usize,
    max_sequence_length: usize,
    device: &Device,
    dtype: DType,
) -> Result<EncodedPrompt> {
    assert!(num_videos_per_prompt >= 1, "num_videos_per_prompt must be >= 1");
    assert!(!prompts.is_empty(), "prompts must be non-empty");
    if let Some(neg) = negative_prompts {
        assert_eq!(
            prompts.len(),
            neg.len(),
            "negative_prompts length must match prompts"
        );
    }

    let (pos_embeds, pos_mask) = encode_one(
        tokenizer,
        text_encoder,
        prompts,
        num_videos_per_prompt,
        max_sequence_length,
        device,
        dtype,
    )?;
    let (neg_embeds, neg_mask) = match negative_prompts {
        Some(neg) => {
            let (e, m) = encode_one(
                tokenizer,
                text_encoder,
                neg,
                num_videos_per_prompt,
                max_sequence_length,
                device,
                dtype,
            )?;
            (Some(e), Some(m))
        }
        None => (None, None),
    };
    Ok(EncodedPrompt {
        prompt_embeds: pos_embeds,
        prompt_attention_mask: pos_mask,
        negative_prompt_embeds: neg_embeds,
        negative_prompt_attention_mask: neg_mask,
    })
}

fn encode_one(
    tokenizer: &mut Umt5Tokenizer,
    text_encoder: &Umt5EncoderStack,
    prompts: &[&str],
    num_videos_per_prompt: usize,
    max_sequence_length: usize,
    device: &Device,
    dtype: DType,
) -> Result<(Tensor, Tensor)> {
    // 1+2: prompt_clean + tokenize. `tokenize_padded` already runs
    // `prompt_clean` internally on each string.
    let batch = tokenizer
        .tokenize_padded(prompts, max_sequence_length, device)
        .map_err(|e| candle_core::Error::Msg(format!("tokenize_padded: {e}")))?;
    let input_ids = batch.input_ids; // (B, T) i64
    let attention_mask = batch.attention_mask; // (B, T) i64

    // 3: UMT5 forward. `embed_tokens` produces fp32; the encoder runs
    // at fp32 internally regardless of caller dtype (matches HF's
    // bfloat16 weights vs. fp32 intermediates pattern; the final cast
    // happens in step 4).
    let last_hidden_state = text_encoder.forward(&input_ids, Some(&attention_mask))?;

    // 4: cast to caller dtype, reshape to (B, 1, T, d_model).
    let (b, t, d) = last_hidden_state.dims3()?;
    let cast = last_hidden_state.to_dtype(dtype)?;
    let with_axis = cast.reshape((b, 1, t, d))?;

    // 5: repeat across num_videos_per_prompt. The Python equivalent:
    //   prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
    //   prompt_embeds = prompt_embeds.view(B * NVP, 1, T, d_model)
    //   mask is *not* repeated upstream (it stays (B, T)); the doubled-
    //   batch concat that follows already handles NVP=1. We match this
    //   for NVP=1 (the only value any LongCat demo passes) and only
    //   tile for NVP>1 — and the matching mask tile so shapes stay
    //   consistent for downstream concat.
    let (final_embeds, final_mask) = if num_videos_per_prompt == 1 {
        (with_axis, attention_mask)
    } else {
        // Repeat embeds along a new axis then collapse: (B,1,T,d) ->
        // (B,NVP,T,d) -> (B*NVP,1,T,d).
        let tiled_embeds = with_axis
            .repeat(&[1, num_videos_per_prompt, 1, 1])?
            .reshape((b * num_videos_per_prompt, 1, t, d))?;
        // Mask tiles to (B*NVP, T).
        let tiled_mask = attention_mask
            .unsqueeze(1)?
            .repeat(&[1, num_videos_per_prompt, 1])?
            .reshape((b * num_videos_per_prompt, t))?;
        (tiled_embeds, tiled_mask)
    };
    Ok((final_embeds, final_mask))
}

/// End-to-end t2v orchestration with pre-encoded text embeddings.
///
/// This is the Rust translation of `LongCatVideoPipeline.generate_t2v`'s
/// body, minus the prompt-tokenization/encoding step (which belongs to
/// the tokenizer + UMT5 integration task — call those separately and
/// pass the resulting `(B, 1, M, d_model)` tensors here).
///
/// Steps:
///   1. Configure scheduler with `t2v_sigmas_linspace`.
///   2. Prepare random latents (or use the supplied ones).
///   3. Concatenate `[negative, positive]` embeds along dim 0.
///   4. Run `denoise_t2v` (CFG-Zero + negation).
///   5. Decode via `decode_video`.
///
/// Returns frames `(B, T, H, W, C)` in `[0, 1]`.
pub fn generate_t2v_with_embeds(
    dit: &LongCatVideoTransformer3D,
    vae: &AutoencoderKLWan,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    prompt_embeds: &Tensor,
    negative_prompt_embeds: &Tensor,
    prompt_attention_mask: Option<&Tensor>,
    negative_prompt_attention_mask: Option<&Tensor>,
    text_tokens_zero_pad: bool,
    height: usize,
    width: usize,
    num_frames: usize,
    num_inference_steps: usize,
    guidance_scale: f64,
    use_distill: bool,
    enhance_hf: bool,
    cfg: &T2VConfig,
    device: &Device,
    initial_latents: Option<&Tensor>,
    dit_dtype: DType,
    vae_dtype: DType,
) -> Result<Tensor> {
    if use_distill {
        candle_core::bail!(
            "generate_t2v_with_embeds: use_distill=true is not yet supported (LoRA + distill schedule pending)"
        );
    }
    if use_distill && enhance_hf {
        candle_core::bail!(
            "generate_t2v_with_embeds: use_distill and enhance_hf cannot both be true \
             (matches upstream assertion in pipeline_longcat_video.py:906)"
        );
    }

    let batch_size = prompt_embeds.dim(0)?;

    // 1. Scheduler timesteps (non-distill linspace), optionally
    //    augmented with the upstream `enhance_hf` low-noise tail.
    let sigmas = t2v_sigmas_linspace(num_inference_steps);
    scheduler.set_timesteps(num_inference_steps, Some(&sigmas), device)?;
    if enhance_hf {
        scheduler.enhance_hf(500.0, 0.0, 10, device)?;
    }

    // 2. Prepare initial latents.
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

    // 3. Concatenate [negative, positive] for CFG along dim 0.
    let prompt_embeds_cat = Tensor::cat(&[negative_prompt_embeds, prompt_embeds], 0)?;
    // Both masks must be supplied together (or neither). Matches the
    // Python pipeline's `prompt_attention_mask = torch.cat([neg, pos])`.
    let mask_cat = match (prompt_attention_mask, negative_prompt_attention_mask) {
        (Some(p), Some(n)) => Some(Tensor::cat(&[n, p], 0)?),
        (None, None) => None,
        _ => {
            candle_core::bail!(
                "generate_t2v_with_embeds: prompt_attention_mask and \
                 negative_prompt_attention_mask must both be Some or both be None"
            )
        }
    };

    // 4. Denoise (production CFG-Zero + sign-flip loop).
    let trajectory = denoise_t2v(
        dit,
        scheduler,
        &latents,
        &prompt_embeds_cat,
        mask_cat.as_ref(),
        text_tokens_zero_pad,
        guidance_scale,
        dit_dtype,
    )?;
    let final_latents = trajectory
        .last()
        .expect("trajectory has at least 1 element")
        .clone();

    // 5. Decode + postprocess.
    decode_video(
        vae,
        &final_latents,
        &cfg.latents_mean,
        &cfg.latents_std,
        vae_dtype,
    )
}

/// Final frame postprocess applied after VAE decode. Mirrors
/// `VideoProcessor.postprocess_video` (with the inner `VaeImageProcessor.postprocess`):
///
///   denormalize_image: clamp(x * 0.5 + 0.5, 0, 1)         # [-1,1] → [0,1]
///   permute (B, C, T, H, W) → (B, T, H, W, C)             # numpy layout
///
/// Returns an fp32 tensor in [0, 1] of shape `(B, T, H, W, C)`. The
/// upstream's final `.cpu().numpy()` is the caller's responsibility.
pub fn frames_postprocess(video: &Tensor) -> Result<Tensor> {
    let (b, c, t_f, h, w) = video.dims5()?;
    let scaled = video.to_dtype(DType::F32)?;
    let scaled = ((scaled * 0.5_f64)? + 0.5_f64)?;
    let clamped = scaled.clamp(0.0_f64, 1.0_f64)?;
    // (B, C, T, H, W) -> (B, T, H, W, C)
    let permuted = clamped.permute((0, 2, 3, 4, 1))?;
    debug!(
        "frames_postprocess: ({b},{c},{t_f},{h},{w}) -> ({b},{t_f},{h},{w},{c})",
        b = b
    );
    permuted.contiguous()
}

/// Inverse of [`frames_postprocess`]: take a generated-frames tensor
/// `(B, T, H, W, C)` in `[0, 1]` and turn it back into a VAE-ready
/// `(B, C, T, H, W)` tensor in `[-1, 1]`.
///
/// Used by long-video orchestration to feed the last K frames of
/// segment `i`'s output as the cond_video of segment `i+1`. The Python
/// pipeline routes the same data through `uint8 → PIL → diffusers
/// VaeImageProcessor.preprocess`; we elide the uint8 round-trip since
/// our generated frames are already f32 in [0, 1].
pub fn frames_to_cond_video(frames: &Tensor) -> Result<Tensor> {
    let (_b, _t, _h, _w, _c) = frames.dims5()?;
    // (B, T, H, W, C) → (B, C, T, H, W)
    let permuted = frames.permute((0, 4, 1, 2, 3))?.contiguous()?;
    // [0, 1] → [-1, 1]: x * 2 - 1
    let scaled = ((permuted * 2.0_f64)? - 1.0_f64)?;
    Ok(scaled)
}

/// End-to-end VAE decode for a t2v latent tensor: denormalize → VAE.decode
/// → frames_postprocess. Mirrors the post-loop block in `generate_t2v`:
///
///   latents = latents.to(vae.dtype)
///   latents = denormalize_latents(latents)
///   output = vae.decode(latents)
///   output = video_processor.postprocess_video(output)
pub fn decode_video(
    vae: &AutoencoderKLWan,
    latents: &Tensor,
    latents_mean: &[f32],
    latents_std: &[f32],
    vae_dtype: DType,
) -> Result<Tensor> {
    // `latents.to(vae.dtype)` upstream — matters once the real bf16
    // VAE checkpoint is loaded (otherwise the in-place broadcast_sub
    // inside denormalize would dtype-mismatch).
    let latents = latents.to_dtype(vae_dtype)?;
    let denorm = denormalize_latents(&latents, latents_mean, latents_std)?;
    let video = vae.decode(&denorm)?;
    frames_postprocess(&video)
}

/// Production t2v inner loop: matches the Python pipeline's
/// `generate_t2v` denoising body exactly. Per step it:
///
/// 1. Concatenates latents along the batch dim → `(2B, C, T, H, W)`.
/// 2. Runs the DiT *once* with the doubled batch and the pre-concatenated
///    `prompt_embeds = cat([neg_embed, pos_embed])` (shape `(2B, 1, M, d)`).
/// 3. Chunks the output back into uncond / cond predictions.
/// 4. Computes the CFG-Zero `st_star = optimized_scale(cond, uncond)`,
///    reshapes to `(B,1,1,1,1)` for broadcast.
/// 5. Mixes:
///        noise_pred = uncond * st_star
///                     + guidance_scale * (cond - uncond * st_star)
/// 6. Negates `noise_pred = -noise_pred` to match the scheduler's
///    sample-update sign convention.
/// 7. Steps the scheduler.
///
/// Returns the trajectory `Vec<Tensor>` (length `num_steps + 1`).
///
/// `prompt_embeds_cat` is `cat([negative_prompt_embed, prompt_embed])`
/// along dim 0, so its batch is `2B`.
pub fn denoise_t2v(
    model: &LongCatVideoTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    prompt_embeds_cat: &Tensor,
    encoder_attention_mask_cat: Option<&Tensor>,
    text_tokens_zero_pad: bool,
    guidance_scale: f64,
    dit_dtype: DType,
) -> Result<Vec<Tensor>> {
    let span = info_span!(
        "denoise_t2v",
        num_steps = scheduler.timesteps.dim(0)?,
        guidance_scale
    );
    let _enter = span.enter();

    let timesteps_host: Vec<f32> = scheduler.timesteps.to_vec1::<f32>()?;
    // Trajectory stays in fp32 (scheduler.step output dtype) to avoid
    // losing precision across steps. Per-step DiT inputs get cast to
    // `dit_dtype` to match the Python pipeline's `.to(dit_dtype)` calls.
    let mut latents = initial_latents.clone();
    let mut trajectory = Vec::with_capacity(timesteps_host.len() + 1);
    trajectory.push(latents.clone());

    let b = latents.dim(0)?;
    if prompt_embeds_cat.dim(0)? != 2 * b {
        candle_core::bail!(
            "denoise_t2v: prompt_embeds_cat must have batch 2*B={} but got {}",
            2 * b,
            prompt_embeds_cat.dim(0)?
        );
    }
    // Cast the (caller-provided) prompt embeds to dit_dtype once; matches
    // Python's `prompt_embeds.to(dit_dtype)` inside encode_prompt.
    let prompt_embeds_cat = prompt_embeds_cat.to_dtype(dit_dtype)?;

    for (i, &t) in timesteps_host.iter().enumerate() {
        debug!(step = i, t = t, "denoise_t2v step");

        // 1. Double the latent batch, cast to dit_dtype (matches
        //    `latent_model_input.to(dit_dtype)` upstream).
        let latent_input = Tensor::cat(&[&latents, &latents], 0)?.to_dtype(dit_dtype)?;
        // 2. Per-element timestep, broadcast over 2B, in dit_dtype.
        let t_batch =
            Tensor::from_vec(vec![t; 2 * b], (2 * b,), latents.device())?.to_dtype(dit_dtype)?;

        // 3. Single DiT forward with the doubled batch.
        let noise_pred = model.forward(
            &latent_input,
            &t_batch,
            &prompt_embeds_cat,
            encoder_attention_mask_cat,
            text_tokens_zero_pad,
        )?;

        // 4. Chunk(2) along dim 0 -> (uncond, cond).
        let noise_uncond = noise_pred.narrow(0, 0, b)?;
        let noise_cond = noise_pred.narrow(0, b, b)?;

        // 5. CFG-Zero scale (per-batch scalar reshaped for broadcast).
        let st_star = optimized_scale(&noise_cond, &noise_uncond)?;
        let st_b = st_star.reshape((b, 1, 1, 1, 1))?;

        // 6. Mix: uncond * st + scale * (cond - uncond * st).
        let uncond_scaled = noise_uncond
            .to_dtype(DType::F32)?
            .broadcast_mul(&st_b)?;
        let diff = noise_cond.to_dtype(DType::F32)?.sub(&uncond_scaled)?;
        let mixed = uncond_scaled.add(&(diff * guidance_scale)?)?;

        // 7. Negate for scheduler-sign convention.
        let neg_noise = mixed.neg()?;

        latents = scheduler.step(&neg_noise, t, &latents)?;
        trajectory.push(latents.clone());
    }
    Ok(trajectory)
}

/// `optimized_scale` from the CFG-Zero paper (used by the production
/// t2v inner loop in `pipeline_longcat_video.py`):
///
///   st_star = (positive · negative) / (||negative||² + 1e-8)
///
/// per-batch (i.e. reduces over all non-batch dims). Returns a `(B,)`
/// fp32 tensor that the caller reshapes for broadcasting against the
/// 5D latent.
///
/// Inputs may be any shape `(B, ...)`; only the batch dim is preserved.
pub fn optimized_scale(positive: &Tensor, negative: &Tensor) -> Result<Tensor> {
    let b = positive.dim(0)?;
    if negative.dim(0)? != b {
        candle_core::bail!(
            "optimized_scale: batch dim mismatch positive={} negative={}",
            b,
            negative.dim(0)?
        );
    }
    let pos = positive.reshape((b, ()))?.to_dtype(DType::F32)?;
    let neg = negative.reshape((b, ()))?.to_dtype(DType::F32)?;
    let dot = pos.mul(&neg)?.sum_keepdim(1)?;
    let sq = neg.sqr()?.sum_keepdim(1)?;
    let eps = Tensor::new(&[1e-8_f32], dot.device())?;
    let denom = sq.broadcast_add(&eps)?;
    dot.div(&denom)?.squeeze(1)
}

/// One denoising trajectory from `latents` → final-step latents, recording
/// the intermediate states between each scheduler step.
///
/// Returns the trajectory as `Vec<Tensor>` of length `num_steps + 1`: the
/// initial noise is index 0; each subsequent entry is the latents *after*
/// one scheduler step.
pub fn denoise(
    model: &LongCatVideoTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    encoder_hidden_states: &Tensor,
) -> Result<Vec<Tensor>> {
    let span = info_span!("denoise", num_steps = scheduler.timesteps.dim(0)?);
    let _enter = span.enter();

    let timesteps_host: Vec<f32> = scheduler.timesteps.to_vec1::<f32>()?;
    let mut latents = initial_latents.clone();
    let mut trajectory = Vec::with_capacity(timesteps_host.len() + 1);
    trajectory.push(latents.clone());

    let b = latents.dim(0)?;
    for (i, &t) in timesteps_host.iter().enumerate() {
        debug!(step = i, t = t, "DiT forward");
        // Upstream broadcasts the scalar timestep to a (B,) batch.
        let t_batch = Tensor::from_vec(vec![t; b], (b,), latents.device())?;
        let noise_pred = model.forward(
            &latents,
            &t_batch,
            encoder_hidden_states,
            None, // no encoder_attention_mask
            false, // no text_tokens_zero_pad
        )?;
        latents = scheduler.step(&noise_pred, t, &latents)?;
        trajectory.push(latents.clone());
    }
    Ok(trajectory)
}

/// Classifier-free guidance: run the DiT twice per step (conditional +
/// unconditional / negative-prompt) and mix:
///
///   noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
///
/// `encoder_hidden_states_cond` / `_uncond` must have the same shape
/// `(B, 1, M, caption_channels)`. The standard recipe for `_uncond` is
/// the encoder output of an empty string (or a negative prompt).
///
/// `guidance_scale = 1.0` is equivalent to no guidance (returns
/// noise_cond exactly); typical values are 4.0–7.5 for diffusion models.
pub fn denoise_cfg(
    model: &LongCatVideoTransformer3D,
    scheduler: &mut FlowMatchEulerDiscreteScheduler,
    initial_latents: &Tensor,
    encoder_hidden_states_cond: &Tensor,
    encoder_hidden_states_uncond: &Tensor,
    guidance_scale: f64,
) -> Result<Vec<Tensor>> {
    let span = info_span!(
        "denoise_cfg",
        num_steps = scheduler.timesteps.dim(0)?,
        guidance_scale
    );
    let _enter = span.enter();

    let timesteps_host: Vec<f32> = scheduler.timesteps.to_vec1::<f32>()?;
    let mut latents = initial_latents.clone();
    let mut trajectory = Vec::with_capacity(timesteps_host.len() + 1);
    trajectory.push(latents.clone());

    let b = latents.dim(0)?;
    for (i, &t) in timesteps_host.iter().enumerate() {
        debug!(step = i, t = t, "DiT forward x2 for CFG");
        let t_batch = Tensor::from_vec(vec![t; b], (b,), latents.device())?;

        let pred_cond =
            model.forward(&latents, &t_batch, encoder_hidden_states_cond, None, false)?;
        let pred_uncond =
            model.forward(&latents, &t_batch, encoder_hidden_states_uncond, None, false)?;

        // pred = uncond + scale * (cond - uncond), computed in fp32 to match
        // the model's output dtype (which is already fp32 per DiT.forward).
        let diff = (pred_cond.to_dtype(DType::F32)? - pred_uncond.to_dtype(DType::F32)?)?;
        let noise_pred = (pred_uncond + (diff * guidance_scale)?)?;

        latents = scheduler.step(&noise_pred, t, &latents)?;
        trajectory.push(latents.clone());
    }
    Ok(trajectory)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn frames_to_cond_video_inverts_postprocess() {
        // Synthesize a (B, C, T, H, W) tensor in [-1, 1], roundtrip through
        // frames_postprocess → frames_to_cond_video and check it matches.
        let dev = Device::Cpu;
        let original = Tensor::from_vec(
            vec![-1.0_f32, -0.5, 0.0, 0.25, 0.75, 1.0, -0.8, 0.3],
            (1, 1, 2, 2, 2),
            &dev,
        )
        .unwrap();
        let frames = frames_postprocess(&original).unwrap();
        // frames shape: (1, T=2, H=2, W=2, C=1)
        assert_eq!(frames.dims(), &[1, 2, 2, 2, 1]);
        let back = frames_to_cond_video(&frames).unwrap();
        assert_eq!(back.dims(), &[1, 1, 2, 2, 2]);
        let orig_vals: Vec<f32> = original.flatten_all().unwrap().to_vec1().unwrap();
        let back_vals: Vec<f32> = back.flatten_all().unwrap().to_vec1().unwrap();
        for (o, b) in orig_vals.iter().zip(back_vals.iter()) {
            assert!(
                (o - b).abs() < 1e-6,
                "roundtrip mismatch: orig={o}, back={b}"
            );
        }
    }

    #[test]
    fn frames_to_cond_video_maps_zero_to_minus_one() {
        // [0, 1] → [-1, 1]: 0 → -1, 0.5 → 0, 1 → 1.
        let dev = Device::Cpu;
        let frames = Tensor::from_vec(vec![0.0_f32, 0.5, 1.0], (1, 1, 1, 1, 3), &dev).unwrap();
        let cond = frames_to_cond_video(&frames).unwrap();
        // (B=1, C=3, T=1, H=1, W=1)
        assert_eq!(cond.dims(), &[1, 3, 1, 1, 1]);
        let vals: Vec<f32> = cond.flatten_all().unwrap().to_vec1().unwrap();
        assert!((vals[0] - (-1.0)).abs() < 1e-6, "vals[0]={}", vals[0]);
        assert!((vals[1] - 0.0).abs() < 1e-6, "vals[1]={}", vals[1]);
        assert!((vals[2] - 1.0).abs() < 1e-6, "vals[2]={}", vals[2]);
    }
}
