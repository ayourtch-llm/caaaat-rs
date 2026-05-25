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
