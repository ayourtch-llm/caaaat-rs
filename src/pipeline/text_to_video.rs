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

use candle_core::{DType, Result, Tensor};
use tracing::{debug, info_span};

use crate::modules::dit::LongCatVideoTransformer3D;
use crate::modules::scheduler::FlowMatchEulerDiscreteScheduler;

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
