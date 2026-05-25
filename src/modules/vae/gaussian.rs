//! `DiagonalGaussianDistribution` for the VAE encoder output.
//!
//! Port of diffusers' `DiagonalGaussianDistribution`. The encoder returns
//! a `(B, 2*z_dim, T_lat, H_lat, W_lat)` tensor with `[mean, logvar]`
//! concatenated along the channel axis. This helper provides:
//!   - [`Self::mode`]: the deterministic posterior (mean).
//!   - [`Self::sample`]: `mean + std * randn_like(mean)` for stochastic
//!     latents, with logvar clamped to the upstream `[-30, 20]` range.
//!
//! Sampling is intentionally separate from `AutoencoderKLWan::encode` so
//! callers can choose deterministic decoding (image conditioning paths)
//! or sampled latents (full posterior).

use candle_core::{D, DType, Result, Tensor};

#[derive(Debug, Clone)]
pub struct DiagonalGaussianDistribution {
    mean: Tensor,
    logvar: Tensor,
}

impl DiagonalGaussianDistribution {
    /// Construct from the raw encoder output. `parameters` must have an
    /// even channel count along `dim=1` (the second axis), which holds
    /// `[mean ; logvar]`.
    pub fn from_parameters(parameters: &Tensor) -> Result<Self> {
        let c = parameters.dim(1)?;
        if c % 2 != 0 {
            candle_core::bail!(
                "DiagonalGaussianDistribution: channel dim must be even, got {c}"
            );
        }
        let half = c / 2;
        let mean = parameters.narrow(1, 0, half)?.contiguous()?;
        let logvar = parameters.narrow(1, half, half)?.contiguous()?;
        // Clamp logvar to upstream's [-30, 20].
        let logvar = logvar.clamp(-30.0_f64, 20.0_f64)?;
        Ok(Self { mean, logvar })
    }

    /// Deterministic posterior — `parameters[:, :z_dim]`.
    pub fn mode(&self) -> &Tensor {
        &self.mean
    }

    /// Stochastic sample: `mean + exp(0.5 * logvar) * randn_like(mean)`.
    /// The noise is drawn fresh each call from candle's default RNG.
    pub fn sample(&self) -> Result<Tensor> {
        let half_logvar = (&self.logvar * 0.5_f64)?;
        let std = half_logvar.exp()?;
        // Draw standard normal noise with the same shape and dtype as mean.
        let noise = Tensor::randn_like(&self.mean, 0.0_f64, 1.0_f64)?;
        &self.mean + std.broadcast_mul(&noise)?
    }

    /// `std = exp(0.5 * logvar)` as an owned tensor — exposed so callers
    /// with their own RNG/noise can do `mean + std * noise` themselves.
    pub fn std(&self) -> Result<Tensor> {
        (&self.logvar * 0.5_f64)?.exp()
    }

    pub fn mean_ref(&self) -> &Tensor { &self.mean }
    pub fn logvar_ref(&self) -> &Tensor { &self.logvar }
}

// Silence unused-import warnings on builds where DType isn't used directly.
#[allow(dead_code)]
fn _imports_marker() {
    let _ = (D::Minus1, DType::F32);
}

// ---------------------------------------------------------------------------
// latents_mean / latents_std normalization (VAE↔DiT boundary)
// ---------------------------------------------------------------------------

/// Normalize VAE latents into the DiT's expected scale:
/// `(latents - latents_mean) * (1 / latents_std)`.
///
/// `latents`: `(B, z_dim, T_lat, H_lat, W_lat)`.
/// `latents_mean`, `latents_std`: per-channel statistics, length `z_dim`.
/// They get reshaped to `(1, z_dim, 1, 1, 1)` for broadcasting — same as
/// `pipeline_longcat_video.py::normalize_latents`.
pub fn normalize_latents(
    latents: &Tensor,
    latents_mean: &[f32],
    latents_std: &[f32],
) -> Result<Tensor> {
    let (mean_t, std_t) = build_mean_std_tensors(latents, latents_mean, latents_std)?;
    let centered = latents.broadcast_sub(&mean_t)?;
    let inv_std = std_t.recip()?;
    centered.broadcast_mul(&inv_std)
}

/// Inverse of [`normalize_latents`]: `latents * latents_std + latents_mean`.
pub fn denormalize_latents(
    latents: &Tensor,
    latents_mean: &[f32],
    latents_std: &[f32],
) -> Result<Tensor> {
    let (mean_t, std_t) = build_mean_std_tensors(latents, latents_mean, latents_std)?;
    let scaled = latents.broadcast_mul(&std_t)?;
    scaled.broadcast_add(&mean_t)
}

fn build_mean_std_tensors(
    latents: &Tensor,
    latents_mean: &[f32],
    latents_std: &[f32],
) -> Result<(Tensor, Tensor)> {
    let z_dim = latents.dim(1)?;
    if latents_mean.len() != z_dim || latents_std.len() != z_dim {
        candle_core::bail!(
            "latents_mean/latents_std length must equal z_dim={z_dim}, got mean={} std={}",
            latents_mean.len(), latents_std.len()
        );
    }
    let dtype = latents.dtype();
    let device = latents.device();
    let shape = [1, z_dim, 1, 1, 1];
    let mean_t = Tensor::from_slice(latents_mean, &shape, device)?
        .to_dtype(dtype)?;
    let std_t = Tensor::from_slice(latents_std, &shape, device)?
        .to_dtype(dtype)?;
    Ok((mean_t, std_t))
}
