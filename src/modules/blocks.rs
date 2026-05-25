//! Building blocks shared across LongCat-Video modules — port of
//! `longcat_video/modules/blocks.py`.
//!
//! Each layer is constructable from a `candle_nn::VarBuilder` so weights
//! load directly from a tensor map (fixture or full checkpoint). All math
//! stays in candle and routes through `Device`; the `_FP32` suffix in the
//! Python originals means "do the normalization math in fp32 even when the
//! activation is fp16/bf16", which the Rust counterparts mirror with
//! explicit dtype round-trips.

use candle_core::{D, DType, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear, linear_no_bias};

// ---------------------------------------------------------------------------
// RMSNorm (computed in fp32)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RmsNormFp32 {
    weight: Tensor,
    eps: f64,
}

impl RmsNormFp32 {
    pub fn new(dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(dim, "weight")?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean_sq = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
        let inv = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let normed = x_f32.broadcast_mul(&inv)?.to_dtype(orig)?;
        normed.broadcast_mul(&self.weight.to_dtype(orig)?)
    }
}

// ---------------------------------------------------------------------------
// LayerNorm (computed in fp32, weight/bias optional)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LayerNormFp32 {
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    dim: usize,
    eps: f64,
}

impl LayerNormFp32 {
    pub fn new(dim: usize, eps: f64, affine: bool, vb: VarBuilder) -> Result<Self> {
        let (weight, bias) = if affine {
            (Some(vb.get(dim, "weight")?), Some(vb.get(dim, "bias")?))
        } else {
            (None, None)
        };
        Ok(Self {
            weight,
            bias,
            dim,
            eps,
        })
    }

    /// No-affine variant for AdaLN modulation paths that supply their own
    /// scale/shift.
    pub fn no_affine(dim: usize, eps: f64) -> Self {
        Self {
            weight: None,
            bias: None,
            dim,
            eps,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let mean = x_f32.mean_keepdim(D::Minus1)?;
        let centered = x_f32.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let inv = (var + self.eps)?.sqrt()?.recip()?;
        let mut y = centered.broadcast_mul(&inv)?;
        if let Some(w) = &self.weight {
            y = y.broadcast_mul(&w.to_dtype(DType::F32)?)?;
        }
        if let Some(b) = &self.bias {
            y = y.broadcast_add(&b.to_dtype(DType::F32)?)?;
        }
        y.to_dtype(orig)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
}

// ---------------------------------------------------------------------------
// SwiGLU feed-forward
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct FeedForwardSwiGLU {
    pub dim: usize,
    pub hidden_dim: usize,
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl FeedForwardSwiGLU {
    /// Mirrors the Python rounding of hidden_dim:
    ///   hidden_dim = ceil_to_multiple( int(2 * hidden_dim / 3) * (ffn_multiplier or 1), multiple_of )
    pub fn rounded_hidden_dim(
        hidden_dim: usize,
        multiple_of: usize,
        ffn_multiplier: Option<f64>,
    ) -> usize {
        let mut h = (2 * hidden_dim) / 3;
        if let Some(m) = ffn_multiplier {
            h = (m * h as f64) as usize;
        }
        multiple_of * ((h + multiple_of - 1) / multiple_of)
    }

    pub fn new(dim: usize, hidden_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            dim,
            hidden_dim,
            w1: linear_no_bias(dim, hidden_dim, vb.pp("w1"))?,
            w2: linear_no_bias(hidden_dim, dim, vb.pp("w2"))?,
            w3: linear_no_bias(dim, hidden_dim, vb.pp("w3"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let a = candle_nn::ops::silu(&self.w1.forward(x)?)?;
        let b = self.w3.forward(x)?;
        self.w2.forward(&(a * b)?)
    }
}

// ---------------------------------------------------------------------------
// AdaLN modulation (norm → scale & shift)
// ---------------------------------------------------------------------------

/// Apply LayerNorm-style modulation: `norm(x.float()) * (scale + 1) + shift`,
/// cast back to `x`'s dtype. Caller provides the (no-affine) normalizer.
pub fn modulate_layernorm(
    norm: &LayerNormFp32,
    x: &Tensor,
    shift: &Tensor,
    scale: &Tensor,
) -> Result<Tensor> {
    let orig = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let normed = norm.forward(&x_f32)?; // already returns f32 since x_f32 is f32
    let scale_p1 = (scale.to_dtype(DType::F32)? + 1.0)?;
    let y = normed
        .broadcast_mul(&scale_p1)?
        .broadcast_add(&shift.to_dtype(DType::F32)?)?;
    y.to_dtype(orig)
}

// ---------------------------------------------------------------------------
// Sinusoidal timestep embedder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TimestepEmbedder {
    pub t_embed_dim: usize,
    pub frequency_embedding_size: usize,
    fc1: Linear,
    fc2: Linear,
}

impl TimestepEmbedder {
    pub fn new(t_embed_dim: usize, frequency_embedding_size: usize, vb: VarBuilder) -> Result<Self> {
        // PyTorch Sequential indexes the children as `mlp.0`, `mlp.2`
        // (SiLU is `mlp.1` with no parameters).
        let mlp = vb.pp("mlp");
        Ok(Self {
            t_embed_dim,
            frequency_embedding_size,
            fc1: linear(frequency_embedding_size, t_embed_dim, mlp.pp("0"))?,
            fc2: linear(t_embed_dim, t_embed_dim, mlp.pp("2"))?,
        })
    }

    /// `t`: 1-D f32 timesteps, shape (N,). Returns (N, t_embed_dim) in `dtype`.
    pub fn forward(&self, t: &Tensor, dtype: DType) -> Result<Tensor> {
        let freq = sinusoidal_timestep_embedding(t, self.frequency_embedding_size, 10_000.0)?;
        let freq = freq.to_dtype(dtype)?;
        let h = self.fc1.forward(&freq)?;
        let h = candle_nn::ops::silu(&h)?;
        self.fc2.forward(&h)
    }
}

/// Standard sinusoidal timestep embedding: produces `(N, dim)` from a
/// 1-D timestep vector. The output is always f32; cast in the caller.
pub fn sinusoidal_timestep_embedding(t: &Tensor, dim: usize, max_period: f64) -> Result<Tensor> {
    let device = t.device();
    let half = dim / 2;
    let log_max = max_period.ln() as f32;
    let freqs: Vec<f32> = (0..half)
        .map(|i| (-log_max * i as f32 / half as f32).exp())
        .collect();
    let freqs = Tensor::from_vec(freqs, &[half], device)?; // (half,)
    let t_f32 = t.to_dtype(DType::F32)?;
    let args = t_f32.unsqueeze(1)?.broadcast_mul(&freqs.unsqueeze(0)?)?; // (N, half)
    let cos = args.cos()?;
    let sin = args.sin()?;
    let mut emb = Tensor::cat(&[&cos, &sin], D::Minus1)?; // (N, 2*half)
    if dim % 2 != 0 {
        let n = emb.dim(0)?;
        let pad = Tensor::zeros((n, 1), DType::F32, device)?;
        emb = Tensor::cat(&[&emb, &pad], D::Minus1)?;
    }
    Ok(emb)
}
