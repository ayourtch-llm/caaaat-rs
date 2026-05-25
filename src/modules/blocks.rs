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
        // Python: `_norm(x.float()).type_as(x) * self.weight`. The cast back
        // to `orig` reproduces the upstream round-trip (lossy for fp16/bf16),
        // but the final multiply with the fp32 weight then promotes the
        // result to fp32. Candle is strict about dtype matching, so cast
        // `normed` up to the weight's dtype before the broadcast_mul to get
        // the same promotion behavior.
        let normed = x_f32.broadcast_mul(&inv)?.to_dtype(orig)?;
        let weight_dtype = self.weight.dtype();
        let normed = normed.to_dtype(weight_dtype)?;
        normed.broadcast_mul(&self.weight)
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

// ---------------------------------------------------------------------------
// PatchEmbed3D (patchify + Linear, equivalent to stride=kernel Conv3d)
// ---------------------------------------------------------------------------

/// `PatchEmbed3D` — the Python original uses `nn.Conv3d(in_chans, embed_dim,
/// kernel=stride=patch_size)`. candle 0.10 doesn't ship Conv3d, but for
/// non-overlapping patches it's mathematically identical to: rearrange the
/// volume into (..., C*pT*pH*pW)-vectors and apply a linear projection.
///
/// Conv3d weight tensors load directly after a reshape from
/// `(embed_dim, C, pT, pH, pW)` to `(embed_dim, C*pT*pH*pW)`.
#[derive(Debug, Clone)]
pub struct PatchEmbed3D {
    pub patch_size: (usize, usize, usize),
    pub in_chans: usize,
    pub embed_dim: usize,
    weight: Tensor, // (embed_dim, C*pT*pH*pW)
    bias: Tensor,   // (embed_dim,)
}

impl PatchEmbed3D {
    pub fn new(
        patch_size: (usize, usize, usize),
        in_chans: usize,
        embed_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let (pt, ph, pw) = patch_size;
        let flat = in_chans * pt * ph * pw;
        // PyTorch stores Conv3d weight as (out_channels, in_channels, kT, kH, kW).
        let weight_5d = vb.pp("proj").get((embed_dim, in_chans, pt, ph, pw), "weight")?;
        let weight = weight_5d.reshape((embed_dim, flat))?;
        let bias = vb.pp("proj").get(embed_dim, "bias")?;
        Ok(Self {
            patch_size,
            in_chans,
            embed_dim,
            weight,
            bias,
        })
    }

    /// `x`: `(B, C, T, H, W)` with `T % pT == H % pH == W % pW == 0`.
    /// Returns `(B, N, embed_dim)` where `N = (T/pT) * (H/pH) * (W/pW)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let (pt, ph, pw) = self.patch_size;
        if c != self.in_chans {
            candle_core::bail!("in channels {c} != {}", self.in_chans);
        }
        if t % pt != 0 || h % ph != 0 || w % pw != 0 {
            candle_core::bail!(
                "input shape {:?} not divisible by patch {:?}",
                (t, h, w),
                (pt, ph, pw)
            );
        }
        let (nt, nh, nw) = (t / pt, h / ph, w / pw);

        // (B, C, T, H, W) → (B, C, Nt, pT, Nh, pH, Nw, pW)
        let x = x.reshape(&[b, c, nt, pt, nh, ph, nw, pw][..])?;
        // permute to (B, Nt, Nh, Nw, C, pT, pH, pW)
        let x = x.permute([0, 2, 4, 6, 1, 3, 5, 7])?.contiguous()?;
        let flat = c * pt * ph * pw;
        // Flatten batch+spatial into a single leading dim so we can use a
        // plain 2-D matmul (candle's broadcast_matmul rejects rank-5 lhs).
        let n = nt * nh * nw;
        let patches = x.reshape((b * n, flat))?;
        let weight_t = self.weight.t()?.contiguous()?; // (flat, embed_dim)
        let y = patches.matmul(&weight_t)?; // (B*N, embed_dim)
        let y = y.broadcast_add(&self.bias)?;
        y.reshape((b, n, self.embed_dim))
    }
}

// ---------------------------------------------------------------------------
// CaptionEmbedder (text conditioning projection)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CaptionEmbedder {
    pub in_channels: usize,
    pub hidden_size: usize,
    fc1: Linear,
    fc2: Linear,
}

impl CaptionEmbedder {
    pub fn new(in_channels: usize, hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let proj = vb.pp("y_proj");
        Ok(Self {
            in_channels,
            hidden_size,
            // Sequential: [0]=Linear, [1]=GELU(tanh), [2]=Linear.
            fc1: linear(in_channels, hidden_size, proj.pp("0"))?,
            fc2: linear(hidden_size, hidden_size, proj.pp("2"))?,
        })
    }

    /// `x`: `(B, 1, N, in_channels)` text embeddings. Returns
    /// `(B, 1, N, hidden_size)`. The singleton dim is preserved (the Python
    /// caller squeezes it later).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.fc1.forward(x)?;
        // PyTorch `nn.GELU(approximate="tanh")` is the tanh approximation;
        // candle's `Tensor::gelu()` uses the tanh approximation (the "new"
        // GELU). `gelu_erf()` is the exact form — don't use it here.
        let h = h.gelu()?;
        self.fc2.forward(&h)
    }
}

// ---------------------------------------------------------------------------
// FinalLayer_FP32 (AdaLN modulation + Linear, no gating, no patch unfold)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct FinalLayerFp32 {
    pub hidden_size: usize,
    pub num_patch: usize,
    pub out_channels: usize,
    pub adaln_tembed_dim: usize,
    norm_final: LayerNormFp32,
    linear: Linear,
    adaln_linear: Linear,
}

impl FinalLayerFp32 {
    pub fn new(
        hidden_size: usize,
        num_patch: usize,
        out_channels: usize,
        adaln_tembed_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            hidden_size,
            num_patch,
            out_channels,
            adaln_tembed_dim,
            norm_final: LayerNormFp32::no_affine(hidden_size, 1e-6),
            linear: linear(hidden_size, num_patch * out_channels, vb.pp("linear"))?,
            adaln_linear: linear(
                adaln_tembed_dim,
                2 * hidden_size,
                vb.pp("adaLN_modulation").pp("1"),
            )?,
        })
    }

    /// `x`: `(B, N, hidden_size)` where `N = T*H*W` after patch embedding.
    /// `t`: `(B, T, adaln_tembed_dim)` per-frame timestep embedding.
    /// Returns `(B, N, num_patch * out_channels)`.
    pub fn forward(
        &self,
        x: &Tensor,
        t: &Tensor,
        latent_shape: (usize, usize, usize),
    ) -> Result<Tensor> {
        let (b, n, c) = x.dims3()?;
        let (t_dim, _, _) = latent_shape;
        if n % t_dim != 0 {
            candle_core::bail!("seq dim {n} not divisible by T={t_dim}");
        }
        let s_per_frame = n / t_dim;

        // adaLN: SiLU(t) -> Linear -> (B, T, 2*C) -> chunks of (B, T, 1, C).
        let t_silu = candle_nn::ops::silu(&t.to_dtype(DType::F32)?)?;
        let mod_params = self.adaln_linear.forward(&t_silu)?.unsqueeze(2)?;
        let chunks = mod_params.chunk(2, D::Minus1)?;
        let (shift, scale) = (&chunks[0], &chunks[1]);

        let x4 = x.reshape((b, t_dim, s_per_frame, c))?;
        let x_m = modulate_layernorm(&self.norm_final, &x4, shift, scale)?
            .reshape((b, n, c))?;
        self.linear.forward(&x_m)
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
