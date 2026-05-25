//! Self- and cross-attention layers used inside the DiT — port of
//! `longcat_video/modules/attention.py`.
//!
//! The Python original delegates the actual attention math to flash-attn,
//! xformers, or block-sparse Triton kernels and intentionally has no plain
//! fallback. Since this port targets candle (CPU / CUDA / Metal), we use
//! candle's scaled-dot-product attention as the universal backend; flash
//! and BSA paths can be added later behind feature gates without changing
//! the surface.
//!
//! Scope cuts (relative to upstream):
//!   - block-sparse attention path is dropped (custom CUDA kernel)
//!   - `num_cond_latents` two-segment branch is dropped (image
//!     conditioning; the avatar pipeline needs it eventually)
//!   - `forward_with_kv_cache` is dropped (long-video continuation)
//!   - Ulysses context-parallel (multi-GPU) is dropped — cp_split_hw=(1,1)
//!
//! Adding any of these later should be additive, not invasive.

use candle_core::{D, DType, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear};

use crate::modules::blocks::RmsNormFp32;
use crate::modules::rope_3d::RotaryPositionalEmbedding3D;

// ---------------------------------------------------------------------------
// Self-attention with 3D RoPE
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Attention {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    qkv: Linear,
    proj: Linear,
    q_norm: RmsNormFp32,
    k_norm: RmsNormFp32,
    rope_3d: RotaryPositionalEmbedding3D,
}

impl Attention {
    pub fn new(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        if dim % num_heads != 0 {
            candle_core::bail!("dim {dim} must be divisible by num_heads {num_heads}");
        }
        let head_dim = dim / num_heads;
        Ok(Self {
            dim,
            num_heads,
            head_dim,
            qkv: linear(dim, dim * 3, vb.pp("qkv"))?,
            proj: linear(dim, dim, vb.pp("proj"))?,
            q_norm: RmsNormFp32::new(head_dim, 1e-6, vb.pp("q_norm"))?,
            k_norm: RmsNormFp32::new(head_dim, 1e-6, vb.pp("k_norm"))?,
            rope_3d: RotaryPositionalEmbedding3D::new(head_dim)?,
        })
    }

    /// `x`: `(B, N, dim)` with `N == T*H*W` (the latent grid flattened).
    pub fn forward(&self, x: &Tensor, grid_size: (usize, usize, usize)) -> Result<Tensor> {
        let (b, n, c) = x.dims3()?;
        if c != self.dim {
            candle_core::bail!("x last dim {c} does not match attn dim {}", self.dim);
        }
        let (t, h, w) = grid_size;
        if t * h * w != n {
            candle_core::bail!("grid_size {t}*{h}*{w}={} mismatches seq dim {n}", t * h * w);
        }

        // qkv projection and reshape into (3, B, H, N, D).
        let qkv = self.qkv.forward(x)?; // (B, N, 3*C)
        let qkv = qkv.reshape((b, n, 3, self.num_heads, self.head_dim))?;
        // Pull out q, k, v as (B, H, N, D).
        let q = qkv
            .narrow(2, 0, 1)?
            .squeeze(2)?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qkv
            .narrow(2, 1, 1)?
            .squeeze(2)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv
            .narrow(2, 2, 1)?
            .squeeze(2)?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.q_norm.forward(&q)?;
        let k = self.k_norm.forward(&k)?;
        let (q, k) = self.rope_3d.forward(&q, &k, grid_size)?;

        let out = scaled_dot_product_attention(&q, &k, &v, self.head_dim)?;

        // (B, H, N, D) -> (B, N, H, D) -> (B, N, C)
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, n, c))?;
        self.proj.forward(&out)
    }
}

// ---------------------------------------------------------------------------
// Cross-attention (latent queries, conditioning key/values)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct MultiHeadCrossAttention {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    q_linear: Linear,
    kv_linear: Linear,
    proj: Linear,
    q_norm: RmsNormFp32,
    k_norm: RmsNormFp32,
}

impl MultiHeadCrossAttention {
    pub fn new(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        if dim % num_heads != 0 {
            candle_core::bail!("dim {dim} must be divisible by num_heads {num_heads}");
        }
        let head_dim = dim / num_heads;
        Ok(Self {
            dim,
            num_heads,
            head_dim,
            q_linear: linear(dim, dim, vb.pp("q_linear"))?,
            kv_linear: linear(dim, dim * 2, vb.pp("kv_linear"))?,
            proj: linear(dim, dim, vb.pp("proj"))?,
            q_norm: RmsNormFp32::new(head_dim, 1e-6, vb.pp("q_norm"))?,
            k_norm: RmsNormFp32::new(head_dim, 1e-6, vb.pp("k_norm"))?,
        })
    }

    /// `x`: `(B, N, dim)` queries from the latent stream.
    /// `cond`: `(B, M, dim)` conditioning tokens (e.g. text embeddings).
    pub fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
        let (b, n, c) = x.dims3()?;
        let (b_c, m, c_c) = cond.dims3()?;
        if b != b_c || c != c_c || c != self.dim {
            candle_core::bail!(
                "shape mismatch: x={:?}, cond={:?}, dim={}",
                x.dims(),
                cond.dims(),
                self.dim
            );
        }

        // q: (B, N, C) → (B, N, H, D) → (B, H, N, D)
        let q = self
            .q_linear
            .forward(x)?
            .reshape((b, n, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        // kv: (B, M, 2C) → (B, M, 2, H, D) → split → each (B, M, H, D) → (B, H, M, D)
        let kv = self
            .kv_linear
            .forward(cond)?
            .reshape((b, m, 2, self.num_heads, self.head_dim))?;
        let k = kv
            .narrow(2, 0, 1)?
            .squeeze(2)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = kv
            .narrow(2, 1, 1)?
            .squeeze(2)?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.q_norm.forward(&q)?;
        let k = self.k_norm.forward(&k)?;

        let out = scaled_dot_product_attention(&q, &k, &v, self.head_dim)?;

        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, n, c))?;
        self.proj.forward(&out)
    }
}

// ---------------------------------------------------------------------------
// Dense scaled dot-product attention
// ---------------------------------------------------------------------------

/// `q`: (B, H, N, D), `k`: (B, H, M, D), `v`: (B, H, M, D). Returns (B, H, N, D).
/// Computed in fp32 for numerical stability, then cast back to q's dtype.
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
) -> Result<Tensor> {
    let orig = q.dtype();
    let q = q.to_dtype(DType::F32)?;
    let k = k.to_dtype(DType::F32)?;
    let v = v.to_dtype(DType::F32)?;
    let scale = 1.0 / (head_dim as f64).sqrt();
    // (B,H,N,D) @ (B,H,D,M) → (B,H,N,M)
    let scores = q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
    let scores = (scores * scale)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    let out = probs.matmul(&v)?;
    out.to_dtype(orig)
}
