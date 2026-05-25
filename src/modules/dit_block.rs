//! `LongCatSingleStreamBlock` — port of the DiT transformer block defined
//! in `longcat_video/modules/longcat_video_dit.py`.
//!
//! Block structure (single denoising step, single layer):
//!   1. AdaLN: a SiLU + Linear projects the timestep embedding into six
//!      modulation tensors (shift/scale/gate) × (attn/ffn).
//!   2. Self-attention path:  x ← x + gate_msa * SelfAttn(modulate(x))
//!   3. Cross-attention path: x ← x + CrossAttn(LayerNorm(x), y)
//!   4. FFN path:              x ← x + gate_mlp * FFN(modulate(x))
//!
//! Scope cuts (deferred to v2):
//!   - `kv_cache` / `return_kv` for long-video continuation
//!   - `num_cond_latents` two-segment mode for image conditioning
//!   - variable-length cross-attention (assumes uniform `y` seqlen)
//!   - LoRA forward hook (handled by a separate layer wrapping the linears)

use candle_core::{D, DType, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear};

use crate::modules::attention::{Attention, MultiHeadCrossAttention};
use crate::modules::blocks::{FeedForwardSwiGLU, LayerNormFp32, modulate_layernorm};

#[derive(Debug, Clone)]
pub struct LongCatSingleStreamBlock {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub adaln_tembed_dim: usize,
    adaln_linear: Linear,
    mod_norm_attn: LayerNormFp32,
    mod_norm_ffn: LayerNormFp32,
    pre_crs_attn_norm: LayerNormFp32,
    attn: Attention,
    cross_attn: MultiHeadCrossAttention,
    ffn: FeedForwardSwiGLU,
}

impl LongCatSingleStreamBlock {
    pub fn new(
        hidden_size: usize,
        num_heads: usize,
        mlp_ratio: usize,
        adaln_tembed_dim: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        // adaLN_modulation = Sequential(SiLU, Linear); index "1" is the Linear.
        let adaln_linear = linear(
            adaln_tembed_dim,
            6 * hidden_size,
            vb.pp("adaLN_modulation").pp("1"),
        )?;

        Ok(Self {
            hidden_size,
            num_heads,
            adaln_tembed_dim,
            adaln_linear,
            mod_norm_attn: LayerNormFp32::no_affine(hidden_size, 1e-6),
            mod_norm_ffn: LayerNormFp32::no_affine(hidden_size, 1e-6),
            pre_crs_attn_norm: LayerNormFp32::new(
                hidden_size,
                1e-6,
                true,
                vb.pp("pre_crs_attn_norm"),
            )?,
            attn: Attention::new(hidden_size, num_heads, vb.pp("attn"))?,
            cross_attn: MultiHeadCrossAttention::new(
                hidden_size,
                num_heads,
                vb.pp("cross_attn"),
            )?,
            ffn: FeedForwardSwiGLU::new(
                hidden_size,
                // Python passes `int(hidden_size * mlp_ratio)` to FeedForwardSwiGLU,
                // which internally applies `int(2*h/3)` and rounds up to
                // `multiple_of=256` — reproduce that here so the weight shapes
                // match the upstream checkpoint.
                FeedForwardSwiGLU::rounded_hidden_dim(
                    hidden_size * mlp_ratio,
                    256,
                    None,
                ),
                vb.pp("ffn"),
            )?,
        })
    }

    /// Forward.
    ///
    /// Shapes:
    ///   - `x`: `(B, N, C)` where `N = T*H*W`
    ///   - `y`: `(B, M, C)` cross-attention conditioning (uniform M).
    ///     The Python pipeline flattens variable-length conditioning into
    ///     `(1, sum_M, C)`; callers should reshape to `(B, M, C)` for the
    ///     uniform-length case this port supports.
    ///   - `t`: `(B, T, adaln_tembed_dim)` per-frame timestep embedding
    ///   - `grid_size`: `(T, H, W)` latent grid
    pub fn forward(
        &self,
        x: &Tensor,
        y: &Tensor,
        t: &Tensor,
        grid_size: (usize, usize, usize),
    ) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let (b, n, c) = x.dims3()?;
        let (t_dim, _, _) = grid_size;
        if n % t_dim != 0 {
            candle_core::bail!("seq dim {n} not divisible by T={t_dim}");
        }
        let s_per_frame = n / t_dim; // H*W (or with CP split: a fraction of it)

        // adaLN: SiLU(t) -> Linear -> (B, T, 6*C) -> chunks of (B, T, 1, C) each.
        let t_silu = candle_nn::ops::silu(&t.to_dtype(DType::F32)?)?;
        let mod_params = self
            .adaln_linear
            .forward(&t_silu)?
            .unsqueeze(2)?; // (B, T, 1, 6*C)
        let chunks: Vec<Tensor> = mod_params.chunk(6, D::Minus1)?;
        let [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] = [
            &chunks[0], &chunks[1], &chunks[2], &chunks[3], &chunks[4], &chunks[5],
        ];

        // --- self-attention with shift/scale modulation, gated residual ---
        let x4 = x.reshape((b, t_dim, s_per_frame, c))?; // (B, T, H*W, C)
        let x_m =
            modulate_layernorm(&self.mod_norm_attn, &x4, shift_msa, scale_msa)?
                .reshape((b, n, c))?;
        let x_s = self.attn.forward(&x_m, grid_size)?; // (B, N, C)
        let x_s4 = x_s.reshape((b, t_dim, s_per_frame, c))?;
        // gate_msa: (B, T, 1, C) — broadcasts across the H*W dim.
        let gated = gate_msa
            .to_dtype(DType::F32)?
            .broadcast_mul(&x_s4.to_dtype(DType::F32)?)?;
        let x_after_attn = (x4.to_dtype(DType::F32)? + gated)?
            .reshape((b, n, c))?
            .to_dtype(x_dtype)?;

        // --- cross-attention residual (no gating) ---
        let pre_norm = self.pre_crs_attn_norm.forward(&x_after_attn)?;
        let x_after_cross =
            (x_after_attn + self.cross_attn.forward(&pre_norm, y)?)?;

        // --- FFN with shift/scale modulation, gated residual ---
        let x4 = x_after_cross.reshape((b, t_dim, s_per_frame, c))?;
        let x_m =
            modulate_layernorm(&self.mod_norm_ffn, &x4, shift_mlp, scale_mlp)?
                .reshape((b, n, c))?;
        let x_s = self.ffn.forward(&x_m)?;
        let x_s4 = x_s.reshape((b, t_dim, s_per_frame, c))?;
        let gated = gate_mlp
            .to_dtype(DType::F32)?
            .broadcast_mul(&x_s4.to_dtype(DType::F32)?)?;
        let out = (x4.to_dtype(DType::F32)? + gated)?
            .reshape((b, n, c))?
            .to_dtype(x_dtype)?;

        Ok(out)
    }
}
