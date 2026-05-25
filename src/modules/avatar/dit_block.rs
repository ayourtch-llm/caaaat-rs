//! `LongCatAvatarSingleStreamBlock` — port of `avatar/longcat_video_dit_avatar.py:24`.
//!
//! Block structure (single denoising step, single layer):
//!   1. AdaLN (6 mods, same as base) + audio-AdaLN (3 mods, new).
//!   2. Self-attention path: x ← x + gate_msa * SelfAttn(modulate(x))
//!   3. Text cross-attention: x ← x + CrossAttn(LayerNorm(x), y)
//!   4. **Audio cross-attention** (new): x ← x + audio_gate * modulate(
//!         AudioCrossAttn(LayerNorm(x), LayerNorm(audio_hidden_states))
//!      )
//!   5. FFN path: x ← x + gate_mlp * FFN(modulate(x))
//!
//! Scope cuts (text-to-video only — additive for the future):
//!   - `kv_cache` / `return_kv`
//!   - `num_cond_latents > 0` (video continuation, image conditioning)
//!   - multitalk's `x_ref_attn_map` / `human_num` paths in audio_cross_attn
//!   - `skip_crs_attn` flag — always runs both cross-attns
//!
//! All scope cuts share the same caller contract: pass the defaults that
//! collapse to the text-to-video path. The Rust forward signature only
//! takes what's actually needed for that path; adding the others later
//! is a matter of widening the signature without restructuring the body.

use candle_core::{D, DType, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear};

use super::attention::SingleStreamAttention;
use super::blocks as _avatar_blocks; // documentation crumb; unused at runtime
use crate::modules::attention::{Attention, MultiHeadCrossAttention};
use crate::modules::blocks::{FeedForwardSwiGLU, LayerNormFp32, modulate_layernorm};

/// Audio-conditioned DiT block. Mirrors
/// `LongCatAvatarSingleStreamBlock` from the avatar Python source.
#[derive(Debug, Clone)]
pub struct LongCatAvatarSingleStreamBlock {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub output_dim: usize,
    pub audio_prenorm: bool,

    adaln_linear: Linear,
    audio_adaln_linear: Linear,

    mod_norm_attn: LayerNormFp32,
    mod_norm_ffn: LayerNormFp32,
    pre_crs_attn_norm: LayerNormFp32,
    pre_video_crs_attn_norm: LayerNormFp32,
    /// Present only when `audio_prenorm=True`; the avatar checkpoint sets
    /// `audio_prenorm=False`, so this is `None` for it.
    pre_audio_crs_attn_norm: Option<LayerNormFp32>,

    attn: Attention,
    cross_attn: MultiHeadCrossAttention,
    audio_cross_attn: SingleStreamAttention,
    ffn: FeedForwardSwiGLU,
}

impl LongCatAvatarSingleStreamBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        hidden_size: usize,
        num_heads: usize,
        mlp_ratio: usize,
        adaln_tembed_dim: usize,
        output_dim: usize,
        audio_prenorm: bool,
        class_range: usize,
        class_interval: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let adaln_linear = linear(
            adaln_tembed_dim,
            6 * hidden_size,
            vb.pp("adaLN_modulation").pp("1"),
        )?;
        let audio_adaln_linear = linear(
            adaln_tembed_dim,
            3 * hidden_size,
            vb.pp("audio_adaLN_modulation").pp("1"),
        )?;

        Ok(Self {
            hidden_size,
            num_heads,
            output_dim,
            audio_prenorm,
            adaln_linear,
            audio_adaln_linear,
            mod_norm_attn: LayerNormFp32::no_affine(hidden_size, 1e-6),
            mod_norm_ffn: LayerNormFp32::no_affine(hidden_size, 1e-6),
            pre_crs_attn_norm: LayerNormFp32::new(
                hidden_size, 1e-6, true,
                vb.pp("pre_crs_attn_norm"),
            )?,
            pre_video_crs_attn_norm: LayerNormFp32::new(
                hidden_size, 1e-6, true,
                vb.pp("pre_video_crs_attn_norm"),
            )?,
            pre_audio_crs_attn_norm: if audio_prenorm {
                Some(LayerNormFp32::new(
                    output_dim, 1e-6, true,
                    vb.pp("pre_audio_crs_attn_norm"),
                )?)
            } else {
                None
            },
            attn: Attention::new(hidden_size, num_heads, vb.pp("attn"))?,
            cross_attn: MultiHeadCrossAttention::new(
                hidden_size, num_heads, vb.pp("cross_attn"),
            )?,
            audio_cross_attn: SingleStreamAttention::new(
                hidden_size,
                output_dim,
                num_heads,
                true, // qkv_bias (checkpoint)
                true, // qk_norm  (checkpoint)
                class_range, class_interval,
                vb.pp("audio_cross_attn"),
            )?,
            ffn: FeedForwardSwiGLU::new(
                hidden_size,
                FeedForwardSwiGLU::rounded_hidden_dim(
                    hidden_size * mlp_ratio, 256, None,
                ),
                vb.pp("ffn"),
            )?,
        })
    }

    /// Forward, text-to-video path.
    ///
    /// Shapes:
    ///   - `x`: `(B, N, C)` with `N = T*H*W`
    ///   - `y`: `(B, M_text, C)` uniform-length text conditioning
    ///   - `t`: `(B, T, adaln_tembed_dim)` per-frame timestep embedding
    ///   - `audio_hidden_states`: `(B*T, M_audio, output_dim)` — already
    ///     rearranged to (b*t)-batched form by the caller.
    ///   - `grid_size`: `(T, H, W)` latent grid
    pub fn forward(
        &self,
        x: &Tensor,
        y: &Tensor,
        t: &Tensor,
        audio_hidden_states: &Tensor,
        grid_size: (usize, usize, usize),
    ) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let (b, n, c) = x.dims3()?;
        let (t_dim, _, _) = grid_size;
        if n % t_dim != 0 {
            candle_core::bail!("seq dim {n} not divisible by T={t_dim}");
        }
        let s_per_frame = n / t_dim;

        // AdaLN (6 mods, fp32) — same dance as the base block.
        let t_f32 = t.to_dtype(DType::F32)?;
        let t_silu = candle_nn::ops::silu(&t_f32)?;
        let mod_params = self.adaln_linear.forward(&t_silu)?.unsqueeze(2)?; // (B, T, 1, 6C)
        let chunks: Vec<Tensor> = mod_params.chunk(6, D::Minus1)?;
        let [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] = [
            &chunks[0], &chunks[1], &chunks[2], &chunks[3], &chunks[4], &chunks[5],
        ];

        // Audio AdaLN (3 mods, fp32).
        let audio_mod = self.audio_adaln_linear.forward(&t_silu)?.unsqueeze(2)?; // (B, T, 1, 3C)
        let achunks: Vec<Tensor> = audio_mod.chunk(3, D::Minus1)?;
        let [audio_shift, audio_scale, audio_gate] =
            [&achunks[0], &achunks[1], &achunks[2]];

        // --- self-attention (same as base) ---
        let x4 = x.reshape((b, t_dim, s_per_frame, c))?;
        let x_m = modulate_layernorm(&self.mod_norm_attn, &x4, shift_msa, scale_msa)?
            .reshape((b, n, c))?;
        let x_s = self.attn.forward(&x_m, grid_size)?;
        let x_s4 = x_s.reshape((b, t_dim, s_per_frame, c))?;
        let gated = gate_msa
            .to_dtype(DType::F32)?
            .broadcast_mul(&x_s4.to_dtype(DType::F32)?)?;
        let x_after_attn = (x4.to_dtype(DType::F32)? + gated)?
            .reshape((b, n, c))?
            .to_dtype(x_dtype)?;

        // --- text cross-attention (same as base) ---
        let pre_norm = self.pre_crs_attn_norm.forward(&x_after_attn)?;
        let x_after_cross =
            (x_after_attn + self.cross_attn.forward(&pre_norm, y)?)?;

        // --- audio cross-attention (new) ---
        // pre_video_crs_attn_norm(x) → SingleStreamAttention with the
        // (optionally normalized) audio_hidden_states.
        let video_normed = self.pre_video_crs_attn_norm.forward(&x_after_cross)?;
        let audio_normed = match &self.pre_audio_crs_attn_norm {
            Some(n) => n.forward(audio_hidden_states)?,
            None => audio_hidden_states.clone(),
        };
        let audio_out = self
            .audio_cross_attn
            .forward_t2v(&video_normed, &audio_normed, t_dim)?; // (B, N, C)

        // Modulate the audio output with audio_shift/audio_scale, then gate.
        let audio_out4 = audio_out.reshape((b, t_dim, s_per_frame, c))?;
        let audio_modulated = modulate_layernorm(
            &self.mod_norm_attn,
            &audio_out4,
            audio_shift,
            audio_scale,
        )?;
        let audio_gated = audio_gate
            .to_dtype(DType::F32)?
            .broadcast_mul(&audio_modulated.to_dtype(DType::F32)?)?
            .reshape((b, n, c))?;
        let x_after_audio = (x_after_cross.to_dtype(DType::F32)? + audio_gated)?
            .to_dtype(x_dtype)?;

        // --- FFN (same as base) ---
        let x4 = x_after_audio.reshape((b, t_dim, s_per_frame, c))?;
        let x_m = modulate_layernorm(&self.mod_norm_ffn, &x4, shift_mlp, scale_mlp)?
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

// `super::blocks` (AudioProjModel) is imported only for documentation /
// link discovery; silence the dead-code warning.
#[allow(dead_code)]
fn _crumb() {
    let _ = std::any::TypeId::of::<_avatar_blocks::AudioProjModel>();
}
