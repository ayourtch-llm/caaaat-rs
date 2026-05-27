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
use crate::modules::attention::{Attention, AttnCondArgs, MultiHeadCrossAttention};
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

    /// Forward, text-to-video path. Convenience wrapper around
    /// [`Self::forward_with_cond`] with all conditioning disabled.
    pub fn forward(
        &self,
        x: &Tensor,
        y: &Tensor,
        t: &Tensor,
        audio_hidden_states: &Tensor,
        grid_size: (usize, usize, usize),
    ) -> Result<Tensor> {
        let (out, _kv) = self.forward_with_cond(
            x,
            y,
            t,
            audio_hidden_states,
            grid_size,
            &BlockCondArgs::default(),
        )?;
        Ok(out)
    }

    /// Avatar-aware forward with optional condition-latent attention masking
    /// and KV-cache I/O. Mirrors
    /// `tmp/LongCat-Video/longcat_video/modules/avatar/longcat_video_dit_avatar.py:96-191`
    /// for the singletalk path (no `ref_target_masks`).
    /// `mask_frame_range > 0` IS supported here — the field is threaded
    /// into the self-attention layer.
    ///
    /// `grid_size = (T_block, H, W)` where:
    /// - **Cache populate / no-cache path:** `T_block = T_total` and `x`
    ///   has shape `(B, T_total*H*W, C)`. `t` has temporal length
    ///   `T_total`. Self-attn uses [`Attention::forward_with_cond`], with
    ///   `return_kv = args.return_kv` to capture the cond K/V.
    /// - **Cached path:** `T_block = T_noise` and `x` has shape
    ///   `(B, T_noise*H*W, C)`. `t` has temporal length `T_noise`.
    ///   Self-attn uses [`Attention::forward_with_kv_cache`] with
    ///   `grid_size = (T_total, H, W)` derived from
    ///   `T_block + num_cond_latents`. Text/audio cross-attn run with
    ///   `num_cond_latents = 0` since `x` is already noise-only.
    ///
    /// When `args.skip_crs_attn` is true, both cross-attentions are bypassed
    /// (matches the `_cache_clean_latents` warm-up call which uses empty
    /// text + audio embeddings).
    pub fn forward_with_cond(
        &self,
        x: &Tensor,
        y: &Tensor,
        t: &Tensor,
        audio_hidden_states: &Tensor,
        grid_size: (usize, usize, usize),
        args: &BlockCondArgs,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let x_dtype = x.dtype();
        let (b, n, c) = x.dims3()?;
        let (t_block, h_dim, w_dim) = grid_size;
        if n != t_block * h_dim * w_dim {
            candle_core::bail!(
                "seq dim {n} != T*H*W = {t_block}*{h_dim}*{w_dim} = {}",
                t_block * h_dim * w_dim
            );
        }
        let s_per_frame = h_dim * w_dim;

        // AdaLN (6 mods, fp32) — operate on whatever T is in t.
        let t_f32 = t.to_dtype(DType::F32)?;
        let t_silu = candle_nn::ops::silu(&t_f32)?;
        let mod_params = self.adaln_linear.forward(&t_silu)?.unsqueeze(2)?; // (B, T_block, 1, 6C)
        let chunks: Vec<Tensor> = mod_params.chunk(6, D::Minus1)?;
        let [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp] = [
            &chunks[0], &chunks[1], &chunks[2], &chunks[3], &chunks[4], &chunks[5],
        ];

        // --- self-attention with cond branches / kv cache ---
        let x4 = x.reshape((b, t_block, s_per_frame, c))?;
        let x_m = modulate_layernorm(&self.mod_norm_attn, &x4, shift_msa, scale_msa)?
            .reshape((b, n, c))?;
        // Build AttnCondArgs from the block args.
        let attn_args = AttnCondArgs {
            num_cond_latents: args.num_cond_latents,
            num_ref_latents: args.num_ref_latents,
            ref_img_index: args.ref_img_index,
            mask_frame_range: args.mask_frame_range,
            return_kv: args.return_kv,
        };
        let (x_s, kv_out, x_ref_attn_map) = if let Some(kv_cache) = args.kv_cache {
            // Cached path: `x` is noise only, attention sees the full grid
            // (T_block + num_cond_latents).
            let full_grid = (t_block + args.num_cond_latents, h_dim, w_dim);
            let (out, x_ref) = self.attn.forward_with_kv_cache_multitalk(
                &x_m,
                full_grid,
                kv_cache,
                &attn_args,
                args.token_ref_target_masks,
            )?;
            (out, None, x_ref)
        } else {
            let (out, kv, x_ref) = self.attn.forward_with_cond_multitalk(
                &x_m,
                grid_size,
                &attn_args,
                args.token_ref_target_masks,
            )?;
            (out, kv, x_ref)
        };
        let x_s4 = x_s.reshape((b, t_block, s_per_frame, c))?;
        let gated = gate_msa
            .to_dtype(DType::F32)?
            .broadcast_mul(&x_s4.to_dtype(DType::F32)?)?;
        let x_after_attn = (x4.to_dtype(DType::F32)? + gated)?
            .reshape((b, n, c))?
            .to_dtype(x_dtype)?;

        if args.skip_crs_attn {
            // For cache-population calls we still need to run the FFN to
            // produce a valid output even if cross-attns are skipped.
            return self
                .ffn_path(&x_after_attn, shift_mlp, scale_mlp, gate_mlp, t_block, s_per_frame)
                .map(|out| (out, kv_out));
        }

        // --- text cross-attention ---
        // When kv_cache was used, x is noise-only — pass num_cond_latents=0
        // to skip the cond-skip path inside MultiHeadCrossAttention.
        let cross_cond = if args.kv_cache.is_some() {
            0
        } else {
            args.num_cond_latents
        };
        let pre_norm = self.pre_crs_attn_norm.forward(&x_after_attn)?;
        let cross_out =
            self.cross_attn
                .forward_with_cond_skip(&pre_norm, y, cross_cond, t_block)?;
        let x_after_cross = (x_after_attn + cross_out)?;

        // --- audio cross-attention ---
        // Same logic: when caching, x is noise-only, so num_cond_latents=0
        // for audio_cross_attn. When not caching, we need the cond skip.
        let video_normed = self.pre_video_crs_attn_norm.forward(&x_after_cross)?;
        let audio_normed = match &self.pre_audio_crs_attn_norm {
            Some(n) => n.forward(audio_hidden_states)?,
            None => audio_hidden_states.clone(),
        };
        let audio_cond_latents = if args.kv_cache.is_some() {
            0
        } else {
            args.num_cond_latents
        };
        // SingleStreamAttention's `n_t` is the temporal extent of the
        // input `x` (and the audio cond), NOT the full T_total grid.
        // In the cached path that's T_noise; in the non-cached path
        // it's T_full. `t_block` already equals the correct value in
        // both cases (it's `x.dim(2)/patch_size[0]` from the DiT level).
        // The earlier `t_block + num_cond_latents` over-counted in the
        // cached path because the audio context tokens were prepared
        // with `prepare_audio_hidden_states(..., n_t=T_noise)`, so the
        // SingleStreamAttention batch check
        // (`cond_batch == B*n_t`) demanded matching n_t = T_noise.
        let full_t_for_audio = t_block;
        let (audio_cond_pad, audio_out_noise) = self
            .audio_cross_attn
            .forward_with_cond_skip_multitalk(
                &video_normed,
                &audio_normed,
                full_t_for_audio,
                audio_cond_latents,
                x_ref_attn_map.as_ref(),
                args.human_num,
            )?;

        // The audio_modulated path in Python applies the audio_adaln on the
        // NOISE portion only (t[:, num_cond_latents:]). Slice the adaLN
        // mod_params here to match. In the cached path the time tensor is
        // already noise-only, so slice with audio_cond_latents=0 → full t.
        let audio_t = if audio_cond_latents > 0 {
            t.narrow(1, audio_cond_latents, t_block - audio_cond_latents)?
                .contiguous()?
        } else {
            t.clone()
        };
        let audio_t_f32 = audio_t.to_dtype(DType::F32)?;
        let audio_t_silu = candle_nn::ops::silu(&audio_t_f32)?;
        let audio_mod = self.audio_adaln_linear.forward(&audio_t_silu)?.unsqueeze(2)?;
        let achunks: Vec<Tensor> = audio_mod.chunk(3, D::Minus1)?;
        let [audio_shift, audio_scale, audio_gate] =
            [&achunks[0], &achunks[1], &achunks[2]];

        let audio_noise_t = full_t_for_audio - audio_cond_latents;
        let audio_noise_n = audio_noise_t * s_per_frame;
        let audio_noise4 = audio_out_noise
            .reshape((b, audio_noise_t, s_per_frame, c))?;
        let audio_modulated = modulate_layernorm(
            &self.mod_norm_attn,
            &audio_noise4,
            audio_shift,
            audio_scale,
        )?;
        let audio_gated = audio_gate
            .to_dtype(DType::F32)?
            .broadcast_mul(&audio_modulated.to_dtype(DType::F32)?)?
            .reshape((b, audio_noise_n, c))?
            .to_dtype(x_dtype)?;

        // Concatenate cond pad (zeros) + audio_gated to get full-length add.
        let audio_add_x = if let Some(pad) = audio_cond_pad {
            Tensor::cat(&[&pad.to_dtype(x_dtype)?, &audio_gated], 1)?
        } else {
            audio_gated
        };
        let x_after_audio = (x_after_cross + audio_add_x)?;

        // --- FFN ---
        let out = self.ffn_path(
            &x_after_audio,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            t_block,
            s_per_frame,
        )?;
        Ok((out, kv_out))
    }

    fn ffn_path(
        &self,
        x: &Tensor,
        shift_mlp: &Tensor,
        scale_mlp: &Tensor,
        gate_mlp: &Tensor,
        t_block: usize,
        s_per_frame: usize,
    ) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let (b, n, c) = x.dims3()?;
        let x4 = x.reshape((b, t_block, s_per_frame, c))?;
        let x_m = modulate_layernorm(&self.mod_norm_ffn, &x4, shift_mlp, scale_mlp)?
            .reshape((b, n, c))?;
        let x_s = self.ffn.forward(&x_m)?;
        let x_s4 = x_s.reshape((b, t_block, s_per_frame, c))?;
        let gated = gate_mlp
            .to_dtype(DType::F32)?
            .broadcast_mul(&x_s4.to_dtype(DType::F32)?)?;
        let out = (x4.to_dtype(DType::F32)? + gated)?
            .reshape((b, n, c))?
            .to_dtype(x_dtype)?;
        Ok(out)
    }
}

/// Conditioning arguments for [`LongCatAvatarSingleStreamBlock::forward_with_cond`].
#[derive(Debug, Clone, Default)]
pub struct BlockCondArgs<'a> {
    /// Number of leading latent frames that are conditioning (ref +
    /// cond_videos). Used by both self-attn and cross-attns when
    /// `kv_cache` is None. When `kv_cache` is Some, the block treats `x`
    /// as noise-only and routes `num_cond_latents` to the cache lookup
    /// only.
    pub num_cond_latents: usize,
    /// How many of the leading frames are reference anchors. Used by the
    /// avatar-style RoPE remap.
    pub num_ref_latents: usize,
    /// Reference-frame temporal coordinate in the RoPE grid.
    pub ref_img_index: Option<usize>,
    /// Frame-range BSA close-toggle (passed to the self-attention layer).
    /// See [`crate::modules::attention::AttnCondArgs::mask_frame_range`].
    pub mask_frame_range: usize,
    /// Pre-populated `(k_cache, v_cache)` from a prior
    /// `forward_with_cond(return_kv=true, num_cond_latents=cond_only)`.
    /// When Some, `x` must be noise-only and grid_size must reflect the
    /// noise temporal extent.
    pub kv_cache: Option<&'a (Tensor, Tensor)>,
    /// Capture the un-roped self-attn K/V on this call (used by the
    /// cache-population pass).
    pub return_kv: bool,
    /// Skip text + audio cross-attns. Used by `_cache_clean_latents`.
    pub skip_crs_attn: bool,
    /// Multitalk-mode per-human reference masks, already flattened to
    /// `(human_num, N_h*N_w)`. When `Some`, the self-attention path
    /// computes an `x_ref_attn_map` and routes the audio cross-attention
    /// per-speaker via 1D RoPE. Mirrors Python `token_ref_target_masks`
    /// from `longcat_video_dit_avatar.py:460`.
    pub token_ref_target_masks: Option<&'a Tensor>,
    /// Multitalk-mode speaker count. Drives the audio encoder split (two
    /// halves for `Some(2)`, three-way + background for `Some(>2)`).
    /// Mirrors Python `human_num` from `longcat_video_dit_avatar.py:443-447`.
    pub human_num: Option<usize>,
}

// `super::blocks` (AudioProjModel) is imported only for documentation /
// link discovery; silence the dead-code warning.
#[allow(dead_code)]
fn _crumb() {
    let _ = std::any::TypeId::of::<_avatar_blocks::AudioProjModel>();
}
