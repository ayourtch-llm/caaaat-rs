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
//!   - Ulysses context-parallel (multi-GPU) is dropped — cp_split_hw=(1,1)
//!
//! What landed in the avatar-1.5 parity pass:
//!   - `num_cond_latents` branching (image-to-video + video continuation)
//!     in [`Attention::forward_with_cond`]
//!   - `forward_with_kv_cache` for the `use_kv_cache=True` path
//!   - `num_ref_latents` / `ref_img_index` RoPE remap (via
//!     [`crate::modules::rope_3d::RotaryPositionalEmbedding3D::forward_with_ref`])
//!   - `ref_target_masks` (multitalk-mode CFG) threaded through both
//!     [`Attention::forward_with_cond_multitalk`] and
//!     [`Attention::forward_with_kv_cache_multitalk`]
//!
//! Adding the remaining cuts later should be additive, not invasive.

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
        let (out, _kv, _x_ref) = self.forward_with_cond_impl(
            x,
            grid_size,
            &AttnCondArgs::default(),
            None,
        )?;
        Ok(out)
    }

    /// Avatar-style forward with optional condition-latent attention masking
    /// and KV-cache return path. Mirrors
    /// `tmp/LongCat-Video/longcat_video/modules/avatar/attention.py:88-214`
    /// for the cases that drop `ref_target_masks` (multitalk). The
    /// `mask_frame_range > 0` frame-range path IS supported here; the
    /// BSA-disable step in the Python original is a no-op for us because
    /// the Rust port has no BSA backend.
    ///
    /// Branches based on `args.num_cond_latents`:
    /// - `0` → standard text-to-video self-attention (same as [`Self::forward`]).
    /// - `1` → image-to-video: `q_cond` attends only to cond k/v; `q_noise`
    ///   attends to all k/v (cond + noise).
    /// - `> 1` → video continuation: `q_ref` attends only to ref k/v
    ///   (when `num_ref_latents > 0`); `q_cond` attends only to cond k/v;
    ///   `q_noise` attends to all k/v.
    ///
    /// When `args.return_kv` is true the un-roped, post-q_norm/k_norm `k`
    /// and the raw `v` are returned alongside the output, matching the
    /// upstream's `k_cache, v_cache = k.clone(), v.clone()` snapshot
    /// taken before `rope_3d` is applied. The cache shape is
    /// `(B, H, N, D)` — full sequence, not just the cond portion. The
    /// downstream forward_with_kv_cache slices to the cond portion via
    /// `num_cond_latents`.
    pub fn forward_with_cond(
        &self,
        x: &Tensor,
        grid_size: (usize, usize, usize),
        args: &AttnCondArgs,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let (out, kv, _x_ref) = self.forward_with_cond_impl(x, grid_size, args, None)?;
        Ok((out, kv))
    }

    /// Multitalk-mode variant of [`Self::forward_with_cond`].
    ///
    /// When `ref_target_masks` is `Some`, also returns the per-class
    /// `x_ref_attn_map: (B*class_num, S_noise)` computed from the post-RoPE
    /// q (noise rows) and k (full). Mirrors `attention.py:206-214`. When
    /// `None`, this is equivalent to [`Self::forward_with_cond`] but with
    /// the wider return tuple.
    ///
    /// Requires `args.num_cond_latents > 0`: per upstream
    /// `attention.py:208`, "multitalk only supports image to video or
    /// video continuation".
    pub fn forward_with_cond_multitalk(
        &self,
        x: &Tensor,
        grid_size: (usize, usize, usize),
        args: &AttnCondArgs,
        ref_target_masks: Option<&Tensor>,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>, Option<Tensor>)> {
        self.forward_with_cond_impl(x, grid_size, args, ref_target_masks)
    }

    fn forward_with_cond_impl(
        &self,
        x: &Tensor,
        grid_size: (usize, usize, usize),
        args: &AttnCondArgs,
        ref_target_masks: Option<&Tensor>,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>, Option<Tensor>)> {
        let (b, n, c) = x.dims3()?;
        if c != self.dim {
            candle_core::bail!("x last dim {c} does not match attn dim {}", self.dim);
        }
        let (t, h, w) = grid_size;
        if t * h * w != n {
            candle_core::bail!("grid_size {t}*{h}*{w}={} mismatches seq dim {n}", t * h * w);
        }
        if args.num_ref_latents > args.num_cond_latents {
            candle_core::bail!(
                "num_ref_latents {} > num_cond_latents {}",
                args.num_ref_latents,
                args.num_cond_latents
            );
        }
        if args.num_cond_latents > t {
            candle_core::bail!(
                "num_cond_latents {} > T {t}",
                args.num_cond_latents
            );
        }

        // qkv projection and reshape into (3, B, H, N, D).
        let qkv = self.qkv.forward(x)?; // (B, N, 3*C)
        let qkv = qkv.reshape((b, n, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;

        let q = self.q_norm.forward(&q)?;
        let k = self.k_norm.forward(&k)?;

        // Cache snapshot is taken AFTER q_norm/k_norm but BEFORE rope_3d
        // — matches upstream attention.py:130 `k_cache, v_cache = k.clone(),
        // v.clone()`.
        let kv_cache = if args.return_kv {
            Some((k.contiguous()?, v.contiguous()?))
        } else {
            None
        };

        // RoPE-3D with optional ref-frame remap. When ref_idx is set the
        // freqs grid_t becomes [ref_img_index, 0, 1, ..., t-num_ref-1]
        // — matches Python rope_3d.precompute_freqs_cis_3d.
        let ref_arg = match (args.ref_img_index, args.num_ref_latents) {
            (Some(ri), n) if n > 0 => Some((ri, n)),
            _ => None,
        };
        let (q, k) = if ref_arg.is_some() {
            self.rope_3d.forward_with_ref(&q, &k, grid_size, ref_arg)?
        } else {
            self.rope_3d.forward(&q, &k, grid_size)?
        };

        let out = if args.num_cond_latents == 0 {
            // text-to-video: standard symmetric attention.
            scaled_dot_product_attention(&q, &k, &v, self.head_dim)?
        } else if args.num_cond_latents == 1 {
            // image-to-video: cond attends only to cond; noise attends to all.
            let s_per_frame = n / t;
            let cond_thw = args.num_cond_latents * s_per_frame;
            let noise_thw = n - cond_thw;
            let q_cond = q.narrow(2, 0, cond_thw)?.contiguous()?;
            let k_cond = k.narrow(2, 0, cond_thw)?.contiguous()?;
            let v_cond = v.narrow(2, 0, cond_thw)?.contiguous()?;
            let x_cond =
                scaled_dot_product_attention(&q_cond, &k_cond, &v_cond, self.head_dim)?;
            if noise_thw > 0 {
                let q_noise = q.narrow(2, cond_thw, noise_thw)?.contiguous()?;
                let x_noise =
                    scaled_dot_product_attention(&q_noise, &k, &v, self.head_dim)?;
                Tensor::cat(&[&x_cond, &x_noise], 2)?
            } else {
                x_cond
            }
        } else {
            // video continuation: ref → ref, cond → cond, noise → all
            // (with optional front/maskref/back split when mask_frame_range>0).
            // Mirrors attention.py:149-194.
            let s_per_frame = n / t;
            let cond_thw = args.num_cond_latents * s_per_frame;
            let ref_thw = args.num_ref_latents * s_per_frame;
            let noise_thw = n - cond_thw;
            let num_noisy_frames = t - args.num_cond_latents;

            let mut parts: Vec<Tensor> = Vec::with_capacity(3);

            if ref_thw > 0 {
                let q_ref = q.narrow(2, 0, ref_thw)?.contiguous()?;
                let k_ref = k.narrow(2, 0, ref_thw)?.contiguous()?;
                let v_ref = v.narrow(2, 0, ref_thw)?.contiguous()?;
                let x_ref =
                    scaled_dot_product_attention(&q_ref, &k_ref, &v_ref, self.head_dim)?;
                parts.push(x_ref);
            }

            let mid_len = cond_thw - ref_thw;
            if mid_len > 0 {
                let q_cond = q.narrow(2, ref_thw, mid_len)?.contiguous()?;
                let k_cond = k.narrow(2, ref_thw, mid_len)?.contiguous()?;
                let v_cond = v.narrow(2, ref_thw, mid_len)?.contiguous()?;
                let x_cond =
                    scaled_dot_product_attention(&q_cond, &k_cond, &v_cond, self.head_dim)?;
                parts.push(x_cond);
            }

            if noise_thw > 0 {
                let q_noise = q.narrow(2, cond_thw, noise_thw)?.contiguous()?;
                let mask_range = compute_mask_range(
                    args.mask_frame_range,
                    args.ref_img_index,
                    args.num_cond_latents,
                    args.num_ref_latents,
                    num_noisy_frames,
                );
                if let Some((start_f, end_f)) = mask_range {
                    // Front/maskref/back split: maskref attends only to
                    // non-ref k/v (cond + noise); front+back attend to all.
                    let start_pos = start_f * s_per_frame;
                    let end_pos = end_f * s_per_frame;
                    let k_non_ref = k.narrow(2, ref_thw, n - ref_thw)?.contiguous()?;
                    let v_non_ref = v.narrow(2, ref_thw, n - ref_thw)?.contiguous()?;
                    let mut noise_parts: Vec<Tensor> = Vec::with_capacity(3);
                    if start_pos > 0 {
                        let q_front = q_noise.narrow(2, 0, start_pos)?.contiguous()?;
                        let x_front =
                            scaled_dot_product_attention(&q_front, &k, &v, self.head_dim)?;
                        noise_parts.push(x_front);
                    }
                    let q_mask = q_noise
                        .narrow(2, start_pos, end_pos - start_pos)?
                        .contiguous()?;
                    let x_mask = scaled_dot_product_attention(
                        &q_mask,
                        &k_non_ref,
                        &v_non_ref,
                        self.head_dim,
                    )?;
                    noise_parts.push(x_mask);
                    if end_pos < noise_thw {
                        let q_back = q_noise
                            .narrow(2, end_pos, noise_thw - end_pos)?
                            .contiguous()?;
                        let x_back =
                            scaled_dot_product_attention(&q_back, &k, &v, self.head_dim)?;
                        noise_parts.push(x_back);
                    }
                    let noise_refs: Vec<&Tensor> = noise_parts.iter().collect();
                    parts.push(Tensor::cat(&noise_refs, 2)?);
                } else {
                    let x_noise =
                        scaled_dot_product_attention(&q_noise, &k, &v, self.head_dim)?;
                    parts.push(x_noise);
                }
            }

            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 2)?
        };

        // (B, H, N, D) -> (B, N, H, D) -> (B, N, C). reshape after transpose
        // needs contiguous backing storage.
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, n, c))?;
        let out = self.proj.forward(&out)?;

        // Multitalk: compute x_ref_attn_map from the post-rope q/k.
        // Mirrors `attention.py:206-214`. The ref is the FIRST frame, so
        // the per-frame token count is N/T. The noise rows of q are the
        // suffix after num_cond_latents frames.
        let x_ref_attn_map = if let Some(masks) = ref_target_masks {
            if args.num_cond_latents == 0 {
                candle_core::bail!(
                    "ref_target_masks (multitalk) requires num_cond_latents > 0"
                );
            }
            let s_per_frame = n / t;
            let cond_thw = args.num_cond_latents * s_per_frame;
            let noise_thw = n - cond_thw;
            if noise_thw == 0 {
                candle_core::bail!(
                    "ref_target_masks (multitalk) requires noise frames"
                );
            }
            // noise_q: (B, H, noise_thw, D); k: full (B, H, N, D).
            let noise_q = q.narrow(2, cond_thw, noise_thw)?.contiguous()?;
            Some(get_attn_map_with_target(&noise_q, &k, s_per_frame, masks)?)
        } else {
            None
        };

        Ok((out, kv_cache, x_ref_attn_map))
    }

    /// `forward_with_kv_cache` — mirrors
    /// `tmp/LongCat-Video/longcat_video/modules/avatar/attention.py:216-278`.
    /// `x` here is only the noisy latent frames (length
    /// `(T - num_cond_latents) * H * W`); the cond-portion K/V are supplied
    /// via `kv_cache`. The function:
    ///
    /// 1. Projects q/k/v from `x` (length `noise_thw`).
    /// 2. Concatenates `k_cache + k → k_full`, `v_cache + v → v_full`
    ///    (length `t * h * w` total = cond + noise).
    /// 3. Pads `q` with an empty prefix the size of the cached portion,
    ///    runs `rope_3d` on the full `(t, h, w)` grid (with optional
    ///    ref-frame remap), strips the prefix back off `q`.
    /// 4. Runs attention `q (noise) @ k_full @ v_full`.
    ///
    /// `args.return_kv` is ignored on this path — the cache was populated
    /// by a separate `forward_with_cond(return_kv=true)` call.
    /// `args.mask_frame_range > 0` triggers the same front/maskref/back
    /// split as the non-cached path, mirroring
    /// `attention.py:240-265` (cached `forward_with_kv_cache`).
    pub fn forward_with_kv_cache(
        &self,
        x: &Tensor,
        grid_size: (usize, usize, usize),
        kv_cache: &(Tensor, Tensor),
        args: &AttnCondArgs,
    ) -> Result<Tensor> {
        let (out, _x_ref) = self.forward_with_kv_cache_impl(x, grid_size, kv_cache, args, None)?;
        Ok(out)
    }

    /// Multitalk-mode variant of [`Self::forward_with_kv_cache`].
    /// Returns `(out, x_ref_attn_map)` where the second element is `Some`
    /// only when `ref_target_masks` is provided.
    pub fn forward_with_kv_cache_multitalk(
        &self,
        x: &Tensor,
        grid_size: (usize, usize, usize),
        kv_cache: &(Tensor, Tensor),
        args: &AttnCondArgs,
        ref_target_masks: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.forward_with_kv_cache_impl(x, grid_size, kv_cache, args, ref_target_masks)
    }

    fn forward_with_kv_cache_impl(
        &self,
        x: &Tensor,
        grid_size: (usize, usize, usize),
        kv_cache: &(Tensor, Tensor),
        args: &AttnCondArgs,
        ref_target_masks: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (b, n_noise, c) = x.dims3()?;
        if c != self.dim {
            candle_core::bail!("x last dim {c} does not match attn dim {}", self.dim);
        }
        let (t, h, w) = grid_size;
        let s_per_frame = h * w;
        let expected_noise = (t - args.num_cond_latents) * s_per_frame;
        if n_noise != expected_noise {
            candle_core::bail!(
                "forward_with_kv_cache: x seq {n_noise} != (T-num_cond)*H*W = ({t}-{})*{s_per_frame} = {expected_noise}",
                args.num_cond_latents
            );
        }
        if args.num_cond_latents == 0 {
            candle_core::bail!("forward_with_kv_cache requires num_cond_latents > 0");
        }

        // 1. qkv projection from x only.
        let qkv = self.qkv.forward(x)?;
        let qkv = qkv.reshape((b, n_noise, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;
        let q = self.q_norm.forward(&q)?;
        let k = self.k_norm.forward(&k)?;

        // 2. Concat cache + new on the seq axis.
        let (k_cache, v_cache) = kv_cache;
        // k_cache is the cache contents, shape (B_cache, H, cache_seq, D) where
        // cache_seq == num_cond_latents * H * W from the populating call.
        // Python allows B_cache in [1, B] and repeats when needed (see
        // attention.py:229-232). We mirror that — the cache populate runs
        // on a single-batch cond_latents tensor while the denoise loop
        // doubles the batch for CFG.
        let (cb, ch, k_cache_seq, kd) = k_cache.dims4()?;
        if ch != self.num_heads || kd != self.head_dim {
            candle_core::bail!(
                "kv_cache head dims (H={ch}, D={kd}) don't match attn (H={}, D={})",
                self.num_heads, self.head_dim
            );
        }
        if cb != b && cb != 1 {
            candle_core::bail!(
                "kv_cache batch {cb} must equal B={b} or 1 (will broadcast)"
            );
        }
        let expected_cache_seq = args.num_cond_latents * s_per_frame;
        if k_cache_seq != expected_cache_seq {
            candle_core::bail!(
                "kv_cache seq {k_cache_seq} != num_cond_latents*H*W = {}*{s_per_frame} = {expected_cache_seq}",
                args.num_cond_latents
            );
        }
        let k_cache_b = if cb == 1 && b > 1 {
            k_cache
                .broadcast_as(&[b, self.num_heads, k_cache_seq, self.head_dim][..])?
                .contiguous()?
        } else {
            k_cache.clone()
        };
        let v_cache_b = if cb == 1 && b > 1 {
            v_cache
                .broadcast_as(&[b, self.num_heads, k_cache_seq, self.head_dim][..])?
                .contiguous()?
        } else {
            v_cache.clone()
        };
        let k_full = Tensor::cat(&[&k_cache_b, &k], 2)?.contiguous()?;
        let v_full = Tensor::cat(&[&v_cache_b, &v], 2)?.contiguous()?;

        // 3. Pad q with zeros along seq to length n_full = t*h*w, apply rope_3d
        //    on the full grid, strip back to (B, H, n_noise, D).
        let pad = Tensor::zeros(
            (b, self.num_heads, k_cache_seq, self.head_dim),
            q.dtype(),
            q.device(),
        )?;
        let q_padded = Tensor::cat(&[&pad, &q], 2)?.contiguous()?;

        let ref_arg = match (args.ref_img_index, args.num_ref_latents) {
            (Some(ri), nr) if nr > 0 => Some((ri, nr)),
            _ => None,
        };
        let (q_padded_rot, k_full_rot) = if ref_arg.is_some() {
            self.rope_3d.forward_with_ref(&q_padded, &k_full, grid_size, ref_arg)?
        } else {
            self.rope_3d.forward(&q_padded, &k_full, grid_size)?
        };
        let q_rot = q_padded_rot.narrow(2, k_cache_seq, n_noise)?.contiguous()?;

        // 4. Attention: q (noise only) attends to k_full / v_full (cond + noise),
        //    optionally split front/maskref/back when mask_frame_range>0.
        //    In the cached branch the noise-only T is the "num_noisy_frames"
        //    (Python attention.py:241 sets num_noisy_frames=N_t with N_t being
        //    the noise-only T passed in `shape`).
        let num_noisy_frames = t - args.num_cond_latents;
        let mask_range = compute_mask_range(
            args.mask_frame_range,
            args.ref_img_index,
            args.num_cond_latents,
            args.num_ref_latents,
            num_noisy_frames,
        );
        let out = if let Some((start_f, end_f)) = mask_range {
            let ref_thw = args.num_ref_latents * s_per_frame;
            let start_pos = start_f * s_per_frame;
            let end_pos = end_f * s_per_frame;
            let n_full = k_full_rot.dim(2)?;
            let k_non_ref = k_full_rot.narrow(2, ref_thw, n_full - ref_thw)?.contiguous()?;
            let v_non_ref = v_full.narrow(2, ref_thw, n_full - ref_thw)?.contiguous()?;
            let mut noise_parts: Vec<Tensor> = Vec::with_capacity(3);
            if start_pos > 0 {
                let q_front = q_rot.narrow(2, 0, start_pos)?.contiguous()?;
                let x_front = scaled_dot_product_attention(
                    &q_front, &k_full_rot, &v_full, self.head_dim,
                )?;
                noise_parts.push(x_front);
            }
            let q_mask = q_rot.narrow(2, start_pos, end_pos - start_pos)?.contiguous()?;
            let x_mask = scaled_dot_product_attention(
                &q_mask, &k_non_ref, &v_non_ref, self.head_dim,
            )?;
            noise_parts.push(x_mask);
            if end_pos < n_noise {
                let q_back = q_rot.narrow(2, end_pos, n_noise - end_pos)?.contiguous()?;
                let x_back = scaled_dot_product_attention(
                    &q_back, &k_full_rot, &v_full, self.head_dim,
                )?;
                noise_parts.push(x_back);
            }
            let refs: Vec<&Tensor> = noise_parts.iter().collect();
            Tensor::cat(&refs, 2)?
        } else {
            scaled_dot_product_attention(&q_rot, &k_full_rot, &v_full, self.head_dim)?
        };
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, n_noise, c))?;
        let out = self.proj.forward(&out)?;

        // Multitalk: compute x_ref_attn_map from the post-rope q (noise rows
        // only — q_rot is already noise-only here) and k_full_rot (full).
        // Mirrors `attention.py:272-276` (cached path).
        let x_ref_attn_map = if let Some(masks) = ref_target_masks {
            Some(get_attn_map_with_target(&q_rot, &k_full_rot, s_per_frame, masks)?)
        } else {
            None
        };

        Ok((out, x_ref_attn_map))
    }
}

/// Multitalk-mode cross-reference attention map.
///
/// Port of `tmp/LongCat-Video/longcat_video/audio_process/torch_utils.py:70`
/// (`get_attn_map_with_target`) plus its helper
/// `calculate_x_ref_attn_map` (line 33). Used by the avatar self-attention
/// path when a per-human `token_ref_target_masks` tensor is supplied.
///
/// Inputs (post-RoPE, dtype = caller's `x` dtype):
/// - `noise_q`: `(B, H, S_noise, D)` — query rows for the noise frames.
/// - `key`:     `(B, H, S_full,  D)` — full key sequence with the ref-frame
///   tokens occupying the leading `s_per_frame` positions.
/// - `s_per_frame`: tokens per latent frame (`N_h * N_w`).
/// - `ref_target_masks`: `(class_num, s_per_frame)` — binary {0,1} per-human
///   masks already flattened from `(class_num, N_h, N_w)`. The avatar DiT
///   prepares them via nearest-neighbor interpolation and `> 0` thresholding;
///   see `tmp/LongCat-Video/longcat_video/modules/avatar/longcat_video_dit_avatar.py:455-461`.
///
/// Output: `(B * class_num, S_noise)` in `noise_q`'s dtype.
///
/// The Python `split_num=2` parameter chunks heads to reduce peak memory;
/// the final result is the mean of per-head attention maps regardless of
/// partition. This port runs a single dense pass — algebraically equivalent
/// to Python's path when `num_heads % split_num == 0`. Upstream Python
/// doesn't actually assert divisibility; with a non-divisible head count
/// Python would silently drop the remainder heads. The shipped avatar
/// configs all use head counts divisible by 2, so the assumption holds in
/// practice.
pub fn get_attn_map_with_target(
    noise_q: &Tensor,
    key: &Tensor,
    s_per_frame: usize,
    ref_target_masks: &Tensor,
) -> Result<Tensor> {
    let (b_q, h_q, _s_noise, d_q) = noise_q.dims4()?;
    let (b_k, h_k, s_full, d_k) = key.dims4()?;
    if b_q != b_k || h_q != h_k || d_q != d_k {
        candle_core::bail!(
            "get_attn_map_with_target: noise_q dims {:?} / key dims {:?} mismatch",
            noise_q.dims(),
            key.dims()
        );
    }
    if s_per_frame == 0 || s_per_frame > s_full {
        candle_core::bail!(
            "get_attn_map_with_target: invalid s_per_frame={s_per_frame} vs S_full={s_full}"
        );
    }
    let mask_dims = ref_target_masks.dims();
    if mask_dims.len() != 2 || mask_dims[1] != s_per_frame {
        candle_core::bail!(
            "get_attn_map_with_target: masks shape {:?} != (class_num, {s_per_frame})",
            mask_dims
        );
    }
    let class_num = mask_dims[0];
    if class_num == 0 {
        candle_core::bail!("get_attn_map_with_target: class_num must be > 0");
    }

    let out_dtype = noise_q.dtype();
    let scale = 1.0 / (d_q as f64).sqrt();

    // ref_k = key[:, :, :s_per_frame, :] — first frame's keys.
    let ref_k = key.narrow(2, 0, s_per_frame)?.contiguous()?;

    // Upcast to F32 for the attention math (matches the project's SDPA).
    let q_f32 = (noise_q.to_dtype(DType::F32)? * scale)?;
    let k_f32 = ref_k.to_dtype(DType::F32)?;

    // attn = q @ k.T → (B, H, S_noise, s_per_frame)
    let k_t = k_f32.transpose(D::Minus2, D::Minus1)?.contiguous()?;
    let attn = q_f32.matmul(&k_t)?;
    // Softmax over the S_per_frame axis.
    let probs = candle_nn::ops::softmax_last_dim(&attn)?; // (B, H, S_noise, s_per_frame)

    let masks_f32 = ref_target_masks.to_dtype(DType::F32)?;

    let mut per_class: Vec<Tensor> = Vec::with_capacity(class_num);
    for c in 0..class_num {
        // mask: pick row c → (S_per_frame,) → (1,1,1,S_per_frame) for broadcast.
        let m = masks_f32
            .narrow(0, c, 1)?
            .squeeze(0)?
            .unsqueeze(0)?
            .unsqueeze(0)?
            .unsqueeze(0)?;
        let mask_sum = m.sum_all()?.to_scalar::<f32>()?;
        if mask_sum == 0.0 {
            candle_core::bail!(
                "get_attn_map_with_target: class {c} has an all-zero mask"
            );
        }
        // Weighted probabilities, sum over S_per_frame → (B, H, S_noise),
        // normalize by the mask's nonzero count, then mean over heads.
        let weighted = probs.broadcast_mul(&m)?;
        let summed = weighted.sum(D::Minus1)?; // (B, H, S_noise)
        let normalized = (summed / mask_sum as f64)?;
        // (B, H, S_n) → permute(0, 2, 1) → (B, S_n, H) → mean over heads.
        let per_b = normalized.permute([0, 2, 1])?.mean(D::Minus1)?; // (B, S_n)
        per_class.push(per_b);
    }
    let refs: Vec<&Tensor> = per_class.iter().collect();
    Tensor::cat(&refs, 0)?.to_dtype(out_dtype)
}

/// Compute the noise-frame range `[start, end)` that should attend only to
/// the non-reference K/V slots when `mask_frame_range > 0`. Mirrors
/// `attention.py:170-174` (non-cached) / `:241-246` (cached).
///
/// Returns `None` when the feature is disabled (`mask_frame_range == 0`,
/// no `ref_img_index`) or the computed range is invalid (negative start,
/// non-positive width, or beyond the noise tail).
fn compute_mask_range(
    mask_frame_range: usize,
    ref_img_index: Option<usize>,
    num_cond_latents: usize,
    num_ref_latents: usize,
    num_noisy_frames: usize,
) -> Option<(usize, usize)> {
    if mask_frame_range == 0 {
        return None;
    }
    let ri = ref_img_index? as i64;
    let m = mask_frame_range as i64;
    let nc = num_cond_latents as i64;
    let nr = num_ref_latents as i64;
    let start = ri - m - nc + nr;
    let end = ri + m - nc + nr + 1;
    if start >= 0 && end > start && end <= num_noisy_frames as i64 {
        Some((start as usize, end as usize))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarBuilder;
    use std::collections::HashMap;

    fn build_random_attention(dim: usize, num_heads: usize, dev: &Device) -> Attention {
        // Synthetic uniform weights so VarBuilder can resolve each tensor.
        // Magnitudes are picked to be small enough that fp32 softmax doesn't
        // saturate but non-trivial enough that the rope/branch differences
        // would show up.
        let head_dim = dim / num_heads;
        let mut map: HashMap<String, Tensor> = HashMap::new();
        let mut put = |name: &str, t: Tensor| {
            map.insert(name.to_string(), t);
        };

        // qkv: (3*dim, dim)
        let qkv_w = Tensor::randn(0f32, 0.1f32, (3 * dim, dim), dev).unwrap();
        let qkv_b = Tensor::zeros((3 * dim,), DType::F32, dev).unwrap();
        put("qkv.weight", qkv_w);
        put("qkv.bias", qkv_b);

        // proj: (dim, dim)
        let proj_w = Tensor::randn(0f32, 0.1f32, (dim, dim), dev).unwrap();
        let proj_b = Tensor::zeros((dim,), DType::F32, dev).unwrap();
        put("proj.weight", proj_w);
        put("proj.bias", proj_b);

        // q_norm / k_norm — RmsNormFp32 expects "weight" of (head_dim,)
        let qn = (Tensor::ones((head_dim,), DType::F32, dev).unwrap() * 1.05_f64).unwrap();
        let kn = (Tensor::ones((head_dim,), DType::F32, dev).unwrap() * 0.95_f64).unwrap();
        put("q_norm.weight", qn);
        put("k_norm.weight", kn);

        let vb = VarBuilder::from_tensors(map, DType::F32, dev);
        Attention::new(dim, num_heads, vb).expect("Attention::new")
    }

    #[test]
    fn forward_with_cond_default_matches_forward() {
        let dev = Device::Cpu;
        let attn = build_random_attention(16, 2, &dev);
        let grid = (2usize, 2usize, 2usize);
        let x = Tensor::randn(0f32, 0.5f32, (1, grid.0 * grid.1 * grid.2, 16), &dev).unwrap();
        let a = attn.forward(&x, grid).unwrap();
        let (b, kv) = attn
            .forward_with_cond(&x, grid, &AttnCondArgs::default())
            .unwrap();
        assert!(kv.is_none());
        let diff = (a - b).unwrap().abs().unwrap();
        let max = diff.max(0).unwrap().max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(max < 1e-5, "forward / forward_with_cond default drift: {max}");
    }

    #[test]
    fn forward_with_kv_cache_matches_full_forward_noise_portion() {
        // Self-consistency: running forward_with_cond on (cond+noise) with
        // return_kv=true and then forward_with_kv_cache on the noise slice
        // alone (with the cached cond K/V) should produce the same noise
        // output as the full call.
        let dev = Device::Cpu;
        let attn = build_random_attention(16, 2, &dev);
        // T=3, H=W=2 → seq=12. num_cond_latents=1 → cond_thw=4, noise_thw=8.
        let grid = (3usize, 2usize, 2usize);
        let s = grid.0 * grid.1 * grid.2;
        let x = Tensor::randn(0f32, 0.5f32, (1, s, 16), &dev).unwrap();
        let args = AttnCondArgs {
            num_cond_latents: 1,
            num_ref_latents: 0,
            ref_img_index: None,
            mask_frame_range: 0,
            return_kv: true,
        };
        let (out_full, kv) = attn.forward_with_cond(&x, grid, &args).unwrap();
        let (k_cache_full, v_cache_full) = kv.expect("kv cache");

        // Cache contains the FULL un-roped k/v (length s). For
        // forward_with_kv_cache we need only the cond portion (length cond_thw).
        let cond_thw = args.num_cond_latents * grid.1 * grid.2;
        let k_cache = k_cache_full.narrow(2, 0, cond_thw).unwrap().contiguous().unwrap();
        let v_cache = v_cache_full.narrow(2, 0, cond_thw).unwrap().contiguous().unwrap();

        // x_noise = the noise portion of x along the seq axis.
        let x_noise = x.narrow(1, cond_thw, s - cond_thw).unwrap().contiguous().unwrap();
        // forward_with_kv_cache args: same num_cond_latents — it's used to
        // compute the cache_seq length and the rope grid.
        let cached_args = AttnCondArgs {
            return_kv: false,
            ..args
        };
        let out_noise_cached = attn
            .forward_with_kv_cache(&x_noise, grid, &(k_cache, v_cache), &cached_args)
            .unwrap();

        // out_full noise portion
        let out_full_noise = out_full
            .narrow(1, cond_thw, s - cond_thw)
            .unwrap()
            .contiguous()
            .unwrap();
        let diff = (out_full_noise - out_noise_cached).unwrap().abs().unwrap();
        let max = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max < 1e-4,
            "full vs kv-cache noise output mismatch: max diff {max}"
        );
    }

    fn build_random_cross_attention(
        dim: usize,
        num_heads: usize,
        dev: &Device,
    ) -> MultiHeadCrossAttention {
        let head_dim = dim / num_heads;
        let mut map: HashMap<String, Tensor> = HashMap::new();
        let mut put = |name: &str, t: Tensor| {
            map.insert(name.to_string(), t);
        };
        let q_w = Tensor::randn(0f32, 0.1f32, (dim, dim), dev).unwrap();
        let q_b = Tensor::zeros((dim,), DType::F32, dev).unwrap();
        put("q_linear.weight", q_w);
        put("q_linear.bias", q_b);
        let kv_w = Tensor::randn(0f32, 0.1f32, (2 * dim, dim), dev).unwrap();
        let kv_b = Tensor::zeros((2 * dim,), DType::F32, dev).unwrap();
        put("kv_linear.weight", kv_w);
        put("kv_linear.bias", kv_b);
        let proj_w = Tensor::randn(0f32, 0.1f32, (dim, dim), dev).unwrap();
        let proj_b = Tensor::zeros((dim,), DType::F32, dev).unwrap();
        put("proj.weight", proj_w);
        put("proj.bias", proj_b);
        put(
            "q_norm.weight",
            Tensor::ones((head_dim,), DType::F32, dev).unwrap(),
        );
        put(
            "k_norm.weight",
            Tensor::ones((head_dim,), DType::F32, dev).unwrap(),
        );
        let vb = VarBuilder::from_tensors(map, DType::F32, dev);
        MultiHeadCrossAttention::new(dim, num_heads, vb).unwrap()
    }

    #[test]
    fn cross_attn_cond_skip_zeros_cond_and_matches_noise() {
        // num_cond_latents=1 with t_total=3, so cond_thw = 1 * (N/3) = N/3.
        // Output cond portion must be exactly zero; output noise portion must
        // equal forward() on x_noise alone.
        let dev = Device::Cpu;
        let attn = build_random_cross_attention(16, 2, &dev);
        let n_t = 3usize;
        let s_per_frame = 4usize;
        let n = n_t * s_per_frame;
        let x = Tensor::randn(0f32, 0.5f32, (1, n, 16), &dev).unwrap();
        let cond = Tensor::randn(0f32, 0.5f32, (1, 5, 16), &dev).unwrap();
        let out_skip = attn.forward_with_cond_skip(&x, &cond, 1, n_t).unwrap();
        assert_eq!(out_skip.dims(), &[1, n, 16]);

        // cond portion should be zero
        let cond_thw = s_per_frame;
        let cond_part = out_skip.narrow(1, 0, cond_thw).unwrap();
        let max_cond = cond_part
            .abs()
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max_cond < 1e-7, "cond portion not zero: {max_cond}");

        // noise portion should match dense forward on x_noise
        let x_noise = x.narrow(1, cond_thw, n - cond_thw).unwrap().contiguous().unwrap();
        let out_dense = attn.forward(&x_noise, &cond).unwrap();
        let noise_part = out_skip.narrow(1, cond_thw, n - cond_thw).unwrap();
        let diff = (noise_part - out_dense).unwrap().abs().unwrap();
        let max = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(max < 1e-5, "noise portion mismatch: {max}");
    }

    #[test]
    fn forward_with_kv_cache_mask_frame_range_matches_full_forward() {
        // Self-consistency: forward_with_cond(return_kv=true, mask=1) on the
        // full grid produces some "noise output". forward_with_kv_cache with
        // the cached cond K/V and mask=1 on the noise-only slice should
        // produce the same noise output, including the maskref rows that
        // skip ref attention.
        let dev = Device::Cpu;
        let attn = build_random_attention(16, 2, &dev);
        // T=7, H=W=2 → 28 seq, s_per_frame=4.
        // num_cond=2, num_ref=1, ref_img_index=3, mask=1 → maskref active
        // (start=1, end=4 → front=1f, maskref=3f, back=1f).
        let grid = (7usize, 2usize, 2usize);
        let s = grid.0 * grid.1 * grid.2;
        let x = Tensor::randn(0f32, 0.4f32, (1, s, 16), &dev).unwrap();
        let args = AttnCondArgs {
            num_cond_latents: 2,
            num_ref_latents: 1,
            ref_img_index: Some(3),
            mask_frame_range: 1,
            return_kv: true,
        };
        let (out_full, kv) = attn.forward_with_cond(&x, grid, &args).unwrap();
        let (k_cache_full, v_cache_full) = kv.expect("kv cache");

        let cond_thw = args.num_cond_latents * grid.1 * grid.2;
        let noise_thw = s - cond_thw;
        let k_cache = k_cache_full.narrow(2, 0, cond_thw).unwrap().contiguous().unwrap();
        let v_cache = v_cache_full.narrow(2, 0, cond_thw).unwrap().contiguous().unwrap();
        let x_noise = x.narrow(1, cond_thw, noise_thw).unwrap().contiguous().unwrap();

        let cached_args = AttnCondArgs {
            return_kv: false,
            ..args.clone()
        };
        let out_cached = attn
            .forward_with_kv_cache(&x_noise, grid, &(k_cache, v_cache), &cached_args)
            .unwrap();

        let out_full_noise = out_full
            .narrow(1, cond_thw, noise_thw)
            .unwrap()
            .contiguous()
            .unwrap();
        let diff = (out_full_noise - out_cached).unwrap().abs().unwrap();
        let max = diff
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max < 1e-4,
            "kv-cache + mask_frame_range output drift vs full forward: {max}"
        );
    }

    #[test]
    fn compute_mask_range_matches_python_formula() {
        // Python: start = ri - m - nc + nr; end = ri + m - nc + nr + 1.
        // Valid iff start>=0 && end>start && end<=num_noisy.
        // Case 1: ri=3, m=1, nc=2, nr=1, noisy=5 → start=1, end=4, valid.
        assert_eq!(
            super::compute_mask_range(1, Some(3), 2, 1, 5),
            Some((1, 4))
        );
        // Case 2: ri=2, m=1, nc=2, nr=1, noisy=3 → start=0, end=3, valid (whole noise window).
        assert_eq!(
            super::compute_mask_range(1, Some(2), 2, 1, 3),
            Some((0, 3))
        );
        // Case 3: mask_frame_range=0 → disabled regardless of indices.
        assert_eq!(super::compute_mask_range(0, Some(3), 2, 1, 5), None);
        // Case 4: end overshoots num_noisy → invalid.
        assert_eq!(super::compute_mask_range(2, Some(3), 2, 1, 4), None);
        // Case 5: ref_img_index=None → disabled.
        assert_eq!(super::compute_mask_range(1, None, 2, 1, 5), None);
        // Case 6: start would be negative → invalid.
        assert_eq!(super::compute_mask_range(3, Some(2), 2, 1, 5), None);
    }

    #[test]
    fn forward_with_cond_mask_frame_range_isolates_maskref_rows() {
        // Configuration where the mask range partitions noise into
        // front/maskref/back with all three non-empty:
        //   T=7, H=W=2 → seq=28, s_per_frame=4
        //   num_cond=2, num_ref=1, ref_img_index=3, mask=1
        //   noise_T=5, start=1, end=4 → front=1 frame, maskref=3 frames, back=1.
        let dev = Device::Cpu;
        let attn = build_random_attention(16, 2, &dev);
        let grid = (7usize, 2usize, 2usize);
        let s = grid.0 * grid.1 * grid.2;
        let x = Tensor::randn(0f32, 0.4f32, (1, s, 16), &dev).unwrap();
        let base = AttnCondArgs {
            num_cond_latents: 2,
            num_ref_latents: 1,
            ref_img_index: Some(3),
            mask_frame_range: 0,
            return_kv: false,
        };
        let masked = AttnCondArgs {
            mask_frame_range: 1,
            ..base.clone()
        };

        let (out_base, _) = attn.forward_with_cond(&x, grid, &base).unwrap();
        let (out_mask, _) = attn.forward_with_cond(&x, grid, &masked).unwrap();

        let s_pf = grid.1 * grid.2;
        let ref_thw = base.num_ref_latents * s_pf;
        let cond_thw = base.num_cond_latents * s_pf;
        let noise_thw = s - cond_thw;
        // start=1, end=4 → start_pos=4, end_pos=16 (within noise[0..20]).
        let start_pos = 1 * s_pf;
        let end_pos = 4 * s_pf;

        // Ref slot: positions [0..ref_thw) — base and masked must agree
        // (mask only changes noise attention to ref, ref→ref is unchanged).
        let max_diff = |a: &Tensor, b: &Tensor| -> f32 {
            let d = (a - b).unwrap().abs().unwrap();
            d.max(0).unwrap().max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap()
        };
        let ref_a = out_base.narrow(1, 0, ref_thw).unwrap();
        let ref_b = out_mask.narrow(1, 0, ref_thw).unwrap();
        assert!(max_diff(&ref_a, &ref_b) < 1e-5, "ref slot must be unaffected by mask");

        // Cond slot: positions [ref_thw..cond_thw) — also unchanged.
        let cond_a = out_base.narrow(1, ref_thw, cond_thw - ref_thw).unwrap();
        let cond_b = out_mask.narrow(1, ref_thw, cond_thw - ref_thw).unwrap();
        assert!(max_diff(&cond_a, &cond_b) < 1e-5, "cond slot must be unaffected by mask");

        // Front noise: [cond_thw..cond_thw+start_pos) — front attends to all
        // k/v in both cases, so identical.
        let front_a = out_base.narrow(1, cond_thw, start_pos).unwrap();
        let front_b = out_mask.narrow(1, cond_thw, start_pos).unwrap();
        assert!(max_diff(&front_a, &front_b) < 1e-5, "front noise unchanged");

        // Back noise: [cond_thw+end_pos..) — also unchanged.
        let back_start = cond_thw + end_pos;
        let back_len = noise_thw - end_pos;
        let back_a = out_base.narrow(1, back_start, back_len).unwrap();
        let back_b = out_mask.narrow(1, back_start, back_len).unwrap();
        assert!(max_diff(&back_a, &back_b) < 1e-5, "back noise unchanged");

        // Maskref: [cond_thw+start_pos..cond_thw+end_pos) — base attends
        // to ref; masked DOES NOT. So they must DIFFER.
        let mask_a = out_base
            .narrow(1, cond_thw + start_pos, end_pos - start_pos)
            .unwrap();
        let mask_b = out_mask
            .narrow(1, cond_thw + start_pos, end_pos - start_pos)
            .unwrap();
        let diff = max_diff(&mask_a, &mask_b);
        assert!(
            diff > 1e-4,
            "maskref rows should differ between mask=0 and mask=1 (got {diff})"
        );
    }

    #[test]
    fn forward_with_cond_num_cond_1_handles_cond_then_noise() {
        // Just ensure the num_cond_latents=1 branch runs and produces a
        // correctly-shaped output. The cond portion of the output should
        // ONLY depend on cond k/v — running with permuted noise should
        // leave the cond output rows unchanged.
        let dev = Device::Cpu;
        let attn = build_random_attention(16, 2, &dev);
        let grid = (3usize, 2usize, 2usize);
        let s = grid.0 * grid.1 * grid.2;
        let cond_thw = grid.1 * grid.2;

        let x_cond = Tensor::randn(0f32, 0.3f32, (1, cond_thw, 16), &dev).unwrap();
        let x_noise_a = Tensor::randn(0f32, 0.3f32, (1, s - cond_thw, 16), &dev).unwrap();
        let x_noise_b = Tensor::randn(0f32, 0.3f32, (1, s - cond_thw, 16), &dev).unwrap();

        let x_a = Tensor::cat(&[&x_cond, &x_noise_a], 1).unwrap();
        let x_b = Tensor::cat(&[&x_cond, &x_noise_b], 1).unwrap();
        let args = AttnCondArgs {
            num_cond_latents: 1,
            ..Default::default()
        };
        let (out_a, _) = attn.forward_with_cond(&x_a, grid, &args).unwrap();
        let (out_b, _) = attn.forward_with_cond(&x_b, grid, &args).unwrap();

        let cond_a = out_a.narrow(1, 0, cond_thw).unwrap();
        let cond_b = out_b.narrow(1, 0, cond_thw).unwrap();
        let diff = (cond_a - cond_b).unwrap().abs().unwrap();
        let max = diff.max(0).unwrap().max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(
            max < 1e-4,
            "cond output should not depend on noise — max diff {max}"
        );
    }

    #[test]
    fn get_attn_map_with_target_basic_shapes_and_math() {
        // Synthetic, hand-checkable case:
        //   B=1, H=2, S_full=8, S_noise=4, D=4, s_per_frame=4 (so S_full = 2 frames).
        //   class_num=2 with disjoint masks of width 2 each (sum=2).
        // The function should return shape (B*class_num=2, S_noise=4) in F32.
        let dev = Device::Cpu;
        let noise_q = Tensor::randn(0f32, 0.3f32, (1, 2, 4, 4), &dev).unwrap();
        let key = Tensor::randn(0f32, 0.3f32, (1, 2, 8, 4), &dev).unwrap();
        // mask 0: tokens [0, 1]; mask 1: tokens [2, 3]
        let masks = Tensor::from_slice(
            &[1f32, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            (2, 4),
            &dev,
        )
        .unwrap();

        let out = super::get_attn_map_with_target(&noise_q, &key, 4, &masks).unwrap();
        assert_eq!(out.dims(), &[2, 4]);

        // The two masks together cover all 4 tokens with disjoint support.
        // For each query row, softmax produces a probability distribution
        // that sums to 1 over the 4 ref-frame tokens. Mask 0 picks rows
        // {0,1} (with sum-norm /2); mask 1 picks {2,3} (with sum-norm /2).
        // So mask0_avg + mask1_avg = (p0+p1)/2 + (p2+p3)/2 = (sum p)/2 = 0.5
        // averaged over heads. Compute that across the noise rows and check.
        let row0 = out.narrow(0, 0, 1).unwrap().squeeze(0).unwrap();
        let row1 = out.narrow(0, 1, 1).unwrap().squeeze(0).unwrap();
        let summed = ((&row0 + &row1).unwrap()).to_vec1::<f32>().unwrap();
        for (i, v) in summed.iter().enumerate() {
            assert!(
                (v - 0.5).abs() < 1e-5,
                "row {i}: mask0+mask1 should equal 0.5, got {v}"
            );
        }
    }

    #[test]
    fn forward_with_cond_multitalk_returns_attn_map_with_correct_shape() {
        // The avatar Attention layer with num_cond_latents=2, masks of width
        // s_per_frame, two classes → x_ref_attn_map has shape
        // (B*class_num, noise_thw).
        let dev = Device::Cpu;
        let attn = build_random_attention(16, 2, &dev);
        let grid = (4usize, 2usize, 2usize); // T=4, H=W=2 → s_per_frame=4, N=16
        let s_per_frame = grid.1 * grid.2;
        let s = grid.0 * s_per_frame;
        let x = Tensor::randn(0f32, 0.3f32, (1, s, 16), &dev).unwrap();
        let args = AttnCondArgs {
            num_cond_latents: 2,
            num_ref_latents: 1,
            ref_img_index: Some(0),
            mask_frame_range: 0,
            return_kv: false,
        };
        // Two classes, each covering half the ref-frame tokens.
        let masks = Tensor::from_slice(
            &[1.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            (2, s_per_frame),
            &dev,
        )
        .unwrap();
        let (out, _kv, attn_map) = attn
            .forward_with_cond_multitalk(&x, grid, &args, Some(&masks))
            .unwrap();
        assert_eq!(out.dims(), &[1, s, 16]);
        let map = attn_map.expect("multitalk map");
        let noise_thw = s - args.num_cond_latents * s_per_frame;
        assert_eq!(map.dims(), &[2, noise_thw]);
    }

    #[test]
    fn forward_with_kv_cache_multitalk_attn_map_matches_full_path() {
        // The multitalk x_ref_attn_map computed from the cached path
        // (noise-only forward + cached cond K/V) must match the one from
        // the full forward_with_cond_multitalk. Both compute it from the
        // post-rope q[:, noise_rows] and the full k.
        let dev = Device::Cpu;
        let attn = build_random_attention(16, 2, &dev);
        let grid = (4usize, 2usize, 2usize);
        let s_per_frame = grid.1 * grid.2;
        let s = grid.0 * s_per_frame;
        let x = Tensor::randn(0f32, 0.3f32, (1, s, 16), &dev).unwrap();
        let args = AttnCondArgs {
            num_cond_latents: 1,
            num_ref_latents: 0,
            ref_img_index: None,
            mask_frame_range: 0,
            return_kv: true,
        };
        let masks = Tensor::from_slice(
            &[1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            (2, s_per_frame),
            &dev,
        )
        .unwrap();
        // Full forward — capture cache + attn map.
        let (_, kv, attn_map_full) = attn
            .forward_with_cond_multitalk(&x, grid, &args, Some(&masks))
            .unwrap();
        let (k_full_cache, v_full_cache) = kv.expect("kv cache");
        let cond_thw = args.num_cond_latents * s_per_frame;
        let k_cache = k_full_cache.narrow(2, 0, cond_thw).unwrap().contiguous().unwrap();
        let v_cache = v_full_cache.narrow(2, 0, cond_thw).unwrap().contiguous().unwrap();
        let x_noise = x.narrow(1, cond_thw, s - cond_thw).unwrap().contiguous().unwrap();

        let cached_args = AttnCondArgs {
            return_kv: false,
            ..args
        };
        let (_, attn_map_cached) = attn
            .forward_with_kv_cache_multitalk(
                &x_noise,
                grid,
                &(k_cache, v_cache),
                &cached_args,
                Some(&masks),
            )
            .unwrap();

        let a = attn_map_full.expect("full path attn map");
        let b = attn_map_cached.expect("cached path attn map");
        let diff = (a - b).unwrap().abs().unwrap();
        let max = diff.max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(
            max < 1e-4,
            "multitalk attn map mismatch between full and cached paths: {max}"
        );
    }

    #[test]
    fn get_attn_map_with_target_zero_mask_errors() {
        let dev = Device::Cpu;
        let noise_q = Tensor::randn(0f32, 0.3f32, (1, 2, 4, 4), &dev).unwrap();
        let key = Tensor::randn(0f32, 0.3f32, (1, 2, 8, 4), &dev).unwrap();
        let masks = Tensor::zeros((1, 4), DType::F32, &dev).unwrap();
        let err = super::get_attn_map_with_target(&noise_q, &key, 4, &masks);
        assert!(err.is_err());
    }
}

/// Conditioning arguments for [`Attention::forward_with_cond`] and
/// [`Attention::forward_with_kv_cache`]. Mirrors the subset of upstream
/// `attention.py` arguments needed for the avatar-1.5 long-video path
/// (everything except `ref_target_masks`, which is an explicit
/// multitalk follow-up).
#[derive(Debug, Clone, Default)]
pub struct AttnCondArgs {
    /// Number of leading frames in the latent volume that are
    /// conditioning (ref + cond_videos). The remaining `T - num_cond_latents`
    /// frames are noise.
    pub num_cond_latents: usize,
    /// How many of the leading `num_cond_latents` frames are reference
    /// frames (anchored to `ref_img_index` in the RoPE temporal axis).
    /// Typically 0 or 1.
    pub num_ref_latents: usize,
    /// Temporal index assigned to the reference frame in the RoPE
    /// remapping. Required when `num_ref_latents > 0`.
    pub ref_img_index: Option<usize>,
    /// When > 0, noise frames within
    /// `[ref_img_index ± mask_frame_range]` (after remapping into the
    /// noise-only temporal axis) skip attention to the reference frame
    /// — preventing repeated actions when the noise window is temporally
    /// close to the ref. Mirrors Python `attention.py:170-189` (non-cached)
    /// and `:241-265` (cached). Only the `num_cond_latents > 1` branch
    /// honors it.
    pub mask_frame_range: usize,
    /// When true, [`Attention::forward_with_cond`] returns the cached
    /// (k, v) — taken after q/k norm but before RoPE-3D.
    pub return_kv: bool,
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
    ///
    /// **Scope note:** assumes uniform conditioning length per batch
    /// element. The Python pipeline supports variable-length conditioning
    /// (flattens to `(1, sum_M, C)` and passes per-sample `kv_seqlen` for
    /// varlen attention with implicit masking of padded positions). If
    /// `cond` here contains padding tokens, those tokens will participate
    /// in attention rather than being masked out. For padded inputs,
    /// either trim per-batch beforehand or extend this with an explicit
    /// attention mask.
    pub fn forward(&self, x: &Tensor, cond: &Tensor) -> Result<Tensor> {
        self.forward_with_cond_skip(x, cond, 0, 0)
    }

    /// Variant of [`Self::forward`] that skips the leading
    /// `num_cond_latents * H * W` query tokens (anchored / conditioning
    /// frames). Mirrors `attention.py:255-276`
    /// (`MultiHeadCrossAttention.forward(num_cond_latents=..., shape=...)`):
    /// the cond portion of the output is zero-padded, only the noise
    /// portion is actually cross-attended to `cond`.
    ///
    /// `t_total` is the temporal extent of the latent grid (so
    /// `num_cond_thw = num_cond_latents * (N / t_total)`). Pass
    /// `num_cond_latents=0` to disable the skip (standard cross-attn).
    pub fn forward_with_cond_skip(
        &self,
        x: &Tensor,
        cond: &Tensor,
        num_cond_latents: usize,
        t_total: usize,
    ) -> Result<Tensor> {
        let (b, n, c) = x.dims3()?;
        if num_cond_latents == 0 {
            return self.forward_dense(x, cond, b, n, c);
        }
        if t_total == 0 {
            candle_core::bail!(
                "MultiHeadCrossAttention: t_total must be > 0 when num_cond_latents > 0"
            );
        }
        if n % t_total != 0 {
            candle_core::bail!(
                "MultiHeadCrossAttention: N={n} not divisible by t_total={t_total}"
            );
        }
        let s_per_frame = n / t_total;
        let cond_thw = num_cond_latents * s_per_frame;
        if cond_thw > n {
            candle_core::bail!(
                "MultiHeadCrossAttention: cond_thw {cond_thw} > N {n}"
            );
        }
        let noise_n = n - cond_thw;
        if noise_n == 0 {
            // No noise to process → output is all zeros.
            return Tensor::zeros((b, n, c), x.dtype(), x.device());
        }
        let x_noise = x.narrow(1, cond_thw, noise_n)?.contiguous()?;
        let out_noise = self.forward_dense(&x_noise, cond, b, noise_n, c)?;
        let pad = Tensor::zeros((b, cond_thw, c), out_noise.dtype(), out_noise.device())?;
        Tensor::cat(&[&pad, &out_noise], 1)
    }

    fn forward_dense(
        &self,
        x: &Tensor,
        cond: &Tensor,
        b: usize,
        n: usize,
        c: usize,
    ) -> Result<Tensor> {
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
            .transpose(1, 2)?;
        // kv: (B, M, 2C) → (B, M, 2, H, D) → split → each (B, M, H, D) → (B, H, M, D)
        let kv = self
            .kv_linear
            .forward(cond)?
            .reshape((b, m, 2, self.num_heads, self.head_dim))?;
        let k = kv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = kv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;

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

/// Dense, **fp32-internal** scaled dot-product attention.
///
/// `q`: (B, H, N, D), `k`: (B, H, M, D), `v`: (B, H, M, D). Returns (B, H, N, D)
/// in the input dtype.
///
/// The fp32 upcast is intentional — it matches the upstream Python path
/// (which normalizes q/k in fp32 via RMSNorm and runs softmax in fp32 on
/// every supported attention backend), and avoids backend-dependent
/// softmax instability on reduced-precision inputs. This is the project's
/// "safe default SDPA", not a generic dtype-preserving helper; callers
/// who specifically want bf16/fp16 softmax should implement it separately.
pub fn scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    head_dim: usize,
) -> Result<Tensor> {
    let orig = q.dtype();
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let k = k.to_dtype(DType::F32)?.contiguous()?;
    let v = v.to_dtype(DType::F32)?.contiguous()?;
    let scale = 1.0 / (head_dim as f64).sqrt();
    // (B,H,N,D) @ (B,H,D,M) → (B,H,N,M)
    let scores = q.matmul(&k.transpose(D::Minus2, D::Minus1)?.contiguous()?)?;
    let scores = (scores * scale)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    let out = probs.matmul(&v)?;
    out.to_dtype(orig)
}
