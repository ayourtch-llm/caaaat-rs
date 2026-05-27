//! Avatar attention layers — port of `longcat_video/modules/avatar/attention.py`.
//!
//! The avatar DiT adds one new attention class on top of the base DiT:
//!   - [`SingleStreamAttention`]: audio cross-attention. Each frame in the
//!     latent stream attends to that frame's audio context tokens.
//!
//! Scope (initial commit):
//!   - Text-to-video path only (`num_cond_latents == 0`).
//!   - No multitalk: `x_ref_attn_map=None`, `human_num=None` → the 1D RoPE
//!     positional-bias path is skipped. The `rope_1d` field is constructed
//!     so the checkpoint loads cleanly, but unused on this forward path.
//!   - Block-sparse attention, Ulysses CP, flash kernels — all out of scope.
//!     The dense fp32 SDPA in `super::super::attention` is the universal
//!     fallback (matches the upstream xformers/flash math up to softmax
//!     precision, which is fp32 on every supported backend).
//!
//! Adding the multitalk / num_cond_latents>0 branches later is purely
//! additive: the q/k 1D-RoPE pass is gated, and the noise/cond split is a
//! tensor narrow + concat — no architectural rework required.

use candle_core::{DType, Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear, linear_no_bias};

use super::rope_3d::RotaryPositionalEmbedding1D;
use crate::modules::attention::scaled_dot_product_attention;
use crate::modules::blocks::RmsNormFp32;

/// Audio cross-attention block: latent video tokens query an audio context
/// per frame. The Python original treats the temporal axis as part of the
/// batch (`rearrange("B (N_t S) C -> (B N_t) S C", N_t=N_t)`), runs dense
/// attention with `cond` (the per-frame audio tokens), then re-folds.
#[derive(Debug, Clone)]
pub struct SingleStreamAttention {
    pub dim: usize,
    pub encoder_hidden_states_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    q_linear: Linear,
    /// `q_norm` / `k_norm` are RMSNorm_FP32 over the head dim. Constructed
    /// unconditionally — `qk_norm=False` is configured upstream but the
    /// avatar checkpoint always uses True.
    q_norm: RmsNormFp32,
    k_norm: RmsNormFp32,
    kv_linear: Linear,
    proj: Linear,
    /// Multitalk-mode 1D rotary embedding applied per-token to q and
    /// audio-encoder k when [`Self::forward_with_cond_skip_multitalk`] is
    /// called with `x_ref_attn_map = Some`.
    rope_1d: RotaryPositionalEmbedding1D,
    /// Multitalk class-range params (from the avatar config). Derived
    /// rope position ranges (rope_h1, rope_h2, rope_bak) are stored
    /// alongside so the forward path doesn't recompute them per call.
    #[allow(dead_code)]
    class_range: usize,
    #[allow(dead_code)]
    class_interval: usize,
    /// First-human rope position range `(rope_h1[0], rope_h1[1])`.
    /// Matches Python `attention.py:324` (`(0, class_interval)`).
    rope_h1: (usize, usize),
    /// Second-human rope position range
    /// `(class_range - class_interval, class_range)`. Matches Python `:325`.
    rope_h2: (usize, usize),
    /// Background rope position. Matches Python `:326`
    /// (`int(class_range // 2)`).
    rope_bak: usize,
}

impl SingleStreamAttention {
    pub fn new(
        dim: usize,
        encoder_hidden_states_dim: usize,
        num_heads: usize,
        qkv_bias: bool,
        qk_norm: bool,
        class_range: usize,
        class_interval: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        if dim % num_heads != 0 {
            candle_core::bail!(
                "SingleStreamAttention: dim {dim} not divisible by num_heads {num_heads}"
            );
        }
        if !qk_norm {
            // The avatar checkpoint always sets qk_norm=True; we don't carry
            // the Identity-norm code path. If a future config flips this,
            // the right move is to make the field `Option<RmsNormFp32>`.
            candle_core::bail!(
                "SingleStreamAttention: qk_norm=False not supported yet (checkpoint uses True)"
            );
        }
        let head_dim = dim / num_heads;

        let q_linear = if qkv_bias {
            linear(dim, dim, vb.pp("q_linear"))?
        } else {
            linear_no_bias(dim, dim, vb.pp("q_linear"))?
        };
        let kv_linear = if qkv_bias {
            linear(encoder_hidden_states_dim, dim * 2, vb.pp("kv_linear"))?
        } else {
            linear_no_bias(encoder_hidden_states_dim, dim * 2, vb.pp("kv_linear"))?
        };

        if class_interval > class_range {
            candle_core::bail!(
                "SingleStreamAttention: class_interval {class_interval} > class_range {class_range}"
            );
        }
        let rope_h1 = (0usize, class_interval);
        let rope_h2 = (class_range - class_interval, class_range);
        let rope_bak = class_range / 2;

        Ok(Self {
            dim,
            encoder_hidden_states_dim,
            num_heads,
            head_dim,
            q_linear,
            // RMSNorm uses `weight` key in the upstream state dict.
            q_norm: RmsNormFp32::new(head_dim, 1e-6, vb.pp("q_norm"))?,
            k_norm: RmsNormFp32::new(head_dim, 1e-6, vb.pp("k_norm"))?,
            kv_linear,
            proj: linear(dim, dim, vb.pp("proj"))?,
            rope_1d: RotaryPositionalEmbedding1D::new(head_dim)?,
            class_range,
            class_interval,
            rope_h1,
            rope_h2,
            rope_bak,
        })
    }

    /// Text-to-video cross-attn forward.
    ///
    /// `x`: `(B, N, C)` with `N = N_t * S` (S = H_lat * W_lat tokens per frame).
    /// `cond`: `(B*N_t, M, C_a)` — audio tokens, already per-frame batched.
    /// `n_t`: temporal extent of the latent grid (used to fold/unfold the
    /// frame axis).
    ///
    /// Returns the cross-attn output as `(B, N, C)` in `x`'s dtype.
    pub fn forward_t2v(&self, x: &Tensor, cond: &Tensor, n_t: usize) -> Result<Tensor> {
        self.forward_with_cond_skip(x, cond, n_t, 0)
            .map(|(_, noise)| noise)
    }

    /// Multitalk-mode audio cross-attention. Mirrors
    /// `tmp/LongCat-Video/longcat_video/modules/avatar/attention.py:442-467`
    /// when `x_ref_attn_map` is Some.
    ///
    /// `x_ref_attn_map`: `(class_num, S_noise)` from
    /// [`crate::modules::attention::get_attn_map_with_target`]. Drives the
    /// per-token rope_1d positions on q (so each noise token gets pushed
    /// into the rope position range belonging to the human it most attends
    /// to in the reference frame) and the per-token positions on the audio
    /// encoder k.
    ///
    /// `human_num`: how many speakers are present. `Some(2)` (or `None` —
    /// treated as 2) splits each frame's `M` audio tokens in half;
    /// `Some(n>2)` splits into `n` equal chunks with the trailing chunk
    /// treated as background.
    ///
    /// When `x_ref_attn_map` is None this is equivalent to
    /// [`Self::forward_with_cond_skip`].
    pub fn forward_with_cond_skip_multitalk(
        &self,
        x: &Tensor,
        cond: &Tensor,
        n_t: usize,
        num_cond_latents: usize,
        x_ref_attn_map: Option<&Tensor>,
        human_num: Option<usize>,
    ) -> Result<(Option<Tensor>, Tensor)> {
        let (b, n, c) = x.dims3()?;
        if num_cond_latents == 0 {
            let out = self.process_cross_attn_impl(
                x, cond, n_t, b, n, c, x_ref_attn_map, human_num,
            )?;
            return Ok((None, out));
        }
        if num_cond_latents >= n_t {
            candle_core::bail!(
                "SingleStreamAttention: num_cond_latents {num_cond_latents} >= n_t {n_t}"
            );
        }
        if n % n_t != 0 {
            candle_core::bail!(
                "SingleStreamAttention: N={n} not divisible by n_t={n_t}"
            );
        }
        let s_per_frame = n / n_t;
        let cond_thw = num_cond_latents * s_per_frame;
        let noise_n = n - cond_thw;
        let noise_n_t = n_t - num_cond_latents;

        let x_noise = x.narrow(1, cond_thw, noise_n)?.contiguous()?;

        let (b_cond_full, m, c_cond) = cond.dims3()?;
        if b_cond_full != b * n_t {
            candle_core::bail!(
                "SingleStreamAttention cond batch {b_cond_full} != B*N_t = {}*{} = {}",
                b, n_t, b * n_t
            );
        }
        let cond_4d = cond.reshape((b, n_t, m, c_cond))?;
        let cond_noise = cond_4d
            .narrow(1, num_cond_latents, noise_n_t)?
            .contiguous()?
            .reshape((b * noise_n_t, m, c_cond))?;

        let out_noise = self.process_cross_attn_impl(
            &x_noise,
            &cond_noise,
            noise_n_t,
            b,
            noise_n,
            c,
            x_ref_attn_map,
            human_num,
        )?;
        let out_cond = Tensor::zeros((b, cond_thw, c), out_noise.dtype(), out_noise.device())?;
        Ok((Some(out_cond), out_noise))
    }

    /// Avatar-aware audio cross-attn forward. Mirrors
    /// `tmp/LongCat-Video/longcat_video/modules/avatar/attention.py:442-467`
    /// (`SingleStreamAttention.forward(x, cond, shape, num_cond_latents,
    /// ...)`).
    ///
    /// Two cases:
    /// - `num_cond_latents == 0`: standard text-to-video path. Returns
    ///   `(None, output)` where `output` has shape `(B, N, C)`.
    /// - `num_cond_latents > 0`: cond frames are skipped: slice `x` to its
    ///   noise portion `(B, N_noise, C)`, slice the per-frame audio `cond`
    ///   to drop the cond-frame entries, run cross-attn on noise only.
    ///   Returns `(Some(zeros (B, N_cond, C)), output_noise (B, N_noise, C))`.
    ///   The caller concatenates if needed.
    ///
    /// `n_t` is the full latent temporal extent (including cond frames).
    /// This matches the Python `shape[0]` argument.
    pub fn forward_with_cond_skip(
        &self,
        x: &Tensor,
        cond: &Tensor,
        n_t: usize,
        num_cond_latents: usize,
    ) -> Result<(Option<Tensor>, Tensor)> {
        self.forward_with_cond_skip_multitalk(x, cond, n_t, num_cond_latents, None, None)
    }

    fn process_cross_attn_impl(
        &self,
        x: &Tensor,
        cond: &Tensor,
        n_t: usize,
        b: usize,
        n: usize,
        c: usize,
        x_ref_attn_map: Option<&Tensor>,
        human_num: Option<usize>,
    ) -> Result<Tensor> {
        if c != self.dim {
            candle_core::bail!(
                "SingleStreamAttention: x last dim {c} != dim {}",
                self.dim
            );
        }
        if n % n_t != 0 {
            candle_core::bail!(
                "SingleStreamAttention: N={n} not divisible by N_t={n_t}"
            );
        }
        let s = n / n_t;
        let (b_cond, m, c_cond) = cond.dims3()?;
        if c_cond != self.encoder_hidden_states_dim {
            candle_core::bail!(
                "SingleStreamAttention: cond last dim {c_cond} != encoder_dim {}",
                self.encoder_hidden_states_dim
            );
        }
        if b_cond != b * n_t {
            candle_core::bail!(
                "SingleStreamAttention: cond batch {b_cond} != B*N_t = {}*{} = {}",
                b, n_t, b * n_t
            );
        }

        // x: (B, N_t*S, C) → (B*N_t, S, C). After this point the temporal
        // axis is folded into batch, so the rest of the function works on
        // (B', S, C) with B' = B*N_t.
        let b_prime = b * n_t;
        let x_folded = x.reshape((b_prime, s, c))?;

        // Q from x: (B', S, C) → (B', S, H, D) → (B', H, S, D)
        let q = self
            .q_linear
            .forward(&x_folded)?
            .reshape((b_prime, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let mut q = self.q_norm.forward(&q)?;

        // Multitalk-mode rope_1d on q: per-token positions derived from
        // x_ref_attn_map. Mirrors `attention.py:343-362`. The positions are
        // computed in the unfolded (B, H, N_t*S, D) layout so each frame's
        // tokens carry their own person-aware offset.
        if let Some(attn_map) = x_ref_attn_map {
            let normalized_pos = self.compute_q_normalized_pos(attn_map)?;
            // (B*N_t, H, S, D) -> (B, H, N_t*S, D)
            let q_unfolded = q
                .reshape((b, n_t, self.num_heads, s, self.head_dim))?
                .transpose(1, 2)? // (B, H, N_t, S, D)
                .contiguous()?
                .reshape((b, self.num_heads, n_t * s, self.head_dim))?;
            let q_roped = self.rope_1d.forward(&q_unfolded, &normalized_pos)?;
            // back to (B*N_t, H, S, D)
            q = q_roped
                .reshape((b, self.num_heads, n_t, s, self.head_dim))?
                .transpose(1, 2)? // (B, N_t, H, S, D)
                .contiguous()?
                .reshape((b_prime, self.num_heads, s, self.head_dim))?;
        }

        // KV from cond: (B', M, 2C) → (B', M, 2, H, D); split; each (B', H, M, D).
        let kv = self
            .kv_linear
            .forward(cond)?
            .reshape((b_prime, m, 2, self.num_heads, self.head_dim))?;
        let k = kv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = kv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let mut k = self.k_norm.forward(&k)?;

        // Multitalk-mode rope_1d on encoder_k: per-audio-token positions
        // tagged with which human each token belongs to. Mirrors
        // `attention.py:374-391`.
        if let Some(attn_map) = x_ref_attn_map {
            // Python `attention.py:380` keys `background_pos` off
            // `x_ref_attn_map.shape[0]` (= class_num), not `human_num`.
            // Pass it down so the >3-class case matches upstream.
            let class_num = attn_map.dim(0)?;
            let encoder_pos = self.compute_encoder_pos(m, n_t, human_num, class_num, k.device())?;
            let k_unfolded = k
                .reshape((b, n_t, self.num_heads, m, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, self.num_heads, n_t * m, self.head_dim))?;
            let k_roped = self.rope_1d.forward(&k_unfolded, &encoder_pos)?;
            k = k_roped
                .reshape((b, self.num_heads, n_t, m, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b_prime, self.num_heads, m, self.head_dim))?;
        }

        let out = scaled_dot_product_attention(&q, &k, &v, self.head_dim)?;

        // (B', H, S, D) → (B', S, H, D) → (B', S, C) → proj → (B', S, C)
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b_prime, s, c))?;
        let out = self.proj.forward(&out)?;

        // Unfold back: (B*N_t, S, C) → (B, N_t*S, C).
        out.reshape((b, n_t * s, c))
    }

    /// Compute the per-token normalized rope_1d position vector for the
    /// query path. Mirrors `attention.py:343-359`. Returns a rank-1 tensor
    /// of length `S_noise = x_ref_attn_map.shape[1]` in `x_ref_attn_map`'s
    /// dtype.
    fn compute_q_normalized_pos(&self, x_ref_attn_map: &Tensor) -> Result<Tensor> {
        let dims = x_ref_attn_map.dims();
        if dims.len() != 2 || dims[0] == 0 {
            candle_core::bail!(
                "x_ref_attn_map must be rank-2 with class_num>0, got {:?}",
                dims
            );
        }
        let class_num = dims[0];
        let s_noise = dims[1];

        // class_num == 1 isn't a supported multitalk mode (would degenerate
        // the rope_1d ranges) — guard explicitly.
        if class_num < 2 {
            candle_core::bail!(
                "multitalk audio routing requires class_num >= 2, got {class_num}"
            );
        }

        let map_f32 = x_ref_attn_map.to_dtype(DType::F32)?;
        let class_max = map_f32.max(1)?; // (class_num,)
        let class_min = map_f32.min(1)?; // (class_num,)
        let class_max_v = class_max.to_vec1::<f32>()?;
        let class_min_v = class_min.to_vec1::<f32>()?;

        // Python:
        //   human1_max = max_min_values[0, :, 0].max();
        //   human1_min = max_min_values[0, :, 1].min();
        // With B=1 these reduce to class_max_v[0] / class_min_v[0].
        let h1_max = class_max_v[0];
        let h1_min = class_min_v[0];
        let h2_max = class_max_v[1];
        let h2_min = class_min_v[1];

        let rope_h1_lo = self.rope_h1.0 as f32;
        let rope_h1_hi = self.rope_h1.1 as f32;
        let rope_h2_lo = self.rope_h2.0 as f32;
        let rope_h2_hi = self.rope_h2.1 as f32;
        let background_pos = if class_num <= 3 {
            self.rope_bak as f32
        } else {
            100.0
        };

        // map_f32[0]: (S_noise,) — class-0 attention map.
        let row0 = map_f32.narrow(0, 0, 1)?.squeeze(0)?;
        let row1 = map_f32.narrow(0, 1, 1)?.squeeze(0)?;

        let human1 = normalize_and_scale(&row0, h1_min, h1_max, rope_h1_lo, rope_h1_hi)?;
        let human2 = normalize_and_scale(&row1, h2_min, h2_max, rope_h2_lo, rope_h2_hi)?;

        let back = Tensor::full(background_pos, (s_noise,), x_ref_attn_map.device())?
            .to_dtype(DType::F32)?;

        // argmax over class axis → (S_noise,), then clamp to {0,1,2} so
        // class >= 2 (extra humans) gets routed to the background slot.
        let argmax = map_f32.argmax(0)?; // (S_noise,) u32
        let argmax_v: Vec<u32> = argmax.to_vec1::<u32>()?;

        let h1_v: Vec<f32> = human1.to_vec1::<f32>()?;
        let h2_v: Vec<f32> = human2.to_vec1::<f32>()?;
        let back_v: Vec<f32> = back.to_vec1::<f32>()?;
        let mut pos: Vec<f32> = Vec::with_capacity(s_noise);
        for (i, &idx_u32) in argmax_v.iter().enumerate() {
            let idx = idx_u32 as usize;
            let clipped = idx.min(2);
            pos.push(match clipped {
                0 => h1_v[i],
                1 => h2_v[i],
                _ => back_v[i],
            });
        }
        Tensor::from_vec(pos, &[s_noise], x_ref_attn_map.device())
    }

    /// Compute the per-token rope_1d position vector for the audio encoder
    /// k. Mirrors `attention.py:376-388`. Returns a rank-1 tensor of length
    /// `N_t * M_audio`.
    ///
    /// `class_num` is `x_ref_attn_map.shape[0]` from the caller and drives
    /// the background-position selection (`rope_bak` when `class_num <= 3`,
    /// `100` otherwise) — Python uses this rather than `human_num` per
    /// `attention.py:380`. In the typical case one mask per human these
    /// are the same value; the `class_num > 3 && human_num <= 3` edge
    /// case matters only if a caller surfaces more masks than speakers.
    fn compute_encoder_pos(
        &self,
        m: usize,
        n_t: usize,
        human_num: Option<usize>,
        class_num: usize,
        device: &candle_core::Device,
    ) -> Result<Tensor> {
        let human1_pos = (self.rope_h1.0 as f32 + self.rope_h1.1 as f32) / 2.0;
        let human2_pos = (self.rope_h2.0 as f32 + self.rope_h2.1 as f32) / 2.0;
        let background_pos = if class_num <= 3 {
            self.rope_bak as f32
        } else {
            100.0
        };

        let mut per_frame = vec![0f32; m];
        match human_num {
            Some(hn) if hn > 2 => {
                let tokens_per_human = m / hn;
                for i in 0..tokens_per_human {
                    per_frame[i] = human1_pos;
                }
                for i in tokens_per_human..2 * tokens_per_human {
                    per_frame[i] = human2_pos;
                }
                for i in 2 * tokens_per_human..m {
                    per_frame[i] = background_pos;
                }
            }
            _ => {
                // Default 2-speaker split (also taken when human_num == 2,
                // matching Python attention.py:386-387).
                let half = m / 2;
                for i in 0..half {
                    per_frame[i] = human1_pos;
                }
                for i in half..m {
                    per_frame[i] = human2_pos;
                }
            }
        }

        let mut tiled: Vec<f32> = Vec::with_capacity(n_t * m);
        for _ in 0..n_t {
            tiled.extend_from_slice(&per_frame);
        }
        Tensor::from_vec(tiled, &[n_t * m], device)
    }
}

/// Min-max rescaling helper. Mirrors
/// `tmp/LongCat-Video/longcat_video/modules/avatar/attention.py:17-22`
/// (`normalize_and_scale`).
fn normalize_and_scale(
    column: &Tensor,
    source_min: f32,
    source_max: f32,
    target_min: f32,
    target_max: f32,
) -> Result<Tensor> {
    let epsilon = 1e-8f32;
    let denom = (source_max - source_min + epsilon) as f64;
    let normalized = ((column - source_min as f64)? / denom)?;
    let scaled = (normalized * (target_max - target_min) as f64)?;
    scaled + target_min as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use candle_nn::VarBuilder;
    use std::collections::HashMap;

    fn build_random_single_stream(
        dim: usize,
        encoder_dim: usize,
        num_heads: usize,
        dev: &Device,
    ) -> SingleStreamAttention {
        let head_dim = dim / num_heads;
        let mut map: HashMap<String, Tensor> = HashMap::new();
        let mut put = |name: &str, t: Tensor| {
            map.insert(name.to_string(), t);
        };

        put(
            "q_linear.weight",
            Tensor::randn(0f32, 0.1f32, (dim, dim), dev).unwrap(),
        );
        put("q_linear.bias", Tensor::zeros((dim,), DType::F32, dev).unwrap());
        put(
            "kv_linear.weight",
            Tensor::randn(0f32, 0.1f32, (dim * 2, encoder_dim), dev).unwrap(),
        );
        put(
            "kv_linear.bias",
            Tensor::zeros((dim * 2,), DType::F32, dev).unwrap(),
        );
        put(
            "proj.weight",
            Tensor::randn(0f32, 0.1f32, (dim, dim), dev).unwrap(),
        );
        put("proj.bias", Tensor::zeros((dim,), DType::F32, dev).unwrap());
        put(
            "q_norm.weight",
            Tensor::ones((head_dim,), DType::F32, dev).unwrap(),
        );
        put(
            "k_norm.weight",
            Tensor::ones((head_dim,), DType::F32, dev).unwrap(),
        );

        let vb = VarBuilder::from_tensors(map, DType::F32, dev);
        SingleStreamAttention::new(dim, encoder_dim, num_heads, true, true, 24, 4, vb).unwrap()
    }

    #[test]
    fn multitalk_passthrough_matches_singletalk_when_mask_is_none() {
        // When x_ref_attn_map is None, the multitalk variant should produce
        // bit-for-bit identical results to forward_with_cond_skip.
        let dev = Device::Cpu;
        let attn = build_random_single_stream(16, 12, 2, &dev);
        let n_t = 3usize;
        let s_per_frame = 4usize;
        let n = n_t * s_per_frame;
        let m = 5usize;
        let b = 1usize;
        let x = Tensor::randn(0f32, 0.3f32, (b, n, 16), &dev).unwrap();
        let cond = Tensor::randn(0f32, 0.3f32, (b * n_t, m, 12), &dev).unwrap();

        let (cond_pad_a, noise_a) = attn.forward_with_cond_skip(&x, &cond, n_t, 1).unwrap();
        let (cond_pad_b, noise_b) = attn
            .forward_with_cond_skip_multitalk(&x, &cond, n_t, 1, None, None)
            .unwrap();
        assert!(cond_pad_a.is_some() && cond_pad_b.is_some());
        let a = cond_pad_a.unwrap();
        let bp = cond_pad_b.unwrap();
        let diff_pad = (&a - &bp).unwrap().abs().unwrap();
        let max_pad = diff_pad.max(0).unwrap().max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(max_pad < 1e-6, "pad mismatch: {max_pad}");
        let diff = (&noise_a - &noise_b).unwrap().abs().unwrap();
        let max = diff.max(0).unwrap().max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(max < 1e-6, "multitalk passthrough mismatch: {max}");
    }

    #[test]
    fn compute_q_normalized_pos_routes_per_token() {
        // Build a synthetic SingleStreamAttention and feed an attn_map
        // where token 0 has class-0 dominant and token 1 has class-1
        // dominant. The resulting normalized_pos vector must put token 0
        // in the rope_h1 range [0, 4] and token 1 in rope_h2 [20, 24].
        let dev = Device::Cpu;
        let attn = build_random_single_stream(16, 12, 2, &dev);
        // class 0 wins token 0; class 1 wins token 1.
        let attn_map = Tensor::from_slice(
            &[0.9f32, 0.1, 0.1, 0.9],
            (2, 2),
            &dev,
        )
        .unwrap();
        let pos = attn.compute_q_normalized_pos(&attn_map).unwrap();
        let pv: Vec<f32> = pos.to_vec1().unwrap();
        assert_eq!(pv.len(), 2);
        // token 0 → rope_h1 = (0, 4); token 1 → rope_h2 = (20, 24).
        assert!(
            pv[0] >= 0.0 && pv[0] <= 4.0,
            "token 0 should fall in rope_h1 [0,4], got {}",
            pv[0]
        );
        assert!(
            pv[1] >= 20.0 && pv[1] <= 24.0,
            "token 1 should fall in rope_h2 [20,24], got {}",
            pv[1]
        );
    }

    #[test]
    fn compute_encoder_pos_two_speaker_split() {
        let dev = Device::Cpu;
        let attn = build_random_single_stream(16, 12, 2, &dev);
        // human_num=None / Some(2) → split in half.
        let n_t = 3usize;
        let m = 8usize;
        // class_num=2 (the mainstream case where it equals human_num).
        let pos = attn.compute_encoder_pos(m, n_t, None, 2, &dev).unwrap();
        // Sanity: when class_num > 3 the background_pos slot becomes 100
        // (Python `attention.py:380`), but the 2-speaker path doesn't use
        // background slots — so the test below stays unchanged.
        assert_eq!(pos.dims(), &[n_t * m]);
        let v: Vec<f32> = pos.to_vec1().unwrap();
        // human1_pos = mean(0,4) = 2.0; human2_pos = mean(20,24) = 22.0.
        // Pattern repeats every m tokens; first m/2 → 2.0, second m/2 → 22.0.
        for frame in 0..n_t {
            for j in 0..m / 2 {
                assert!((v[frame * m + j] - 2.0).abs() < 1e-6);
            }
            for j in m / 2..m {
                assert!((v[frame * m + j] - 22.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn compute_encoder_pos_background_uses_class_num_not_human_num() {
        // Python `attention.py:380` keys the background_pos value off
        // `x_ref_attn_map.shape[0]` (= class_num). With class_num > 3 it
        // becomes 100; with class_num <= 3 it stays at rope_bak (=12 for
        // class_range=24). This test pins that the Rust port uses
        // class_num for the switch even when human_num <= 3.
        let dev = Device::Cpu;
        let attn = build_random_single_stream(16, 12, 2, &dev);
        let n_t = 1usize;
        let m = 9usize; // divisible by 3 humans
        // 3 humans, class_num=3 → background_pos = rope_bak = 12.
        let pos3 = attn
            .compute_encoder_pos(m, n_t, Some(3), 3, &dev)
            .unwrap();
        let v3: Vec<f32> = pos3.to_vec1().unwrap();
        // Last m/3 tokens should be the background slot (rope_bak=12).
        for j in 2 * (m / 3)..m {
            assert!((v3[j] - 12.0).abs() < 1e-6, "rope_bak slot {j}: {}", v3[j]);
        }
        // Same human_num, class_num=4 → background_pos = 100.
        let pos4 = attn
            .compute_encoder_pos(m, n_t, Some(3), 4, &dev)
            .unwrap();
        let v4: Vec<f32> = pos4.to_vec1().unwrap();
        for j in 2 * (m / 3)..m {
            assert!((v4[j] - 100.0).abs() < 1e-6, "100 slot {j}: {}", v4[j]);
        }
    }

    #[test]
    fn multitalk_with_mask_changes_output_and_returns_shape() {
        // With a non-None mask the output should differ from the
        // singletalk path (rope_1d kicks in on q and k). Shapes must remain
        // the same.
        let dev = Device::Cpu;
        let attn = build_random_single_stream(16, 12, 2, &dev);
        let n_t = 3usize;
        let s_per_frame = 4usize;
        let n = n_t * s_per_frame;
        // human_num=2 → audio tokens per frame = 2 * audio_tokens_per_human.
        // For the test we use m = 6 (3 per human).
        let m = 6usize;
        let b = 1usize;
        let num_cond = 1usize;
        let noise_n_t = n_t - num_cond;
        let s_noise = noise_n_t * s_per_frame;
        let x = Tensor::randn(0f32, 0.3f32, (b, n, 16), &dev).unwrap();
        let cond = Tensor::randn(0f32, 0.3f32, (b * n_t, m, 12), &dev).unwrap();

        // Two classes, disjoint half-masks.
        let attn_map = Tensor::from_slice(
            &(0..2 * s_noise)
                .map(|i| if (i / s_noise) == ((i % s_noise) % 2) { 0.8 } else { 0.2 })
                .collect::<Vec<f32>>(),
            (2, s_noise),
            &dev,
        )
        .unwrap();

        let (_, noise_plain) = attn
            .forward_with_cond_skip_multitalk(&x, &cond, n_t, num_cond, None, None)
            .unwrap();
        let (_, noise_mt) = attn
            .forward_with_cond_skip_multitalk(
                &x, &cond, n_t, num_cond, Some(&attn_map), Some(2),
            )
            .unwrap();

        assert_eq!(noise_plain.dims(), noise_mt.dims());
        let diff = (&noise_plain - &noise_mt).unwrap().abs().unwrap();
        let max = diff.max(0).unwrap().max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(
            max > 1e-4,
            "multitalk path should differ from singletalk when mask is provided (got {max})"
        );
    }
}
