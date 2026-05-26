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

use candle_core::{Result, Tensor};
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
    /// Multitalk-mode positional helper. Carried for future use but not
    /// invoked on the text-to-video path.
    #[allow(dead_code)]
    rope_1d: RotaryPositionalEmbedding1D,
    /// Multitalk class-range params. Stored verbatim from the config so a
    /// future port of the multitalk path can use them without changing this
    /// signature. Unused in the current forward.
    #[allow(dead_code)]
    class_range: usize,
    #[allow(dead_code)]
    class_interval: usize,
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
        let (b, n, c) = x.dims3()?;
        if num_cond_latents == 0 {
            let out = self.forward_t2v_impl(x, cond, n_t, b, n, c)?;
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

        // Slice x to noise portion.
        let x_noise = x.narrow(1, cond_thw, noise_n)?.contiguous()?;

        // Slice cond (B*N_t, M, C_a) → reshape (B, N_t, M, C_a) → drop
        // first num_cond_latents temporal entries → reshape back to
        // (B*(N_t-num_cond_latents), M, C_a).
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

        let out_noise =
            self.forward_t2v_impl(&x_noise, &cond_noise, noise_n_t, b, noise_n, c)?;
        let out_cond = Tensor::zeros((b, cond_thw, c), out_noise.dtype(), out_noise.device())?;
        Ok((Some(out_cond), out_noise))
    }

    fn forward_t2v_impl(
        &self,
        x: &Tensor,
        cond: &Tensor,
        n_t: usize,
        b: usize,
        n: usize,
        c: usize,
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
        let q = self.q_norm.forward(&q)?;
        // Text-to-video path: no x_ref_attn_map → skip rope_1d on q.

        // KV from cond: (B', M, 2C) → (B', M, 2, H, D); split; each (B', H, M, D).
        let kv = self
            .kv_linear
            .forward(cond)?
            .reshape((b_prime, m, 2, self.num_heads, self.head_dim))?;
        let k = kv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = kv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let k = self.k_norm.forward(&k)?;
        // Text-to-video path: no x_ref_attn_map → skip rope_1d on encoder_k.

        let out = scaled_dot_product_attention(&q, &k, &v, self.head_dim)?;

        // (B', H, S, D) → (B', S, H, D) → (B', S, C) → proj → (B', S, C)
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b_prime, s, c))?;
        let out = self.proj.forward(&out)?;

        // Unfold back: (B*N_t, S, C) → (B, N_t*S, C).
        out.reshape((b, n_t * s, c))
    }
}
