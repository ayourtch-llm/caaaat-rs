//! Whisper encoder self-attention.
//!
//! HF layout (no rotary, no relative bias, no past_key_value plumbing
//! for the encoder branch):
//!   q_proj.{weight,bias}    in_dim=d_model → out_dim=d_model
//!   k_proj.weight           (no bias)
//!   v_proj.{weight,bias}
//!   out_proj.{weight,bias}
//!
//! Scaling: standard 1/sqrt(d_k) on the QKᵀ matmul. Encoder ignores any
//! attention_mask in HF's reference implementation, but we accept an
//! optional additive mask for forward-compatibility.

use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{linear, linear_no_bias, Linear, VarBuilder};

#[derive(Debug, Clone)]
pub struct WhisperSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    n_heads: usize,
    head_dim: usize,
}

impl WhisperSelfAttention {
    pub fn new(d_model: usize, n_heads: usize, vb: VarBuilder) -> Result<Self> {
        assert!(d_model % n_heads == 0, "d_model {d_model} % n_heads {n_heads} != 0");
        let head_dim = d_model / n_heads;
        let q_proj = linear(d_model, d_model, vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(d_model, d_model, vb.pp("k_proj"))?;
        let v_proj = linear(d_model, d_model, vb.pp("v_proj"))?;
        let out_proj = linear(d_model, d_model, vb.pp("out_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            n_heads,
            head_dim,
        })
    }

    /// `x`: `(B, T, d_model)` — already pre-normed by the caller.
    /// `mask`: optional additive `(B, 1, T, T)` mask (rarely used for
    /// the encoder, but the API leaves the door open).
    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let h = self.n_heads;
        let d = self.head_dim;

        let reshape = |t_in: Tensor| -> Result<Tensor> {
            t_in.reshape((b, t, h, d))?.transpose(1, 2)?.contiguous()
        };
        let q = reshape(self.q_proj.forward(x)?)?;
        let k = reshape(self.k_proj.forward(x)?)?;
        let v = reshape(self.v_proj.forward(x)?)?;

        // (B, H, T, T)
        let scale = 1.0_f64 / (d as f64).sqrt();
        let kt = k.transpose(2, 3)?.contiguous()?;
        let mut scores = (q.matmul(&kt)? * scale)?;

        if let Some(m) = mask {
            scores = scores.broadcast_add(m)?;
        }

        // softmax in fp32 to match HF's `softmax(dim=-1, dtype=torch.float32)` path
        let scores_f32 = scores.to_dtype(DType::F32)?;
        let attn = candle_nn::ops::softmax_last_dim(&scores_f32)?.to_dtype(v.dtype())?;

        let ctx = attn
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, h * d))?;
        self.out_proj.forward(&ctx)
    }
}
