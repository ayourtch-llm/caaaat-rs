//! One Whisper encoder layer: pre-norm self-attention + pre-norm FFN.
//!
//! Forward (matches HF `WhisperEncoderLayer`):
//!   x = x + self_attn(self_attn_layer_norm(x))
//!   x = x + fc2(gelu_erf(fc1(final_layer_norm(x))))
//!
//! Activation is `nn.GELU()` — the erf form. Candle's `Tensor::gelu()`
//! is the tanh approximation; we explicitly use `gelu_erf()`.

use candle_core::{Module, Result, Tensor};
use candle_nn::{layer_norm, linear, LayerNorm, Linear, VarBuilder};

use super::attention::WhisperSelfAttention;
use super::config::WhisperEncoderConfig;

#[derive(Debug, Clone)]
pub struct WhisperEncoderLayer {
    self_attn_layer_norm: LayerNorm,
    self_attn: WhisperSelfAttention,
    final_layer_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl WhisperEncoderLayer {
    pub fn new(cfg: &WhisperEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let self_attn_layer_norm =
            layer_norm(cfg.d_model, cfg.layer_norm_eps, vb.pp("self_attn_layer_norm"))?;
        let self_attn = WhisperSelfAttention::new(
            cfg.d_model,
            cfg.encoder_attention_heads,
            vb.pp("self_attn"),
        )?;
        let final_layer_norm =
            layer_norm(cfg.d_model, cfg.layer_norm_eps, vb.pp("final_layer_norm"))?;
        let fc1 = linear(cfg.d_model, cfg.encoder_ffn_dim, vb.pp("fc1"))?;
        let fc2 = linear(cfg.encoder_ffn_dim, cfg.d_model, vb.pp("fc2"))?;
        Ok(Self {
            self_attn_layer_norm,
            self_attn,
            final_layer_norm,
            fc1,
            fc2,
        })
    }

    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        // Self-attention sublayer (pre-norm + residual).
        let h = self.self_attn_layer_norm.forward(x)?;
        let h = self.self_attn.forward(&h, mask)?;
        let x = (x + h)?;

        // FFN sublayer (pre-norm + residual). fc1 → gelu(erf) → fc2.
        let h = self.final_layer_norm.forward(&x)?;
        let h = self.fc1.forward(&h)?.gelu_erf()?;
        let h = self.fc2.forward(&h)?;
        x + h
    }
}
