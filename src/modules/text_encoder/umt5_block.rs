//! UMT5 encoder block: pre-LN self-attention with residual, then
//! pre-LN feed-forward with residual. Mirrors `UMT5Block(is_decoder=False)`
//! which composes `UMT5LayerSelfAttention` (layer.0) and `UMT5LayerFF`
//! (layer.1).
//!
//! State-dict layout under this block's VarBuilder:
//!   layer.0.layer_norm.weight                          (pre-attn LN)
//!   layer.0.SelfAttention.{q,k,v,o}.weight             (no bias)
//!   layer.0.SelfAttention.relative_attention_bias.weight  ((num_buckets, n_heads))
//!   layer.1.layer_norm.weight                          (pre-FF LN)
//!   layer.1.DenseReluDense.wi_0.weight
//!   layer.1.DenseReluDense.wi_1.weight
//!   layer.1.DenseReluDense.wo.weight
//!
//! The encoder has `has_relative_attention_bias=True` on every block (UMT5
//! per-layer biases — the key difference from T5).

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::umt5_attention::Umt5SelfAttention;
use super::umt5_blocks::{Umt5LayerFF, Umt5LayerNorm};

#[derive(Debug, Clone)]
pub struct Umt5LayerSelfAttention {
    layer_norm: Umt5LayerNorm,
    self_attention: Umt5SelfAttention,
}

impl Umt5LayerSelfAttention {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_kv: usize,
        num_buckets: usize,
        max_distance: usize,
        layer_norm_eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let layer_norm = Umt5LayerNorm::new(d_model, layer_norm_eps, vb.pp("layer_norm"))?;
        let self_attention = Umt5SelfAttention::new(
            d_model,
            n_heads,
            d_kv,
            num_buckets,
            max_distance,
            vb.pp("SelfAttention"),
        )?;
        Ok(Self {
            layer_norm,
            self_attention,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let normed = self.layer_norm.forward(hidden_states)?;
        let attn_out = self.self_attention.forward(&normed, attention_mask)?;
        // Cast residual to attn dtype if they diverged (attn returns the
        // bf16/f16 inference dtype; in our fp32 tests this is a no-op).
        let attn_out = attn_out.to_dtype(hidden_states.dtype())?;
        hidden_states.add(&attn_out)
    }
}

#[derive(Debug, Clone)]
pub struct Umt5EncoderBlock {
    self_attn_layer: Umt5LayerSelfAttention,
    ff_layer: Umt5LayerFF,
}

impl Umt5EncoderBlock {
    pub fn new(
        d_model: usize,
        d_ff: usize,
        n_heads: usize,
        d_kv: usize,
        num_buckets: usize,
        max_distance: usize,
        layer_norm_eps: f64,
        vb: VarBuilder,
    ) -> Result<Self> {
        let self_attn_layer = Umt5LayerSelfAttention::new(
            d_model,
            n_heads,
            d_kv,
            num_buckets,
            max_distance,
            layer_norm_eps,
            vb.pp("layer.0"),
        )?;
        let ff_layer = Umt5LayerFF::new(d_model, d_ff, layer_norm_eps, vb.pp("layer.1"))?;
        Ok(Self {
            self_attn_layer,
            ff_layer,
        })
    }

    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let h = self.self_attn_layer.forward(hidden_states, attention_mask)?;
        self.ff_layer.forward(&h)
    }
}
