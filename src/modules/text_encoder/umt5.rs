//! UMT5 encoder stack — the entry point that
//! `pipeline_longcat_video.py:_get_t5_prompt_embeds` calls
//! (`text_encoder(input_ids, attention_mask).last_hidden_state`).
//!
//! Mirrors `UMT5EncoderModel` → `UMT5Stack(is_decoder=False)`. State-dict
//! layout (under the VarBuilder this struct receives):
//!
//!   embed_tokens.weight                              (vocab_size, d_model)
//!   block.<i>.layer.0.layer_norm.weight              for i in 0..num_layers
//!   block.<i>.layer.0.SelfAttention.{q,k,v,o}.weight
//!   block.<i>.layer.0.SelfAttention.relative_attention_bias.weight
//!   block.<i>.layer.1.layer_norm.weight
//!   block.<i>.layer.1.DenseReluDense.{wi_0,wi_1,wo}.weight
//!   final_layer_norm.weight                          (d_model,)
//!
//! `UMT5EncoderModel` wraps this stack with `shared.weight` tied to
//! `encoder.embed_tokens.weight`. The tying is a state-dict concern;
//! this struct treats `embed_tokens.weight` as authoritative.

use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{Embedding, VarBuilder, embedding};

use super::umt5_block::Umt5EncoderBlock;
use super::umt5_blocks::Umt5LayerNorm;

/// Topology parameters; loaded from `config.json` (or hard-coded for
/// tests). For LongCat the UMT5-XXL defaults are:
///   d_model=4096, d_kv=64, num_heads=64, d_ff=10240, num_layers=24,
///   num_buckets=32, max_distance=128, vocab_size=250112.
#[derive(Debug, Clone, Copy)]
pub struct Umt5EncoderConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_kv: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_buckets: usize,
    pub max_distance: usize,
    pub layer_norm_eps: f64,
}

impl Umt5EncoderConfig {
    /// Defaults from `google/umt5-xxl` (also
    /// `meituan-longcat/LongCat-Video/text_encoder/config.json`).
    pub fn umt5_xxl() -> Self {
        Self {
            vocab_size: 256_384,
            d_model: 4096,
            d_kv: 64,
            n_heads: 64,
            d_ff: 10_240,
            num_layers: 24,
            num_buckets: 32,
            max_distance: 128,
            layer_norm_eps: 1e-6,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Umt5EncoderStack {
    embed_tokens: Embedding,
    blocks: Vec<Umt5EncoderBlock>,
    final_layer_norm: Umt5LayerNorm,
}

impl Umt5EncoderStack {
    /// Default constructor: looks for the embedding at `vb.pp("embed_tokens")`.
    /// Matches the fixture layout where the encoder weights are nested
    /// directly under `weight.` (so `weight.embed_tokens.weight`,
    /// `weight.block.X.*`, `weight.final_layer_norm.weight`).
    pub fn new(cfg: &Umt5EncoderConfig, vb: VarBuilder) -> Result<Self> {
        Self::new_with_embed(cfg, vb.clone(), vb.pp("embed_tokens"))
    }

    /// Constructor that takes the embedding's VarBuilder separately.
    /// Use this when loading the real HuggingFace
    /// `meituan-longcat/LongCat-Video/text_encoder/` checkpoint — that
    /// checkpoint stores the shared word embedding at `shared.weight`
    /// (peer of `encoder.*`), not at `encoder.embed_tokens.weight`. So
    /// the caller passes `vb=root.pp("encoder")` for the blocks and
    /// `embed_vb=root.pp("shared")` for the embedding.
    pub fn new_with_embed(
        cfg: &Umt5EncoderConfig,
        vb: VarBuilder,
        embed_vb: VarBuilder,
    ) -> Result<Self> {
        let embed_tokens = embedding(cfg.vocab_size, cfg.d_model, embed_vb)?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Umt5EncoderBlock::new(
                cfg.d_model,
                cfg.d_ff,
                cfg.n_heads,
                cfg.d_kv,
                cfg.num_buckets,
                cfg.max_distance,
                cfg.layer_norm_eps,
                vb.pp(format!("block.{i}")),
            )?);
        }
        let final_layer_norm =
            Umt5LayerNorm::new(cfg.d_model, cfg.layer_norm_eps, vb.pp("final_layer_norm"))?;
        Ok(Self {
            embed_tokens,
            blocks,
            final_layer_norm,
        })
    }

    /// `input_ids`: `(B, T)` token ids (any int dtype castable to u32 via
    /// candle's Embedding flow — typically `i64` from HF tokenizers).
    /// `attention_mask`: optional `(B, T)` mask with `1` for real tokens
    /// and `0` for padding. The stack converts it to the additive
    /// `(B, 1, 1, T)` form internally to mirror upstream behavior.
    ///
    /// Returns `last_hidden_state` of shape `(B, T, d_model)`.
    pub fn forward(
        &self,
        input_ids: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        // (B, T) -> (B, T, d_model)
        let inputs_embeds = self.embed_tokens.forward(input_ids)?;
        let dtype = inputs_embeds.dtype();
        let device = inputs_embeds.device();

        // Build the additive mask the encoder blocks consume.
        // UMT5Stack does:
        //   causal_mask = attention_mask[:, None, None, :].to(dtype)
        //   causal_mask = (1.0 - causal_mask) * dtype_min
        let additive_mask = match attention_mask {
            Some(m) => {
                let (b, t) = m.dims2()?;
                // Cast to model dtype to match upstream's `.to(inputs_embeds.dtype)`.
                let m_typed = m.to_dtype(dtype)?;
                // dtype.min — use a large finite negative; for fp32 the
                // Python uses torch.finfo(fp32).min which is ~-3.4e38. We
                // use that directly via DType bounds.
                let mask_min = match dtype {
                    DType::F32 => f32::MIN as f64,
                    DType::F16 => -65504.0, // f16 min finite
                    DType::BF16 => -3.3895314e38, // bf16 min finite
                    _ => f64::MIN,
                };
                let ones = Tensor::ones_like(&m_typed)?;
                let inv = ones.sub(&m_typed)?;
                let scaled = (inv * mask_min)?;
                // (B, T) -> (B, 1, 1, T)
                let _ = device; // device borrowed indirectly via tensor ops
                Some(scaled.reshape((b, 1, 1, t))?)
            }
            None => None,
        };

        let mut h = inputs_embeds;
        for block in &self.blocks {
            h = block.forward(&h, additive_mask.as_ref())?;
        }
        self.final_layer_norm.forward(&h)
    }
}
