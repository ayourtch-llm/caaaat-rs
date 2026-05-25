//! Whisper encoder forward, with optional hidden-state collection.
//!
//! Forward (HF `WhisperEncoder.forward`):
//!   1. inputs_embeds = gelu_erf(conv1(input_features))     (B, d_model, T_mel)
//!   2. inputs_embeds = gelu_erf(conv2(inputs_embeds))      (B, d_model, T_mel/2)
//!   3. inputs_embeds = inputs_embeds.transpose(1, 2)       (B, T, d_model)
//!   4. hidden_states = inputs_embeds + embed_positions[:T]
//!   5. for layer in layers:
//!          (yield hidden_states)         <- if collecting hiddens
//!          hidden_states = layer(hidden_states)
//!   6. hidden_states = layer_norm(hidden_states)
//!      (yield hidden_states)             <- final, after layer_norm
//!
//! `forward_with_hiddens` returns `Vec<Tensor>` of length `encoder_layers
//! + 1`: index 0..encoder_layers are pre-layer states, index
//! encoder_layers is post-`layer_norm`. This matches HF's
//! `output_hidden_states=True` ordering and is what the LongCat avatar
//! pipeline's layer-bucket extractor expects.

use candle_core::{Module, Result, Tensor};
use candle_nn::{layer_norm, Conv1d, Conv1dConfig, LayerNorm, VarBuilder};

use super::block::WhisperEncoderLayer;
use super::config::WhisperEncoderConfig;

fn conv1d(
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    cfg: Conv1dConfig,
    vb: VarBuilder,
) -> Result<Conv1d> {
    let weight = vb.get((out_channels, in_channels, kernel), "weight")?;
    let bias = vb.get(out_channels, "bias")?;
    Ok(Conv1d::new(weight, Some(bias), cfg))
}

#[derive(Debug, Clone)]
pub struct WhisperEncoder {
    cfg: WhisperEncoderConfig,
    conv1: Conv1d,
    conv2: Conv1d,
    /// Learned positional embedding `(max_source_positions, d_model)`.
    /// HF treats this as a parameter (not sinusoidal at runtime).
    embed_positions: Tensor,
    layers: Vec<WhisperEncoderLayer>,
    layer_norm: LayerNorm,
}

impl WhisperEncoder {
    /// Load from a VarBuilder pointed at the encoder root (the prefix
    /// containing `conv1.weight`, `layers.0.*`, ...).
    pub fn new(cfg: WhisperEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let conv1_cfg = Conv1dConfig {
            padding: 1,
            stride: 1,
            groups: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let conv2_cfg = Conv1dConfig {
            padding: 1,
            stride: 2,
            groups: 1,
            dilation: 1,
            cudnn_fwd_algo: None,
        };
        let conv1 = conv1d(cfg.num_mel_bins, cfg.d_model, 3, conv1_cfg, vb.pp("conv1"))?;
        let conv2 = conv1d(cfg.d_model, cfg.d_model, 3, conv2_cfg, vb.pp("conv2"))?;
        let embed_positions =
            vb.get((cfg.max_source_positions, cfg.d_model), "embed_positions.weight")?;
        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for i in 0..cfg.encoder_layers {
            layers.push(WhisperEncoderLayer::new(&cfg, vb.pp(format!("layers.{i}")))?);
        }
        let layer_norm = layer_norm(cfg.d_model, cfg.layer_norm_eps, vb.pp("layer_norm"))?;
        Ok(Self {
            cfg,
            conv1,
            conv2,
            embed_positions,
            layers,
            layer_norm,
        })
    }

    pub fn config(&self) -> &WhisperEncoderConfig {
        &self.cfg
    }

    /// Run the conv stem + positional add. Returns `(B, T, d_model)`.
    fn embed(&self, input_features: &Tensor) -> Result<Tensor> {
        // (B, n_mels, T_mel) -> conv1 -> gelu_erf -> (B, d, T_mel)
        let h = self.conv1.forward(input_features)?.gelu_erf()?;
        // -> conv2 (stride=2) -> gelu_erf -> (B, d, T_enc)
        let h = self.conv2.forward(&h)?.gelu_erf()?;
        // -> (B, T_enc, d)
        let h = h.transpose(1, 2)?.contiguous()?;
        let t = h.dim(1)?;
        if t > self.cfg.max_source_positions {
            candle_core::bail!(
                "whisper encoder input length {t} exceeds max_source_positions {}",
                self.cfg.max_source_positions
            );
        }
        // Slice the positional table to the actual T, then broadcast-add.
        let pos = self.embed_positions.narrow(0, 0, t)?;
        h.broadcast_add(&pos)
    }

    /// Standard encoder forward. Returns `(B, T_enc, d_model)`.
    pub fn forward(&self, input_features: &Tensor) -> Result<Tensor> {
        let mut h = self.embed(input_features)?;
        for layer in &self.layers {
            h = layer.forward(&h, None)?;
        }
        self.layer_norm.forward(&h)
    }

    /// Encoder forward returning all hidden states for the layer-bucket
    /// audio_emb extraction. Length = `encoder_layers + 1`:
    ///   - hiddens[0..encoder_layers]: state before each layer (so [0]
    ///     is post-conv+pos, pre-layer-0; [i] is post-layer-(i-1)).
    ///   - hiddens[encoder_layers]: post-final-`layer_norm` (the value
    ///     `forward` returns).
    ///
    /// Matches HF's `output_hidden_states=True` ordering.
    pub fn forward_with_hiddens(&self, input_features: &Tensor) -> Result<Vec<Tensor>> {
        let mut hiddens = Vec::with_capacity(self.cfg.encoder_layers + 1);
        let mut h = self.embed(input_features)?;
        for layer in &self.layers {
            hiddens.push(h.clone());
            h = layer.forward(&h, None)?;
        }
        // Final-norm output is the trailing entry.
        let h_final = self.layer_norm.forward(&h)?;
        hiddens.push(h_final);
        Ok(hiddens)
    }
}
