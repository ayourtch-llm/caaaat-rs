//! Whisper encoder topology (config.json subset).

/// Subset of `WhisperConfig` the encoder actually uses. The full HF
/// config has decoder + tokenizer-related fields we don't load.
#[derive(Debug, Clone, Copy)]
pub struct WhisperEncoderConfig {
    /// `d_model` (hidden width). v3 = 1280.
    pub d_model: usize,
    /// `encoder_layers`. v3 = 32.
    pub encoder_layers: usize,
    /// `encoder_attention_heads`. v3 = 20, head_dim = d_model/heads = 64.
    pub encoder_attention_heads: usize,
    /// `encoder_ffn_dim`. v3 = 5120.
    pub encoder_ffn_dim: usize,
    /// `max_source_positions`. v3 = 1500 (30 s @ 50 fps post-conv2).
    pub max_source_positions: usize,
    /// `num_mel_bins`. v3 = 128, v1/v2 = 80.
    pub num_mel_bins: usize,
    /// LayerNorm epsilon. HF default = 1e-5.
    pub layer_norm_eps: f64,
}

impl WhisperEncoderConfig {
    /// Whisper-Large v3 — the avatar pipeline checkpoint.
    pub fn large_v3() -> Self {
        Self {
            d_model: 1280,
            encoder_layers: 32,
            encoder_attention_heads: 20,
            encoder_ffn_dim: 5120,
            max_source_positions: 1500,
            num_mel_bins: 128,
            layer_norm_eps: 1e-5,
        }
    }
}
