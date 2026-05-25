//! Whisper-Large v3 encoder, the audio side of the LongCat avatar pipeline.
//!
//! Layout mirrors HuggingFace `WhisperEncoder` (state-dict prefix
//! `model.encoder.`):
//!
//!   conv1.{weight,bias}              (d_model, n_mels, 3)
//!   conv2.{weight,bias}              (d_model, d_model, 3)
//!   embed_positions.weight           (max_source_positions, d_model)
//!   layers.<i>.self_attn_layer_norm.{weight,bias}
//!   layers.<i>.self_attn.q_proj.{weight,bias}
//!   layers.<i>.self_attn.k_proj.weight    (no bias)
//!   layers.<i>.self_attn.v_proj.{weight,bias}
//!   layers.<i>.self_attn.out_proj.{weight,bias}
//!   layers.<i>.final_layer_norm.{weight,bias}
//!   layers.<i>.fc1.{weight,bias}
//!   layers.<i>.fc2.{weight,bias}
//!   layer_norm.{weight,bias}
//!
//! Only the encoder is ported; the LongCat avatar pipeline never invokes
//! the decoder, it consumes the encoder hidden states directly via
//! `forward_with_hiddens` and then runs the
//! `audio_emb::layer_bucket_and_interpolate` post-processing.

pub mod attention;
pub mod audio_emb;
pub mod block;
pub mod config;
pub mod encoder;
pub mod feature_extractor;

pub use audio_emb::{layer_bucket_and_interpolate, window_audio_emb, AUDIO_BUCKETS, ENC_FPS};
pub use config::WhisperEncoderConfig;
pub use encoder::WhisperEncoder;
pub use feature_extractor::{mel_filter_bank_slaney, WhisperFeatureExtractor};
