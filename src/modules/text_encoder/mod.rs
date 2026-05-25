//! UMT5 text encoder — the model behind `_get_t5_prompt_embeds` in
//! `pipeline_longcat_video.py`. The avatar checkpoint's
//! `caption_channels = 4096` matches the d_model of `google/umt5-xxl`.
//!
//! Port of HuggingFace's `transformers/models/umt5/modeling_umt5.py`. The
//! encoder branch differs from T5 mainly in that each block owns its
//! own `relative_attention_bias` embedding (T5 shares the first block's
//! across all layers).

pub mod umt5;
pub mod umt5_attention;
pub mod umt5_block;
pub mod umt5_blocks;
