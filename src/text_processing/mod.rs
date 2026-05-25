//! Text-side preprocessing: prompt cleaning and tokenization.
//!
//! Mirrors the helpers at the top of `pipeline_longcat_video.py`
//! (`basic_clean`/`whitespace_clean`/`prompt_clean`) and the
//! `self.tokenizer(prompt, padding="max_length", ...)` call inside
//! `_get_t5_prompt_embeds`. Kept in its own module so the inference
//! pipeline doesn't have to pull in `tokenizers` just to wire the
//! embedder.

pub mod prompt_clean;
pub mod umt5_tokenizer;

pub use prompt_clean::prompt_clean;
pub use umt5_tokenizer::{Umt5Tokenizer, TokenizedBatch};
