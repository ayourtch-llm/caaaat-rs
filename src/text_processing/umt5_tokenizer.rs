//! Thin wrapper around HuggingFace's `tokenizers` crate for UMT5.
//!
//! Mirrors the single call inside `LongCatVideoPipeline._get_t5_prompt_embeds`:
//!
//! ```python
//! text_inputs = self.tokenizer(
//!     prompt,
//!     padding="max_length",
//!     max_length=max_sequence_length,
//!     truncation=True,
//!     add_special_tokens=True,
//!     return_attention_mask=True,
//!     return_tensors="pt",
//! )
//! text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
//! ```
//!
//! Three things matter for parity:
//! 1. **`add_special_tokens=True`** — UMT5 appends `</s>` (id `1`) as
//!    the EOS marker. The HuggingFace `Tokenizer` honors this via its
//!    template processor; we use `encode_batch(..., true)`.
//! 2. **`truncation=True` to `max_length`** — each encoding is truncated
//!    to at most `max_len` tokens. We apply this by `with_truncation`
//!    before encoding (the alternative — slicing post-hoc — is wrong
//!    when the EOS template runs *after* truncation, which it does in
//!    HF's pipeline; setting truncation on the tokenizer lets it handle
//!    the special-token bookkeeping correctly).
//! 3. **`padding="max_length"`** — pad every sequence (not just the
//!    batch's longest one) to exactly `max_len`. UMT5's pad id is `0`.
//!    The attention mask is `1` for real tokens and `0` for padding.
//!
//! UMT5 (encoder-only T5 family) has these special tokens by config:
//!   pad_token_id=0, eos_token_id=1. We read them from the loaded
//!   tokenizer.json rather than hard-coding so that pad-id changes (if
//!   any) propagate. The pad-id-is-0 default is hard-coded only as a
//!   fallback if the tokenizer doesn't report one (it always does for
//!   UMT5).

use std::path::Path;

use candle_core::{Device, Tensor};
use tokenizers::{
    PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer,
    TruncationDirection, TruncationParams, TruncationStrategy,
};

use super::prompt_clean::prompt_clean;

/// Tokenized batch returned by [`Umt5Tokenizer::tokenize_padded`].
/// `input_ids` and `attention_mask` are both shape `(B, T)` with
/// `T == max_len`. Both are `i64` on the requested device — UMT5's
/// `embed_tokens` lookup accepts any int dtype but i64 matches the
/// PyTorch default and avoids a downstream cast.
#[derive(Debug)]
pub struct TokenizedBatch {
    pub input_ids: Tensor,
    pub attention_mask: Tensor,
}

/// Owns a `tokenizers::Tokenizer` loaded from a `tokenizer.json` file
/// (the format `AutoTokenizer.from_pretrained` writes).
#[derive(Debug)]
pub struct Umt5Tokenizer {
    inner: Tokenizer,
    pad_id: u32,
}

impl Umt5Tokenizer {
    /// Load from a `tokenizer.json` file as written by HuggingFace's
    /// `AutoTokenizer.from_pretrained(...).save_pretrained(...)`.
    ///
    /// The `path` should point directly at the JSON file (not a
    /// directory). For the LongCat repos this is
    /// `<repo>/tokenizer/tokenizer.json`.
    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let inner = Tokenizer::from_file(path.as_ref())
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer.json: {e}"))?;
        let pad_id = inner
            .get_padding()
            .map(|p| p.pad_id)
            .unwrap_or(0); // UMT5 fallback; covered by from_pretrained config in practice.
        Ok(Self { inner, pad_id })
    }

    /// Construct from an already-built `Tokenizer`. Mostly useful for
    /// tests that build a tiny in-memory tokenizer.
    pub fn from_inner(inner: Tokenizer) -> Self {
        let pad_id = inner.get_padding().map(|p| p.pad_id).unwrap_or(0);
        Self { inner, pad_id }
    }

    /// Tokenizer-reported pad id. UMT5's is `0`.
    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }

    /// `prompt_clean` each input, then tokenize with `add_special_tokens=True`,
    /// truncate to `max_len`, and pad with `pad_id` to exactly `max_len`.
    ///
    /// Returns `(input_ids: i64, attention_mask: i64)` on `device`,
    /// both of shape `(B, max_len)` — same layout the Python
    /// `_get_t5_prompt_embeds` hands to `text_encoder.forward`.
    pub fn tokenize_padded(
        &mut self,
        prompts: &[&str],
        max_len: usize,
        device: &Device,
    ) -> anyhow::Result<TokenizedBatch> {
        let cleaned: Vec<String> = prompts.iter().map(|p| prompt_clean(p)).collect();

        // Mirror Python's `truncation=True, max_length=max_len, padding="max_length"`.
        // Truncation must run *during* encode so the EOS template applies
        // to the truncated body, not post-hoc on already-finalized ids.
        self.inner
            .with_truncation(Some(TruncationParams {
                max_length: max_len,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                direction: TruncationDirection::Right,
            }))
            .map_err(|e| anyhow::anyhow!("with_truncation failed: {e}"))?;

        self.inner.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(max_len),
            direction: PaddingDirection::Right,
            pad_to_multiple_of: None,
            pad_id: self.pad_id,
            pad_type_id: 0,
            pad_token: "<pad>".to_string(),
        }));

        let encodings = self
            .inner
            .encode_batch(cleaned.iter().map(|s| s.as_str()).collect::<Vec<_>>(), true)
            .map_err(|e| anyhow::anyhow!("encode_batch failed: {e}"))?;

        let batch = encodings.len();
        let mut ids = Vec::with_capacity(batch * max_len);
        let mut mask = Vec::with_capacity(batch * max_len);
        for enc in &encodings {
            let row_ids = enc.get_ids();
            let row_mask = enc.get_attention_mask();
            // Padding+truncation guarantee the row is exactly `max_len`;
            // assert it so downstream tensor construction can't silently
            // produce a misshapen batch.
            anyhow::ensure!(
                row_ids.len() == max_len && row_mask.len() == max_len,
                "tokenizer produced row of length {} (expected {})",
                row_ids.len(),
                max_len
            );
            ids.extend(row_ids.iter().map(|&v| v as i64));
            mask.extend(row_mask.iter().map(|&v| v as i64));
        }

        let input_ids = Tensor::from_vec(ids, (batch, max_len), device)?;
        let attention_mask = Tensor::from_vec(mask, (batch, max_len), device)?;
        Ok(TokenizedBatch {
            input_ids,
            attention_mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reusable in-memory tokenizer for prompt_clean+tokenize_padded
    // smoke tests that don't need a real UMT5 vocab.
    //
    // We build a WordLevel tokenizer with a tiny vocab: each ASCII
    // word maps to a small id, plus `<pad>=0`, `</s>=1`, `<unk>=2`,
    // so the truncation/padding behavior can be exercised
    // deterministically without downloading google/umt5-small.
    fn tiny_tokenizer() -> Tokenizer {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        use tokenizers::processors::template::TemplateProcessing;

        // WordLevel::builder().vocab(...) expects AHashMap (the
        // hash-map flavor tokenizers uses internally).
        let mut vocab: ahash::AHashMap<String, u32> = ahash::AHashMap::default();
        vocab.insert("<pad>".to_string(), 0);
        vocab.insert("</s>".to_string(), 1);
        vocab.insert("<unk>".to_string(), 2);
        for (i, word) in [
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "the", "cat", "sat", "on", "mat",
            "hello", "world",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*word).to_string(), (i as u32) + 3);
        }
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(Whitespace {}));
        // Mirror UMT5's eos-only post-processor for `add_special_tokens=true`.
        let template = TemplateProcessing::builder()
            .try_single("$A </s>")
            .unwrap()
            .special_tokens(vec![("</s>", 1u32)])
            .build()
            .unwrap();
        tok.with_post_processor(Some(template));
        tok
    }

    #[test]
    fn pads_short_to_max_len() {
        let mut t = Umt5Tokenizer::from_inner(tiny_tokenizer());
        let dev = Device::Cpu;
        let out = t.tokenize_padded(&["the cat sat"], 8, &dev).unwrap();
        assert_eq!(out.input_ids.dims(), &[1, 8]);
        assert_eq!(out.attention_mask.dims(), &[1, 8]);
        // "the cat sat" = 3 word tokens + 1 EOS = 4 real tokens,
        // remaining 4 are pad. So attention mask = [1,1,1,1,0,0,0,0].
        let mask: Vec<i64> = out.attention_mask.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(mask, vec![1, 1, 1, 1, 0, 0, 0, 0]);
    }

    #[test]
    fn truncates_long_to_max_len() {
        let mut t = Umt5Tokenizer::from_inner(tiny_tokenizer());
        let dev = Device::Cpu;
        // 12 tokens of input, truncate to 4 — should yield 4 tokens
        // total (the EOS counted in the budget per HF semantics).
        let prompt = "a b c d e f g h i j the cat";
        let out = t.tokenize_padded(&[prompt], 4, &dev).unwrap();
        assert_eq!(out.input_ids.dims(), &[1, 4]);
        let mask: Vec<i64> = out.attention_mask.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(mask, vec![1, 1, 1, 1]);
        // Last id should be EOS=1 (template appended after truncation).
        let ids: Vec<i64> = out.input_ids.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(ids.last().copied(), Some(1));
    }

    #[test]
    fn batches_with_uneven_lengths() {
        let mut t = Umt5Tokenizer::from_inner(tiny_tokenizer());
        let dev = Device::Cpu;
        let out = t
            .tokenize_padded(&["hello world", "the cat sat on the mat"], 8, &dev)
            .unwrap();
        assert_eq!(out.input_ids.dims(), &[2, 8]);
        let mask: Vec<i64> = out.attention_mask.flatten_all().unwrap().to_vec1().unwrap();
        // Row 0: 2 words + EOS = 3 real, 5 pad.
        // Row 1: 6 words + EOS = 7 real, 1 pad.
        assert_eq!(&mask[0..8], &[1, 1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(&mask[8..16], &[1, 1, 1, 1, 1, 1, 1, 0]);
    }

    #[test]
    fn applies_prompt_clean_before_tokenize() {
        let mut t = Umt5Tokenizer::from_inner(tiny_tokenizer());
        let dev = Device::Cpu;
        // Excess whitespace + HTML entity should collapse before tokenization.
        // "  the  cat  &amp; the mat " -> "the cat & the mat".
        // Our tiny vocab has no `&` mapping so it becomes <unk>=2.
        let out = t
            .tokenize_padded(&["  the  cat  &amp; the mat "], 8, &dev)
            .unwrap();
        let ids: Vec<i64> = out.input_ids.flatten_all().unwrap().to_vec1().unwrap();
        // Expected words: the=13, cat=14, &=<unk>=2, the=13, mat=17, EOS=1, pad, pad.
        assert_eq!(&ids[0..8], &[13, 14, 2, 13, 17, 1, 0, 0]);
    }
}
