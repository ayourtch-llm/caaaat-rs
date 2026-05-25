//! Smoke test for `encode_prompt`. Verifies the composition
//! tokenize → UMT5.forward → (B, 1, T, d) reshape produces tensors with
//! the right shapes, dtype, and CFG-pair invariants — without needing
//! real UMT5 weights (each piece already has its own parity fixture).
//!
//! Uses a hand-built tiny `Umt5EncoderStack` and a tiny in-memory
//! `Umt5Tokenizer` so the test runs fast and is hermetic.

use ahash::AHashMap;
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::processors::template::TemplateProcessing;

use caaaat_rs::modules::text_encoder::umt5::{Umt5EncoderConfig, Umt5EncoderStack};
use caaaat_rs::pipeline::text_to_video::encode_prompt;
use caaaat_rs::text_processing::Umt5Tokenizer;

fn tiny_tokenizer() -> Tokenizer {
    let mut vocab: AHashMap<String, u32> = AHashMap::default();
    vocab.insert("<pad>".to_string(), 0);
    vocab.insert("</s>".to_string(), 1);
    vocab.insert("<unk>".to_string(), 2);
    for (i, word) in ["a", "the", "cat", "sat", "on", "mat"].iter().enumerate() {
        vocab.insert((*word).to_string(), (i as u32) + 3);
    }
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("<unk>".to_string())
        .build()
        .unwrap();
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Whitespace {}));
    let template = TemplateProcessing::builder()
        .try_single("$A </s>")
        .unwrap()
        .special_tokens(vec![("</s>", 1u32)])
        .build()
        .unwrap();
    tok.with_post_processor(Some(template));
    tok
}

fn tiny_encoder(device: &Device) -> Umt5EncoderStack {
    let cfg = Umt5EncoderConfig {
        vocab_size: 16, // bigger than our tiny vocab
        d_model: 8,
        d_kv: 4,
        n_heads: 2,
        d_ff: 16,
        num_layers: 1,
        num_buckets: 4,
        max_distance: 16,
        layer_norm_eps: 1e-6,
    };
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    // The varmap will lazy-init each parameter on first access. We need
    // to feed it through the encoder constructor (which calls vb.pp()
    // and `embedding`, `linear`, etc., all of which materialize zero-
    // initialized tensors by default — fine for a shape-smoke test).
    Umt5EncoderStack::new(&cfg, vb).expect("build tiny encoder")
}

#[test]
fn encode_prompt_no_negative_shapes() {
    let dev = Device::Cpu;
    let mut tok = Umt5Tokenizer::from_inner(tiny_tokenizer());
    let enc = tiny_encoder(&dev);

    let out = encode_prompt(
        &mut tok,
        &enc,
        &["the cat sat on the mat"],
        None,
        1,
        8,
        &dev,
        DType::F32,
    )
    .expect("encode_prompt no-neg");

    // (B=1, 1, T=8, d=8)
    assert_eq!(out.prompt_embeds.dims(), &[1, 1, 8, 8]);
    assert_eq!(out.prompt_attention_mask.dims(), &[1, 8]);
    assert!(out.negative_prompt_embeds.is_none());
    assert!(out.negative_prompt_attention_mask.is_none());
    assert_eq!(out.prompt_embeds.dtype(), DType::F32);
}

#[test]
fn encode_prompt_with_negative_shapes_match() {
    let dev = Device::Cpu;
    let mut tok = Umt5Tokenizer::from_inner(tiny_tokenizer());
    let enc = tiny_encoder(&dev);

    let out = encode_prompt(
        &mut tok,
        &enc,
        &["the cat"],
        Some(&[""]), // matches Python default `negative_prompt = negative_prompt or ""`
        1,
        16,
        &dev,
        DType::F32,
    )
    .expect("encode_prompt with neg");

    assert_eq!(out.prompt_embeds.dims(), &[1, 1, 16, 8]);
    assert_eq!(out.prompt_attention_mask.dims(), &[1, 16]);
    let neg = out.negative_prompt_embeds.as_ref().unwrap();
    let neg_mask = out.negative_prompt_attention_mask.as_ref().unwrap();
    assert_eq!(neg.dims(), &[1, 1, 16, 8]);
    assert_eq!(neg_mask.dims(), &[1, 16]);
}

#[test]
fn encode_prompt_num_videos_per_prompt_tiles_batch() {
    let dev = Device::Cpu;
    let mut tok = Umt5Tokenizer::from_inner(tiny_tokenizer());
    let enc = tiny_encoder(&dev);

    let out = encode_prompt(
        &mut tok,
        &enc,
        &["the cat"],
        Some(&[""]),
        3, // num_videos_per_prompt
        8,
        &dev,
        DType::F32,
    )
    .expect("encode_prompt nvp=3");

    // Single prompt × NVP=3 → batch dim of 3 after tile.
    assert_eq!(out.prompt_embeds.dims(), &[3, 1, 8, 8]);
    assert_eq!(out.prompt_attention_mask.dims(), &[3, 8]);
    let neg = out.negative_prompt_embeds.as_ref().unwrap();
    assert_eq!(neg.dims(), &[3, 1, 8, 8]);

    // Mask rows are repeats of the same single-prompt mask.
    let mask_vec: Vec<i64> = out
        .prompt_attention_mask
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    assert_eq!(&mask_vec[0..8], &mask_vec[8..16]);
    assert_eq!(&mask_vec[8..16], &mask_vec[16..24]);
}

#[test]
fn encode_prompt_handles_batched_prompts() {
    let dev = Device::Cpu;
    let mut tok = Umt5Tokenizer::from_inner(tiny_tokenizer());
    let enc = tiny_encoder(&dev);

    // B=2 prompts, with B=2 negatives.
    let out = encode_prompt(
        &mut tok,
        &enc,
        &["the cat sat", "a cat on the mat"],
        Some(&["", "a"]),
        1,
        8,
        &dev,
        DType::F32,
    )
    .expect("encode_prompt batched");

    assert_eq!(out.prompt_embeds.dims(), &[2, 1, 8, 8]);
    assert_eq!(out.prompt_attention_mask.dims(), &[2, 8]);
    let neg = out.negative_prompt_embeds.as_ref().unwrap();
    let neg_mask = out.negative_prompt_attention_mask.as_ref().unwrap();
    assert_eq!(neg.dims(), &[2, 1, 8, 8]);
    assert_eq!(neg_mask.dims(), &[2, 8]);
}

#[test]
fn encode_prompt_dtype_casts_embeds() {
    let dev = Device::Cpu;
    let mut tok = Umt5Tokenizer::from_inner(tiny_tokenizer());
    let enc = tiny_encoder(&dev);

    let out = encode_prompt(
        &mut tok,
        &enc,
        &["the cat"],
        None,
        1,
        8,
        &dev,
        DType::BF16,
    )
    .expect("encode_prompt bf16");
    assert_eq!(out.prompt_embeds.dtype(), DType::BF16);
    // Mask stays i64 (per HF convention; UMT5 stack converts internally).
    assert_eq!(out.prompt_attention_mask.dtype(), DType::I64);
}
