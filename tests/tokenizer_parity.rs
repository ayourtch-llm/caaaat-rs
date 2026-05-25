//! Parity test for `Umt5Tokenizer` against the real LongCat-Video
//! `tokenizer/tokenizer.json`. Fixtures are produced by
//! `python/extract_fixtures.py tokenizer` using the Python `tokenizers`
//! library loaded from the same JSON file — apples-to-apples with the
//! Rust crate.
//!
//! The fixture directory contains:
//!   fixtures/tokenizer/prompts.txt    one prompt per line, batch order
//!   fixtures/tokenizer/L<N>.safetensors  out_input_ids + out_attention_mask
//!
//! Both tokenizer.json and the fixtures are optional — the test skips
//! cleanly with a printed reason if either is missing, so a fresh
//! checkout without the HF download still passes.

mod common;

use std::fs;
use std::path::PathBuf;

use candle_core::Device;

use caaaat_rs::text_processing::Umt5Tokenizer;

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn tokenizer_json_path() -> PathBuf {
    let mut p = project_root();
    p.push("tmp");
    p.push("longcat_tokenizer");
    p.push("tokenizer.json");
    p
}

fn prompts_json_path() -> PathBuf {
    let mut p = project_root();
    p.push("fixtures");
    p.push("tokenizer");
    p.push("prompts.json");
    p
}

fn load_prompts() -> Option<Vec<String>> {
    let p = prompts_json_path();
    if !p.exists() {
        return None;
    }
    let raw = fs::read_to_string(&p).expect("read prompts.json");
    Some(serde_json::from_str(&raw).expect("parse prompts.json"))
}

fn run_max_len(max_len: usize) {
    let tok_path = tokenizer_json_path();
    if !tok_path.exists() {
        eprintln!(
            "skipping tokenizer parity test: {} not present (download from HF to enable)",
            tok_path.display()
        );
        return;
    }
    let Some(prompts) = load_prompts() else {
        eprintln!("skipping tokenizer parity test: prompts.txt fixture missing");
        return;
    };

    let fixture = common::load_fixture(&format!("tokenizer/L{max_len}"))
        .unwrap_or_else(|| panic!("fixture tokenizer/L{max_len} missing"));

    let expected_ids = fixture
        .get("out_input_ids")
        .expect("out_input_ids in fixture");
    let expected_mask = fixture
        .get("out_attention_mask")
        .expect("out_attention_mask in fixture");

    let mut tokenizer = Umt5Tokenizer::from_file(&tok_path).expect("load real tokenizer.json");

    let prompt_refs: Vec<&str> = prompts.iter().map(|s| s.as_str()).collect();
    let out = tokenizer
        .tokenize_padded(&prompt_refs, max_len, &Device::Cpu)
        .expect("tokenize_padded");

    assert_eq!(out.input_ids.dims(), expected_ids.dims());
    assert_eq!(out.attention_mask.dims(), expected_mask.dims());

    let actual_ids: Vec<i64> = out
        .input_ids
        .flatten_all()
        .unwrap()
        .to_vec1()
        .expect("ids to_vec1");
    let expected_ids_vec: Vec<i64> = expected_ids
        .flatten_all()
        .unwrap()
        .to_vec1()
        .expect("expected ids to_vec1");
    assert_eq!(
        actual_ids, expected_ids_vec,
        "input_ids mismatch at max_len={max_len}"
    );

    let actual_mask: Vec<i64> = out
        .attention_mask
        .flatten_all()
        .unwrap()
        .to_vec1()
        .expect("mask to_vec1");
    let expected_mask_vec: Vec<i64> = expected_mask
        .flatten_all()
        .unwrap()
        .to_vec1()
        .expect("expected mask to_vec1");
    assert_eq!(
        actual_mask, expected_mask_vec,
        "attention_mask mismatch at max_len={max_len}"
    );
}

#[test]
fn tokenizer_parity_l16() {
    run_max_len(16);
}

#[test]
fn tokenizer_parity_l64() {
    run_max_len(64);
}

#[test]
fn tokenizer_parity_l512() {
    run_max_len(512);
}

