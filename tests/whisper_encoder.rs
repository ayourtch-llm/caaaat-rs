//! Fixture-driven parity test for the Whisper encoder (conv stem +
//! learned positional add + N pre-norm self-attention blocks + final
//! `layer_norm`). HF state-dict keys map directly to ours, and we cross-
//! check every `output_hidden_states` entry.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::whisper::{WhisperEncoder, WhisperEncoderConfig};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    whisper_encoder` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    let cfg = WhisperEncoderConfig {
        d_model: read_scalar(&fix["meta_d_model"]),
        encoder_layers: read_scalar(&fix["meta_encoder_layers"]),
        encoder_attention_heads: read_scalar(&fix["meta_encoder_attention_heads"]),
        encoder_ffn_dim: read_scalar(&fix["meta_encoder_ffn_dim"]),
        max_source_positions: read_scalar(&fix["meta_max_source_positions"]),
        num_mel_bins: read_scalar(&fix["meta_n_mels"]),
        layer_norm_eps: 1e-5,
    };
    let encoder = WhisperEncoder::new(cfg, vb_from(&fix)).expect("WhisperEncoder::new");

    // Single-pass forward (returns final layer_norm output).
    let out = encoder
        .forward(&fix["in_input_features"])
        .expect("encoder.forward");
    assert_allclose(&out, &fix["out_last_hidden"], 5e-5, 5e-5, rel);

    // All hidden states via forward_with_hiddens — must match HF's
    // `output_hidden_states=True` ordering: indices 0..L are pre-layer
    // states (so [0] is the conv+pos sum), index L is post-`layer_norm`.
    let hiddens = encoder
        .forward_with_hiddens(&fix["in_input_features"])
        .expect("encoder.forward_with_hiddens");
    let expected_len = cfg.encoder_layers + 1;
    assert_eq!(
        hiddens.len(),
        expected_len,
        "[{rel}] hidden count mismatch: got {}, expected {}",
        hiddens.len(),
        expected_len
    );
    for i in 0..expected_len {
        let key = format!("out_hidden_{i}");
        let label = format!("{rel}#hidden[{i}]");
        assert_allclose(&hiddens[i], &fix[&key], 5e-5, 5e-5, &label);
    }
}

#[test]
fn b1_m16_t48_d64_l4_h4() {
    check("whisper_encoder/b1_m16_t48_d64_l4_h4");
}

#[test]
fn b2_m16_t64_d96_l6_h4() {
    check("whisper_encoder/b2_m16_t64_d96_l6_h4");
}
