//! Fixture-driven parity test for the multitalk-mode
//! `get_attn_map_with_target` helper. The Rust port collapses Python's
//! `split_num=2` head chunking into a single dense pass; this test
//! pins that those are algebraically equivalent for the standard
//! `num_heads % split_num == 0` configurations the shipped avatar
//! checkpoint uses (4, 8, 32 heads — all divisible by 2).

mod common;

use caaaat_rs::modules::attention::get_attn_map_with_target;
use candle_core::{D, Tensor};
use common::{assert_allclose, load_fixture};

const HINT: &str = "run `tmp/venv/bin/python python/extract_fixtures.py \
                    get_attn_map_with_target` from the project root";

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

fn check(rel: &str) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };
    // Python lays the inputs out as (B, S, H, D); the Rust function takes
    // (B, H, S, D). Transpose dims 1↔2 before passing.
    let noise_q = fix["in_noise_q"].transpose(1, 2).expect("transpose noise_q");
    let key = fix["in_key"].transpose(1, 2).expect("transpose key");
    let masks = fix["in_masks"].clone();
    let s_per_frame = read_scalar(&fix["meta_s_per_frame"]);
    let expected = &fix["out_y"];

    let got = get_attn_map_with_target(&noise_q, &key, s_per_frame, &masks)
        .expect("get_attn_map_with_target");
    let got = got
        .contiguous()
        .and_then(|t| t.to_dtype(candle_core::DType::F32))
        .expect("got contig + f32");
    // The math runs a softmax in fp32 plus chained reductions; expect
    // ~1e-5 absolute drift between Python's split-into-chunks summation
    // and our single dense matmul.
    assert_allclose(&got, expected, 1e-5, 1e-5, rel);

    // Sanity: with disjoint masks that partition the full ref-frame token
    // set, the per-class outputs should sum (per query row) to a
    // mean-over-heads of softmax probabilities = exactly 1/class_num_in_
    // partition. We don't assert that here — the assert_allclose above is
    // the load-bearing check — but we do verify the output dims.
    let (rows, cols) = got.dims2().expect("got dims2");
    assert!(rows > 0 && cols > 0);
    let _ = D::Minus1; // keep candle import warning down if compiler trims
}

#[test]
fn b1_h4_sn6_d8_t3_y2_x2_c2() {
    check("get_attn_map_with_target/b1_h4_sn6_d8_t3_y2_x2_c2");
}

#[test]
fn b1_h8_sn12_d16_t4_y3_x3_c2() {
    check("get_attn_map_with_target/b1_h8_sn12_d16_t4_y3_x3_c2");
}

#[test]
fn b1_h4_sn8_d8_t3_y2_x4_c3() {
    check("get_attn_map_with_target/b1_h4_sn8_d8_t3_y2_x4_c3");
}
