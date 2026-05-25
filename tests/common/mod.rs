//! Helpers shared by the fixture-driven integration tests.

use std::collections::HashMap;
use std::path::PathBuf;

use candle_core::{Device, Result, Tensor};

/// Returns `(project_root)/fixtures/<rel>.safetensors`.
pub fn fixture_path(rel: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("fixtures");
    p.push(format!("{rel}.safetensors"));
    p
}

/// Load every tensor in a fixture into a name -> Tensor map on CPU.
/// Returns `None` if the fixture file is missing (so tests can skip with a
/// helpful message rather than fail confusingly).
pub fn load_fixture(rel: &str) -> Option<HashMap<String, Tensor>> {
    let path = fixture_path(rel);
    if !path.exists() {
        return None;
    }
    Some(
        candle_core::safetensors::load(&path, &Device::Cpu)
            .unwrap_or_else(|e| panic!("failed to load fixture {}: {e}", path.display())),
    )
}

/// `assert!`-style allclose: panics if any element differs by more than the
/// tolerance, with a useful diagnostic message naming the worst offender.
pub fn assert_allclose(actual: &Tensor, expected: &Tensor, atol: f32, rtol: f32, label: &str) {
    let actual = to_f32_vec(actual).expect("to_f32_vec actual");
    let expected = to_f32_vec(expected).expect("to_f32_vec expected");
    assert_eq!(
        actual.len(),
        expected.len(),
        "[{label}] tensor length mismatch: {} vs {}",
        actual.len(),
        expected.len()
    );
    let mut worst_abs = 0.0_f32;
    let mut worst_rel = 0.0_f32;
    let mut worst_i = 0usize;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let abs = (a - e).abs();
        let rel = if e.abs() > 1e-30 { abs / e.abs() } else { 0.0 };
        let tol = atol + rtol * e.abs();
        if abs > tol && abs > worst_abs {
            worst_abs = abs;
            worst_rel = rel;
            worst_i = i;
        }
    }
    if worst_abs > 0.0 {
        panic!(
            "[{label}] allclose failed: worst at idx {worst_i}: actual={} expected={} abs_err={worst_abs} rel_err={worst_rel} (atol={atol} rtol={rtol})",
            actual[worst_i], expected[worst_i],
        );
    }
}

fn to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(candle_core::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}
