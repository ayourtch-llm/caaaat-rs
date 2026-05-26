//! Fixture-driven parity tests for FlowMatchEulerDiscreteScheduler.

mod common;

use caaaat_rs::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use candle_core::Device;
use common::{assert_allclose, load_fixture};

const FIXTURE_HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py scheduler` from the project root";

const SHIFT: f64 = 7.0;
const NUM_TRAIN: usize = 1000;

fn make() -> FlowMatchEulerDiscreteScheduler {
    FlowMatchEulerDiscreteScheduler::new(SHIFT, NUM_TRAIN, &Device::Cpu).expect("scheduler::new")
}

fn read_i64_scalar(t: &candle_core::Tensor) -> usize {
    let v = t.to_vec1::<i64>().expect("i64[1]");
    v[0] as usize
}

fn check_set_timesteps(rel: &str, custom: bool) {
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {FIXTURE_HINT}");
        return;
    };
    let n_steps = read_i64_scalar(&fix["meta_n_steps"]);
    let expected_timesteps = &fix["out_timesteps"];
    let expected_sigmas = &fix["out_sigmas"];

    let mut sch = make();
    if custom {
        let in_sigmas: Vec<f32> = fix["in_sigmas"]
            .to_vec1::<f32>()
            .expect("in_sigmas as f32");
        sch.set_timesteps(n_steps, Some(&in_sigmas), &Device::Cpu)
            .expect("set_timesteps");
    } else {
        sch.set_timesteps(n_steps, None, &Device::Cpu)
            .expect("set_timesteps");
    }

    // sigmas/timesteps are pure linear-shift math on small f32 — tight tolerance.
    assert_allclose(&sch.timesteps, expected_timesteps, 1e-5, 1e-5, &format!("{rel}/timesteps"));
    assert_allclose(&sch.sigmas, expected_sigmas, 1e-6, 1e-6, &format!("{rel}/sigmas"));
}

#[test]
fn set_timesteps_n4() {
    check_set_timesteps("scheduler/set_timesteps_n4", false);
}
#[test]
fn set_timesteps_n16() {
    check_set_timesteps("scheduler/set_timesteps_n16", false);
}
#[test]
fn set_timesteps_n50() {
    check_set_timesteps("scheduler/set_timesteps_n50", false);
}
#[test]
fn set_timesteps_custom() {
    check_set_timesteps("scheduler/set_timesteps_custom", true);
}

#[test]
fn step_loop_n8() {
    let rel = "scheduler/step_loop_n8";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {FIXTURE_HINT}");
        return;
    };
    let n_steps = read_i64_scalar(&fix["meta_n_steps"]);

    // The fixture's first dim is the step axis (length n_steps).
    let in_samples = &fix["in_samples"]; // (N, B, C, H, W)
    let in_model_outs = &fix["in_model_outs"];
    let in_timesteps = &fix["in_timesteps"]; // (N,) f32
    let expected_out = &fix["out_samples"];

    let timesteps_vec: Vec<f32> = in_timesteps.to_vec1::<f32>().expect("timesteps f32");

    let mut sch = make();
    sch.set_timesteps(n_steps, None, &Device::Cpu)
        .expect("set_timesteps");

    for i in 0..n_steps {
        let sample = in_samples.get(i).expect("sample slice");
        let model_out = in_model_outs.get(i).expect("model_out slice");
        let expected = expected_out.get(i).expect("expected slice");

        let got = sch
            .step(&model_out, timesteps_vec[i], &sample)
            .expect("step");
        assert_allclose(&got, &expected, 1e-5, 1e-5, &format!("{rel}/step{i}"));
    }
}

/// Unit test for `enhance_hf`: reproduces the upstream's
/// `filter(t > 500) + linspace(500, 0, 10, endpoint=False)` augmentation
/// against the hand-computed expected output.
#[test]
fn enhance_hf_shape_and_values() {
    let device = Device::Cpu;
    let mut sch = make();
    // Start with 20 inference steps so we have some > 500 (early
    // schedule timesteps are typically near num_train_timesteps=1000).
    sch.set_timesteps(20, None, &device).expect("set_timesteps");
    let before_ts: Vec<f32> = sch.timesteps.to_vec1::<f32>().expect("before ts");

    sch.enhance_hf(500.0, 0.0, 10, &device).expect("enhance_hf");

    let after_ts: Vec<f32> = sch.timesteps.to_vec1::<f32>().expect("after ts");
    let after_sg: Vec<f32> = sch.sigmas.to_vec1::<f32>().expect("after sg");

    let kept: Vec<f32> = before_ts.iter().copied().filter(|&t| t > 500.0).collect();
    let expected_tail: Vec<f32> = (0..10).map(|i| 500.0 - 50.0 * i as f32).collect();
    let mut expected_ts: Vec<f32> = kept.clone();
    expected_ts.extend(&expected_tail);

    assert_eq!(
        after_ts.len(),
        expected_ts.len(),
        "expected {} timesteps, got {}",
        expected_ts.len(),
        after_ts.len()
    );
    for (i, (&a, &e)) in after_ts.iter().zip(expected_ts.iter()).enumerate() {
        assert!(
            (a - e).abs() < 1e-4,
            "timesteps[{i}] = {a}, expected {e}"
        );
    }

    // Sigmas = timesteps / 1000, with a trailing 0.
    assert_eq!(after_sg.len(), expected_ts.len() + 1);
    for (i, &s) in after_sg.iter().enumerate() {
        let expected_s = if i == after_sg.len() - 1 {
            0.0
        } else {
            expected_ts[i] / 1000.0
        };
        assert!(
            (s - expected_s).abs() < 1e-6,
            "sigmas[{i}] = {s}, expected {expected_s}"
        );
    }

    // Last tail value before the trailing 0 should be 50.0 (since
    // linspace(500, 0, 10, endpoint=False) = [500, 450, 400, ..., 50]).
    assert!((after_ts[after_ts.len() - 1] - 50.0).abs() < 1e-4);
}

/// Distill sigmas for the avatar-v1.5 path. Numeric reference computed
/// by the Python pipeline (`get_timesteps_sigmas(8, use_distill=True,
/// model_type="avatar-v1.5")` against the LongCat 1000-step scheduler).
#[test]
fn avatar_v15_distill_sigmas_k8() {
    use caaaat_rs::pipeline::text_to_video::avatar_v15_distill_sigmas;
    let sigmas = avatar_v15_distill_sigmas(8, 8, 1000);
    let expected = [
        1.000000, 0.874875, 0.749750, 0.624625, 0.499499, 0.374374, 0.249249, 0.124124,
    ];
    assert_eq!(sigmas.len(), expected.len());
    for (i, (&got, &exp)) in sigmas.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got - exp).abs() < 1e-5,
            "distill sigma[{i}] = {got}, expected {exp}"
        );
    }
}
