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
