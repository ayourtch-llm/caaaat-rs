//! End-to-end fixture parity for the denoising loop.
//!
//! Runs scheduler + DiT for `num_steps` Euler steps and compares each
//! intermediate latent against the matching Python trajectory snapshot.
//! If everything ports correctly, the Rust trajectory should follow the
//! Python one to within accumulated fp32 noise.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::dit::{LongCatDitConfig, LongCatVideoTransformer3D};
use caaaat_rs::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use caaaat_rs::pipeline::text_to_video::{denoise, denoise_cfg};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py pipeline_loop` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_meta(t: &Tensor) -> Vec<usize> {
    t.to_vec1::<i64>()
        .expect("meta i64[N]")
        .into_iter()
        .map(|v| v as usize)
        .collect()
}

#[test]
fn pipeline_loop_tiny() {
    let rel = "pipeline/loop_tiny";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };

    let cfg_vals = read_meta(&fix["meta_cfg"]);
    let cfg = LongCatDitConfig {
        in_channels: cfg_vals[0],
        out_channels: cfg_vals[1],
        hidden_size: cfg_vals[2],
        depth: cfg_vals[3],
        num_heads: cfg_vals[4],
        caption_channels: cfg_vals[5],
        mlp_ratio: cfg_vals[6],
        adaln_tembed_dim: cfg_vals[7],
        frequency_embedding_size: cfg_vals[8],
        patch_size: (cfg_vals[9], cfg_vals[10], cfg_vals[11]),
    };
    let n_steps = read_meta(&fix["meta_n_steps"])[0];

    let model =
        LongCatVideoTransformer3D::new(cfg, vb_from(&fix)).expect("DiT::new");

    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(7.0, 1000, &Device::Cpu).expect("scheduler::new");
    scheduler
        .set_timesteps(n_steps, None, &Device::Cpu)
        .expect("set_timesteps");

    let initial = &fix["in_initial_latents"];
    let enc = &fix["in_encoder"];
    let traj = denoise(&model, &mut scheduler, initial, enc).expect("denoise");
    assert_eq!(traj.len(), n_steps + 1);

    let expected = &fix["out_trajectory"]; // (n_steps+1, B, C, T, H, W)
    for i in 0..=n_steps {
        let want = expected.get(i).expect("traj slice");
        // Each step compounds the noise of the previous, so widen tolerance
        // a touch beyond the per-step DiT tolerance.
        assert_allclose(
            &traj[i],
            &want,
            1e-3,
            1e-3,
            &format!("pipeline/loop_tiny/step{i}"),
        );
    }
}

#[test]
fn pipeline_cfg_tiny() {
    let rel = "pipeline/cfg_tiny";
    let Some(fix) = load_fixture(rel) else {
        eprintln!("skipping {rel}: fixture missing — {HINT}");
        return;
    };

    let cfg_vals = read_meta(&fix["meta_cfg"]);
    let cfg = LongCatDitConfig {
        in_channels: cfg_vals[0],
        out_channels: cfg_vals[1],
        hidden_size: cfg_vals[2],
        depth: cfg_vals[3],
        num_heads: cfg_vals[4],
        caption_channels: cfg_vals[5],
        mlp_ratio: cfg_vals[6],
        adaln_tembed_dim: cfg_vals[7],
        frequency_embedding_size: cfg_vals[8],
        patch_size: (cfg_vals[9], cfg_vals[10], cfg_vals[11]),
    };
    let n_steps = read_meta(&fix["meta_n_steps"])[0];
    let guidance_scale = read_meta(&fix["meta_guidance_scale_x100"])[0] as f64 / 100.0;

    let model = LongCatVideoTransformer3D::new(cfg, vb_from(&fix)).expect("DiT::new");
    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(7.0, 1000, &Device::Cpu).expect("scheduler::new");
    scheduler
        .set_timesteps(n_steps, None, &Device::Cpu)
        .expect("set_timesteps");

    let traj = denoise_cfg(
        &model,
        &mut scheduler,
        &fix["in_initial_latents"],
        &fix["in_encoder_cond"],
        &fix["in_encoder_uncond"],
        guidance_scale,
    )
    .expect("denoise_cfg");

    let expected = &fix["out_trajectory"];
    for i in 0..=n_steps {
        let want = expected.get(i).expect("cfg traj slice");
        // CFG amplifies errors by `guidance_scale`, so widen tolerance.
        assert_allclose(
            &traj[i],
            &want,
            5e-3,
            5e-3,
            &format!("pipeline/cfg_tiny/step{i}"),
        );
    }
}
