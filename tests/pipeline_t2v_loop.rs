//! Fixture-driven parity for the production t2v inner loop:
//! single DiT call per step on a doubled batch, chunked, CFG-Zero
//! mix, sign-negated, scheduler-stepped.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::dit::{LongCatDitConfig, LongCatVideoTransformer3D};
use caaaat_rs::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use caaaat_rs::pipeline::text_to_video::denoise_t2v;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py pipeline_t2v_loop` from the project root";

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

fn check_t2v_loop(rel: &str) {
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

    let traj = denoise_t2v(
        &model,
        &mut scheduler,
        &fix["in_initial_latents"],
        &fix["in_prompt_embeds_cat"],
        None,  // no encoder_attention_mask in this fixture
        false, // text_tokens_zero_pad=False for the t2v config
        guidance_scale,
        DType::F32,
    )
    .expect("denoise_t2v");

    let expected = &fix["out_trajectory"];
    for i in 0..=n_steps {
        let want = expected.get(i).expect("traj slice");
        // CFG-Zero amplifies errors similarly to vanilla CFG; the
        // per-step tolerance widens with each step.
        assert_allclose(
            &traj[i],
            &want,
            5e-3,
            5e-3,
            &format!("{rel}/step{i}"),
        );
    }
}

#[test]
fn pipeline_t2v_loop_cfg_zero_tiny() {
    check_t2v_loop("pipeline_t2v_loop/cfg_zero_tiny");
}

/// B=2 guard for CFG-Zero: optimized_scale is a per-batch reduction and
/// the st_star broadcast is batch-sensitive. The upstream Python
/// `st_star.view(B, 1, 1, 1)` actually errors at runtime for B>1
/// (broadcast misalignment against the 5D noise tensor); our Rust
/// `reshape((B,1,1,1,1))` expresses the right intent. This test pins
/// that intent against a Python fixture that uses the corrected 5D
/// reshape.
#[test]
fn pipeline_t2v_loop_cfg_zero_b2() {
    check_t2v_loop("pipeline_t2v_loop/cfg_zero_b2");
}
