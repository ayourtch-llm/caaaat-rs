//! Real-weights end-to-end smoke for the avatar pipeline.
//!
//! Loads the shipped checkpoints (~50 GB mmap'd together) and walks
//! the at2v path far enough to confirm every state-dict key matches:
//!
//!   * `tmp/LongCat-Video-weights/tokenizer/tokenizer.json`
//!   * `tmp/LongCat-Video-weights/text_encoder/model-0000?-of-00005.safetensors`
//!   * `tmp/LongCat-Video-weights/vae/diffusion_pytorch_model.safetensors`
//!   * `tmp/LongCat-Video-Avatar-1.5/base_model/diffusion_pytorch_model-*.safetensors`
//!
//! Two tests:
//!
//!   * [`smoke_load_all_real_weights`] — load every model, tokenize +
//!     encode a 1-token prompt through UMT5, encode a tiny image
//!     through VAE, run `prepare_audio_hidden_states` on a synthetic
//!     audio_embs tensor. Confirms every state-dict prefix our port
//!     names matches the shipped checkpoint. ~3-5 min on CPU
//!     (dominated by the first-touch page-in of the mmap'd shards).
//!
//!   * [`smoke_avatar_at2v_1_step_real_weights`] — one full denoising
//!     step through the avatar DiT (`generate_at2v_with_embeds` with
//!     `num_inference_steps=1`) at the smallest meaningful spatial
//!     size (32x32 → 2x2 patch tokens). This actually exercises the
//!     dual-CFG forward chain. Marked `#[ignore]` — opt-in via
//!     `cargo test ... -- --ignored` because each forward at the
//!     shipped avatar-1.5 scale (depth=48, hidden=4096) is several
//!     minutes on CPU.
//!
//! Both tests skip with a log line when the checkpoint directories
//! are not present.

use std::path::PathBuf;

use caaaat_rs::modules::avatar::dit::{
    LongCatAvatarDitConfig, LongCatVideoAvatarTransformer3D,
};
use caaaat_rs::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use caaaat_rs::modules::text_encoder::umt5::{Umt5EncoderConfig, Umt5EncoderStack};
use caaaat_rs::modules::vae::encoder_decoder::{AutoencoderKLWan, AutoencoderKLWanConfig};
use caaaat_rs::pipeline::audio_to_video::generate_at2v_with_embeds;
use caaaat_rs::pipeline::text_to_video::{T2VConfig, encode_prompt};
use caaaat_rs::text_processing::Umt5Tokenizer;
use caaaat_rs::weights::open_sharded_safetensors;
use caaaat_rs::weights_overlay::{lora_coverage_check, open_sharded_safetensors_int8};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn tokenizer_path() -> Option<PathBuf> {
    let p = project_root()
        .join("tmp/LongCat-Video-weights/tokenizer/tokenizer.json");
    if p.exists() { Some(p) } else { None }
}

fn umt5_shard_paths() -> Option<Vec<PathBuf>> {
    let root = project_root().join("tmp/LongCat-Video-weights/text_encoder");
    let mut paths = Vec::with_capacity(5);
    for i in 1..=5 {
        let p = root.join(format!("model-0000{i}-of-00005.safetensors"));
        if !p.exists() {
            return None;
        }
        paths.push(p);
    }
    Some(paths)
}

fn vae_path() -> Option<PathBuf> {
    let p = project_root()
        .join("tmp/LongCat-Video-weights/vae/diffusion_pytorch_model.safetensors");
    if p.exists() { Some(p) } else { None }
}

fn avatar_dit_dir() -> Option<PathBuf> {
    let p = project_root().join("tmp/LongCat-Video-Avatar-1.5/base_model");
    if p.exists() { Some(p) } else { None }
}

fn dmd_lora_path() -> Option<PathBuf> {
    let p = project_root().join("tmp/LongCat-Video-Avatar-1.5/lora/dmd_lora.safetensors");
    if p.exists() { Some(p) } else { None }
}

fn avatar_int8_dir() -> Option<PathBuf> {
    let p = project_root().join("tmp/LongCat-Video-Avatar-1.5/base_model_int8");
    if p.exists() { Some(p) } else { None }
}

/// Best-effort skip helper: returns false (and prints a skip message)
/// if any required checkpoint isn't on disk.
fn require_all_checkpoints() -> bool {
    let missing: Vec<&str> = [
        ("tokenizer", tokenizer_path().is_some()),
        ("UMT5 shards", umt5_shard_paths().is_some()),
        ("VAE", vae_path().is_some()),
        ("avatar DiT", avatar_dit_dir().is_some()),
    ]
    .iter()
    .filter(|(_, ok)| !ok)
    .map(|(name, _)| *name)
    .collect();
    if !missing.is_empty() {
        eprintln!(
            "skipping real-weights smoke: missing checkpoints: {:?}\n\
             Download via the README's huggingface-cli command; smaller subset:\n  \
             see tmp/handover7.md item #1 for what's needed.",
            missing
        );
        return false;
    }
    true
}

#[test]
fn smoke_load_all_real_weights() {
    if !require_all_checkpoints() {
        return;
    }
    let device = Device::Cpu;

    // 1. Tokenizer.
    let mut tokenizer = Umt5Tokenizer::from_file(tokenizer_path().unwrap())
        .expect("Umt5Tokenizer::from_file");

    // 2. UMT5 from 5 sharded safetensors. The HF state-dict for
    //    UMT5EncoderModel prefixes keys with `encoder.` (no `model.`
    //    prefix because the checkpoint was saved as the encoder-only
    //    variant) — verify with the index.json `weight_map`.
    let umt5_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &umt5_shard_paths().unwrap(),
            DType::F32,
            &device,
        )
        .expect("open UMT5 shards")
    };
    let umt5_cfg = Umt5EncoderConfig::umt5_xxl();
    let umt5 = Umt5EncoderStack::new_with_embed(
        &umt5_cfg,
        umt5_vb.pp("encoder"),
        umt5_vb.pp("shared"),
    )
    .expect("Umt5EncoderStack::new_with_embed against real weights");

    // 3. VAE — single-shard safetensors.
    let vae_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &[vae_path().unwrap()],
            DType::F32,
            &device,
        )
        .expect("open VAE safetensors")
    };
    let vae_cfg = AutoencoderKLWanConfig::longcat();
    let vae = AutoencoderKLWan::new(vae_cfg, vae_vb)
        .expect("AutoencoderKLWan::new against real weights");

    // 4. Avatar DiT — sharded loader (already used by weights_smoke).
    let dit_vb = unsafe {
        open_sharded_safetensors(&avatar_dit_dir().unwrap(), &device)
            .expect("open avatar DiT shards")
    };
    let dit_cfg = LongCatAvatarDitConfig::defaults_avatar_1_5();
    let dit = LongCatVideoAvatarTransformer3D::new(dit_cfg, dit_vb)
        .expect("LongCatVideoAvatarTransformer3D::new against real weights");

    // 5. Cheap functional smokes that don't require a DiT forward:
    //
    //   a) encode_prompt: tokenize + run UMT5 on a 4-token prompt.
    //      The UMT5-XXL model is huge but this is just a single
    //      forward pass on a (1, 8) input — should take well under
    //      a minute even on CPU.
    let prompt_out = encode_prompt(
        &mut tokenizer,
        &umt5,
        &["hello world"],
        None,
        1,
        8, // max_sequence_length
        &device,
        DType::F32,
    )
    .expect("encode_prompt");
    let (b, one, t, d) = prompt_out.prompt_embeds.dims4().expect("dims4");
    assert_eq!(b, 1);
    assert_eq!(one, 1);
    assert_eq!(t, 8);
    assert_eq!(d, 4096);
    let flat = prompt_out
        .prompt_embeds
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec1");
    assert!(
        flat.iter().all(|v| v.is_finite()),
        "encode_prompt produced NaN/Inf"
    );

    //   b) VAE: encode a tiny (1, 3, 1, 32, 32) image, verify the
    //      latent shape is (1, 16, 1, 4, 4) (spatial 8x downsample,
    //      no temporal compression for T=1 → T_lat=1).
    let img = Tensor::zeros((1, 3, 1, 32, 32), DType::F32, &device).expect("zeros img");
    let enc = vae.encode(&img).expect("vae.encode");
    let dims = enc.dims();
    // `encode` returns the (B, 2*z_dim, T_lat, H_lat, W_lat) posterior
    // params (mean + logvar concatenated along the channel axis).
    assert_eq!(dims, &[1, 32, 1, 4, 4], "VAE encode shape mismatch: {dims:?}");

    //   c) Avatar DiT: prepare_audio_hidden_states from a small
    //      synthetic audio_embs. n_t=2 → t_audio=5.
    let n_t = 2;
    let audio_embs = Tensor::zeros((1, 5, 5, 5, 1280), DType::F32, &device)
        .expect("zeros audio_embs");
    let audio_hidden = dit
        .prepare_audio_hidden_states(&audio_embs, n_t, 0)
        .expect("prepare_audio_hidden_states");
    let (bt, m_audio, output_dim) = audio_hidden.dims3().expect("dims3");
    assert_eq!(bt, 1 * n_t, "expected (B*N_t,...) audio_hidden");
    assert_eq!(output_dim, 768);
    assert!(m_audio > 0);

    eprintln!(
        "smoke_load_all_real_weights: all 4 checkpoints load, encode_prompt + VAE.encode + \
         prepare_audio_hidden_states all produce correct shapes."
    );
}

/// Coverage check for the DMD LoRA against the shipped avatar base model.
/// Confirms every LoRA module in `dmd_lora.safetensors` finds a matching
/// `<module>.weight` in the avatar checkpoint. Cheap (just mmap metadata),
/// no tensor materialization.
#[test]
fn smoke_dmd_lora_coverage() {
    let Some(dit_dir) = avatar_dit_dir() else {
        eprintln!("skipping: avatar base_model dir not present");
        return;
    };
    let Some(lora_path) = dmd_lora_path() else {
        eprintln!("skipping: DMD LoRA not present");
        return;
    };
    let stats = lora_coverage_check(&dit_dir, &lora_path).expect("lora_coverage_check");
    eprintln!(
        "smoke_dmd_lora_coverage: merged={} skipped={}",
        stats.merged,
        stats.skipped.len()
    );
    assert!(stats.merged > 0, "no LoRA modules matched the base — wrong avatar dir?");
    // Empirically the shipped DMD LoRA covers all 336 of its module
    // paths against the avatar-1.5 base, so any miss is a real bug
    // (renamed module, mismatched checkpoint version, etc.).
    assert!(
        stats.skipped.is_empty(),
        "{} LoRA modules did not match the base; first 5: {:?}",
        stats.skipped.len(),
        stats.skipped.iter().take(5).collect::<Vec<_>>()
    );
}

/// Coverage check for the INT8 avatar checkpoint: opens
/// `base_model_int8/`, dequantizes all 633 `*.weight_int8` modules
/// into BF16 overrides, and structurally instantiates the avatar DiT
/// to confirm every state-dict key the Rust port expects is present
/// (either as a dequant override or as an mmap'd non-quant tensor).
///
/// Slow on first run (must page in ~12.5 GB of mmap'd I8 plus compute
/// 633 dequants). Marked `#[ignore]` so the default `cargo test` sweep
/// skips it; run explicitly with
/// `cargo test --release --test avatar_real_weights_smoke smoke_int8_avatar_coverage -- --ignored --nocapture`.
#[test]
#[ignore]
fn smoke_int8_avatar_coverage() {
    let Some(dir) = avatar_int8_dir() else {
        eprintln!("skipping smoke_int8_avatar_coverage: base_model_int8 dir not present");
        return;
    };
    let device = Device::Cpu;
    let t = std::time::Instant::now();
    let (vb, stats) =
        unsafe { open_sharded_safetensors_int8(&dir, DType::BF16, &device) }
            .expect("open_sharded_safetensors_int8");
    eprintln!(
        "smoke_int8_avatar_coverage: dequant {} modules in {:.1}s",
        stats.modules,
        t.elapsed().as_secs_f64()
    );
    assert!(
        stats.modules >= 600,
        "expected ~633 INT8 modules in avatar-1.5 base_model_int8, got {}",
        stats.modules
    );
    let t = std::time::Instant::now();
    let _dit = LongCatVideoAvatarTransformer3D::new(
        LongCatAvatarDitConfig::defaults_avatar_1_5(),
        vb,
    )
    .expect("Avatar DiT::new (INT8 overlay)");
    eprintln!(
        "smoke_int8_avatar_coverage: DiT::new from INT8 overlay in {:.1}s",
        t.elapsed().as_secs_f64()
    );
}

/// Opt-in (slow) full-forward smoke: 1 dual-CFG denoising step on a
/// 32x32, 5-frame latent input through the real avatar pipeline.
/// Several minutes on CPU.
#[test]
#[ignore]
fn smoke_avatar_at2v_1_step_real_weights() {
    if !require_all_checkpoints() {
        return;
    }
    let device = Device::Cpu;

    let mut tokenizer = Umt5Tokenizer::from_file(tokenizer_path().unwrap())
        .expect("Umt5Tokenizer::from_file");
    let umt5_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &umt5_shard_paths().unwrap(),
            DType::F32,
            &device,
        )
        .expect("open UMT5 shards")
    };
    let umt5_cfg = Umt5EncoderConfig::umt5_xxl();
    let umt5 = Umt5EncoderStack::new_with_embed(
        &umt5_cfg,
        umt5_vb.pp("encoder"),
        umt5_vb.pp("shared"),
    )
    .expect("Umt5EncoderStack::new_with_embed");
    let vae_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &[vae_path().unwrap()],
            DType::F32,
            &device,
        )
        .expect("open VAE")
    };
    let vae = AutoencoderKLWan::new(AutoencoderKLWanConfig::longcat(), vae_vb)
        .expect("VAE::new");
    let dit_vb = unsafe {
        open_sharded_safetensors(&avatar_dit_dir().unwrap(), &device)
            .expect("open avatar DiT shards")
    };
    let dit = LongCatVideoAvatarTransformer3D::new(
        LongCatAvatarDitConfig::defaults_avatar_1_5(),
        dit_vb,
    )
    .expect("Avatar DiT::new");

    // Encode tiny prompt + negative.
    let prompt_out = encode_prompt(
        &mut tokenizer,
        &umt5,
        &["a person speaking"],
        Some(&["bad quality"]),
        1,
        16,
        &device,
        DType::F32,
    )
    .expect("encode_prompt");

    // Synthetic audio_embs: 5 t_audio frames (matches n_t=2 latent
    // frames after vae_scale=4).
    let audio_embs = Tensor::zeros((1, 5, 5, 5, 1280), DType::F32, &device)
        .expect("zeros audio_embs");

    // Smallest meaningful at2v shape: 32x32 spatial → 2x2 patch tokens
    // after the 16x spatial downsample (8x VAE + 2x patch).
    // num_frames=5 → n_t=2 latent frames.
    let height = 32;
    let width = 32;
    let num_frames = 5;
    let num_inference_steps = 1;

    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(7.0, 1000, &device).expect("scheduler");
    let t2v_cfg = T2VConfig::longcat_defaults();

    let pos_embeds = &prompt_out.prompt_embeds;
    let neg_embeds = prompt_out
        .negative_prompt_embeds
        .as_ref()
        .expect("neg_embeds");
    let pos_mask = Some(&prompt_out.prompt_attention_mask);
    let neg_mask = prompt_out.negative_prompt_attention_mask.as_ref();

    let final_video = generate_at2v_with_embeds(
        &dit,
        &vae,
        &mut scheduler,
        pos_embeds,
        neg_embeds,
        pos_mask,
        neg_mask,
        &audio_embs,
        height,
        width,
        num_frames,
        num_inference_steps,
        4.0,
        4.0,
        false, // enhance_hf — skipped for the 1-step smoke (no t > 500 anyway)
        false, // use_distill — standard linspace sigmas
        &t2v_cfg,
        &device,
        None,
        DType::F32,
        DType::F32,
    )
    .expect("generate_at2v_with_embeds");

    // Output is (B, T, H, W, 3) f32 in [0, 1].
    let dims = final_video.dims();
    assert_eq!(dims.len(), 5, "expected (B, T, H, W, 3) output");
    assert_eq!(dims[0], 1);
    assert_eq!(dims[4], 3);
    assert_eq!(dims[2], height as usize);
    assert_eq!(dims[3], width as usize);

    let flat = final_video
        .flatten_all()
        .expect("flatten")
        .to_vec1::<f32>()
        .expect("vec1");
    let any_finite_nonzero = flat.iter().any(|v| v.is_finite() && *v != 0.0);
    let all_finite = flat.iter().all(|v| v.is_finite());
    assert!(all_finite, "avatar at2v output contains NaN/Inf");
    assert!(
        any_finite_nonzero,
        "avatar at2v output is all zeros — suspicious for a real-weights forward"
    );
    eprintln!(
        "smoke_avatar_at2v_1_step_real_weights: 1-step at2v at 32x32x5 succeeded, \
         output shape {:?}, all-finite, non-trivial.",
        dims
    );
}
