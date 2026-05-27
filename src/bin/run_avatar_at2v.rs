//! caaaat-rs avatar at2v demo CLI.
//!
//! End-to-end audio-text-to-video binary. Wires up tokenizer, UMT5,
//! Whisper-Large v3, avatar DiT, and VAE; runs `generate_at2v_with_embeds`;
//! writes the decoded video as PNG frames.
//!
//! Default checkpoint layout (override with --weights-dir / --avatar-dir /
//! --whisper-path):
//!   tmp/LongCat-Video-weights/{vae,text_encoder,tokenizer,scheduler}/
//!   tmp/LongCat-Video-Avatar-1.5/base_model/        (6 sharded safetensors)
//!   tmp/LongCat-Video-Avatar-1.5/whisper-large-v3/model.safetensors
//!
//! Usage:
//!   cargo run --release --bin run_avatar_at2v -- \
//!     --prompt "a person speaking" \
//!     --wav path/to/audio.wav \
//!     --output-dir frames/
//!
//! With CUDA:
//!   cargo run --release --features cuda --bin run_avatar_at2v -- \
//!     --prompt "..." --wav ... --output-dir ... --device cuda

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use caaaat_rs::frame_writer::write_batched_frames_to_png;
use caaaat_rs::modules::avatar::dit::{
    LongCatAvatarDitConfig, LongCatVideoAvatarTransformer3D,
};
use caaaat_rs::modules::scheduler::FlowMatchEulerDiscreteScheduler;
use caaaat_rs::modules::text_encoder::umt5::{Umt5EncoderConfig, Umt5EncoderStack};
use caaaat_rs::modules::vae::encoder_decoder::{AutoencoderKLWan, AutoencoderKLWanConfig};
use caaaat_rs::modules::whisper::{
    WhisperEncoder, WhisperEncoderConfig, WhisperFeatureExtractor, layer_bucket_and_interpolate,
    window_audio_emb,
};
use caaaat_rs::audio_preprocess::loudness_norm;
use caaaat_rs::pipeline::audio_to_video::{
    generate_at2v_with_embeds, generate_at2v_with_embeds_and_latents,
    generate_avc_with_embeds_full_multitalk,
};
use caaaat_rs::pipeline::text_to_video::{T2VConfig, encode_prompt, frames_to_cond_video};
use caaaat_rs::text_processing::Umt5Tokenizer;
use caaaat_rs::weights::open_sharded_safetensors;
use caaaat_rs::weights_overlay::{
    open_sharded_safetensors_int8, open_sharded_safetensors_int8_with_lora,
    open_sharded_safetensors_with_lora,
};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use tracing::{info, warn};

#[derive(Debug, Clone)]
struct Args {
    prompt: String,
    negative_prompt: String,
    wav: PathBuf,
    output_dir: PathBuf,
    weights_dir: PathBuf,
    avatar_dir: PathBuf,
    whisper_path: PathBuf,
    height: usize,
    width: usize,
    num_frames: usize,
    steps: usize,
    text_cfg: f64,
    audio_cfg: f64,
    device: String,
    enhance_hf: bool,
    use_distill: bool,
    max_sequence_length: usize,
    skip_loudness_norm: bool,
    lora_path: Option<PathBuf>,
    lora_multiplier: f32,
    int8: bool,
    num_segments: usize,
    num_cond_frames: usize,
    use_kv_cache: bool,
    /// Path to a safetensors file containing a `(human_num, H, W)` F32
    /// tensor named `ref_target_masks`. When set, switches the avc
    /// segments to multitalk-mode CFG (three DiT calls per step).
    ref_target_masks: Option<PathBuf>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut prompt: Option<String> = None;
        let mut neg = "bad quality, blurry, low resolution, watermark, distorted".to_string();
        let mut wav: Option<PathBuf> = None;
        let mut output_dir = PathBuf::from("frames");
        let mut weights_dir = PathBuf::from("tmp/LongCat-Video-weights");
        let mut avatar_dir = PathBuf::from("tmp/LongCat-Video-Avatar-1.5/base_model");
        let mut whisper_path =
            PathBuf::from("tmp/LongCat-Video-Avatar-1.5/whisper-large-v3/model.safetensors");
        let mut height: usize = 480;
        let mut width: usize = 832;
        let mut num_frames: usize = 33;
        let mut steps: usize = 8;
        let mut text_cfg: f64 = 4.0;
        let mut audio_cfg: f64 = 4.0;
        let mut device = "cpu".to_string();
        let mut enhance_hf = true;
        let mut use_distill = false;
        let mut max_sequence_length: usize = 512;
        let mut skip_loudness_norm = false;
        let mut lora_path: Option<PathBuf> = None;
        let mut lora_multiplier: f32 = 1.0;
        let mut int8 = false;
        let mut num_segments: usize = 1;
        let mut num_cond_frames: usize = 13;
        // Upstream default is `use_kv_cache=True` for generate_avc.
        let mut use_kv_cache = true;
        let mut ref_target_masks: Option<PathBuf> = None;

        let mut iter = std::env::args().skip(1);
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--prompt" => prompt = iter.next(),
                "--neg-prompt" | "--negative-prompt" => {
                    neg = iter.next().ok_or_else(|| anyhow!("--neg-prompt requires value"))?
                }
                "--wav" => wav = iter.next().map(PathBuf::from),
                "--output-dir" | "-o" => {
                    output_dir =
                        iter.next().map(PathBuf::from).ok_or_else(|| anyhow!("--output-dir requires value"))?
                }
                "--weights-dir" => {
                    weights_dir =
                        iter.next().map(PathBuf::from).ok_or_else(|| anyhow!("--weights-dir requires value"))?
                }
                "--avatar-dir" => {
                    avatar_dir =
                        iter.next().map(PathBuf::from).ok_or_else(|| anyhow!("--avatar-dir requires value"))?
                }
                "--whisper-path" => {
                    whisper_path =
                        iter.next().map(PathBuf::from).ok_or_else(|| anyhow!("--whisper-path requires value"))?
                }
                "--height" => height = iter.next().unwrap_or_default().parse().context("--height")?,
                "--width" => width = iter.next().unwrap_or_default().parse().context("--width")?,
                "--num-frames" => {
                    num_frames = iter.next().unwrap_or_default().parse().context("--num-frames")?
                }
                "--steps" => steps = iter.next().unwrap_or_default().parse().context("--steps")?,
                "--text-cfg" => text_cfg = iter.next().unwrap_or_default().parse().context("--text-cfg")?,
                "--audio-cfg" => audio_cfg = iter.next().unwrap_or_default().parse().context("--audio-cfg")?,
                "--device" => {
                    device = iter.next().ok_or_else(|| anyhow!("--device requires value"))?
                }
                "--no-enhance-hf" => enhance_hf = false,
                "--use-distill" => {
                    // Just set the flag; the v1.5 distill defaults are
                    // applied after the argv loop completes so later
                    // --steps / --text-cfg / --audio-cfg flags can't
                    // silently override them. Matches the upstream
                    // run_demo_avatar_single_audio_to_video.py post-parse
                    // reset (codex #1 found order-dependent override bug).
                    use_distill = true;
                }
                "--max-sequence-length" => {
                    max_sequence_length =
                        iter.next().unwrap_or_default().parse().context("--max-sequence-length")?
                }
                "--skip-loudness-norm" => skip_loudness_norm = true,
                "--lora-path" => {
                    lora_path = Some(
                        iter.next()
                            .map(PathBuf::from)
                            .ok_or_else(|| anyhow!("--lora-path requires value"))?,
                    );
                }
                "--lora-multiplier" => {
                    lora_multiplier = iter
                        .next()
                        .unwrap_or_default()
                        .parse()
                        .context("--lora-multiplier")?;
                }
                "--no-lora" => lora_path = Some(PathBuf::new()),
                "--int8" => int8 = true,
                "--num-segments" => {
                    num_segments = iter
                        .next()
                        .unwrap_or_default()
                        .parse()
                        .context("--num-segments")?;
                }
                "--num-cond-frames" => {
                    num_cond_frames = iter
                        .next()
                        .unwrap_or_default()
                        .parse()
                        .context("--num-cond-frames")?;
                }
                "--use-kv-cache" => use_kv_cache = true,
                "--no-kv-cache" => use_kv_cache = false,
                "--ref-target-masks" => {
                    ref_target_masks = iter.next().map(PathBuf::from);
                }
                "--help" | "-h" => {
                    Self::print_help();
                    std::process::exit(0);
                }
                _ => bail!("unknown argument: {arg}"),
            }
        }

        let prompt = prompt.ok_or_else(|| anyhow!("--prompt is required"))?;
        let wav = wav.ok_or_else(|| anyhow!("--wav is required"))?;

        // Post-parse: apply the v1.5 distill invariants AFTER the argv
        // loop, so later flags can't override them silently. Matches
        // upstream run_demo_avatar_single_audio_to_video.py:71 reset.
        if use_distill {
            enhance_hf = false;
            text_cfg = 1.0;
            audio_cfg = 1.0;
            steps = 8;
        }

        // `--use-distill` implies the DMD LoRA: if no explicit --lora-path
        // was given, default to the bundled `lora/dmd_lora.safetensors`.
        // `--no-lora` (encoded as empty path) wins to allow ablation.
        let lora_path = match lora_path {
            Some(p) if p.as_os_str().is_empty() => None,
            Some(p) => Some(p),
            None if use_distill => {
                // Default location: a sibling of `avatar_dir` named `lora/`.
                let default = avatar_dir
                    .parent()
                    .map(|d| d.join("lora").join("dmd_lora.safetensors"))
                    .unwrap_or_else(|| {
                        PathBuf::from("tmp/LongCat-Video-Avatar-1.5/lora/dmd_lora.safetensors")
                    });
                if default.exists() {
                    Some(default)
                } else {
                    None
                }
            }
            None => None,
        };

        if num_segments < 1 {
            bail!("--num-segments must be >= 1");
        }
        if num_segments > 1 {
            if num_cond_frames == 0 {
                bail!("--num-cond-frames must be >= 1 for multi-segment runs");
            }
            if num_cond_frames >= num_frames {
                bail!(
                    "--num-cond-frames ({}) must be < --num-frames ({})",
                    num_cond_frames,
                    num_frames
                );
            }
        }

        Ok(Self {
            prompt,
            negative_prompt: neg,
            wav,
            output_dir,
            weights_dir,
            avatar_dir,
            whisper_path,
            height,
            width,
            num_frames,
            steps,
            text_cfg,
            audio_cfg,
            device,
            enhance_hf,
            use_distill,
            max_sequence_length,
            skip_loudness_norm,
            lora_path,
            lora_multiplier,
            int8,
            num_segments,
            num_cond_frames,
            use_kv_cache,
            ref_target_masks,
        })
    }

    fn print_help() {
        println!("caaaat-rs avatar at2v demo CLI");
        println!();
        println!("Required:");
        println!("  --prompt <STR>           Text prompt for video generation");
        println!("  --wav <PATH>             Audio file (16 kHz mono WAV)");
        println!();
        println!("Optional:");
        println!("  --negative-prompt <STR>  Negative prompt (default: 'bad quality, blurry, ...')");
        println!("  --output-dir <DIR>       Output dir for PNG frames (default: 'frames')");
        println!("  --height <N>             Output height (default: 480)");
        println!("  --width <N>              Output width (default: 832)");
        println!("  --num-frames <N>         Number of frames (default: 33; satisfies (N-1)%4==0+1)");
        println!("  --steps <N>              Inference steps (default: 8; avatar-1.5 distill default)");
        println!("  --text-cfg <F>           Text guidance scale (default: 4.0)");
        println!("  --audio-cfg <F>          Audio guidance scale (default: 4.0)");
        println!("  --device <cpu|cuda>      Compute device (default: cpu)");
        println!("  --no-enhance-hf          Disable enhance_hf schedule augmentation");
        println!("  --use-distill            Use avatar-v1.5 distillation schedule (8-step DMD2);");
        println!("                           also disables enhance_hf and sets text/audio cfg=1.0;");
        println!("                           auto-loads the DMD LoRA from <avatar_dir>/../lora/dmd_lora.safetensors");
        println!("  --lora-path <FILE>       Explicit LoRA file path; overrides --use-distill default");
        println!("  --no-lora                Disable LoRA loading even under --use-distill");
        println!("  --lora-multiplier <F>    LoRA delta scale (default 1.0; matches Python)");
        println!("  --int8                   Load INT8-quantized DiT (point --avatar-dir at base_model_int8);");
        println!("                           dequantizes weights on load. Composes with --use-distill /");
        println!("                           --lora-path — LoRA delta is merged on top of the dequant.");
        println!("  --num-segments <N>       Number of chained avc segments (default 1; >1 enables long-video).");
        println!("                           Total frames = num_frames + (num_segments-1)*(num_frames-num_cond_frames).");
        println!("  --num-cond-frames <K>    Overlap between segments (default 13; ignored if num_segments=1).");
        println!("  --use-kv-cache           Use KV-cache fast path for avc segments (default; upstream default).");
        println!("  --no-kv-cache            Disable KV-cache, recompute cond K/V at every step (slower).");
        println!("  --ref-target-masks <FILE> Safetensors file holding a (human_num, H, W) F32 tensor under");
        println!("                           the key 'ref_target_masks'. Enables multitalk-mode CFG on the");
        println!("                           avc segments (three DiT calls per step + per-speaker audio");
        println!("                           routing). Requires the wav to encode all speakers; the CLI");
        println!("                           tiles the single audio_emb across human_num.");
        println!("  --max-sequence-length N  UMT5 max tokens (default: 512)");
        println!("  --skip-loudness-norm     Skip BS.1770 loudness normalization");
        println!("  --weights-dir <DIR>      LongCat-Video weights dir (default: tmp/LongCat-Video-weights)");
        println!("  --avatar-dir <DIR>       Avatar DiT base_model dir");
        println!("  --whisper-path <FILE>    Whisper-Large model.safetensors");
        println!();
        println!("Example:");
        println!("  cargo run --release --bin run_avatar_at2v -- \\");
        println!("    --prompt 'A cat in a tuxedo telling a joke at a podium' \\");
        println!("    --wav speech.wav --output-dir cat_video/ \\");
        println!("    --num-frames 33 --steps 8");
    }
}

fn pick_device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        "cuda" => Device::new_cuda(0).context("Device::new_cuda(0)"),
        #[cfg(not(feature = "cuda"))]
        "cuda" => bail!("--device cuda requires building with `--features cuda`"),
        other => bail!("unknown device {other:?}; valid: cpu, cuda"),
    }
}

/// Read a WAV file and return mono f32 samples at the file's sample rate.
fn read_wav_mono(path: &PathBuf) -> Result<(Vec<f32>, u32)> {
    let reader = hound::WavReader::open(path).with_context(|| format!("open WAV {}", path.display()))?;
    let spec = reader.spec();
    let n_channels = spec.channels as usize;
    let sr = spec.sample_rate;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .into_samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .context("read float WAV samples")?,
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            let denom = (1i64 << (bits - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|r| r.map(|s| s as f32 / denom))
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("read int WAV samples")?
        }
    };

    let mono: Vec<f32> = if n_channels == 1 {
        samples
    } else {
        // Average across channels: samples are interleaved.
        let n_frames = samples.len() / n_channels;
        (0..n_frames)
            .map(|i| {
                let mut acc = 0.0f32;
                for c in 0..n_channels {
                    acc += samples[i * n_channels + c];
                }
                acc / n_channels as f32
            })
            .collect()
    };
    Ok((mono, sr))
}

/// Naive linear resampler. Good enough for speech at the precision the
/// downstream Whisper extractor needs. For higher fidelity swap in
/// `rubato` or similar.
fn resample_linear(samples: &[f32], from_sr: u32, to_sr: u32) -> Vec<f32> {
    if from_sr == to_sr {
        return samples.to_vec();
    }
    let ratio = from_sr as f64 / to_sr as f64;
    let out_len = (samples.len() as f64 / ratio) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_idx_f = i as f64 * ratio;
        let lo = src_idx_f.floor() as usize;
        let hi = (lo + 1).min(samples.len() - 1);
        let frac = (src_idx_f - lo as f64) as f32;
        let s = samples[lo] * (1.0 - frac) + samples[hi] * frac;
        out.push(s);
    }
    out
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse()?;
    info!(?args, "caaaat-rs avatar at2v demo starting");

    let device = pick_device(&args.device)?;
    let dtype = DType::F32;

    std::fs::create_dir_all(&args.output_dir)
        .with_context(|| format!("mkdir {}", args.output_dir.display()))?;

    // ---- 1. Tokenizer ----
    let t = Instant::now();
    let mut tokenizer = Umt5Tokenizer::from_file(args.weights_dir.join("tokenizer/tokenizer.json"))
        .context("Umt5Tokenizer::from_file")?;
    info!("tokenizer loaded in {:.1}s", t.elapsed().as_secs_f64());

    // ---- 2. UMT5 text encoder ----
    let t = Instant::now();
    let umt5_paths: Vec<PathBuf> = (1..=5)
        .map(|i| args.weights_dir.join(format!("text_encoder/model-0000{i}-of-00005.safetensors")))
        .collect();
    let umt5_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&umt5_paths, dtype, &device).context("UMT5 mmap")?
    };
    let umt5_cfg = Umt5EncoderConfig::umt5_xxl();
    let umt5 = Umt5EncoderStack::new_with_embed(
        &umt5_cfg,
        umt5_vb.pp("encoder"),
        umt5_vb.pp("shared"),
    )
    .context("Umt5EncoderStack::new_with_embed")?;
    info!("UMT5 loaded in {:.1}s", t.elapsed().as_secs_f64());

    // ---- 3. VAE ----
    let t = Instant::now();
    let vae_path = args.weights_dir.join("vae/diffusion_pytorch_model.safetensors");
    let vae_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[vae_path], dtype, &device).context("VAE mmap")?
    };
    let vae = AutoencoderKLWan::new(AutoencoderKLWanConfig::longcat(), vae_vb)
        .context("AutoencoderKLWan::new")?;
    info!("VAE loaded in {:.1}s", t.elapsed().as_secs_f64());

    // ---- 4. Avatar DiT ----
    let t = Instant::now();
    let dit_vb = match (args.int8, args.lora_path.as_ref()) {
        (true, Some(lora_path)) => {
            // Merge at the final dtype (bf16) for the INT8 composed path —
            // F32 intermediates for 336 LoRA-merged DiT modules OOM the
            // GPU. The INT8 base is already 8-bit so F32 merge precision
            // is overkill.
            let (vb, int8_stats, lora_stats) = unsafe {
                open_sharded_safetensors_int8_with_lora(
                    &args.avatar_dir,
                    lora_path,
                    args.lora_multiplier,
                    dtype,
                    dtype,
                    &device,
                )
                .context("avatar DiT shards (INT8 dequant + LoRA)")?
            };
            info!(
                "INT8 dequant: {} modules; LoRA on top: merged {} (skipped {})",
                int8_stats.modules,
                lora_stats.merged,
                lora_stats.skipped.len()
            );
            if !lora_stats.skipped.is_empty() {
                warn!(
                    "LoRA had {} unmatched modules; first 3: {:?}",
                    lora_stats.skipped.len(),
                    lora_stats.skipped.iter().take(3).collect::<Vec<_>>()
                );
            }
            vb
        }
        (true, None) => {
            let (vb, stats) = unsafe {
                open_sharded_safetensors_int8(&args.avatar_dir, dtype, &device)
                    .context("avatar DiT shards (INT8 dequant)")?
            };
            info!("INT8 dequant overlay: materialized {} modules", stats.modules);
            vb
        }
        (false, Some(lora_path)) => {
            let (vb, stats) = unsafe {
                open_sharded_safetensors_with_lora(
                    &args.avatar_dir,
                    lora_path,
                    args.lora_multiplier,
                    dtype,
                    DType::F32,
                    &device,
                )
                .context("avatar DiT shards + LoRA")?
            };
            info!(
                "LoRA overlay: merged {} modules (skipped {})",
                stats.merged,
                stats.skipped.len()
            );
            if !stats.skipped.is_empty() {
                warn!(
                    "LoRA had {} unmatched modules; first 3: {:?}",
                    stats.skipped.len(),
                    stats.skipped.iter().take(3).collect::<Vec<_>>()
                );
            }
            vb
        }
        (false, None) => unsafe {
            open_sharded_safetensors(&args.avatar_dir, &device).context("avatar DiT shards")?
        },
    };
    let dit = LongCatVideoAvatarTransformer3D::new(
        LongCatAvatarDitConfig::defaults_avatar_1_5(),
        dit_vb,
    )
    .context("Avatar DiT::new")?;
    info!("avatar DiT loaded in {:.1}s", t.elapsed().as_secs_f64());

    // ---- 5. Whisper encoder ----
    let t = Instant::now();
    let whisper_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[&args.whisper_path], dtype, &device)
            .context("Whisper mmap")?
    };
    let whisper_cfg = WhisperEncoderConfig::large_v3();
    let whisper = WhisperEncoder::new(whisper_cfg, whisper_vb.pp("model").pp("encoder"))
        .context("WhisperEncoder::new")?;
    info!("Whisper loaded in {:.1}s", t.elapsed().as_secs_f64());

    // ---- 6. Read WAV → mel → encoder → audio_emb ----
    let t = Instant::now();
    let (raw_samples, sr) = read_wav_mono(&args.wav)?;
    info!(
        "wav: {} samples @ {} Hz ({:.2} s)",
        raw_samples.len(),
        sr,
        raw_samples.len() as f64 / sr as f64
    );
    let samples_16k = resample_linear(&raw_samples, sr, 16000);
    let samples_norm = if args.skip_loudness_norm {
        samples_16k
    } else {
        loudness_norm(&samples_16k, 16000)
    };

    let feat_extractor = WhisperFeatureExtractor::whisper_large_v3();
    let mel = feat_extractor.extract(&samples_norm, &device).context("mel extract")?;
    info!("mel: shape {:?}", mel.dims());

    let hiddens = whisper.forward_with_hiddens(&mel).context("Whisper.forward_with_hiddens")?;
    // For multi-segment runs the audio embedding spans every generated
    // frame including the trailing-K overlaps between segments. Matches
    // `run_demo_avatar_single_audio_to_video.py:186`:
    //   total = num_frames + (num_segments-1)*(num_frames-num_cond_frames)
    let total_video_length = args.num_frames
        + args.num_segments.saturating_sub(1) * (args.num_frames - args.num_cond_frames);
    let full_audio_emb = layer_bucket_and_interpolate(&hiddens, total_video_length)
        .context("layer_bucket_and_interpolate")?;
    // window_audio_emb takes rank-3 (T, 5, D) for single source — squeeze B=1.
    let full_squeezed = full_audio_emb.squeeze(0).context("squeeze audio_emb")?;
    let full_audio_embs = window_audio_emb(&full_squeezed, total_video_length, 1)
        .context("window_audio_emb")?;
    info!(
        "audio_embs ready in {:.1}s, total shape {:?} (num_segments={})",
        t.elapsed().as_secs_f64(),
        full_audio_embs.dims(),
        args.num_segments,
    );

    // ---- 7. Encode prompt ----
    let t = Instant::now();
    let prompt_out = encode_prompt(
        &mut tokenizer,
        &umt5,
        &[args.prompt.as_str()],
        Some(&[args.negative_prompt.as_str()]),
        1,
        args.max_sequence_length,
        &device,
        dtype,
    )
    .context("encode_prompt")?;
    info!("prompt encoded in {:.1}s", t.elapsed().as_secs_f64());

    // ---- 7.5. (optional) Load ref_target_masks for multitalk mode ----
    //
    // The masks tensor lives in a safetensors file under the key
    // `ref_target_masks`. We resize it to the latent grid inside the DiT
    // (longcat_video_dit_avatar.py:455-461 mirror), so the source resolution
    // here can be anything — typical setups use the same (H, W) as the
    // video output to keep mask geometry crisp.
    let ref_target_masks_t: Option<candle_core::Tensor> = if let Some(p) = &args.ref_target_masks {
        let tensors = candle_core::safetensors::load(p, &device)
            .with_context(|| format!("load ref_target_masks safetensors {}", p.display()))?;
        let t = tensors
            .get("ref_target_masks")
            .ok_or_else(|| anyhow!("safetensors file {} has no 'ref_target_masks' key", p.display()))?
            .clone()
            .to_dtype(DType::F32)
            .context("ref_target_masks to F32")?;
        let dims = t.dims();
        if dims.len() != 3 {
            bail!(
                "ref_target_masks must be rank-3 (human_num, H, W); got {:?}",
                dims
            );
        }
        info!(
            "ref_target_masks loaded from {} with shape {:?}",
            p.display(),
            dims
        );
        Some(t)
    } else {
        None
    };
    let human_num: Option<usize> = ref_target_masks_t.as_ref().map(|m| m.dims()[0]);

    // ---- 8. Run at2v (segment 0) + chained avc (segments 1..N) ----
    info!(
        "running at2v: {}x{} x {} frames x {} steps (text_cfg={:.1}, audio_cfg={:.1}, \
         enhance_hf={}, num_segments={}, multitalk={})",
        args.height,
        args.width,
        args.num_frames,
        args.steps,
        args.text_cfg,
        args.audio_cfg,
        args.enhance_hf,
        args.num_segments,
        ref_target_masks_t.is_some(),
    );

    if ref_target_masks_t.is_some() && args.num_segments < 2 {
        warn!(
            "--ref-target-masks was provided but num_segments=1; segment 0 is at2v which doesn't \
             use multitalk. The mask will not take effect. Use --num-segments >=2 to exercise the \
             multitalk avc path."
        );
    }
    let t = Instant::now();
    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(7.0, 1000, &device).context("scheduler")?;
    let t2v_cfg = T2VConfig::longcat_defaults();
    let neg_embeds = prompt_out
        .negative_prompt_embeds
        .as_ref()
        .ok_or_else(|| anyhow!("encode_prompt did not return neg embeds"))?;
    let pos_mask = Some(&prompt_out.prompt_attention_mask);
    let neg_mask = prompt_out.negative_prompt_attention_mask.as_ref();

    // Segment 0: at2v with the first audio window. For multi-segment
    // runs we use the latents-returning variant so we can extract a
    // reference anchor (segment 0's first denoised latent) for the
    // chained avc calls. Mirrors upstream
    // run_demo_avatar_single_audio_to_video.py:301
    // `ref_latent = latent[:, :, :1].clone()`.
    let seg0_audio = full_audio_embs
        .narrow(1, 0, args.num_frames)
        .context("slice audio_embs for segment 0")?;
    let (seg0_video, ref_latent_for_avc) = if args.num_segments > 1 {
        let (v, l) = generate_at2v_with_embeds_and_latents(
            &dit,
            &vae,
            &mut scheduler,
            &prompt_out.prompt_embeds,
            neg_embeds,
            pos_mask,
            neg_mask,
            &seg0_audio,
            args.height,
            args.width,
            args.num_frames,
            args.steps,
            args.text_cfg,
            args.audio_cfg,
            args.enhance_hf,
            args.use_distill,
            &t2v_cfg,
            &device,
            None,
            dtype,
            dtype,
        )
        .context("generate_at2v_with_embeds_and_latents (segment 0)")?;
        // Take the first latent frame as the anchor.
        let ref_l = l.narrow(2, 0, 1).context("extract ref_latent")?.contiguous()?;
        (v, Some(ref_l))
    } else {
        let v = generate_at2v_with_embeds(
            &dit,
            &vae,
            &mut scheduler,
            &prompt_out.prompt_embeds,
            neg_embeds,
            pos_mask,
            neg_mask,
            &seg0_audio,
            args.height,
            args.width,
            args.num_frames,
            args.steps,
            args.text_cfg,
            args.audio_cfg,
            args.enhance_hf,
            args.use_distill,
            &t2v_cfg,
            &device,
            None,
            dtype,
            dtype,
        )
        .context("generate_at2v_with_embeds (segment 0)")?;
        (v, None)
    };
    info!(
        "segment 1/{}: at2v in {:.1}s, output {:?}",
        args.num_segments,
        t.elapsed().as_secs_f64(),
        seg0_video.dims()
    );

    // Stitch segments: keep segment 0 fully, then append seg_i frames after
    // the leading `num_cond_frames` overlap.
    let mut all_segments: Vec<candle_core::Tensor> = vec![seg0_video];

    for seg_idx in 1..args.num_segments {
        let seg_t = Instant::now();
        // Audio window for this segment.
        let audio_start = seg_idx * (args.num_frames - args.num_cond_frames);
        let seg_audio = full_audio_embs
            .narrow(1, audio_start, args.num_frames)
            .with_context(|| {
                format!(
                    "slice audio_embs for segment {seg_idx} (start={audio_start}, len={})",
                    args.num_frames
                )
            })?;

        // cond_video = last `num_cond_frames` of previous output, mapped
        // (B, T, H, W, 3) [0,1] → (B, 3, T, H, W) [-1,1].
        let prev_video = all_segments
            .last()
            .expect("at least one segment generated by now");
        let prev_t = prev_video.dim(1)?;
        let tail = prev_video.narrow(1, prev_t - args.num_cond_frames, args.num_cond_frames)?;
        let cond_video_5d = frames_to_cond_video(&tail)
            .context("frames_to_cond_video")?
            .to_dtype(dtype)?;

        // For multitalk we tile the single-speaker `seg_audio` across
        // `human_num` so each "human" sees the same audio. A real
        // multi-speaker setup would source distinct per-speaker waveforms;
        // this is enough to exercise the three-call CFG end-to-end.
        let seg_audio_multitalk = if let Some(hn) = human_num {
            seg_audio
                .broadcast_as(&[hn, seg_audio.dim(1)?, seg_audio.dim(2)?,
                                seg_audio.dim(3)?, seg_audio.dim(4)?][..])
                .with_context(|| format!("broadcast seg_audio to human_num={hn}"))?
                .contiguous()?
        } else {
            seg_audio.clone()
        };

        // ref_latent: segment 0's first denoised latent frame, anchored
        // at ref_img_index=10 in the RoPE temporal axis. Mirrors
        // upstream run_demo_avatar_single_audio_to_video.py:301,333.
        let seg_video = generate_avc_with_embeds_full_multitalk(
            &dit,
            &vae,
            &mut scheduler,
            &cond_video_5d,
            ref_latent_for_avc.as_ref(),
            Some(10), // ref_img_index — upstream default
            &prompt_out.prompt_embeds,
            neg_embeds,
            pos_mask,
            neg_mask,
            &seg_audio_multitalk,
            args.height,
            args.width,
            args.num_frames,
            args.num_cond_frames,
            args.steps,
            args.text_cfg,
            args.audio_cfg,
            args.enhance_hf,
            args.use_distill,
            args.use_kv_cache,
            &t2v_cfg,
            &device,
            None,
            dtype,
            dtype,
            ref_target_masks_t.as_ref(),
            human_num,
        )
        .with_context(|| format!("generate_avc_with_embeds_full_multitalk (segment {seg_idx})"))?;
        info!(
            "segment {}/{}: avc in {:.1}s, output {:?}",
            seg_idx + 1,
            args.num_segments,
            seg_t.elapsed().as_secs_f64(),
            seg_video.dims()
        );
        all_segments.push(seg_video);
    }

    // Concatenate segments along the temporal axis (dim=1), dropping the
    // leading `num_cond_frames` of each segment after the first to avoid
    // duplicating overlap frames.
    let final_video = if all_segments.len() == 1 {
        all_segments.into_iter().next().unwrap()
    } else {
        let mut pieces: Vec<candle_core::Tensor> = Vec::with_capacity(all_segments.len());
        pieces.push(all_segments[0].clone());
        for seg in all_segments.iter().skip(1) {
            let t_seg = seg.dim(1)?;
            let new = seg.narrow(
                1,
                args.num_cond_frames,
                t_seg - args.num_cond_frames,
            )?;
            pieces.push(new);
        }
        candle_core::Tensor::cat(&pieces, 1).context("stitch segments")?
    };
    info!(
        "total inference: {:.1}s across {} segments, stitched output {:?}",
        t.elapsed().as_secs_f64(),
        args.num_segments,
        final_video.dims()
    );

    // ---- 9. Write frames ----
    let paths = write_batched_frames_to_png(&final_video, &args.output_dir, "frame")
        .map_err(|e| anyhow!("write_batched_frames_to_png: {e}"))?;
    info!(
        "wrote {} PNG frames to {}",
        paths.len(),
        args.output_dir.display()
    );

    println!(
        "OK: {n} frames in {dir}. Mux with: ffmpeg -framerate 24 -i {dir}/frame_b0_%06d.png \
         -i {wav} -c:v libx264 -pix_fmt yuv420p out.mp4",
        n = paths.len(),
        dir = args.output_dir.display(),
        wav = args.wav.display(),
    );
    Ok(())
}
