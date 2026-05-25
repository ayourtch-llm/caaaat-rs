//! End-to-end Whisper-side smoke test: wav → mel → encoder hiddens →
//! layer-bucket+interpolate → window. Confirms the full chain composes
//! into the `(1, num_frames, 5, 5, 1280)` tensor the avatar DiT
//! consumes.
//!
//! Uses the real Whisper-Large v3 checkpoint when present (this is
//! the only way to get a real hidden_state stack; the tiny fixture
//! lives in a separate file). Skips if not present.

use std::path::PathBuf;

use caaaat_rs::modules::whisper::{
    layer_bucket_and_interpolate, window_audio_emb, WhisperEncoder, WhisperEncoderConfig,
    WhisperFeatureExtractor,
};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

fn whisper_path() -> Option<PathBuf> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tmp")
        .join("LongCat-Video-Avatar-1.5")
        .join("whisper-large-v3")
        .join("model.safetensors");
    if p.exists() { Some(p) } else { None }
}

#[test]
fn smoke_whisper_audio_emb_e2e() {
    let Some(path) = whisper_path() else {
        eprintln!("skipping: whisper-large-v3/model.safetensors not present");
        return;
    };
    let device = Device::Cpu;

    // 1. Load the real Whisper-Large v3 encoder.
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &device).expect("VB")
    };
    let cfg = WhisperEncoderConfig::large_v3();
    let encoder =
        WhisperEncoder::new(cfg, vb.pp("model").pp("encoder")).expect("WhisperEncoder::new");

    // 2. Synthetic 5-second wav at 16 kHz.
    let sample_rate = 16000;
    let duration_s = 5;
    let n_samples = sample_rate * duration_s;
    let wav: Vec<f32> = (0..n_samples)
        .map(|i| {
            // Mild sine wave + a touch of noise so the mel isn't degenerate.
            let phase = 2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sample_rate as f32);
            phase.sin() * 0.3 + ((i as u32).wrapping_mul(2654435761) as f32 / u32::MAX as f32) * 0.01
        })
        .collect();

    // 3. Mel feature extractor (pads to 30 s → 3000 mel frames).
    let fe = WhisperFeatureExtractor::whisper_large_v3();
    let mel = fe.extract(&wav, &device).expect("fe.extract");
    let (b, n_mels, t_mel) = mel.dims3().expect("mel dims3");
    assert_eq!(b, 1);
    assert_eq!(n_mels, 128);
    assert_eq!(t_mel, 3000);

    // 4. Whisper encoder forward with all hidden states.
    let hiddens = encoder.forward_with_hiddens(&mel).expect("forward_with_hiddens");
    assert_eq!(hiddens.len(), 33);
    for h in &hiddens {
        let (hb, ht, hd) = h.dims3().expect("hid dims3");
        assert_eq!(hb, 1);
        assert_eq!(ht, cfg.max_source_positions); // 1500
        assert_eq!(hd, cfg.d_model); // 1280
    }

    // 5. Layer-bucket + interpolate to video frames.
    //    video_length = duration_s * 25 (fps) = 125 frames.
    let fps = 25;
    let video_length = duration_s * fps;
    let audio_emb_b = layer_bucket_and_interpolate(&hiddens, video_length)
        .expect("layer_bucket_and_interpolate");
    let (bb, vl, n_buckets, d) = audio_emb_b.dims4().expect("audio_emb dims4");
    assert_eq!((bb, vl, n_buckets, d), (1, video_length, 5, 1280));

    // 6. Window — input is rank-4, output is (B, num_frames, 5, 5, D).
    //    Use num_frames < video_length so the gather stays inside bounds.
    let num_frames = 32;
    let audio_stride = 1;
    let audio_emb = window_audio_emb(&audio_emb_b, num_frames, audio_stride)
        .expect("window_audio_emb");
    let (wb, wnf, ww, wbk, wd) = audio_emb.dims5().expect("windowed dims5");
    assert_eq!((wb, wnf, ww, wbk, wd), (1, num_frames, 5, 5, 1280));
}
