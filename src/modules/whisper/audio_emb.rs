//! LongCat audio_emb extraction from Whisper encoder hidden states.
//!
//! Mirrors the Python in `pipeline_longcat_video_avatar.py:545-612`:
//!
//!   1. Stack `(encoder_layers + 1,)` hiddens → `(B, T_enc, L, d)` where
//!      `L = encoder_layers + 1` (= 33 for v3).
//!   2. Truncate the time axis to `video_length * 2` (the over-sampling
//!      factor coming out of conv2's stride-2 downsample relative to
//!      the target video fps).
//!   3. Layer-bucket-and-mean over `L`. For Whisper-v3 (32 layers):
//!         feat0 = hiddens[0:8].mean(dim=2)      (1, T_enc, d)
//!         feat1 = hiddens[8:16].mean(dim=2)
//!         feat2 = hiddens[16:24].mean(dim=2)
//!         feat3 = hiddens[24:32].mean(dim=2)
//!         feat4 = hiddens[32]                   (final, NOT averaged)
//!      Codex review highlights:
//!        - The 5 is a fixed layer-bucket stack, not a generic sequence
//!          axis. Always assert.
//!        - feat4 must be the raw final layer, not averaged with anything.
//!   4. Linearly interpolate each bucket from `ENC_FPS = 50` to the
//!      target video fps along T.
//!   5. Stack along a new dim=1 → `(B, T_video, 5, d)`.

use candle_core::{DType, Result, Tensor};

/// Encoder output frame rate after the conv2 stride-2 downsample on a
/// mel spectrogram produced at the standard Whisper feature-extractor
/// rate (hop=160 → 100 fps mel → /2 = 50 fps).
pub const ENC_FPS: usize = 50;

/// Number of layer-bucket channels emitted to the avatar transformer.
pub const AUDIO_BUCKETS: usize = 5;

/// For Whisper-Large v3 (32 encoder layers): the first four buckets
/// average 8 consecutive *pre*-layer hidden states; the fifth bucket
/// is the post-final-`layer_norm` state taken raw. This 33-state
/// scheme exactly matches `output_hidden_states=True` ordering: index 0
/// is post-embed (pre-layer-0), indices 1..32 are post-layer-i
/// (pre-`layer_norm`), index 32 is post-`layer_norm`.
const BUCKETS_V3: [(usize, usize, bool); AUDIO_BUCKETS] = [
    (0, 8, true),    // mean(hiddens[0..8])
    (8, 16, true),   // mean(hiddens[8..16])
    (16, 24, true),  // mean(hiddens[16..24])
    (24, 32, true),  // mean(hiddens[24..32])
    (32, 33, false), // hiddens[32] (raw)
];

/// Linearly interpolate `x` from `src_len` frames to `dst_len` along
/// `dim`. Matches `torch.nn.functional.interpolate(mode='linear', ...)`
/// for a 1-D temporal axis. The `align_corners` flag picks the position
/// formula:
///
/// * `align_corners = false` (PyTorch default): `p = (i+0.5)*src/dst - 0.5`
/// * `align_corners = true`  : `p = i * (src-1)/(dst-1)`
///
/// The avatar audio path uses `align_corners=True` (see
/// `pipeline_longcat_video_avatar.py:568`); other callers may pick the
/// PyTorch default.
///
/// Implemented as `index_select` lo/hi gather + fp32 weight blend.
fn linear_interp_time(
    x: &Tensor,
    src_len: usize,
    dst_len: usize,
    dim: usize,
    align_corners: bool,
) -> Result<Tensor> {
    if src_len == dst_len {
        return Ok(x.clone());
    }
    if src_len == 0 || dst_len == 0 {
        candle_core::bail!("linear_interp_time: zero length src={src_len} dst={dst_len}");
    }
    let device = x.device();
    let src_dtype = x.dtype();

    let mut idx_lo = vec![0u32; dst_len];
    let mut idx_hi = vec![0u32; dst_len];
    let mut w_hi = vec![0f32; dst_len];
    for i in 0..dst_len {
        let p = if align_corners {
            // p = i * (src_len-1) / (dst_len-1); special case dst_len == 1.
            if dst_len == 1 {
                0.0
            } else {
                (i as f64) * ((src_len - 1) as f64) / ((dst_len - 1) as f64)
            }
        } else {
            let scale = src_len as f64 / dst_len as f64;
            (i as f64 + 0.5) * scale - 0.5
        };
        let p_clamped = p.clamp(0.0, (src_len - 1) as f64);
        let lo = p_clamped.floor() as i64;
        let hi = (lo + 1).min(src_len as i64 - 1).max(0);
        let lo = lo.max(0) as i64;
        let frac = (p_clamped - lo as f64) as f32;
        idx_lo[i] = lo as u32;
        idx_hi[i] = hi as u32;
        w_hi[i] = frac;
    }
    let idx_lo_t = Tensor::from_vec(idx_lo, dst_len, device)?;
    let idx_hi_t = Tensor::from_vec(idx_hi, dst_len, device)?;
    let w_hi_t = Tensor::from_vec(w_hi, dst_len, device)?.to_dtype(DType::F32)?;

    // Promote to f32 for blending (matches HF behaviour for interpolate).
    let x_f32 = x.to_dtype(DType::F32)?;
    let lo = x_f32.index_select(&idx_lo_t, dim)?;
    let hi = x_f32.index_select(&idx_hi_t, dim)?;

    // Build a broadcasting weight shape: 1s except for the time dim.
    let mut wshape: Vec<usize> = vec![1; lo.dims().len()];
    wshape[dim] = dst_len;
    let w = w_hi_t.reshape(wshape)?;
    let one_minus_w = (w.affine(-1.0, 1.0))?;

    let blended = (lo.broadcast_mul(&one_minus_w)? + hi.broadcast_mul(&w)?)?;
    blended.to_dtype(src_dtype)
}

/// Layer-bucket + interpolate. Consumes `hiddens` (length must be
/// `encoder_layers + 1 = 33` for v3), produces `(B, T_video, 5, d)`.
///
/// * `hiddens` — output of `WhisperEncoder::forward_with_hiddens`.
/// * `video_length` — target frame count `T_video`.
///
/// This function is the Whisper-v3 / `avatar-v1.5` path specifically:
/// the upstream `get_audio_embedding_whisper` hard-codes the truncate
/// to `video_length * 2` (= `video_length * (ENC_FPS/target_fps)` with
/// ENC_FPS=50, fps=25). The wav2vec2 v1.0 path uses a different
/// truncation rule and lives elsewhere (not this function).
///
/// Codex review #d1cea25: don't tie truncation to integer fps
/// divisibility — upstream hard-codes `* 2`, not a runtime division.
pub fn layer_bucket_and_interpolate(
    hiddens: &[Tensor],
    video_length: usize,
) -> Result<Tensor> {
    if hiddens.len() != 33 {
        candle_core::bail!(
            "layer_bucket_and_interpolate: expected 33 hiddens for Whisper-v3, got {}",
            hiddens.len()
        );
    }
    // Sanity: all hiddens must share `(B, T_enc, d)` shape.
    let (b, t_enc, d) = hiddens[0].dims3()?;
    for h in hiddens.iter().skip(1) {
        let (b2, t2, d2) = h.dims3()?;
        if (b2, t2, d2) != (b, t_enc, d) {
            candle_core::bail!(
                "hidden_states shape mismatch: got ({b2},{t2},{d2}) expected ({b},{t_enc},{d})"
            );
        }
    }

    // Truncate to `video_length * 2`: the upstream
    // `pipeline_longcat_video_avatar.py:603` hard-codes this for the
    // Whisper-v3 path (encoder at 50 fps → video at 25 fps).
    let truncate_to = (video_length * 2).min(t_enc);

    let mut feats: Vec<Tensor> = Vec::with_capacity(AUDIO_BUCKETS);
    for (lo, hi, do_mean) in BUCKETS_V3 {
        if do_mean {
            // Stack hiddens[lo..hi] then mean along the new stacked dim.
            // Result: (B, t_enc, d).
            let mut acc = hiddens[lo].clone();
            for j in (lo + 1)..hi {
                acc = (acc + &hiddens[j])?;
            }
            acc = (acc / ((hi - lo) as f64))?;
            feats.push(acc);
        } else {
            // (B, t_enc, d) — single layer, taken raw.
            feats.push(hiddens[lo].clone());
        }
    }

    // Truncate, then interpolate each bucket from `truncate_to` frames to
    // `video_length` frames along the time axis (dim=1). The avatar
    // pipeline calls `F.interpolate(..., align_corners=True)` here.
    let mut resampled = Vec::with_capacity(AUDIO_BUCKETS);
    for f in feats.iter() {
        let trimmed = f.narrow(1, 0, truncate_to)?;
        let interp = linear_interp_time(&trimmed, truncate_to, video_length, 1, true)?;
        resampled.push(interp);
    }

    // Stack along a new dim=2 → (B, T_video, 5, d).
    let stacked = Tensor::stack(&resampled, 2)?;
    let (sb, st, sl, sd) = stacked.dims4()?;
    if (sb, st, sl, sd) != (b, video_length, AUDIO_BUCKETS, d) {
        candle_core::bail!(
            "audio_emb final shape mismatch: got ({sb},{st},{sl},{sd}) expected ({b},{video_length},{AUDIO_BUCKETS},{d})"
        );
    }
    Ok(stacked)
}

/// Centered audio-window gather, mirroring `run_demo_avatar_*.py:219`.
///
/// Accepts either:
/// * `(T_full, 5, D)` — single audio source. The leading batch dim of
///   the result is 1, matching `audio_emb[None, ...]` in the demo.
/// * `(B, T_full, 5, D)` — already-batched audio sources (one per video
///   in the current denoise run); the windowing is applied per-batch.
///
/// Inner formula (per batch row, demo-style):
///   indices = arange(2*2+1) - 2 = [-2,-1,0,1,2]   (window=5)
///   center_indices = arange(0, audio_stride*num_frames, audio_stride)
///                    .unsqueeze(1) + indices.unsqueeze(0)
///   center_indices = clamp(center_indices, 0, T_full-1)
///   audio_emb[b] = full_audio_emb[b, center_indices]
///
/// Result: `(B, num_frames, 5, 5, D)` matching the avatar dit's
/// `(B, T_audio, audio_window, audio_block, audio_channel)` input.
/// The 5 window members are temporally adjacent audio frames; the
/// inner 5 are the Whisper-bucket axis from
/// `layer_bucket_and_interpolate`. Codex review: "the 5 is a fixed
/// layer-bucket stack, not a generic sequence axis" — we treat it as
/// such by preserving its position throughout and asserting size 5.
pub fn window_audio_emb(
    full_audio_emb: &Tensor,
    num_frames: usize,
    audio_stride: usize,
) -> Result<Tensor> {
    // Promote rank-3 input to rank-4 (B=1) so the rest of the code is
    // batch-agnostic.
    let (b, t_full, n_buckets, d, was_unbatched) = match full_audio_emb.dims() {
        [t_full, n_buckets, d] => (1usize, *t_full, *n_buckets, *d, true),
        [b, t_full, n_buckets, d] => (*b, *t_full, *n_buckets, *d, false),
        other => candle_core::bail!(
            "window_audio_emb: expected rank-3 (T_full, 5, D) or rank-4 (B, T_full, 5, D), got {:?}",
            other
        ),
    };
    let full_4d = if was_unbatched {
        full_audio_emb.unsqueeze(0)?
    } else {
        full_audio_emb.clone()
    };
    if n_buckets != AUDIO_BUCKETS {
        candle_core::bail!(
            "window_audio_emb: expected bucket dim {AUDIO_BUCKETS}, got {n_buckets}"
        );
    }
    if t_full == 0 {
        candle_core::bail!("window_audio_emb: full_audio_emb is empty");
    }

    let window = AUDIO_BUCKETS; // 5 — same numeric value, different role
    // Per-batch index_select on the T_full axis. We build one shared
    // gather-index of length `num_frames * 5` (clamped to [0, T_full-1])
    // and apply it independently to each batch row, then stack.
    let max_idx = (t_full as i64) - 1;
    let mut flat_idx = Vec::with_capacity(num_frames * window);
    for f in 0..num_frames {
        let center = (f as i64) * (audio_stride as i64);
        for k in 0..window {
            let raw = center + (k as i64) - 2;
            flat_idx.push(raw.clamp(0, max_idx) as u32);
        }
    }
    let idx = Tensor::from_vec(flat_idx, num_frames * window, full_audio_emb.device())?;

    let mut windowed_rows = Vec::with_capacity(b);
    for bi in 0..b {
        let row = full_4d.narrow(0, bi, 1)?.squeeze(0)?; // (T_full, 5, D)
        // index_select on dim 0 → (num_frames*5, 5, D), reshape →
        // (num_frames, 5, 5, D).
        let gathered = row.index_select(&idx, 0)?;
        let reshaped = gathered.reshape((num_frames, window, n_buckets, d))?;
        windowed_rows.push(reshaped);
    }
    // Stack batch rows → (B, num_frames, 5, 5, D).
    Tensor::stack(&windowed_rows, 0)
}
