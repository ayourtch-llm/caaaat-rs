//! Audio preprocessing for the avatar pipeline.
//!
//! Currently exposes `loudness_norm`, a port of
//! `pipeline_longcat_video_avatar.py:478 _loudness_norm`. Implements
//! ITU-R BS.1770-4 K-weighted integrated loudness via two biquad
//! filters and gated mean-square (matches the `pyloudnorm.Meter`
//! algorithm with `filter_class="K-weighting"`).
//!
//! The avatar-v1.0 wav2vec2 path also applies `_add_noise_floor` and
//! `_smooth_transients` (lowpass Butterworth), but those are *not*
//! used by the avatar-v1.5 Whisper path that LongCat-Avatar-1.5 ships.

use std::f64::consts::PI;

/// Biquad filter in direct-form II transposed (`scipy.signal.lfilter`
/// with first-order state init = 0). Numerator `b = [b0, b1, b2]`,
/// denominator `a = [a0, a1, a2]`. Coefficients are normalized so
/// `a0 == 1.0` by the constructor.
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Biquad {
    /// Construct from raw coefficients, normalizing by `a0`.
    fn from_raw(b: [f64; 3], a: [f64; 3]) -> Self {
        let inv_a0 = 1.0 / a[0];
        Self {
            b0: b[0] * inv_a0,
            b1: b[1] * inv_a0,
            b2: b[2] * inv_a0,
            a1: a[1] * inv_a0,
            a2: a[2] * inv_a0,
        }
    }

    /// High-shelf biquad (RBJ cookbook). Used by ITU-R BS.1770
    /// K-weighting stage 1.
    fn high_shelf(gain_db: f64, q: f64, fc: f64, rate: f64) -> Self {
        let a = 10f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (fc / rate);
        let alpha = w0.sin() / (2.0 * q);
        let sqrt_a = a.sqrt();
        let cos_w0 = w0.cos();

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha;
        Self::from_raw([b0, b1, b2], [a0, a1, a2])
    }

    /// High-pass biquad (RBJ cookbook). Used by ITU-R BS.1770
    /// K-weighting stage 2.
    fn high_pass(_gain_db_ignored: f64, q: f64, fc: f64, rate: f64) -> Self {
        let w0 = 2.0 * PI * (fc / rate);
        let alpha = w0.sin() / (2.0 * q);
        let cos_w0 = w0.cos();

        let b0 = (1.0 + cos_w0) / 2.0;
        let b1 = -(1.0 + cos_w0);
        let b2 = (1.0 + cos_w0) / 2.0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_raw([b0, b1, b2], [a0, a1, a2])
    }

    /// Apply via direct-form II transposed (matches scipy.signal.lfilter
    /// for an empty initial-state vector). Operates in place on `data`.
    fn apply_in_place(&self, data: &mut [f64]) {
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for x in data.iter_mut() {
            let y = self.b0 * (*x) + s1;
            s1 = self.b1 * (*x) - self.a1 * y + s2;
            s2 = self.b2 * (*x) - self.a2 * y;
            *x = y;
        }
    }
}

/// Compute ITU-R BS.1770-4 integrated loudness in LUFS for a mono
/// signal at `rate` Hz. Matches `pyloudnorm.Meter(rate,
/// filter_class="K-weighting", block_size=0.4, overlap=0.75)
/// .integrated_loudness(audio)`.
///
/// Returns the integrated LUFS value, or `-inf`/`NaN` for degenerate
/// inputs (e.g. all-silence). Callers may want to special-case those.
pub fn integrated_loudness(audio: &[f32], rate: usize) -> f64 {
    let rate_f = rate as f64;
    let block_size = 0.4_f64; // 400 ms
    let overlap = 0.75_f64;
    let step = 1.0 - overlap;

    // K-weighting filter chain (mono, single channel — gain G=1.0).
    let mut data: Vec<f64> = audio.iter().map(|&x| x as f64).collect();
    let high_shelf = Biquad::high_shelf(4.0, 1.0 / 2f64.sqrt(), 1500.0, rate_f);
    let high_pass = Biquad::high_pass(0.0, 0.5, 38.0, rate_f);
    high_shelf.apply_in_place(&mut data);
    high_pass.apply_in_place(&mut data);

    let num_samples = data.len();
    let t = num_samples as f64 / rate_f;
    if t < block_size {
        // Not enough audio for even one block; pyloudnorm would
        // raise ValueError. Return NaN to let callers decide.
        return f64::NAN;
    }
    let num_blocks = (((t - block_size) / (block_size * step)).round() as i64 + 1).max(1) as usize;

    // Per-block mean-square (eq. 1 in BS.1770).
    let mut z = vec![0f64; num_blocks];
    for j in 0..num_blocks {
        let l = (block_size * (j as f64 * step) * rate_f) as usize;
        let u = (block_size * (j as f64 * step + 1.0) * rate_f) as usize;
        let u = u.min(num_samples);
        let win = &data[l..u];
        if win.is_empty() {
            continue;
        }
        let sum_sq: f64 = win.iter().map(|&x| x * x).sum();
        // pyloudnorm uses `(1 / (T_g * rate))` regardless of actual
        // window length (so partial trailing windows have a slightly
        // dimmer mean-square — matches the reference implementation).
        z[j] = sum_sq / (block_size * rate_f);
    }

    // Per-block loudness (eq. 4). G[0] = 1.0 for mono/L channel.
    let block_loudness: Vec<f64> = z
        .iter()
        .map(|&zj| {
            if zj > 0.0 {
                -0.691 + 10.0 * zj.log10()
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    // Absolute gate at -70 LUFS.
    let gamma_a = -70.0_f64;
    let abs_indices: Vec<usize> = (0..num_blocks)
        .filter(|&j| block_loudness[j] >= gamma_a)
        .collect();
    if abs_indices.is_empty() {
        return f64::NEG_INFINITY;
    }
    let z_avg_abs: f64 =
        abs_indices.iter().map(|&j| z[j]).sum::<f64>() / (abs_indices.len() as f64);
    let gamma_r = -0.691 + 10.0 * z_avg_abs.log10() - 10.0;

    // Relative + absolute gate.
    let rel_indices: Vec<usize> = (0..num_blocks)
        .filter(|&j| block_loudness[j] > gamma_r && block_loudness[j] > gamma_a)
        .collect();
    if rel_indices.is_empty() {
        return f64::NEG_INFINITY;
    }
    let z_avg_rel: f64 =
        rel_indices.iter().map(|&j| z[j]).sum::<f64>() / (rel_indices.len() as f64);
    -0.691 + 10.0 * z_avg_rel.log10()
}

/// Port of `pipeline_longcat_video_avatar.py:_loudness_norm`.
///
/// Steps:
///   1. Measure the integrated LUFS of the input.
///   2. If `|loudness| > threshold` (default 100), return the audio
///      unchanged — the heuristic avoids amplifying silence by a
///      huge gain.
///   3. Otherwise compute `gain = 10^((target_lufs - loudness)/20)`
///      and scale.
///
/// Defaults match the Python (`target_lufs=-23.0`, `threshold=100.0`).
pub fn loudness_norm(audio: &[f32], rate: usize) -> Vec<f32> {
    loudness_norm_to(audio, rate, -23.0, 100.0)
}

/// Same as [`loudness_norm`] but explicit about target / threshold.
pub fn loudness_norm_to(
    audio: &[f32],
    rate: usize,
    target_lufs: f64,
    threshold: f64,
) -> Vec<f32> {
    let loudness = integrated_loudness(audio, rate);
    if !loudness.is_finite() || loudness.abs() > threshold {
        return audio.to_vec();
    }
    let delta = target_lufs - loudness;
    let gain = 10f64.powf(delta / 20.0) as f32;
    audio.iter().map(|&x| x * gain).collect()
}
