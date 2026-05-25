//! Port of `transformers.WhisperFeatureExtractor`: wav → log-mel
//! spectrogram input expected by the Whisper encoder.
//!
//! The math is a faithful port of HuggingFace's `_np_extract_fbank_
//! features` (which itself wraps `transformers.audio_utils.spectrogram`)
//! plus the `mel_filter_bank` Slaney-style filterbank constructor.
//!
//! Pipeline (Whisper-Large v3 defaults):
//!   1. Pad/truncate audio to `chunk_length * sampling_rate = 480000`
//!      samples (30 s @ 16 kHz).
//!   2. `spectrogram(...)` with `n_fft=400`, `hop_length=160`,
//!      `power=2.0`, `center=True`, `pad_mode='reflect'`, hann window:
//!         a. Reflect-pad by `n_fft/2 = 200` on each end.
//!         b. For each hop, window an n_fft-sample frame and rFFT it.
//!         c. Magnitude squared (power spectrogram).
//!         d. Multiply by mel_filters → `(n_mels, n_frames)`.
//!         e. `log10(max(spec, 1e-10))`.
//!   3. Drop the last frame (`log_spec[:, :-1]`).
//!   4. Clamp at `log_spec.max() - 8` and normalize: `(x + 4) / 4`.
//!
//! Returns a `(B, n_mels, n_frames)` tensor — directly the input
//! Whisper encoder expects.

use candle_core::{Device, Result, Tensor};

/// Convert frequency from hertz to mels (Slaney style — librosa's
/// default and what HF's `mel_filter_bank` uses with `mel_scale="slaney"`).
///
/// Below 1000 Hz the relationship is linear (`mel = 3*f/200`); above
/// it transitions to log with the cross-over at `mel=15` (corresponding
/// to f=1000).
fn hertz_to_mel_slaney(f: f64) -> f64 {
    let min_log_hertz = 1000.0;
    let min_log_mel = 15.0;
    let logstep = 27.0 / 6.4_f64.ln();
    if f >= min_log_hertz {
        min_log_mel + (f / min_log_hertz).ln() * logstep
    } else {
        3.0 * f / 200.0
    }
}

/// Inverse of [`hertz_to_mel_slaney`].
fn mel_to_hertz_slaney(m: f64) -> f64 {
    let min_log_hertz = 1000.0;
    let min_log_mel = 15.0;
    let logstep = 6.4_f64.ln() / 27.0;
    if m >= min_log_mel {
        min_log_hertz * (logstep * (m - min_log_mel)).exp()
    } else {
        200.0 * m / 3.0
    }
}

/// Triangular mel filter bank with Slaney-style energy normalization.
/// Direct port of `transformers.audio_utils.mel_filter_bank` for the
/// case `norm="slaney"`, `mel_scale="slaney"`, `triangularize_in_mel_
/// space=False` — what `WhisperFeatureExtractor` uses.
///
/// Returns a `(num_frequency_bins, num_mel_filters)` row-major Vec
/// (matches numpy's default layout). For Whisper-v3:
/// `mel_filter_bank(201, 128, 0.0, 8000.0, 16000) → (201, 128)`.
pub fn mel_filter_bank_slaney(
    num_frequency_bins: usize,
    num_mel_filters: usize,
    min_frequency: f64,
    max_frequency: f64,
    sampling_rate: usize,
) -> Vec<f32> {
    assert!(num_frequency_bins >= 2);
    assert!(min_frequency <= max_frequency);

    // 1. n+2 evenly-spaced mel centers, then back to Hz.
    let mel_min = hertz_to_mel_slaney(min_frequency);
    let mel_max = hertz_to_mel_slaney(max_frequency);
    let n_mel_pts = num_mel_filters + 2;
    let mel_freqs: Vec<f64> = (0..n_mel_pts)
        .map(|i| mel_min + (mel_max - mel_min) * (i as f64) / ((n_mel_pts - 1) as f64))
        .collect();
    let filter_freqs: Vec<f64> = mel_freqs
        .iter()
        .map(|&m| mel_to_hertz_slaney(m))
        .collect();

    // 2. FFT-bin frequencies in Hz: linspace(0, sr/2, num_frequency_bins).
    let sr_half = (sampling_rate as f64) / 2.0;
    let fft_freqs: Vec<f64> = (0..num_frequency_bins)
        .map(|i| sr_half * (i as f64) / ((num_frequency_bins - 1) as f64))
        .collect();

    // 3. Build the (num_frequency_bins, num_mel_filters) filter bank.
    //    For each (frequency_bin i, mel filter j) compute
    //      slope_lo = (fft_freqs[i] - filter_freqs[j])  / (filter_freqs[j+1] - filter_freqs[j])
    //      slope_hi = (filter_freqs[j+2] - fft_freqs[i]) / (filter_freqs[j+2] - filter_freqs[j+1])
    //      w = max(0, min(slope_lo, slope_hi))
    //    which is the triangular ramp peaking at filter_freqs[j+1].
    let mut mel = vec![0f32; num_frequency_bins * num_mel_filters];
    for i in 0..num_frequency_bins {
        let f = fft_freqs[i];
        for j in 0..num_mel_filters {
            let lo = filter_freqs[j];
            let center = filter_freqs[j + 1];
            let hi = filter_freqs[j + 2];
            let slope_lo = (f - lo) / (center - lo);
            let slope_hi = (hi - f) / (hi - center);
            let w = slope_lo.min(slope_hi).max(0.0);
            mel[i * num_mel_filters + j] = w as f32;
        }
    }

    // 4. Slaney norm: divide each column j by 2 / (filter_freqs[j+2] - filter_freqs[j]).
    for j in 0..num_mel_filters {
        let enorm = 2.0 / (filter_freqs[j + 2] - filter_freqs[j]);
        for i in 0..num_frequency_bins {
            mel[i * num_mel_filters + j] = (mel[i * num_mel_filters + j] as f64 * enorm) as f32;
        }
    }
    mel
}

/// Periodic Hann window of length `n` (matches numpy/PyTorch's
/// `window_function("hann")`, which is the periodic — *not* symmetric —
/// variant used by `scipy.signal.get_window("hann", n_fft)` for STFT
/// frames). For Whisper this corresponds to `window_function(400,
/// "hann")` in HF code.
fn hann_window(n: usize) -> Vec<f32> {
    use std::f64::consts::PI;
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * (i as f64) / (n as f64)).cos()) as f32)
        .collect()
}

/// `np.pad(x, n, mode='reflect')`: mirror the first/last `n` samples
/// around the boundary, *excluding* the boundary itself (matches NumPy
/// reflect padding, which the HF spectrogram uses for `center=True`).
fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    assert!(pad < n, "reflect_pad: pad {pad} must be < signal length {n}");
    let mut out = Vec::with_capacity(n + 2 * pad);
    // Front: x[pad], x[pad-1], ..., x[1]
    for i in (1..=pad).rev() {
        out.push(x[i]);
    }
    out.extend_from_slice(x);
    // Back: x[n-2], x[n-3], ..., x[n-1-pad]
    for i in 1..=pad {
        out.push(x[n - 1 - i]);
    }
    out
}

/// Radix-2 Cooley-Tukey FFT with DFT fallback for odd `n`. Input is a
/// length-`n` real signal; output is the complex spectrum as
/// `[re0, im0, re1, im1, ...]` of length `2n`. Matches the convention
/// candle-transformers uses (and what whisper.cpp does).
fn fft_real_inplace_layout(inp: &[f32]) -> Vec<f32> {
    let n = inp.len();
    if n == 1 {
        return vec![inp[0], 0.0];
    }
    if n % 2 == 1 {
        // Naive DFT for odd length.
        return dft(inp);
    }
    let mut even = Vec::with_capacity(n / 2);
    let mut odd = Vec::with_capacity(n / 2);
    for (i, &v) in inp.iter().enumerate() {
        if i & 1 == 0 {
            even.push(v);
        } else {
            odd.push(v);
        }
    }
    let even_fft = fft_real_inplace_layout(&even);
    let odd_fft = fft_real_inplace_layout(&odd);

    let two_pi = std::f64::consts::TAU;
    let n_f = n as f64;
    let mut out = vec![0f32; 2 * n];
    for k in 0..n / 2 {
        let theta = two_pi * (k as f64) / n_f;
        let re = theta.cos() as f32;
        let im = -(theta.sin() as f32);

        let re_odd = odd_fft[2 * k];
        let im_odd = odd_fft[2 * k + 1];

        out[2 * k] = even_fft[2 * k] + re * re_odd - im * im_odd;
        out[2 * k + 1] = even_fft[2 * k + 1] + re * im_odd + im * re_odd;

        out[2 * (k + n / 2)] = even_fft[2 * k] - re * re_odd + im * im_odd;
        out[2 * (k + n / 2) + 1] = even_fft[2 * k + 1] - re * im_odd - im * re_odd;
    }
    out
}

fn dft(inp: &[f32]) -> Vec<f32> {
    let n = inp.len();
    let two_pi = std::f64::consts::TAU;
    let n_f = n as f64;
    let mut out = Vec::with_capacity(2 * n);
    for k in 0..n {
        let mut re = 0f64;
        let mut im = 0f64;
        for (j, &v) in inp.iter().enumerate() {
            let angle = two_pi * (k as f64) * (j as f64) / n_f;
            re += (v as f64) * angle.cos();
            im -= (v as f64) * angle.sin();
        }
        out.push(re as f32);
        out.push(im as f32);
    }
    out
}

/// Whisper-Large v3 feature extractor.
///
/// Stateless apart from the cached mel filterbank (computed once in
/// [`WhisperFeatureExtractor::new`]). Thread-safe — call `extract`
/// from anywhere.
#[derive(Debug, Clone)]
pub struct WhisperFeatureExtractor {
    pub sampling_rate: usize,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub chunk_length: usize,
    /// `(num_frequency_bins, n_mels)` row-major filterbank.
    mel_filters: Vec<f32>,
    /// `(n_fft,)` periodic Hann window.
    hann: Vec<f32>,
}

impl WhisperFeatureExtractor {
    /// Whisper-Large v3 defaults — the LongCat-Avatar-1.5 audio path.
    pub fn whisper_large_v3() -> Self {
        Self::new(16000, 400, 160, 128, 30)
    }

    /// Construct with explicit parameters. The filterbank is built
    /// once (`max_frequency = sampling_rate / 2` rounded down to the
    /// nearest 1000 Hz multiple — matches HF's default of `8000.0` for
    /// the 16 kHz / 80-/128-mel configs).
    pub fn new(
        sampling_rate: usize,
        n_fft: usize,
        hop_length: usize,
        n_mels: usize,
        chunk_length: usize,
    ) -> Self {
        let num_freq_bins = n_fft / 2 + 1;
        let mel_filters = mel_filter_bank_slaney(
            num_freq_bins,
            n_mels,
            0.0,
            8000.0,
            sampling_rate,
        );
        let hann = hann_window(n_fft);
        Self {
            sampling_rate,
            n_fft,
            hop_length,
            n_mels,
            chunk_length,
            mel_filters,
            hann,
        }
    }

    /// Number of mel frames per `chunk_length`-second input (= 3000 for
    /// the Whisper-v3 defaults).
    pub fn nb_max_frames(&self) -> usize {
        self.chunk_length * self.sampling_rate / self.hop_length
    }

    /// `chunk_length * sampling_rate` (= 480000 for v3) — the
    /// pad/truncate target.
    pub fn n_samples(&self) -> usize {
        self.chunk_length * self.sampling_rate
    }

    /// Top-level call mirroring `WhisperFeatureExtractor.__call__`:
    /// pad/truncate input to `n_samples`, run the spectrogram, slice
    /// off the trailing frame, clamp & normalize. Returns
    /// `(1, n_mels, nb_max_frames)` float32 on the requested device.
    pub fn extract(&self, samples: &[f32], device: &Device) -> Result<Tensor> {
        // Pad with zeros or truncate to exactly n_samples (matches HF's
        // `padding="max_length", max_length=self.n_samples`).
        let n_samples = self.n_samples();
        let mut audio = vec![0f32; n_samples];
        let copy_len = samples.len().min(n_samples);
        audio[..copy_len].copy_from_slice(&samples[..copy_len]);

        let (mel, n_frames_full) = self.log_mel_spectrogram(&audio);
        // Drop the trailing frame (HF's `log_spec[:, :-1]`).
        let kept = n_frames_full.saturating_sub(1);
        if kept != self.nb_max_frames() {
            // Sanity check: for the standard chunk_length config this
            // is exactly nb_max_frames; if it isn't, we've got a
            // STFT-frame-count bug.
            tracing::debug!(
                "WhisperFeatureExtractor: kept={kept} differs from nb_max_frames={}",
                self.nb_max_frames()
            );
        }
        let n_mels = self.n_mels;
        // Find the global max across kept bins for the `max-8` floor.
        let mut max_val = f32::NEG_INFINITY;
        for m in 0..n_mels {
            for t in 0..kept {
                let v = mel[m * n_frames_full + t];
                if v > max_val {
                    max_val = v;
                }
            }
        }
        let floor = max_val - 8.0;

        let mut out = vec![0f32; n_mels * kept];
        for m in 0..n_mels {
            for t in 0..kept {
                let v = mel[m * n_frames_full + t].max(floor);
                out[m * kept + t] = (v + 4.0) / 4.0;
            }
        }
        Tensor::from_vec(out, (1, n_mels, kept), device)
    }

    /// Run STFT → power spectrogram → mel filterbank → log10. Returns
    /// `(mel_flat, n_frames)` where `mel_flat` is the row-major
    /// `(n_mels, n_frames)` data and `n_frames` lets the caller index it
    /// without rederiving STFT framing.
    fn log_mel_spectrogram(&self, audio: &[f32]) -> (Vec<f32>, usize) {
        let pad = self.n_fft / 2;
        let padded = reflect_pad(audio, pad);
        let n_padded = padded.len();
        // `n_frames` matches scipy.signal.stft default; for our inputs
        // it works out to `n_samples / hop_length + 1`.
        let n_frames = (n_padded - self.n_fft) / self.hop_length + 1;
        let num_freq_bins = self.n_fft / 2 + 1;
        let n_mels = self.n_mels;

        // Result laid out row-major (n_mels, n_frames).
        let mut mel = vec![0f32; n_mels * n_frames];

        let mut frame = vec![0f32; self.n_fft];
        for t in 0..n_frames {
            let off = t * self.hop_length;
            // Window the frame.
            for j in 0..self.n_fft {
                frame[j] = padded[off + j] * self.hann[j];
            }
            let spec = fft_real_inplace_layout(&frame);
            // Power spectrogram on the first num_freq_bins entries.
            // spec layout: [re0, im0, re1, im1, ...] of length 2*n_fft.
            // We need bins 0..n_fft/2+1.
            let mut power = vec![0f32; num_freq_bins];
            for k in 0..num_freq_bins {
                let re = spec[2 * k];
                let im = spec[2 * k + 1];
                power[k] = re * re + im * im;
            }
            // Mel-filter project: mel[m] = sum_k power[k] * mel_filters[k * n_mels + m].
            for m in 0..n_mels {
                let mut acc = 0f32;
                for k in 0..num_freq_bins {
                    acc += power[k] * self.mel_filters[k * n_mels + m];
                }
                // log10(max(acc, 1e-10))
                mel[m * n_frames + t] = acc.max(1e-10_f32).log10();
            }
        }
        (mel, n_frames)
    }
}
