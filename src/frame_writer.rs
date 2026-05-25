//! PNG frame writer for the decoded video output.
//!
//! The avatar / t2v pipelines' `decode_video` returns a (B, T, H, W, C)
//! tensor in `[0, 1]` f32. This module turns the (T, H, W, 3) slice for
//! a single batch element into a sequence of PNG files on disk — the
//! cheapest possible "see the result" path that needs neither ffmpeg
//! nor an mp4 muxer.
//!
//! Files are named `"{prefix}_{i:06}.png"` in `out_dir`. The directory
//! must already exist (callers manage their own scratch space). The
//! returned `Vec<PathBuf>` lists every written path in frame order.

use std::path::{Path, PathBuf};

use candle_core::{DType, IndexOp, Result, Tensor};

/// Convert a (T, H, W, 3) f32 tensor in `[0, 1]` to a `Vec<Vec<u8>>` of
/// per-frame RGB byte buffers (one buffer per frame, length `H*W*3`).
///
/// Values are clamped to `[0, 1]` before scaling — `decode_video`
/// already clamps but a slightly out-of-range input from elsewhere
/// won't silently wrap.
fn frames_to_u8_buffers(frames: &Tensor) -> Result<Vec<Vec<u8>>> {
    let (t, h, w, c) = frames.dims4()?;
    if c != 3 {
        candle_core::bail!(
            "frame_writer expects (T, H, W, C=3) — got C={c}. Convert grayscale or RGBA tensors \
             upstream."
        );
    }
    let flat = frames
        .to_dtype(DType::F32)?
        .clamp(0.0_f64, 1.0_f64)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let per_frame = h * w * c;
    let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(t);
    for fi in 0..t {
        let start = fi * per_frame;
        let mut buf = Vec::with_capacity(per_frame);
        for &v in &flat[start..start + per_frame] {
            // Nearest-rounding f32 → u8. Matches the typical video
            // postprocess `(x * 255).round().to(uint8)` used by
            // diffusers' VideoProcessor (note: this is NOT what
            // `numpy.asarray(x*255).astype(u8)` / PIL does — that
            // path truncates instead of rounds). Rounding produces
            // closer-to-true intensity at the cost of treating 0.5
            // as 128 rather than 127.
            let scaled = (v * 255.0).round();
            buf.push(scaled.clamp(0.0, 255.0) as u8);
        }
        bufs.push(buf);
    }
    Ok(bufs)
}

/// Write a (T, H, W, 3) f32 tensor in `[0, 1]` to `out_dir` as a
/// sequence of PNG files named `"{prefix}_{i:06}.png"`.
///
/// `out_dir` must already exist. Returns the written file paths in
/// frame order.
pub fn write_frames_to_png(
    frames: &Tensor,
    out_dir: &Path,
    prefix: &str,
) -> Result<Vec<PathBuf>> {
    if !out_dir.is_dir() {
        candle_core::bail!(
            "frame_writer: out_dir {} does not exist or is not a directory",
            out_dir.display()
        );
    }
    let (t, h, w, _) = frames.dims4()?;
    let bufs = frames_to_u8_buffers(frames)?;
    let mut written = Vec::with_capacity(t);
    for (i, buf) in bufs.into_iter().enumerate() {
        let path = out_dir.join(format!("{prefix}_{i:06}.png"));
        image::save_buffer(
            &path,
            &buf,
            w as u32,
            h as u32,
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| candle_core::Error::Msg(format!(
            "frame_writer: failed to write {}: {e}",
            path.display()
        )))?;
        written.push(path);
    }
    Ok(written)
}

/// Convenience: write all frames of a (B, T, H, W, 3) batched output to
/// `out_dir`, naming each file `"{prefix}_b{batch}_{frame:06}.png"`.
pub fn write_batched_frames_to_png(
    batched_frames: &Tensor,
    out_dir: &Path,
    prefix: &str,
) -> Result<Vec<PathBuf>> {
    let (b, _, _, _, _) = batched_frames.dims5()?;
    let mut all_paths: Vec<PathBuf> = Vec::new();
    for bi in 0..b {
        let frames = batched_frames.i(bi)?; // (T, H, W, C)
        let per_batch_prefix = format!("{prefix}_b{bi}");
        let written = write_frames_to_png(&frames, out_dir, &per_batch_prefix)?;
        all_paths.extend(written);
    }
    Ok(all_paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};
    use std::path::PathBuf;

    fn tmp_dir(test_name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("caaaat_rs_frame_writer_{test_name}_{}", std::process::id()));
        // Best-effort cleanup of any prior run.
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("create tmp dir");
        p
    }

    #[test]
    fn round_trip_2x3x4x3() {
        // Build a deterministic (T=2, H=3, W=4, C=3) tensor with
        // distinct values per pixel so the PNG round-trip can detect
        // any swizzle / dim-order bug.
        let device = Device::Cpu;
        let t = 2;
        let h = 3;
        let w = 4;
        let c = 3;
        let mut data: Vec<f32> = Vec::with_capacity(t * h * w * c);
        for fi in 0..t {
            for yi in 0..h {
                for xi in 0..w {
                    // Hand-crafted RGB triple keyed off (fi, yi, xi).
                    let r = (fi * 50 + 10) as f32 / 255.0;
                    let g = (yi * 60 + 20) as f32 / 255.0;
                    let b = (xi * 30 + 5) as f32 / 255.0;
                    data.push(r);
                    data.push(g);
                    data.push(b);
                    let _ = c;
                }
            }
        }
        let tensor = Tensor::from_vec(data.clone(), (t, h, w, c), &device).expect("tensor");
        let out_dir = tmp_dir("round_trip");
        let paths = write_frames_to_png(&tensor, &out_dir, "frame").expect("write");
        assert_eq!(paths.len(), t);
        assert_eq!(paths[0].file_name().unwrap().to_string_lossy(), "frame_000000.png");
        assert_eq!(paths[1].file_name().unwrap().to_string_lossy(), "frame_000001.png");

        // Re-read each PNG and verify pixels match the source data
        // exactly (deterministic round value, no quantization slip).
        for (fi, path) in paths.iter().enumerate() {
            let img = image::open(path).expect("re-open png").to_rgb8();
            assert_eq!(img.width() as usize, w);
            assert_eq!(img.height() as usize, h);
            for yi in 0..h {
                for xi in 0..w {
                    let px = img.get_pixel(xi as u32, yi as u32);
                    let base = ((fi * h * w + yi * w + xi) * c) as usize;
                    let expect_r = (data[base] * 255.0).round() as u8;
                    let expect_g = (data[base + 1] * 255.0).round() as u8;
                    let expect_b = (data[base + 2] * 255.0).round() as u8;
                    assert_eq!(
                        (px[0], px[1], px[2]),
                        (expect_r, expect_g, expect_b),
                        "pixel mismatch at frame {fi} ({xi},{yi})"
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn batched_write_naming() {
        // (B=2, T=1, H=2, W=2, C=3) — verifies batch-prefix naming and
        // that all batch elements get written.
        let device = Device::Cpu;
        let data: Vec<f32> = vec![0.0; 2 * 1 * 2 * 2 * 3];
        let tensor = Tensor::from_vec(data, (2, 1, 2, 2, 3), &device).expect("tensor");
        let out_dir = tmp_dir("batched_naming");
        let paths = write_batched_frames_to_png(&tensor, &out_dir, "x").expect("write");
        assert_eq!(paths.len(), 2);
        let names: Vec<String> = paths
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert!(names.iter().any(|n| n == "x_b0_000000.png"));
        assert!(names.iter().any(|n| n == "x_b1_000000.png"));
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn rejects_wrong_channels() {
        let device = Device::Cpu;
        // (T=1, H=2, W=2, C=4) — RGBA, not supported.
        let tensor = Tensor::zeros((1, 2, 2, 4), DType::F32, &device).expect("zeros");
        let out_dir = tmp_dir("wrong_channels");
        let err = write_frames_to_png(&tensor, &out_dir, "p").expect_err("must reject");
        assert!(format!("{err:?}").contains("C=3"));
        let _ = std::fs::remove_dir_all(&out_dir);
    }

    #[test]
    fn clamps_out_of_range_values() {
        // Out-of-range input: f32 values outside [0, 1] should be
        // clamped to [0, 255] u8, never wrap or overflow.
        let device = Device::Cpu;
        let data: Vec<f32> = vec![-0.5, 1.5, 0.5, 2.0, -1.0, 0.0, 0.0, 0.0, 0.0];
        let tensor = Tensor::from_vec(data, (1, 1, 3, 3), &device).expect("tensor");
        let out_dir = tmp_dir("clamp");
        let paths = write_frames_to_png(&tensor, &out_dir, "c").expect("write");
        let img = image::open(&paths[0]).expect("re-open").to_rgb8();
        // First pixel: (-0.5 → 0, 1.5 → 255, 0.5 → 128)
        assert_eq!(img.get_pixel(0, 0).0, [0u8, 255, 128]);
        // Second pixel: (2.0 → 255, -1.0 → 0, 0.0 → 0)
        assert_eq!(img.get_pixel(1, 0).0, [255u8, 0, 0]);
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
