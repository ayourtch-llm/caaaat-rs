//! Shape + invariance tests for `tiled_encode` / `tiled_decode`. We
//! exercise the dispatch and tile-loop integrity using the same tiny
//! VAE config the `autoencoder` fixture-driven tests already exercise.
//!
//! These tests don't have a Python-fixture parity check for the full
//! tiled path (that would need either real VAE weights or a Python
//! pipeline mirroring our tiny config to produce expected tensors —
//! `blend_v` / `blend_h_overlap` are independently parity-tested in
//! `vae_blend.rs`). Instead we verify:
//!   - non-tiled and tiled output match when the input fits in a single
//!     tile (no blend triggered).
//!   - dispatch routes correctly based on `use_tiling` + input vs.
//!     `tile_sample_min_*`.
//!   - the multi-tile path produces the right output shape.

mod common;

use std::collections::HashMap;

use caaaat_rs::modules::vae::encoder_decoder::{AutoencoderKLWan, AutoencoderKLWanConfig};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use common::{assert_allclose, load_fixture};

const HINT: &str =
    "run `tmp/venv/bin/python python/extract_fixtures.py autoencoder` from the project root";

fn vb_from(fix: &HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(fix.clone(), DType::F32, &Device::Cpu).pp("weight")
}

fn read_scalar(t: &Tensor) -> usize {
    t.to_vec1::<i64>().expect("i64[1]")[0] as usize
}

/// Build the tiny-config VAE that the autoencoder fixture set uses,
/// configured for a `spatial_compression_ratio` of 4 (2 down stages
/// in `dim_mult=[1,2,2]`).
fn tiny_vae(rel: &str, is_residual: bool) -> Option<(AutoencoderKLWan, HashMap<String, Tensor>)> {
    let fix = load_fixture(rel)?;
    let cfg = AutoencoderKLWanConfig {
        base_dim: 16,
        decoder_base_dim: Some(16),
        z_dim: read_scalar(&fix["meta_z_dim"]),
        dim_mult: vec![1, 2, 2],
        num_res_blocks: 1,
        attn_scales: vec![],
        temperal_downsample: vec![true, false],
        in_channels: 3,
        out_channels: 3,
        patch_size: None,
        is_residual,
    };
    let mut vae = AutoencoderKLWan::new(cfg, vb_from(&fix)).expect("AutoencoderKLWan::new");
    vae.spatial_compression_ratio = 4;
    Some((vae, fix))
}

#[test]
fn tiled_encode_single_tile_matches_non_tiled() {
    let Some((mut vae, fix)) = tiny_vae("autoencoder/roundtrip_vanilla", false) else {
        eprintln!("skipping: fixture missing — {HINT}");
        return;
    };
    // Use the fixture's `in_x` directly. Set tile_min to exactly its
    // (H, W) so dispatch picks "tiled" but the loop runs a single
    // (0, 0) tile with no blend.
    let x = &fix["in_x"];
    let (_, _, _, h, w) = x.dims5().unwrap();
    vae.enable_tiling(Some(h), Some(w), Some(h), Some(w));

    let non_tiled = vae.tiled_encode(x).expect("tiled_encode single");
    vae.disable_tiling();
    let original = vae.encode(x).expect("encode untiled");
    assert_eq!(non_tiled.dims(), original.dims());
    assert_allclose(&non_tiled, &original, 1e-5, 1e-5, "single-tile encode");
}

#[test]
fn tiled_decode_single_tile_matches_non_tiled() {
    let Some((mut vae, fix)) = tiny_vae("autoencoder/roundtrip_vanilla", false) else {
        eprintln!("skipping: fixture missing — {HINT}");
        return;
    };
    let z = &fix["in_z"];
    let (_, _, _, lh, lw) = z.dims5().unwrap();
    let s = vae.spatial_compression_ratio;
    vae.enable_tiling(Some(lh * s), Some(lw * s), Some(lh * s), Some(lw * s));
    let tiled = vae.tiled_decode(z).expect("tiled_decode single");
    vae.disable_tiling();
    let original = vae.decode(z).expect("decode untiled");
    assert_eq!(tiled.dims(), original.dims());
    assert_allclose(&tiled, &original, 1e-5, 1e-5, "single-tile decode");
}

#[test]
fn dispatch_skips_tiling_when_input_fits_in_min() {
    // use_tiling=true but input is *not* larger than tile_min, so
    // `encode` / `decode` should *not* enter the tiled path — output
    // is identical to the non-tiled call.
    let Some((mut vae, fix)) = tiny_vae("autoencoder/roundtrip_vanilla", false) else {
        eprintln!("skipping: fixture missing — {HINT}");
        return;
    };
    let x = &fix["in_x"];
    let (_, _, _, h, w) = x.dims5().unwrap();
    // tile_min much larger than input → dispatch falls through to
    // the non-tiled path.
    vae.enable_tiling(Some(h * 4), Some(w * 4), None, None);
    let dispatched = vae.encode(x).expect("encode dispatched");
    vae.disable_tiling();
    let direct = vae.encode(x).expect("encode direct");
    assert_allclose(&dispatched, &direct, 1e-6, 1e-6, "non-tiling dispatch");
}

#[test]
fn tiled_decode_multi_tile_output_shape() {
    // For a multi-tile decode we just verify the result shape matches
    // the non-tiled decode — numerical equality across blends would
    // need a real Python parity fixture and the per-tile feat_cache
    // boundary errors would dominate the diff. Shape is the strongest
    // we can verify without that.
    let Some((mut vae, fix)) = tiny_vae("autoencoder/roundtrip_vanilla", false) else {
        eprintln!("skipping: fixture missing — {HINT}");
        return;
    };
    let z = &fix["in_z"];
    let (_, _, _, lh, lw) = z.dims5().unwrap();
    let s = vae.spatial_compression_ratio;
    // Force multi-tile: min half input + stride a quarter input.
    let min_sample_h = (lh * s / 2).max(s);
    let min_sample_w = (lw * s / 2).max(s);
    let stride_sample_h = (min_sample_h * 3 / 4).max(s);
    let stride_sample_w = (min_sample_w * 3 / 4).max(s);
    vae.enable_tiling(
        Some(min_sample_h),
        Some(min_sample_w),
        Some(stride_sample_h),
        Some(stride_sample_w),
    );
    let tiled = vae.decode(z).expect("tiled decode");
    vae.disable_tiling();
    let untiled = vae.decode(z).expect("untiled decode");
    assert_eq!(tiled.dims(), untiled.dims(), "tiled vs untiled shape");
}
