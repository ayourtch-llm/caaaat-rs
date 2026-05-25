//! Wan VAE — port of `longcat_video/modules/autoencoder_kl_wan.py`.
//!
//! The Wan VAE is a 3D autoencoder (encoder + decoder) operating on
//! `(B, C, T, H, W)` video volumes. It uses causal 3D convolutions in
//! the temporal direction, L2-normalize-based RMSNorm (different from
//! the DiT's mean-square RMSNorm in `src/modules/blocks.rs`), and a
//! complex up/down-sampling layout that mixes 2D spatial convolutions
//! over flattened-time-as-batch with separate 1D temporal causal
//! convolutions.
//!
//! The port is layered:
//!   - `feat_cache`: stateful temporal cache (Python's `feat_cache` list)
//!   - `primitives`: leaf modules
//!   - (more to come)
//!
//! ## Why the cache exists
//!
//! Real inference in upstream is **chunked**: the decoder processes one
//! latent frame at a time, with each `WanCausalConv3d` / `WanResample`
//! storing its last `CACHE_T=2` input frames so the next chunk's
//! temporal convolution gets the right left-side context. The non-
//! cached "full video at once" path silently skips temporal upsampling
//! in `WanResample::upsample3d`, so the cache is **mandatory** for the
//! decoder to produce the correct number of output frames.

pub mod blocks;
pub mod encoder_decoder;
pub mod feat_cache;
pub mod gaussian;
pub mod primitives;
pub mod structural;
