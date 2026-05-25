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
//!   - `primitives`: leaf modules with no internal VAE dependencies
//!   - (more to come)

pub mod primitives;
