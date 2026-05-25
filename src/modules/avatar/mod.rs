//! Avatar variant of the LongCat DiT — port of
//! `longcat_video/modules/avatar/`.
//!
//! Adds audio-conditioned cross-attention (`SingleStreamAttention`) and
//! reference-image support on top of the base DiT (in `super`). The
//! avatar checkpoint at `tmp/LongCat-Video-Avatar-1.5/base_model` is the
//! target — its blocks carry `audio_cross_attn.*`, `pre_video_crs_attn_norm.*`
//! and `audio_adaLN_modulation.*` weights that need this variant to load.
//!
//! Scope cuts (matches `super::dit` policy — explicit, rejected at the
//! boundary):
//!   - Block-sparse attention (BSA)
//!   - Ulysses context-parallel
//!   - `forward_with_kv_cache` (video continuation)
//!   - Multitalk-mode `x_ref_attn_map` blending
//!
//! Layered port:
//!   - `rope_3d`: 1D RoPE (the avatar-specific positional helper used by
//!     SingleStreamAttention).
//!   - `attention`: audio cross-attention (`SingleStreamAttention`).
//!     The avatar's own `Attention` class reduces to the base
//!     `super::super::attention::Attention` on the text-to-video path —
//!     `tests/avatar_attention.rs` pins that.
//!   - `blocks`: `AudioProjModel`.
//!   - `dit_block`: `LongCatAvatarSingleStreamBlock` (audio-conditioned).
//!   - `dit`: top-level `LongCatVideoAvatarTransformer3D`.

pub mod attention;
pub mod blocks;
pub mod dit;
pub mod dit_block;
pub mod rope_3d;
