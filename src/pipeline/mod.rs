//! End-to-end inference pipelines built on top of `modules`.
//!
//! For now this only exposes the bare denoising loop (scheduler + DiT)
//! used by all of LongCat's text/image/audio-driven pipelines. The full
//! pipelines from `pipeline_longcat_video*.py` layer on top of this:
//! text/audio conditioning preparation, classifier-free guidance,
//! latent encoding (VAE encode for image-to-video / video continuation),
//! and latent decoding (VAE decode → frames → mp4). Those wrap this
//! core loop rather than replacing it.

pub mod audio_to_video;
pub mod text_to_video;
