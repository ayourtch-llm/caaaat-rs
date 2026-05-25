//! Avatar-specific small modules — port of
//! `longcat_video/modules/avatar/blocks.py`.
//!
//! Currently this is just `AudioProjModel`: the small MLP that turns
//! wav2vec-style audio embeddings into the context tokens consumed by
//! `SingleStreamAttention`. The avatar DiT block itself lives in
//! `avatar_dit.rs`.

use candle_core::{Module, Result, Tensor};
use candle_nn::{LayerNorm, Linear, VarBuilder, layer_norm, linear};

/// `audio_embeds`-style first/latter frame audio projector.
///
/// Two separate first-projections handle the differently-sized first-frame
/// and latter-frame inputs (the upstream packs the audio sequence
/// differently across the temporal boundary). The outputs are concatenated
/// along the frame axis, run through a shared `proj2 → relu → proj3 →
/// reshape → norm` stack, and reshaped back to `(B, T, context_tokens, output_dim)`.
#[derive(Debug, Clone)]
pub struct AudioProjModel {
    pub seq_len: usize,
    pub seq_len_vf: usize,
    pub blocks: usize,
    pub channels: usize,
    pub intermediate_dim: usize,
    pub output_dim: usize,
    pub context_tokens: usize,
    input_dim: usize,
    input_dim_vf: usize,
    proj1: Linear,
    proj1_vf: Linear,
    proj2: Linear,
    proj3: Linear,
    /// `nn.LayerNorm(output_dim)` when `norm_output_audio=True`, else
    /// `Identity`. The avatar checkpoint always sets True; we make it
    /// optional anyway to mirror the upstream signature.
    norm: Option<LayerNorm>,
}

impl AudioProjModel {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        seq_len: usize,
        seq_len_vf: usize,
        blocks: usize,
        channels: usize,
        intermediate_dim: usize,
        output_dim: usize,
        context_tokens: usize,
        norm_output_audio: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let input_dim = seq_len * blocks * channels;
        let input_dim_vf = seq_len_vf * blocks * channels;
        let proj1 = linear(input_dim, intermediate_dim, vb.pp("proj1"))?;
        let proj1_vf = linear(input_dim_vf, intermediate_dim, vb.pp("proj1_vf"))?;
        let proj2 = linear(intermediate_dim, intermediate_dim, vb.pp("proj2"))?;
        let proj3 = linear(intermediate_dim, context_tokens * output_dim, vb.pp("proj3"))?;
        let norm = if norm_output_audio {
            Some(layer_norm(output_dim, 1e-5, vb.pp("norm"))?)
        } else {
            None
        };
        Ok(Self {
            seq_len,
            seq_len_vf,
            blocks,
            channels,
            intermediate_dim,
            output_dim,
            context_tokens,
            input_dim,
            input_dim_vf,
            proj1,
            proj1_vf,
            proj2,
            proj3,
            norm,
        })
    }

    /// `audio_embeds`: `(B, F1, seq_len, blocks, channels)` — first-frame audio.
    /// `audio_embeds_vf`: `(B, F2, seq_len_vf, blocks, channels)` — latter frames.
    ///
    /// Returns `(B, F1+F2, context_tokens, output_dim)`.
    pub fn forward(&self, audio_embeds: &Tensor, audio_embeds_vf: &Tensor) -> Result<Tensor> {
        // Validate inner shapes — catches state-dict vs input mismatches early.
        let dims = audio_embeds.dims();
        if dims.len() != 5
            || dims[2] != self.seq_len
            || dims[3] != self.blocks
            || dims[4] != self.channels
        {
            candle_core::bail!(
                "AudioProjModel: audio_embeds shape {:?} doesn't match \
                 (B, F1, seq_len={}, blocks={}, channels={})",
                dims, self.seq_len, self.blocks, self.channels
            );
        }
        let dims_vf = audio_embeds_vf.dims();
        if dims_vf.len() != 5
            || dims_vf[2] != self.seq_len_vf
            || dims_vf[3] != self.blocks
            || dims_vf[4] != self.channels
            || dims_vf[0] != dims[0]
        {
            candle_core::bail!(
                "AudioProjModel: audio_embeds_vf shape {:?} mismatch with \
                 (B={}, F2, seq_len_vf={}, blocks={}, channels={})",
                dims_vf, dims[0], self.seq_len_vf, self.blocks, self.channels
            );
        }
        let b = dims[0];
        let f1 = dims[1];
        let f2 = dims_vf[1];
        let video_length = f1 + f2;

        // (B, F1, W, Bk, C) → (B*F1, W*Bk*C). reshape is enough because
        // F1 is the outer-of-batch axis we want to flatten in.
        let x = audio_embeds.reshape((b * f1, self.input_dim))?;
        let x_vf = audio_embeds_vf.reshape((b * f2, self.input_dim_vf))?;

        let x = self.proj1.forward(&x)?.relu()?;
        let x_vf = self.proj1_vf.forward(&x_vf)?.relu()?;

        // (B*F, I) → (B, F, I)
        let x = x.reshape((b, f1, self.intermediate_dim))?;
        let x_vf = x_vf.reshape((b, f2, self.intermediate_dim))?;
        let cat = Tensor::cat(&[&x, &x_vf], 1)?; // (B, F1+F2, I)
        // (B, T, I) → (B*T, I)
        let c = cat.reshape((b * video_length, self.intermediate_dim))?;

        let c = self.proj2.forward(&c)?.relu()?;
        // proj3 → (B*T, context_tokens * output_dim) → reshape to last two dims
        let c = self.proj3.forward(&c)?;
        let c = c.reshape((b * video_length, self.context_tokens, self.output_dim))?;

        // LayerNorm over the last dim only — candle's layer_norm normalizes
        // over the configured size's last axis. Note: ensure dtype matches.
        let c = match &self.norm {
            Some(ln) => ln.forward(&c)?,
            None => c,
        };

        // Final shape: "(bz f) m c -> bz f m c"
        c.reshape((b, video_length, self.context_tokens, self.output_dim))
    }
}

