//! `LongCatVideoAvatarTransformer3D` — top-level avatar DiT, port of
//! `avatar/longcat_video_dit_avatar.py:194`.
//!
//! Same structural skeleton as the base [`super::super::dit::LongCatVideoTransformer3D`]
//! with two additions:
//!   1. The block stack is built from [`super::dit_block::LongCatAvatarSingleStreamBlock`],
//!      which carries an audio cross-attn pass.
//!   2. An [`super::blocks::AudioProjModel`] is loaded under `audio_proj.*`.
//!
//! Scope for this commit:
//!   - Text-to-video only (the same scope cuts as the avatar block).
//!   - `forward_with_audio_hidden_states` takes already-prepared
//!     `audio_hidden_states` of shape `(B*N_t, M_audio, output_dim)`. The
//!     audio preprocessing pipeline (`audio_embs` → first/latter chunks →
//!     `AudioProjModel` → reshape) is wired in a follow-up; this commit
//!     pins the block-stack composition first.

use candle_core::{D, DType, Result, Tensor};
use candle_nn::VarBuilder;

use super::blocks::AudioProjModel;
use super::dit_block::LongCatAvatarSingleStreamBlock;
use crate::modules::blocks::{
    CaptionEmbedder, FinalLayerFp32, PatchEmbed3D, TimestepEmbedder,
};

#[derive(Debug, Clone)]
pub struct LongCatAvatarDitConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub hidden_size: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub caption_channels: usize,
    pub mlp_ratio: usize,
    pub adaln_tembed_dim: usize,
    pub frequency_embedding_size: usize,
    pub patch_size: (usize, usize, usize),

    // Avatar-specific.
    pub audio_window: usize,
    pub audio_block: usize,
    pub audio_channel: usize,
    pub intermediate_dim: usize,
    pub output_dim: usize,
    pub context_tokens: usize,
    pub vae_scale: usize,
    pub audio_prenorm: bool,
    pub class_range: usize,
    pub class_interval: usize,
}

impl LongCatAvatarDitConfig {
    /// Defaults from `tmp/LongCat-Video-Avatar-1.5/base_model/config.json`.
    pub fn defaults_avatar_1_5() -> Self {
        Self {
            in_channels: 16,
            out_channels: 16,
            hidden_size: 4096,
            depth: 48,
            num_heads: 32,
            caption_channels: 4096,
            mlp_ratio: 4,
            adaln_tembed_dim: 512,
            frequency_embedding_size: 256,
            patch_size: (1, 2, 2),
            audio_window: 5,
            audio_block: 5,
            audio_channel: 1280,
            intermediate_dim: 512,
            output_dim: 768,
            context_tokens: 32,
            vae_scale: 4,
            audio_prenorm: false,
            class_range: 24,
            class_interval: 4,
        }
    }
}

pub struct LongCatVideoAvatarTransformer3D {
    pub cfg: LongCatAvatarDitConfig,
    x_embedder: PatchEmbed3D,
    t_embedder: TimestepEmbedder,
    y_embedder: CaptionEmbedder,
    pub audio_proj: AudioProjModel,
    blocks: Vec<LongCatAvatarSingleStreamBlock>,
    final_layer: FinalLayerFp32,
}

impl LongCatVideoAvatarTransformer3D {
    pub fn new(cfg: LongCatAvatarDitConfig, vb: VarBuilder) -> Result<Self> {
        let x_embedder = PatchEmbed3D::new(
            cfg.patch_size, cfg.in_channels, cfg.hidden_size, vb.pp("x_embedder"),
        )?;
        let t_embedder = TimestepEmbedder::new(
            cfg.adaln_tembed_dim, cfg.frequency_embedding_size, vb.pp("t_embedder"),
        )?;
        let y_embedder = CaptionEmbedder::new(
            cfg.caption_channels, cfg.hidden_size, vb.pp("y_embedder"),
        )?;
        let audio_proj = AudioProjModel::new(
            cfg.audio_window,
            cfg.audio_window + cfg.vae_scale - 1, // seq_len_vf
            cfg.audio_block,
            cfg.audio_channel,
            cfg.intermediate_dim,
            cfg.output_dim,
            cfg.context_tokens,
            true, // norm_output_audio — the avatar checkpoint always has it
            vb.pp("audio_proj"),
        )?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(LongCatAvatarSingleStreamBlock::new(
                cfg.hidden_size,
                cfg.num_heads,
                cfg.mlp_ratio,
                cfg.adaln_tembed_dim,
                cfg.output_dim,
                cfg.audio_prenorm,
                cfg.class_range,
                cfg.class_interval,
                vb.pp("blocks").pp(i.to_string()),
            )?);
        }

        let final_layer = FinalLayerFp32::new(
            cfg.hidden_size,
            cfg.patch_size.0 * cfg.patch_size.1 * cfg.patch_size.2,
            cfg.out_channels,
            cfg.adaln_tembed_dim,
            vb.pp("final_layer"),
        )?;

        Ok(Self {
            cfg,
            x_embedder,
            t_embedder,
            y_embedder,
            audio_proj,
            blocks,
            final_layer,
        })
    }

    /// Forward with already-prepared audio context tokens. Text-to-video only.
    ///
    /// `hidden_states`: `(B, C_in, T, H, W)` latent volume
    /// `timestep`: `(B,)` or `(B, N_t)`
    /// `encoder_hidden_states`: `(B, 1, M, caption_channels)`
    /// `audio_hidden_states`: `(B*N_t, M_audio, output_dim)` — output of
    ///   `audio_proj` plus the upstream `rearrange("b t n c -> (b t) n c")`.
    ///   This is exactly what `LongCatAvatarSingleStreamBlock.forward` expects.
    pub fn forward_with_audio_hidden_states(
        &self,
        hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_hidden_states: &Tensor,
        audio_hidden_states: &Tensor,
    ) -> Result<Tensor> {
        let (b, _, t_in, h_in, w_in) = hidden_states.dims5()?;
        let (p_t, p_h, p_w) = self.cfg.patch_size;
        if p_t != 1 {
            candle_core::bail!("patch_size[0] must be 1, got {p_t}");
        }
        let n_t = t_in / p_t;
        let n_h = h_in / p_h;
        let n_w = w_in / p_w;

        // 1. Patch-embed the latent volume.
        let x = self.x_embedder.forward(hidden_states)?;

        // 2. Timestep embedding (per-frame).
        let t_per_frame = match timestep.rank() {
            1 => timestep
                .unsqueeze(1)?
                .broadcast_as(&[b, n_t])?
                .contiguous()?,
            2 => {
                let dims = timestep.dims();
                if dims != [b, n_t] {
                    candle_core::bail!(
                        "rank-2 timestep must be (B, N_t)=({b}, {n_t}); got {:?}",
                        dims
                    );
                }
                timestep.clone()
            }
            r => candle_core::bail!("timestep must be rank 1 or 2, got {r}"),
        };
        let t_flat = t_per_frame.flatten_all()?;
        let t_emb = self
            .t_embedder
            .forward(&t_flat, DType::F32)?
            .reshape((b, n_t, self.cfg.adaln_tembed_dim))?;

        // 3. Caption embedding (no encoder_attention_mask in this scope —
        //    matches base DiT's strict-mode assumption).
        let y4 = self.y_embedder.forward(encoder_hidden_states)?;
        let y = y4.squeeze(1)?;

        // 4. Block stack.
        let mut hs = x;
        for block in &self.blocks {
            hs = block.forward(&hs, &y, &t_emb, audio_hidden_states, (n_t, n_h, n_w))?;
        }

        // 5. Final layer.
        let hs = self.final_layer.forward(&hs, &t_emb, (n_t, n_h, n_w))?;

        // 6. Unpatchify back to (B, C_out, T, H, W).
        let out = unpatchify(
            &hs,
            (n_t, n_h, n_w),
            (p_t, p_h, p_w),
            self.cfg.out_channels,
        )?;
        out.to_dtype(DType::F32)
    }
}

/// Inverse of patch embedding. Identical to the helper in `super::super::dit`
/// — copy-pasted to keep this file self-contained.
fn unpatchify(
    x: &Tensor,
    grid: (usize, usize, usize),
    patch: (usize, usize, usize),
    c_out: usize,
) -> Result<Tensor> {
    let (n_t, n_h, n_w) = grid;
    let (p_t, p_h, p_w) = patch;
    let (b, n, payload) = x.dims3()?;
    if n != n_t * n_h * n_w {
        candle_core::bail!(
            "unpatchify: N={n} != Nt*Nh*Nw={}",
            n_t * n_h * n_w
        );
    }
    if payload != p_t * p_h * p_w * c_out {
        candle_core::bail!(
            "unpatchify: payload={payload} != pT*pH*pW*C_out={}",
            p_t * p_h * p_w * c_out
        );
    }
    let x = x.reshape(&[b, n_t, n_h, n_w, p_t, p_h, p_w, c_out][..])?;
    let x = x.permute([0, 7, 1, 4, 2, 5, 3, 6])?.contiguous()?;
    x.reshape(&[b, c_out, n_t * p_t, n_h * p_h, n_w * p_w][..])
}

// Quiet the unused-import warnings on builds where D is only conditional.
#[allow(dead_code)]
fn _imports_marker() {
    let _ = D::Minus1;
}
