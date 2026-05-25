//! `LongCatVideoTransformer3DModel` — port of the DiT backbone defined in
//! `longcat_video/modules/longcat_video_dit.py`.
//!
//! Pipeline:
//!   1. PatchEmbed3D: `(B, C_in, T, H, W) → (B, N, hidden_size)`
//!      where `N = (T/p_T) * (H/p_H) * (W/p_W)`.
//!   2. TimestepEmbedder: scalar timesteps `(B,)` are expanded to `(B, N_t)`,
//!      flattened to `(B*N_t,)`, embedded sinusoidally + MLP, reshaped back
//!      to `(B, N_t, adaln_tembed_dim)` so each frame can have its own
//!      modulation parameters.
//!   3. CaptionEmbedder: `(B, 1, M, caption_channels) → (B, 1, M, hidden_size)`;
//!      we drop the singleton dim to get `(B, M, hidden_size)` ready for
//!      cross-attention.
//!   4. Block stack: each `LongCatSingleStreamBlock` does AdaLN self-attn,
//!      cross-attn, and FFN with gated residuals.
//!   5. FinalLayer: AdaLN + Linear projects to `(B, N, p_T*p_H*p_W*C_out)`.
//!   6. Unpatchify: `(B, N, ...) → (B, C_out, T, H, W)`.
//!
//! Scope cuts (relative to upstream):
//!   - LoRA hook (no `enable_loras`, `disable_all_loras`)
//!   - BSA toggle (`enable_bsa`/`disable_bsa`)
//!   - Context-parallel (multi-GPU only)
//!   - kv_cache / return_kv for video continuation
//!   - encoder_attention_mask handling (uniform conditioning length only)
//!   - `text_tokens_zero_pad` masking
//!
//! These are additive; the surface here matches the inference path for
//! plain text-to-video with no padding and no model-parallelism.

use candle_core::{DType, Result, Tensor};
use candle_nn::VarBuilder;

use crate::modules::blocks::{
    CaptionEmbedder, FinalLayerFp32, PatchEmbed3D, TimestepEmbedder,
};
use crate::modules::dit_block::LongCatSingleStreamBlock;

#[derive(Debug, Clone)]
pub struct LongCatDitConfig {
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
}

impl LongCatDitConfig {
    /// Defaults from the upstream LongCat base-model config
    /// (`base_model/config.json` in the Avatar-1.5 checkpoint, before any
    /// avatar-specific overrides).
    pub fn defaults_4096_48() -> Self {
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
        }
    }
}

pub struct LongCatVideoTransformer3D {
    pub cfg: LongCatDitConfig,
    x_embedder: PatchEmbed3D,
    t_embedder: TimestepEmbedder,
    y_embedder: CaptionEmbedder,
    blocks: Vec<LongCatSingleStreamBlock>,
    final_layer: FinalLayerFp32,
}

impl LongCatVideoTransformer3D {
    pub fn new(cfg: LongCatDitConfig, vb: VarBuilder) -> Result<Self> {
        let x_embedder = PatchEmbed3D::new(
            cfg.patch_size,
            cfg.in_channels,
            cfg.hidden_size,
            vb.pp("x_embedder"),
        )?;
        let t_embedder = TimestepEmbedder::new(
            cfg.adaln_tembed_dim,
            cfg.frequency_embedding_size,
            vb.pp("t_embedder"),
        )?;
        let y_embedder = CaptionEmbedder::new(
            cfg.caption_channels,
            cfg.hidden_size,
            vb.pp("y_embedder"),
        )?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(LongCatSingleStreamBlock::new(
                cfg.hidden_size,
                cfg.num_heads,
                cfg.mlp_ratio,
                cfg.adaln_tembed_dim,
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
            blocks,
            final_layer,
        })
    }

    /// Forward.
    ///   - `hidden_states`: `(B, C_in, T, H, W)`
    ///   - `timestep`: `(B,)` scalar timesteps (one per batch element)
    ///   - `encoder_hidden_states`: `(B, 1, M, caption_channels)` text
    ///     embeddings (uniform `M` across the batch). The singleton dim
    ///     matches the upstream Python convention.
    ///
    /// Returns `(B, C_out, T, H, W)` as fp32 (regardless of input dtype).
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_hidden_states: &Tensor,
    ) -> Result<Tensor> {
        let (b, _, t_in, h_in, w_in) = hidden_states.dims5()?;
        let (p_t, p_h, p_w) = self.cfg.patch_size;
        if p_t != 1 {
            // Upstream asserts the same — temporal patch must be 1 because
            // the model isn't trained for temporal compression at this layer.
            candle_core::bail!("patch_size[0] must be 1, got {p_t}");
        }
        let n_t = t_in / p_t;
        let n_h = h_in / p_h;
        let n_w = w_in / p_w;

        // 1. Patchify the latent volume.
        let x = self.x_embedder.forward(hidden_states)?; // (B, N, C)

        // 2. Per-frame timestep embedding. The Python expands a 1-D
        //    timestep to (B, T) then flattens and re-shapes after embedding.
        let t_expanded = timestep.unsqueeze(1)?.broadcast_as(&[b, n_t])?.contiguous()?;
        let t_flat = t_expanded.flatten_all()?; // (B*T,)
        let t_emb = self
            .t_embedder
            .forward(&t_flat, DType::F32)?
            .reshape((b, n_t, self.cfg.adaln_tembed_dim))?;

        // 3. Caption embedding and squeeze of the singleton dim.
        let y4 = self.y_embedder.forward(encoder_hidden_states)?; // (B, 1, M, C)
        let y = y4.squeeze(1)?; // (B, M, C)

        // 4. Block stack.
        let mut hs = x;
        for block in &self.blocks {
            hs = block.forward(&hs, &y, &t_emb, (n_t, n_h, n_w))?;
        }

        // 5. Final layer (AdaLN + linear to patch payload).
        let hs = self.final_layer.forward(&hs, &t_emb, (n_t, n_h, n_w))?;

        // 6. Unpatchify back to (B, C_out, T, H, W).
        let out = unpatchify(
            &hs,
            (n_t, n_h, n_w),
            (p_t, p_h, p_w),
            self.cfg.out_channels,
        )?;

        // Match upstream: cast to fp32 for output precision regardless of
        // internal compute dtype.
        out.to_dtype(DType::F32)
    }
}

/// `(B, N_t*N_h*N_w, p_T*p_H*p_W*C_out) → (B, C_out, N_t*p_T, N_h*p_H, N_w*p_W)`.
/// Matches `einops.rearrange(.., "B (Nt Nh Nw) (pT pH pW Cout) -> B Cout (Nt pT) (Nh pH) (Nw pW)")`.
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
            "unpatchify: N={n} does not match Nt*Nh*Nw={} ({n_t}*{n_h}*{n_w})",
            n_t * n_h * n_w
        );
    }
    if payload != p_t * p_h * p_w * c_out {
        candle_core::bail!(
            "unpatchify: payload={payload} does not match pT*pH*pW*C_out={}",
            p_t * p_h * p_w * c_out
        );
    }
    // (B, N_t, N_h, N_w, p_T, p_H, p_W, C_out)
    let x = x.reshape(&[b, n_t, n_h, n_w, p_t, p_h, p_w, c_out][..])?;
    // Permute to (B, C_out, N_t, p_T, N_h, p_H, N_w, p_W): dims (0, 7, 1, 4, 2, 5, 3, 6)
    let x = x.permute([0, 7, 1, 4, 2, 5, 3, 6])?.contiguous()?;
    x.reshape(&[b, c_out, n_t * p_t, n_h * p_h, n_w * p_w][..])
}
