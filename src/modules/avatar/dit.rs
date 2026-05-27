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

    /// When true, padded encoder positions (as indicated by
    /// `encoder_attention_mask == 0`) are zeroed in `encoder_hidden_states`
    /// before being fed to the block stack. Matches the upstream
    /// `text_tokens_zero_pad` field on
    /// `tmp/LongCat-Video-Avatar-1.5/base_model/config.json` (true for
    /// the shipped 1.5 checkpoint).
    pub text_tokens_zero_pad: bool,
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
            text_tokens_zero_pad: true,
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

    /// Full text-to-video forward: takes raw `audio_embs` and runs the
    /// upstream preprocessing pipeline before the block stack.
    ///
    /// `audio_embs`: `(B, T_audio, audio_window, audio_block, audio_channel)`.
    /// The total audio length `T_audio` must be `1 + audio_n_t * vae_scale`
    /// where `audio_n_t >= N_t - 1` (we take the last `N_t` of `1 + audio_n_t`
    /// projected frames). For matching N_t exactly: `T_audio = 1 + (N_t-1)*vae_scale`.
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_hidden_states: &Tensor,
        encoder_attention_mask: Option<&Tensor>,
        audio_embs: &Tensor,
    ) -> Result<Tensor> {
        let (_, _, t_in, _, _) = hidden_states.dims5()?;
        let n_t = t_in / self.cfg.patch_size.0;
        let audio_hidden = self.prepare_audio_hidden_states(audio_embs, n_t, 0)?;
        self.forward_with_audio_hidden_states(
            hidden_states, timestep, encoder_hidden_states, encoder_attention_mask, &audio_hidden,
        )
    }

    /// Avatar-aware forward with optional conditioning + KV-cache.
    ///
    /// `args` carries the avatar-1.5 long-video knobs (num_cond_latents,
    /// num_ref_latents, ref_img_index, kv_cache_dict, return_kv,
    /// skip_crs_attn). Mirrors
    /// `tmp/LongCat-Video/longcat_video/modules/avatar/longcat_video_dit_avatar.py:377-516`.
    ///
    /// The audio preprocessing branch is identical to [`Self::forward`].
    /// The block stack is run through
    /// [`super::dit_block::LongCatAvatarSingleStreamBlock::forward_with_cond`]
    /// which threads the per-block KV-cache and num_cond_latents args.
    ///
    /// Returns `(output, Some(kv_cache_dict))` when `args.return_kv == true`,
    /// otherwise `(output, None)`.
    pub fn forward_with_cond(
        &self,
        hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_hidden_states: &Tensor,
        encoder_attention_mask: Option<&Tensor>,
        audio_embs: &Tensor,
        args: &DitCondArgs,
    ) -> Result<(Tensor, Option<KvCacheDict>)> {
        let (_, _, t_in, _, _) = hidden_states.dims5()?;
        let n_t = t_in / self.cfg.patch_size.0;
        let multitalk = args.ref_target_masks.is_some();
        let audio_hidden = self.prepare_audio_hidden_states_with_mode(
            audio_embs,
            n_t,
            multitalk,
            args.num_ref_latents,
        )?;
        self.forward_with_cond_and_audio(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            &audio_hidden,
            args,
        )
    }

    /// Singletalk-mode wrapper around
    /// [`Self::prepare_audio_hidden_states_with_mode`].
    ///
    /// Returns `(B*N_t, context_tokens, output_dim)`.
    pub fn prepare_audio_hidden_states(
        &self,
        audio_embs: &Tensor,
        n_t: usize,
        num_ref_latents: usize,
    ) -> Result<Tensor> {
        self.prepare_audio_hidden_states_with_mode(audio_embs, n_t, false, num_ref_latents)
    }

    /// Build the audio context tokens fed to each avatar block, from the
    /// raw `audio_embs`. Mirrors the einops rearrange dance in
    /// `avatar/longcat_video_dit_avatar.py:420-450`.
    ///
    /// When `multitalk == false` returns `(B*N_t, context_tokens, output_dim)`.
    /// When `multitalk == true` returns `(N_t, B*context_tokens, output_dim)`
    /// — the per-frame B-way concat that Python does at
    /// `longcat_video_dit_avatar.py:446-448`. The caller is responsible for
    /// pairing this with `human_num = B` and a latent-batch of 1.
    ///
    /// When `num_ref_latents > 0`, the projected audio sequence is
    /// padded with a duplicate of its FIRST frame before the last-N_t
    /// slice. Mirrors `longcat_video_dit_avatar.py:438-441`:
    /// ```text
    /// audio_start_ref = audio_hidden_states[:, [0], :, :]   # padding
    /// audio_hidden_states = torch.cat([audio_start_ref, audio_hidden_states], dim=1)
    /// audio_hidden_states = audio_hidden_states[:, -N_t:]
    /// ```
    /// The pad lets the ref-frame position (at the front of the latent
    /// volume) carry the same audio context as the first real audio
    /// frame; without it, the audio→latent alignment is off by one frame
    /// for all avc segments that prepend a ref_latent.
    pub fn prepare_audio_hidden_states_with_mode(
        &self,
        audio_embs: &Tensor,
        n_t: usize,
        multitalk: bool,
        num_ref_latents: usize,
    ) -> Result<Tensor> {
        let dims = audio_embs.dims();
        if dims.len() != 5 {
            candle_core::bail!(
                "audio_embs must be rank-5 (B, T_audio, audio_window, audio_block, audio_channel), got {:?}",
                dims
            );
        }
        let (b, t_audio, aw, ab, ac) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
        if aw != self.cfg.audio_window
            || ab != self.cfg.audio_block
            || ac != self.cfg.audio_channel
        {
            candle_core::bail!(
                "audio_embs inner shape ({aw}, {ab}, {ac}) doesn't match config \
                 (audio_window={}, audio_block={}, audio_channel={})",
                self.cfg.audio_window, self.cfg.audio_block, self.cfg.audio_channel
            );
        }
        if t_audio < 1 + (n_t.saturating_sub(1)) * self.cfg.vae_scale {
            candle_core::bail!(
                "audio_embs T_audio={t_audio} too short for N_t={n_t} with vae_scale={}",
                self.cfg.vae_scale
            );
        }

        // first_frame: audio_embs[:, :1, ...] → (B, 1, W, S, C_a)
        let first_frame = audio_embs.narrow(1, 0, 1)?.contiguous()?;

        // latter_frame: audio_embs[:, 1:, ...] → (B, T_audio-1, W, S, C_a)
        let latter = audio_embs.narrow(1, 1, t_audio - 1)?;
        let audio_n_t = (t_audio - 1) / self.cfg.vae_scale;
        if audio_n_t * self.cfg.vae_scale != t_audio - 1 {
            candle_core::bail!(
                "audio_embs latter length {} not divisible by vae_scale={}",
                t_audio - 1, self.cfg.vae_scale
            );
        }
        // rearrange "b (n_t n) w s c -> b n_t n w s c" = reshape only.
        let latter6 = latter
            .reshape(&[b, audio_n_t, self.cfg.vae_scale, aw, ab, ac][..])?
            .contiguous()?;

        let middle_index = self.cfg.audio_window / 2;
        let mi1 = middle_index + 1; // first slice width
        let m_lo = middle_index;
        let m_hi = aw; // exclusive

        // latter_first: [:, :, :1, :middle_index+1, ...] → (B, audio_n_t, 1, mi1, S, C_a)
        // then rearrange "b n_t n w s c -> b n_t (n w) s c" = reshape to (B, audio_n_t, 1*mi1, S, C_a).
        let latter_first = latter6
            .narrow(2, 0, 1)? // (B, audio_n_t, 1, W, S, C_a)
            .narrow(3, 0, mi1)? // (B, audio_n_t, 1, mi1, S, C_a)
            .contiguous()?
            .reshape(&[b, audio_n_t, mi1, ab, ac][..])?;

        // latter_last: [:, :, -1:, middle_index:, ...] → (B, audio_n_t, 1, W-middle_index, S, C_a)
        let last_w = m_hi - m_lo;
        let latter_last = latter6
            .narrow(2, self.cfg.vae_scale - 1, 1)? // (B, audio_n_t, 1, W, S, C_a)
            .narrow(3, m_lo, last_w)? // (B, audio_n_t, 1, W-mi, S, C_a)
            .contiguous()?
            .reshape(&[b, audio_n_t, last_w, ab, ac][..])?;

        // latter_middle: [:, :, 1:-1, middle_index:middle_index+1, ...]
        //   → (B, audio_n_t, vae_scale-2, 1, S, C_a) for vae_scale>=2.
        let mid_n = self.cfg.vae_scale.saturating_sub(2);
        let latter_middle = if mid_n == 0 {
            None
        } else {
            Some(
                latter6
                    .narrow(2, 1, mid_n)? // (B, audio_n_t, mid_n, W, S, C_a)
                    .narrow(3, middle_index, 1)? // (B, audio_n_t, mid_n, 1, S, C_a)
                    .contiguous()?
                    .reshape(&[b, audio_n_t, mid_n, ab, ac][..])?,
            )
        };

        // Concat along W dim: (latter_first, latter_middle, latter_last)
        let latter_concat = match latter_middle {
            Some(mid) => Tensor::cat(&[&latter_first, &mid, &latter_last], 2)?,
            None => Tensor::cat(&[&latter_first, &latter_last], 2)?,
        };
        // Final shape: (B, audio_n_t, audio_window + vae_scale - 1, S, C_a)

        // Call audio_proj.
        let audio_hidden = self.audio_proj.forward(&first_frame, &latter_concat)?;
        // audio_hidden: (B, 1 + audio_n_t, context_tokens, output_dim)

        // Ref-frame audio padding. Python prepends a copy of audio_hidden[0]
        // when num_ref_latents > 0 so the ref-frame slot at the front of the
        // latent volume can carry the same audio context as the first real
        // frame. See `longcat_video_dit_avatar.py:438-441`.
        let audio_hidden = if num_ref_latents > 0 {
            let audio_start_ref = audio_hidden.narrow(1, 0, 1)?.contiguous()?;
            Tensor::cat(&[&audio_start_ref, &audio_hidden], 1)?.contiguous()?
        } else {
            audio_hidden
        };

        // Take last N_t frames.
        let video_length = audio_hidden.dim(1)?;
        if video_length < n_t {
            candle_core::bail!("audio_proj output T={video_length} < N_t={n_t}");
        }
        let tail = audio_hidden.narrow(1, video_length - n_t, n_t)?.contiguous()?;
        // (B, N_t, context_tokens, output_dim).
        let (b_, t_, n_, c_) = tail.dims4()?;
        if multitalk {
            // Multitalk: "B N_t M C -> N_t (B*M) C". Each frame's audio
            // tokens are concat'd across humans. Mirrors
            // `longcat_video_dit_avatar.py:446-448`:
            //   audio_hidden_states = torch.concat(audio_hidden_states.split(1), dim=2)
            //   audio_hidden_states = audio_hidden_states.squeeze(0)
            // Splitting on dim=0 (B) into B chunks of shape (1, N_t, M, C),
            // then concat on dim=2 (M) gives (1, N_t, B*M, C); squeeze(0)
            // gives (N_t, B*M, C). Equivalent to
            // permute(1, 0, 2, 3).reshape(N_t, B*M, C).
            tail.permute([1, 0, 2, 3])?
                .contiguous()?
                .reshape((t_, b_ * n_, c_))
        } else {
            // Singletalk: "B N_t M C -> (B N_t) M C" = a flat reshape.
            tail.reshape((b_ * t_, n_, c_))
        }
    }

    /// Forward with already-prepared audio context tokens. Text-to-video only.
    ///
    /// `hidden_states`: `(B, C_in, T, H, W)` latent volume
    /// `timestep`: `(B,)` or `(B, N_t)`
    /// `encoder_hidden_states`: `(B, 1, M, caption_channels)`
    /// `encoder_attention_mask`: optional `(B, M)` mask, `1` for valid
    ///   tokens, `0` for padding. Same `text_tokens_zero_pad` semantics
    ///   as the base DiT (`src/modules/dit.rs:136-148`):
    ///     (a) None — caller asserts all M tokens are valid.
    ///     (b) Provided with `text_tokens_zero_pad = true` — padded
    ///         positions are zeroed in `encoder_hidden_states` before
    ///         the cross-attention.
    ///     (c) Provided with `text_tokens_zero_pad = false` AND not all
    ///         positions valid — rejected (no varlen attention in this
    ///         port).
    ///   Non-uniform per-batch seqlens are rejected (cross-attn is
    ///   batched).
    /// `audio_hidden_states`: `(B*N_t, M_audio, output_dim)` — output of
    ///   `audio_proj` plus the upstream `rearrange("b t n c -> (b t) n c")`.
    ///   This is exactly what `LongCatAvatarSingleStreamBlock.forward` expects.
    pub fn forward_with_audio_hidden_states(
        &self,
        hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_hidden_states: &Tensor,
        encoder_attention_mask: Option<&Tensor>,
        audio_hidden_states: &Tensor,
    ) -> Result<Tensor> {
        let (out, _kv) = self.forward_with_cond_and_audio(
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            audio_hidden_states,
            &DitCondArgs::default(),
        )?;
        Ok(out)
    }

    /// `forward_with_audio_hidden_states` extended with the conditioning
    /// + KV-cache args used by `generate_avc` (long-video).
    pub fn forward_with_cond_and_audio(
        &self,
        hidden_states: &Tensor,
        timestep: &Tensor,
        encoder_hidden_states: &Tensor,
        encoder_attention_mask: Option<&Tensor>,
        audio_hidden_states: &Tensor,
        args: &DitCondArgs,
    ) -> Result<(Tensor, Option<KvCacheDict>)> {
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

        // 3. Caption embedding, with optional `text_tokens_zero_pad`
        //    masking of padded positions. Mirrors the base DiT's
        //    behavior in `src/modules/dit.rs:198-248`.
        let (_, _, m, _) = encoder_hidden_states.dims4()?;
        let mut enc = encoder_hidden_states.clone();
        if let Some(mask) = encoder_attention_mask {
            let mask_dims = mask.dims();
            if mask_dims != [b, m] {
                candle_core::bail!(
                    "encoder_attention_mask shape {:?} must be (B, M)=({b}, {m})",
                    mask_dims
                );
            }
            let seqlens = mask
                .to_dtype(DType::F32)?
                .sum(1)?
                .to_vec1::<f32>()?
                .into_iter()
                .map(|s| s as usize)
                .collect::<Vec<_>>();
            let uniform = seqlens.iter().all(|&s| s == seqlens[0]);
            let all_full = seqlens.iter().all(|&s| s == m);
            let _ = uniform; // Non-uniform seqlens are fine with zero-pad: each
                             // batch element is attended independently and the
                             // padded-key contribution is multiplied by 0.

            if !all_full {
                if !self.cfg.text_tokens_zero_pad {
                    candle_core::bail!(
                        "encoder_attention_mask indicates padded positions but text_tokens_zero_pad=false; \
                         avatar DiT doesn't yet support variable-length cross-attention without padding-by-zeroing. \
                         valid seqlens={:?}, M={m}",
                        seqlens
                    );
                }
                // Zero out padded positions in encoder_hidden_states.
                // mask: (B, M) → (B, 1, M, 1) broadcast across the (B,1,M,C) input.
                // This handles non-uniform per-batch seqlens correctly because
                // each batch element's softmax is independent and zeroed v[k]
                // contributes 0 to the output regardless of the softmax weight.
                let mask_b = mask
                    .to_dtype(DType::F32)?
                    .unsqueeze(1)?
                    .unsqueeze(D::Minus1)?;
                let enc_f32 = enc.to_dtype(DType::F32)?.broadcast_mul(&mask_b)?;
                enc = enc_f32.to_dtype(encoder_hidden_states.dtype())?;
            }
        }
        let y4 = self.y_embedder.forward(&enc)?;
        let y = y4.squeeze(1)?;

        // 4. Block stack — thread per-block KV-cache + cond args.
        // Pre-compute `token_ref_target_masks` once at the DiT level: resize
        // from `(human_num, H_src, W_src)` to `(human_num, N_h, N_w)` via
        // nearest-neighbor interp, threshold > 0, flatten to
        // `(human_num, N_h*N_w)`. Mirrors
        // `longcat_video_dit_avatar.py:455-461`.
        let token_ref_target_masks = match args.ref_target_masks {
            Some(masks) => Some(resize_token_ref_target_masks(masks, n_h, n_w)?),
            None => None,
        };
        let mut hs = x;
        let mut out_kv: Option<KvCacheDict> = if args.return_kv {
            Some(KvCacheDict::with_capacity(self.blocks.len()))
        } else {
            None
        };
        for (i, block) in self.blocks.iter().enumerate() {
            let kv_in = args
                .kv_cache_dict
                .as_ref()
                .and_then(|d| d.get(&i));
            let block_args = crate::modules::avatar::dit_block::BlockCondArgs {
                num_cond_latents: args.num_cond_latents,
                num_ref_latents: args.num_ref_latents,
                ref_img_index: args.ref_img_index,
                mask_frame_range: args.mask_frame_range,
                kv_cache: kv_in,
                return_kv: args.return_kv,
                skip_crs_attn: args.skip_crs_attn,
                token_ref_target_masks: token_ref_target_masks.as_ref(),
                human_num: args.human_num,
            };
            let (h_out, kv) = block.forward_with_cond(
                &hs,
                &y,
                &t_emb,
                audio_hidden_states,
                (n_t, n_h, n_w),
                &block_args,
            )?;
            hs = h_out;
            if let (Some(map), Some(kv_pair)) = (out_kv.as_mut(), kv) {
                map.insert(i, kv_pair);
            }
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
        Ok((out.to_dtype(DType::F32)?, out_kv))
    }
}

/// Per-block KV-cache map: block index → `(k_cache, v_cache)`. Mirrors
/// the Python `kv_cache_dict` dict.
pub type KvCacheDict = std::collections::HashMap<usize, (Tensor, Tensor)>;

/// Conditioning + KV-cache args for
/// [`LongCatVideoAvatarTransformer3D::forward_with_cond`] /
/// [`LongCatVideoAvatarTransformer3D::forward_with_cond_and_audio`].
#[derive(Debug, Clone, Default)]
pub struct DitCondArgs<'a> {
    /// Number of leading latent frames that are conditioning (ref +
    /// cond_videos). 0 disables all conditioning branches.
    pub num_cond_latents: usize,
    /// How many of the leading frames are reference anchors.
    pub num_ref_latents: usize,
    /// RoPE temporal coordinate for the reference frame.
    pub ref_img_index: Option<usize>,
    /// Frame-range BSA close-toggle threaded to the self-attention.
    /// See [`crate::modules::attention::AttnCondArgs::mask_frame_range`].
    pub mask_frame_range: usize,
    /// Per-block KV-cache (populated by a prior `return_kv=true` call).
    /// When provided, the DiT input is expected to be NOISE-ONLY in the
    /// temporal axis (`T_in = T_total - num_cond_latents`).
    pub kv_cache_dict: Option<&'a KvCacheDict>,
    /// Capture the un-roped self-attn K/V on this call.
    pub return_kv: bool,
    /// Skip text + audio cross-attns (used by `_cache_clean_latents`).
    pub skip_crs_attn: bool,
    /// Multitalk-mode reference target masks, shape `(human_num, H, W)`
    /// at source resolution. When `Some`, the DiT prepares
    /// `token_ref_target_masks` via nearest-neighbor interpolation to
    /// `(N_h, N_w)`, flattens to `(human_num, N_h*N_w)`, and threads it
    /// through every block. Mirrors Python `ref_target_masks` from
    /// `longcat_video_dit_avatar.py:393`.
    pub ref_target_masks: Option<&'a Tensor>,
    /// Multitalk-mode speaker count. When `ref_target_masks` is set,
    /// this is `len(audio_hidden_states)` from
    /// `longcat_video_dit_avatar.py:446` — i.e. the leading dim of the
    /// audio_embs tensor *before* the multi-speaker concat.
    pub human_num: Option<usize>,
}

/// Resize the per-human `ref_target_masks` from its source resolution to
/// the latent grid `(N_h, N_w)`, threshold to binary, and flatten the
/// spatial axes. Mirrors `longcat_video_dit_avatar.py:455-461`:
/// ```text
/// ref_target_masks = ref_target_masks.unsqueeze(0).to(float32)      # [1, B, H, W]
/// token = F.interpolate(ref_target_masks, size=(N_h, N_w), mode='nearest')
/// token = token.squeeze(0)                                          # [B, N_h, N_w]
/// token = (token > 0).to(dtype)
/// token = token.view(B, -1)                                         # [B, N_h*N_w]
/// ```
///
/// Returns a `(human_num, N_h*N_w)` F32 binary tensor on the input's
/// device. The exact dtype used downstream is irrelevant — the multitalk
/// math casts again as needed.
fn resize_token_ref_target_masks(
    masks: &Tensor,
    n_h: usize,
    n_w: usize,
) -> Result<Tensor> {
    let dims = masks.dims();
    if dims.len() != 3 {
        candle_core::bail!(
            "ref_target_masks must be rank-3 (human_num, H, W), got {:?}",
            dims
        );
    }
    let (human_num, src_h, src_w) = (dims[0], dims[1], dims[2]);
    if human_num == 0 {
        candle_core::bail!("ref_target_masks human_num must be > 0");
    }
    if src_h == 0 || src_w == 0 {
        candle_core::bail!(
            "ref_target_masks spatial dims must be > 0, got {src_h}x{src_w}"
        );
    }

    let masks_f32 = masks.to_dtype(DType::F32)?;
    let m_v: Vec<f32> = masks_f32.flatten_all()?.to_vec1::<f32>()?;
    let stride_b = src_h * src_w;
    let mut out = Vec::with_capacity(human_num * n_h * n_w);
    for b in 0..human_num {
        for y_dst in 0..n_h {
            let y_src = (y_dst * src_h) / n_h;
            for x_dst in 0..n_w {
                let x_src = (x_dst * src_w) / n_w;
                let idx = b * stride_b + y_src * src_w + x_src;
                let v = m_v[idx];
                out.push(if v > 0.0 { 1.0f32 } else { 0.0f32 });
            }
        }
    }
    Tensor::from_vec(out, &[human_num, n_h * n_w], masks.device())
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

