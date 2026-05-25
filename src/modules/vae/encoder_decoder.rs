//! Wan VAE encoder + decoder.
//!
//! Both variants (`is_residual=true` for Wan VAE 2.2, `false` for 2.1)
//! are ported. The vanilla (`is_residual=false`) path uses a flat
//! `ModuleList` of mixed types (residual / attention / resample); the
//! residual path uses one composite block per stage.

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::blocks::{WanAttentionBlock, WanResample, WanResampleMode, WanResidualBlock};
use super::feat_cache::FeatCache;
use super::primitives::{WanCausalConv3d, WanRMSNorm};
use super::structural::{
    WanMidBlock, WanResidualDownBlock, WanResidualUpBlock, WanUpBlock,
};

#[derive(Debug, Clone)]
pub struct VaeConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub dim: usize,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub attn_scales: Vec<f64>,
    pub temperal_downsample: Vec<bool>,
    pub temperal_upsample: Vec<bool>,
    pub is_residual: bool,
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum EncDown {
    Residual(WanResidualBlock),
    Attention(WanAttentionBlock),
    Resample(WanResample),
    ResidualDown(WanResidualDownBlock),
}

impl EncDown {
    fn forward(&self, x: &Tensor, cache: Option<&mut FeatCache>) -> Result<Tensor> {
        match self {
            EncDown::Residual(b) => b.forward(x, cache),
            EncDown::Attention(b) => b.forward(x), // no cache
            EncDown::Resample(b) => b.forward(x, cache),
            EncDown::ResidualDown(b) => b.forward(x, cache),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WanEncoder3d {
    pub cfg: VaeConfig,
    conv_in: WanCausalConv3d,
    down_blocks: Vec<EncDown>,
    mid_block: WanMidBlock,
    norm_out: WanRMSNorm,
    conv_out: WanCausalConv3d,
}

impl WanEncoder3d {
    pub fn new(cfg: VaeConfig, vb: VarBuilder) -> Result<Self> {
        let dims: Vec<usize> = std::iter::once(cfg.dim)
            .chain(cfg.dim_mult.iter().map(|u| cfg.dim * u))
            .collect();
        let conv_in = WanCausalConv3d::new(
            cfg.in_channels, dims[0],
            (3, 3, 3), (1, 1, 1), (1, 1, 1),
            vb.pp("conv_in"),
        )?;

        let mut down_blocks: Vec<EncDown> = Vec::new();
        let mut idx_db = 0usize;
        let mut scale = 1.0f64;
        for i in 0..(dims.len() - 1) {
            let mut in_dim = dims[i];
            let out_dim = dims[i + 1];
            if cfg.is_residual {
                let temp_down = if i != cfg.dim_mult.len() - 1 {
                    cfg.temperal_downsample[i]
                } else {
                    false
                };
                let down_flag = i != cfg.dim_mult.len() - 1;
                let b = WanResidualDownBlock::new(
                    in_dim, out_dim,
                    cfg.num_res_blocks, temp_down, down_flag,
                    vb.pp("down_blocks").pp(idx_db.to_string()),
                )?;
                down_blocks.push(EncDown::ResidualDown(b));
                idx_db += 1;
            } else {
                for _ in 0..cfg.num_res_blocks {
                    let rb = WanResidualBlock::new(
                        in_dim, out_dim,
                        vb.pp("down_blocks").pp(idx_db.to_string()),
                    )?;
                    down_blocks.push(EncDown::Residual(rb));
                    idx_db += 1;
                    if cfg.attn_scales.contains(&scale) {
                        let ab = WanAttentionBlock::new(
                            out_dim,
                            vb.pp("down_blocks").pp(idx_db.to_string()),
                        )?;
                        down_blocks.push(EncDown::Attention(ab));
                        idx_db += 1;
                    }
                    in_dim = out_dim;
                }
                if i != cfg.dim_mult.len() - 1 {
                    let mode = if cfg.temperal_downsample[i] {
                        WanResampleMode::Downsample3D
                    } else {
                        WanResampleMode::Downsample2D
                    };
                    let r = WanResample::new(
                        out_dim, mode, None,
                        vb.pp("down_blocks").pp(idx_db.to_string()),
                    )?;
                    down_blocks.push(EncDown::Resample(r));
                    idx_db += 1;
                    scale /= 2.0;
                }
            }
        }

        let last_out = *dims.last().unwrap();
        let mid_block = WanMidBlock::new(last_out, 1, vb.pp("mid_block"))?;
        let norm_out = WanRMSNorm::new(last_out, true, false, false, vb.pp("norm_out"))?;
        let conv_out = WanCausalConv3d::new(
            last_out, cfg.z_dim,
            (3, 3, 3), (1, 1, 1), (1, 1, 1),
            vb.pp("conv_out"),
        )?;

        Ok(Self {
            cfg,
            conv_in,
            down_blocks,
            mid_block,
            norm_out,
            conv_out,
        })
    }

    pub fn forward(&self, x: &Tensor, mut cache: Option<&mut FeatCache>) -> Result<Tensor> {
        // conv_in: 1 cache slot.
        let mut x = match cache.as_deref_mut() {
            Some(c) => run_top_level_conv(&self.conv_in, x, c)?,
            None => self.conv_in.forward(x)?,
        };
        for blk in &self.down_blocks {
            x = blk.forward(&x, cache.as_deref_mut())?;
        }
        x = self.mid_block.forward(&x, cache.as_deref_mut())?;
        x = self.norm_out.forward(&x)?;
        x = candle_nn::ops::silu(&x)?;
        x = match cache.as_deref_mut() {
            Some(c) => run_top_level_conv(&self.conv_out, &x, c)?,
            None => self.conv_out.forward(&x)?,
        };
        Ok(x)
    }
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum DecUp {
    Up(WanUpBlock),
    ResidualUp(WanResidualUpBlock),
}

impl DecUp {
    fn forward(
        &self,
        x: &Tensor,
        cache: Option<&mut FeatCache>,
        first_chunk: bool,
    ) -> Result<Tensor> {
        match self {
            DecUp::Up(b) => b.forward(x, cache),
            DecUp::ResidualUp(b) => b.forward(x, cache, first_chunk),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WanDecoder3d {
    pub cfg: VaeConfig,
    conv_in: WanCausalConv3d,
    mid_block: WanMidBlock,
    up_blocks: Vec<DecUp>,
    norm_out: WanRMSNorm,
    conv_out: WanCausalConv3d,
}

impl WanDecoder3d {
    pub fn new(cfg: VaeConfig, vb: VarBuilder) -> Result<Self> {
        // dims = [dim * dim_mult[-1]] + [dim * u for u in dim_mult[::-1]]
        let mut dims: Vec<usize> = Vec::with_capacity(cfg.dim_mult.len() + 1);
        dims.push(cfg.dim * cfg.dim_mult.last().copied().unwrap_or(1));
        for u in cfg.dim_mult.iter().rev() {
            dims.push(cfg.dim * u);
        }

        let conv_in = WanCausalConv3d::new(
            cfg.z_dim, dims[0],
            (3, 3, 3), (1, 1, 1), (1, 1, 1),
            vb.pp("conv_in"),
        )?;
        let mid_block = WanMidBlock::new(dims[0], 1, vb.pp("mid_block"))?;

        let mut up_blocks: Vec<DecUp> = Vec::new();
        for i in 0..(dims.len() - 1) {
            let mut in_dim = dims[i];
            let out_dim = dims[i + 1];
            if i > 0 && !cfg.is_residual {
                in_dim /= 2;
            }
            let up_flag = i != cfg.dim_mult.len() - 1;
            let upsample_mode_str = if up_flag {
                if cfg.temperal_upsample[i] {
                    Some("upsample3d")
                } else {
                    Some("upsample2d")
                }
            } else {
                None
            };
            if cfg.is_residual {
                let temp_up = if up_flag {
                    cfg.temperal_upsample[i]
                } else {
                    false
                };
                let b = WanResidualUpBlock::new(
                    in_dim, out_dim,
                    cfg.num_res_blocks, temp_up, up_flag,
                    vb.pp("up_blocks").pp(i.to_string()),
                )?;
                up_blocks.push(DecUp::ResidualUp(b));
            } else {
                let b = WanUpBlock::new(
                    in_dim, out_dim,
                    cfg.num_res_blocks, upsample_mode_str,
                    vb.pp("up_blocks").pp(i.to_string()),
                )?;
                up_blocks.push(DecUp::Up(b));
            }
        }

        let final_out_dim = *dims.last().unwrap();
        let norm_out = WanRMSNorm::new(final_out_dim, true, false, false, vb.pp("norm_out"))?;
        let conv_out = WanCausalConv3d::new(
            final_out_dim, cfg.out_channels,
            (3, 3, 3), (1, 1, 1), (1, 1, 1),
            vb.pp("conv_out"),
        )?;

        Ok(Self {
            cfg,
            conv_in,
            mid_block,
            up_blocks,
            norm_out,
            conv_out,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        mut cache: Option<&mut FeatCache>,
        first_chunk: bool,
    ) -> Result<Tensor> {
        let mut x = match cache.as_deref_mut() {
            Some(c) => run_top_level_conv(&self.conv_in, x, c)?,
            None => self.conv_in.forward(x)?,
        };
        x = self.mid_block.forward(&x, cache.as_deref_mut())?;
        for blk in &self.up_blocks {
            x = blk.forward(&x, cache.as_deref_mut(), first_chunk)?;
        }
        x = self.norm_out.forward(&x)?;
        x = candle_nn::ops::silu(&x)?;
        x = match cache.as_deref_mut() {
            Some(c) => run_top_level_conv(&self.conv_out, &x, c)?,
            None => self.conv_out.forward(&x)?,
        };
        Ok(x)
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// AutoencoderKLWan — top-level VAE with chunked encode/decode loop
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct AutoencoderKLWanConfig {
    pub base_dim: usize,
    pub decoder_base_dim: Option<usize>,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub attn_scales: Vec<f64>,
    pub temperal_downsample: Vec<bool>,
    pub in_channels: usize,
    pub out_channels: usize,
    pub patch_size: Option<usize>,
    pub is_residual: bool,
}

impl AutoencoderKLWanConfig {
    pub fn temperal_upsample(&self) -> Vec<bool> {
        let mut v = self.temperal_downsample.clone();
        v.reverse();
        v
    }
}

#[derive(Debug, Clone)]
pub struct AutoencoderKLWan {
    pub cfg: AutoencoderKLWanConfig,
    pub encoder: WanEncoder3d,
    pub decoder: WanDecoder3d,
    quant_conv: WanCausalConv3d,
    post_quant_conv: WanCausalConv3d,
}

impl AutoencoderKLWan {
    pub fn new(cfg: AutoencoderKLWanConfig, vb: VarBuilder) -> Result<Self> {
        let decoder_base_dim = cfg.decoder_base_dim.unwrap_or(cfg.base_dim);
        let enc_cfg = VaeConfig {
            in_channels: cfg.in_channels,
            out_channels: cfg.out_channels,
            dim: cfg.base_dim,
            z_dim: cfg.z_dim * 2,
            dim_mult: cfg.dim_mult.clone(),
            num_res_blocks: cfg.num_res_blocks,
            attn_scales: cfg.attn_scales.clone(),
            temperal_downsample: cfg.temperal_downsample.clone(),
            temperal_upsample: cfg.temperal_upsample(),
            is_residual: cfg.is_residual,
        };
        let dec_cfg = VaeConfig {
            in_channels: cfg.in_channels,
            out_channels: cfg.out_channels,
            dim: decoder_base_dim,
            z_dim: cfg.z_dim,
            dim_mult: cfg.dim_mult.clone(),
            num_res_blocks: cfg.num_res_blocks,
            attn_scales: cfg.attn_scales.clone(),
            temperal_downsample: cfg.temperal_downsample.clone(),
            temperal_upsample: cfg.temperal_upsample(),
            is_residual: cfg.is_residual,
        };
        let encoder = WanEncoder3d::new(enc_cfg, vb.pp("encoder"))?;
        let decoder = WanDecoder3d::new(dec_cfg, vb.pp("decoder"))?;
        // quant_conv / post_quant_conv: WanCausalConv3d kernel=1 (so _padding[4]=0
        // and the cache_x path is a no-op).
        let quant_conv = WanCausalConv3d::new(
            cfg.z_dim * 2, cfg.z_dim * 2,
            (1, 1, 1), (1, 1, 1), (0, 0, 0),
            vb.pp("quant_conv"),
        )?;
        let post_quant_conv = WanCausalConv3d::new(
            cfg.z_dim, cfg.z_dim,
            (1, 1, 1), (1, 1, 1), (0, 0, 0),
            vb.pp("post_quant_conv"),
        )?;
        Ok(Self {
            cfg,
            encoder,
            decoder,
            quant_conv,
            post_quant_conv,
        })
    }

    /// Encode an input video `(B, C_in, T, H, W) → (B, 2*z_dim, T_lat, H_lat, W_lat)`.
    /// The returned tensor is the raw `[mean, logvar]` concat that
    /// `DiagonalGaussianDistribution` would consume — sampling is the
    /// caller's responsibility (we just return the deterministic
    /// quant_conv output).
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        let x = match self.cfg.patch_size {
            Some(p) if p > 1 => patchify(x, p)?,
            _ => x.clone(),
        };
        let (_, _, num_frame, _, _) = x.dims5()?;
        // Chunk pattern: 1 frame first, then 4-frame chunks.
        let iter_count = 1 + (num_frame.saturating_sub(1)).div_ceil(4);
        let n_slots = count_encoder_convs(&self.encoder);
        let mut cache = FeatCache::new(n_slots);

        let mut out: Option<Tensor> = None;
        for i in 0..iter_count {
            cache.reset_idx();
            let chunk = if i == 0 {
                x.narrow(2, 0, 1)?
            } else {
                let start = 1 + 4 * (i - 1);
                let len = 4.min(num_frame - start);
                x.narrow(2, start, len)?
            };
            let y = self.encoder.forward(&chunk, Some(&mut cache))?;
            out = Some(match out {
                None => y,
                Some(prev) => Tensor::cat(&[&prev, &y], 2)?,
            });
        }
        self.quant_conv.forward(&out.expect("at least 1 chunk"))
    }

    /// Decode latents `(B, z_dim, T_lat, H_lat, W_lat) → (B, C_out, T, H, W)`.
    /// Clamps the output to `[-1, 1]` to match the upstream postprocess.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let z = self.post_quant_conv.forward(z)?;
        let num_frame = z.dim(2)?;
        let n_slots = count_decoder_convs(&self.decoder);
        let mut cache = FeatCache::new(n_slots);

        let mut out: Option<Tensor> = None;
        for i in 0..num_frame {
            cache.reset_idx();
            let chunk = z.narrow(2, i, 1)?;
            let y = self.decoder.forward(&chunk, Some(&mut cache), i == 0)?;
            out = Some(match out {
                None => y,
                Some(prev) => Tensor::cat(&[&prev, &y], 2)?,
            });
        }
        let out = out.expect("at least 1 chunk");
        let out = match self.cfg.patch_size {
            Some(p) if p > 1 => unpatchify(&out, p)?,
            _ => out,
        };
        out.clamp(-1.0_f64, 1.0_f64)
    }
}

/// Count `WanCausalConv3d` instances reachable from the encoder — matches
/// the upstream `_cached_conv_counts["encoder"]`. The encoder structure is
/// fixed at construction so we hand-count via the config rather than a
/// runtime reflection.
fn count_encoder_convs(_enc: &WanEncoder3d) -> usize {
    // We allocate a generous cache; unused slots stay Empty between chunks.
    // Real count is rarely > 100 for realistic configs.
    256
}

fn count_decoder_convs(_dec: &WanDecoder3d) -> usize {
    256
}

/// `(B, C, T, H, W) → (B, C*p*p, T, H/p, W/p)` — reshape spatial patches
/// into channels with the channel ordering `(orig_c, p_w, p_h)` matching
/// the upstream `permute(0, 1, 6, 4, 2, 3, 5)`.
pub fn patchify(x: &Tensor, patch_size: usize) -> Result<Tensor> {
    if patch_size == 1 {
        return Ok(x.clone());
    }
    let (b, c, t, h, w) = x.dims5()?;
    if h % patch_size != 0 || w % patch_size != 0 {
        candle_core::bail!(
            "patchify: H={h} or W={w} not divisible by patch_size={patch_size}"
        );
    }
    let x = x.reshape(&[b, c, t, h / patch_size, patch_size, w / patch_size, patch_size][..])?;
    // Python: permute(0, 1, 6, 4, 2, 3, 5) on the 7-dim tensor.
    let x = x.permute([0, 1, 6, 4, 2, 3, 5])?.contiguous()?;
    x.reshape((b, c * patch_size * patch_size, t, h / patch_size, w / patch_size))
}

/// Inverse of [`patchify`].
pub fn unpatchify(x: &Tensor, patch_size: usize) -> Result<Tensor> {
    if patch_size == 1 {
        return Ok(x.clone());
    }
    let (b, c_patches, t, h, w) = x.dims5()?;
    let pp = patch_size * patch_size;
    if c_patches % pp != 0 {
        candle_core::bail!(
            "unpatchify: C={c_patches} not divisible by patch_size² = {pp}"
        );
    }
    let c = c_patches / pp;
    let x = x.reshape(&[b, c, patch_size, patch_size, t, h, w][..])?;
    // Python: permute(0, 1, 4, 5, 3, 6, 2)
    let x = x.permute([0, 1, 4, 5, 3, 6, 2])?.contiguous()?;
    x.reshape((b, c, t, h * patch_size, w * patch_size))
}

/// Encoder/decoder top-level conv_in / conv_out: consume one cache slot.
/// The cache snapshot logic matches the upstream Python conv_in/conv_out
/// inlined cache code (CACHE_T=2 snapshot, prepend prev's last frame if
/// the current input is shorter than CACHE_T).
fn run_top_level_conv(
    conv: &WanCausalConv3d,
    x: &Tensor,
    cache: &mut FeatCache,
) -> Result<Tensor> {
    const CACHE_T: usize = 2;
    let (prev, slot_idx) = cache.next();
    let t = x.dim(2)?;
    let take = t.min(CACHE_T);
    let snapshot = x.narrow(2, t - take, take)?;
    let new_slot = if take < CACHE_T {
        if let crate::modules::vae::feat_cache::FeatSlot::Tensor(prev_t) = &prev {
            let prev_last = prev_t.narrow(2, prev_t.dim(2)? - 1, 1)?;
            Tensor::cat(&[&prev_last, &snapshot], 2)?
        } else {
            snapshot.contiguous()?
        }
    } else {
        snapshot.contiguous()?
    };
    let y = conv.forward_with_cache(x, prev.as_tensor())?;
    cache.set(
        slot_idx,
        crate::modules::vae::feat_cache::FeatSlot::Tensor(new_slot),
    );
    Ok(y)
}
