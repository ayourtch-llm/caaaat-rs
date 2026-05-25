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
