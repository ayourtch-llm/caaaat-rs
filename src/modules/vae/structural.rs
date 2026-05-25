//! Wan VAE structural blocks: the encoder/decoder building blocks one
//! level below the encoder/decoder themselves.
//!
//! Each block composes the primitives + blocks from the layers below,
//! threading `Option<&mut FeatCache>` through to the cache-aware
//! sub-modules. Slot allocation order in Rust matches the depth-first
//! call order in the Python forward, so the cache indices line up
//! identically.

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

use super::blocks::{WanAttentionBlock, WanResample, WanResampleMode, WanResidualBlock};
use super::feat_cache::FeatCache;
use super::primitives::{AvgDown3D, DupUp3D};

// ---------------------------------------------------------------------------
// WanMidBlock — residual stack with interleaved attention
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WanMidBlock {
    pub dim: usize,
    pub num_layers: usize,
    resnets: Vec<WanResidualBlock>,
    attentions: Vec<WanAttentionBlock>,
}

impl WanMidBlock {
    pub fn new(dim: usize, num_layers: usize, vb: VarBuilder) -> Result<Self> {
        // resnets has num_layers+1 entries (one before, then interleaved with attn).
        let mut resnets = Vec::with_capacity(num_layers + 1);
        let mut attentions = Vec::with_capacity(num_layers);
        for i in 0..num_layers + 1 {
            resnets.push(WanResidualBlock::new(
                dim, dim,
                vb.pp("resnets").pp(i.to_string()),
            )?);
        }
        for i in 0..num_layers {
            attentions.push(WanAttentionBlock::new(
                dim, vb.pp("attentions").pp(i.to_string()),
            )?);
        }
        Ok(Self { dim, num_layers, resnets, attentions })
    }

    pub fn forward(&self, x: &Tensor, mut cache: Option<&mut FeatCache>) -> Result<Tensor> {
        let mut x = self.resnets[0].forward(x, cache.as_deref_mut())?;
        for (attn, resnet) in self.attentions.iter().zip(self.resnets.iter().skip(1)) {
            x = attn.forward(&x)?;
            x = resnet.forward(&x, cache.as_deref_mut())?;
        }
        Ok(x)
    }
}

// ---------------------------------------------------------------------------
// WanResidualDownBlock — encoder block (residual stack + AvgDown shortcut)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WanResidualDownBlock {
    pub in_dim: usize,
    pub out_dim: usize,
    avg_shortcut: AvgDown3D,
    resnets: Vec<WanResidualBlock>,
    downsampler: Option<WanResample>,
}

impl WanResidualDownBlock {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        num_res_blocks: usize,
        temperal_downsample: bool,
        down_flag: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let avg_shortcut = AvgDown3D::new(
            in_dim, out_dim,
            if temperal_downsample { 2 } else { 1 },
            if down_flag { 2 } else { 1 },
        )?;
        let mut resnets = Vec::with_capacity(num_res_blocks);
        let mut current_in = in_dim;
        for i in 0..num_res_blocks {
            resnets.push(WanResidualBlock::new(
                current_in, out_dim,
                vb.pp("resnets").pp(i.to_string()),
            )?);
            current_in = out_dim;
        }
        let downsampler = if down_flag {
            let mode = if temperal_downsample {
                WanResampleMode::Downsample3D
            } else {
                WanResampleMode::Downsample2D
            };
            Some(WanResample::new(out_dim, mode, None, vb.pp("downsampler"))?)
        } else {
            None
        };
        Ok(Self { in_dim, out_dim, avg_shortcut, resnets, downsampler })
    }

    pub fn forward(&self, x: &Tensor, mut cache: Option<&mut FeatCache>) -> Result<Tensor> {
        let x_copy = x.clone();
        let mut x = x.clone();
        for resnet in &self.resnets {
            x = resnet.forward(&x, cache.as_deref_mut())?;
        }
        if let Some(ds) = &self.downsampler {
            x = ds.forward(&x, cache.as_deref_mut())?;
        }
        let shortcut = self.avg_shortcut.forward(&x_copy)?;
        &x + &shortcut
    }
}

// ---------------------------------------------------------------------------
// WanResidualUpBlock — decoder block (residual stack + DupUp shortcut)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WanResidualUpBlock {
    pub in_dim: usize,
    pub out_dim: usize,
    avg_shortcut: Option<DupUp3D>,
    resnets: Vec<WanResidualBlock>,
    upsampler: Option<WanResample>,
}

impl WanResidualUpBlock {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        num_res_blocks: usize,
        temperal_upsample: bool,
        up_flag: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let avg_shortcut = if up_flag {
            Some(DupUp3D::new(
                in_dim, out_dim,
                if temperal_upsample { 2 } else { 1 },
                2,
            )?)
        } else {
            None
        };
        let mut resnets = Vec::with_capacity(num_res_blocks + 1);
        let mut current = in_dim;
        for i in 0..num_res_blocks + 1 {
            resnets.push(WanResidualBlock::new(
                current, out_dim,
                vb.pp("resnets").pp(i.to_string()),
            )?);
            current = out_dim;
        }
        let upsampler = if up_flag {
            let mode = if temperal_upsample {
                WanResampleMode::Upsample3D
            } else {
                WanResampleMode::Upsample2D
            };
            // upsample_out_dim = out_dim (set explicitly upstream)
            Some(WanResample::new(out_dim, mode, Some(out_dim), vb.pp("upsampler"))?)
        } else {
            None
        };
        Ok(Self { in_dim, out_dim, avg_shortcut, resnets, upsampler })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        mut cache: Option<&mut FeatCache>,
        first_chunk: bool,
    ) -> Result<Tensor> {
        let x_copy = x.clone();
        let mut x = x.clone();
        for resnet in &self.resnets {
            x = resnet.forward(&x, cache.as_deref_mut())?;
        }
        if let Some(up) = &self.upsampler {
            x = up.forward(&x, cache.as_deref_mut())?;
        }
        if let Some(s) = &self.avg_shortcut {
            let shortcut = s.forward(&x_copy, first_chunk)?;
            x = (&x + &shortcut)?;
        }
        Ok(x)
    }
}

// ---------------------------------------------------------------------------
// WanUpBlock — non-residual decoder block (resnet stack + optional upsample)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WanUpBlock {
    pub in_dim: usize,
    pub out_dim: usize,
    resnets: Vec<WanResidualBlock>,
    upsamplers: Option<WanResample>,
}

impl WanUpBlock {
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        num_res_blocks: usize,
        upsample_mode: Option<&str>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let mut resnets = Vec::with_capacity(num_res_blocks + 1);
        let mut current = in_dim;
        for i in 0..num_res_blocks + 1 {
            resnets.push(WanResidualBlock::new(
                current, out_dim,
                vb.pp("resnets").pp(i.to_string()),
            )?);
            current = out_dim;
        }
        // Upsamplers is a 1-element ModuleList in Python; weights live at
        // `upsamplers.0.*`.
        let upsamplers = match upsample_mode {
            None => None,
            Some(m) => {
                let mode = match m {
                    "upsample2d" => WanResampleMode::Upsample2D,
                    "upsample3d" => WanResampleMode::Upsample3D,
                    other => candle_core::bail!("unknown upsample mode: {other}"),
                };
                Some(WanResample::new(
                    out_dim,
                    mode,
                    None,
                    vb.pp("upsamplers").pp("0"),
                )?)
            }
        };
        Ok(Self { in_dim, out_dim, resnets, upsamplers })
    }

    pub fn forward(&self, x: &Tensor, mut cache: Option<&mut FeatCache>) -> Result<Tensor> {
        let mut x = x.clone();
        for resnet in &self.resnets {
            x = resnet.forward(&x, cache.as_deref_mut())?;
        }
        if let Some(up) = &self.upsamplers {
            x = up.forward(&x, cache.as_deref_mut())?;
        }
        Ok(x)
    }
}
