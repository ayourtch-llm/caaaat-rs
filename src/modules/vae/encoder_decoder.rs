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

    /// Defaults from `meituan-longcat/LongCat-Video/vae/config.json` —
    /// the shipped `AutoencoderKLWan` (Wan 2.1) VAE that the LongCat
    /// pipeline uses for both the main DiT and the avatar variant.
    pub fn longcat() -> Self {
        Self {
            base_dim: 96,
            decoder_base_dim: Some(96),
            z_dim: 16,
            dim_mult: vec![1, 2, 4, 4],
            num_res_blocks: 2,
            attn_scales: vec![],
            temperal_downsample: vec![false, true, true],
            in_channels: 3,
            out_channels: 3,
            patch_size: None,
            is_residual: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AutoencoderKLWan {
    pub cfg: AutoencoderKLWanConfig,
    pub encoder: WanEncoder3d,
    pub decoder: WanDecoder3d,
    quant_conv: WanCausalConv3d,
    post_quant_conv: WanCausalConv3d,

    /// Spatial tiling state. Mirrors the fields set by
    /// `AutoencoderKLWan.enable_tiling()`. When `use_tiling=true` and
    /// either dim of the input exceeds the corresponding `tile_*_min`,
    /// `encode` / `decode` route to the tiled variants.
    pub use_tiling: bool,
    pub tile_sample_min_height: usize,
    pub tile_sample_min_width: usize,
    pub tile_sample_stride_height: usize,
    pub tile_sample_stride_width: usize,
    /// Spatial compression factor (`H_in / H_lat`). The upstream
    /// `enable_tiling` divides tile metrics by this to get latent-side
    /// tile metrics for `tiled_decode`. Defaults to the LongCat VAE's
    /// factor of 8.
    pub spatial_compression_ratio: usize,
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
            // Defaults match Python's AutoencoderKLWan.__init__.
            use_tiling: false,
            tile_sample_min_height: 256,
            tile_sample_min_width: 256,
            tile_sample_stride_height: 192,
            tile_sample_stride_width: 192,
            spatial_compression_ratio: 8,
        })
    }

    /// Enable tiled VAE encode/decode. Mirrors
    /// `AutoencoderKLWan.enable_tiling`. `None` for any field keeps
    /// the current value.
    pub fn enable_tiling(
        &mut self,
        tile_sample_min_height: Option<usize>,
        tile_sample_min_width: Option<usize>,
        tile_sample_stride_height: Option<usize>,
        tile_sample_stride_width: Option<usize>,
    ) {
        self.use_tiling = true;
        if let Some(v) = tile_sample_min_height {
            self.tile_sample_min_height = v;
        }
        if let Some(v) = tile_sample_min_width {
            self.tile_sample_min_width = v;
        }
        if let Some(v) = tile_sample_stride_height {
            self.tile_sample_stride_height = v;
        }
        if let Some(v) = tile_sample_stride_width {
            self.tile_sample_stride_width = v;
        }
    }

    pub fn disable_tiling(&mut self) {
        self.use_tiling = false;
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
        let (_, _, _, height, width) = x.dims5()?;
        if self.use_tiling
            && (width > self.tile_sample_min_width || height > self.tile_sample_min_height)
        {
            return self.tiled_encode(&x);
        }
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
        let (_, _, _, lh, lw) = z.dims5()?;
        let tile_latent_min_h = self.tile_sample_min_height / self.spatial_compression_ratio;
        let tile_latent_min_w = self.tile_sample_min_width / self.spatial_compression_ratio;
        if self.use_tiling && (lw > tile_latent_min_w || lh > tile_latent_min_h) {
            return self.tiled_decode(z);
        }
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

    /// Tiled spatial encode. Mirrors `AutoencoderKLWan.tiled_encode`:
    /// split the (H, W) plane into overlapping `tile_sample_min × …`
    /// tiles spaced by `tile_sample_stride`, encode each tile with its
    /// own feat-cache (one full temporal-chunk loop per tile), then
    /// linearly blend the latent-side overlaps and crop to the latent
    /// extent corresponding to the original (H, W).
    pub fn tiled_encode(&self, x: &Tensor) -> Result<Tensor> {
        let (_b, _c_in, num_frame, height, width) = x.dims5()?;
        let s = self.spatial_compression_ratio;
        let latent_h = height / s;
        let latent_w = width / s;

        let tile_lat_min_h = self.tile_sample_min_height / s;
        let tile_lat_min_w = self.tile_sample_min_width / s;
        let tile_lat_stride_h = self.tile_sample_stride_height / s;
        let tile_lat_stride_w = self.tile_sample_stride_width / s;
        let blend_h = tile_lat_min_h - tile_lat_stride_h;
        let blend_w = tile_lat_min_w - tile_lat_stride_w;

        let n_slots = count_encoder_convs(&self.encoder);

        // Process each (i, j) tile origin. Per tile, run the same
        // temporal chunking pattern the non-tiled encode uses:
        //   chunk0 = 1 frame, then 4-frame chunks until num_frame is
        // covered.
        let mut rows: Vec<Vec<Tensor>> = Vec::new();
        let mut i = 0usize;
        while i < height {
            let mut row: Vec<Tensor> = Vec::new();
            let mut j = 0usize;
            while j < width {
                let h_take = self.tile_sample_min_height.min(height - i);
                let w_take = self.tile_sample_min_width.min(width - j);

                let mut cache = FeatCache::new(n_slots);
                let mut tile_out: Option<Tensor> = None;
                let frame_range = 1 + num_frame.saturating_sub(1).div_ceil(4);
                for k in 0..frame_range {
                    cache.reset_idx();
                    let chunk = if k == 0 {
                        x.narrow(2, 0, 1)?
                            .narrow(3, i, h_take)?
                            .narrow(4, j, w_take)?
                    } else {
                        let start = 1 + 4 * (k - 1);
                        let len = 4.min(num_frame - start);
                        x.narrow(2, start, len)?
                            .narrow(3, i, h_take)?
                            .narrow(4, j, w_take)?
                    };
                    let y = self.encoder.forward(&chunk, Some(&mut cache))?;
                    tile_out = Some(match tile_out {
                        None => y,
                        Some(prev) => Tensor::cat(&[&prev, &y], 2)?,
                    });
                }
                let tile_latent = self
                    .quant_conv
                    .forward(&tile_out.expect("at least 1 chunk"))?;
                row.push(tile_latent);

                j += self.tile_sample_stride_width;
            }
            rows.push(row);
            i += self.tile_sample_stride_height;
        }

        // Blend pass: each (i, j) tile blends with rows[i-1][j] above
        // and row[j-1] to its left, then crops to (tile_lat_stride_h,
        // tile_lat_stride_w) before concatenation.
        let mut result_rows: Vec<Tensor> = Vec::with_capacity(rows.len());
        for i in 0..rows.len() {
            let mut result_row: Vec<Tensor> = Vec::with_capacity(rows[i].len());
            for j in 0..rows[i].len() {
                let mut tile = rows[i][j].clone();
                if i > 0 {
                    tile = blend_v(&rows[i - 1][j], &tile, blend_h)?;
                }
                if j > 0 {
                    let prev = result_row[j - 1].clone();
                    // Match Python: `blend_h(row[j-1], tile, blend_w)` —
                    // `row[j-1]` is the *pre-blend* tile from `rows[i][j-1]`.
                    let _ = prev;
                    tile = blend_h_overlap(&rows[i][j - 1], &tile, blend_w)?;
                }
                let (_, _, _, th, tw) = tile.dims5()?;
                let crop_h = tile_lat_stride_h.min(th);
                let crop_w = tile_lat_stride_w.min(tw);
                let cropped = tile.narrow(3, 0, crop_h)?.narrow(4, 0, crop_w)?;
                result_row.push(cropped);
            }
            let row_cat = Tensor::cat(&result_row.iter().collect::<Vec<_>>(), 4)?;
            result_rows.push(row_cat);
        }
        let full = Tensor::cat(&result_rows.iter().collect::<Vec<_>>(), 3)?;
        // Crop to the expected latent extent.
        let (_, _, _, fh, fw) = full.dims5()?;
        let final_h = latent_h.min(fh);
        let final_w = latent_w.min(fw);
        full.narrow(3, 0, final_h)?.narrow(4, 0, final_w)
    }

    /// Tiled spatial decode. Mirrors `AutoencoderKLWan.tiled_decode`:
    /// split the latent (H, W) plane into overlapping `tile_lat_min_*`
    /// tiles spaced by `tile_lat_stride_*`, decode each via its own
    /// feat-cache (one full per-frame loop per tile), then linearly
    /// blend in sample-space along the overlap and crop to the sample
    /// extent corresponding to the latent input.
    pub fn tiled_decode(&self, z: &Tensor) -> Result<Tensor> {
        let (_b, _c, num_frame, latent_h, latent_w) = z.dims5()?;
        let s = self.spatial_compression_ratio;
        let sample_h = latent_h * s;
        let sample_w = latent_w * s;

        let tile_lat_min_h = self.tile_sample_min_height / s;
        let tile_lat_min_w = self.tile_sample_min_width / s;
        let tile_lat_stride_h = self.tile_sample_stride_height / s;
        let tile_lat_stride_w = self.tile_sample_stride_width / s;
        let blend_h_sample = self.tile_sample_min_height - self.tile_sample_stride_height;
        let blend_w_sample = self.tile_sample_min_width - self.tile_sample_stride_width;

        let n_slots = count_decoder_convs(&self.decoder);

        let mut rows: Vec<Vec<Tensor>> = Vec::new();
        let mut i = 0usize;
        while i < latent_h {
            let mut row: Vec<Tensor> = Vec::new();
            let mut j = 0usize;
            while j < latent_w {
                let h_take = tile_lat_min_h.min(latent_h - i);
                let w_take = tile_lat_min_w.min(latent_w - j);
                let mut cache = FeatCache::new(n_slots);
                let mut tile_out: Option<Tensor> = None;
                for k in 0..num_frame {
                    cache.reset_idx();
                    let frame = z
                        .narrow(2, k, 1)?
                        .narrow(3, i, h_take)?
                        .narrow(4, j, w_take)?;
                    let pq = self.post_quant_conv.forward(&frame)?;
                    let y = self.decoder.forward(&pq, Some(&mut cache), k == 0)?;
                    tile_out = Some(match tile_out {
                        None => y,
                        Some(prev) => Tensor::cat(&[&prev, &y], 2)?,
                    });
                }
                row.push(tile_out.expect("at least 1 frame"));
                j += tile_lat_stride_w;
            }
            rows.push(row);
            i += tile_lat_stride_h;
        }

        // Blend in sample space (after decoder expansion).
        let mut result_rows: Vec<Tensor> = Vec::with_capacity(rows.len());
        for i in 0..rows.len() {
            let mut result_row: Vec<Tensor> = Vec::with_capacity(rows[i].len());
            for j in 0..rows[i].len() {
                let mut tile = rows[i][j].clone();
                if i > 0 {
                    tile = blend_v(&rows[i - 1][j], &tile, blend_h_sample)?;
                }
                if j > 0 {
                    tile = blend_h_overlap(&rows[i][j - 1], &tile, blend_w_sample)?;
                }
                let (_, _, _, th, tw) = tile.dims5()?;
                let crop_h = self.tile_sample_stride_height.min(th);
                let crop_w = self.tile_sample_stride_width.min(tw);
                let cropped = tile.narrow(3, 0, crop_h)?.narrow(4, 0, crop_w)?;
                result_row.push(cropped);
            }
            let row_cat = Tensor::cat(&result_row.iter().collect::<Vec<_>>(), 4)?;
            result_rows.push(row_cat);
        }
        let full = Tensor::cat(&result_rows.iter().collect::<Vec<_>>(), 3)?;
        let (_, _, _, fh, fw) = full.dims5()?;
        let final_h = sample_h.min(fh);
        let final_w = sample_w.min(fw);
        let cropped = full.narrow(3, 0, final_h)?.narrow(4, 0, final_w)?;
        cropped.clamp(-1.0_f64, 1.0_f64)
    }
}

/// Linear blend along the height (`-2`) axis between the bottom
/// `blend_extent` rows of `a` and the top `blend_extent` rows of `b`.
/// Returns a tensor shaped like `b`. Mirrors `blend_v`:
///
///   for y in range(blend_extent):
///       b[..., y, :] = a[..., -blend_extent + y, :] * (1 - y/blend_extent)
///                    + b[..., y, :]               * (y / blend_extent)
pub fn blend_v(a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
    let (_, _, _, ah, _) = a.dims5()?;
    let (_, _, _, bh, _) = b.dims5()?;
    let be = blend_extent.min(ah).min(bh);
    if be == 0 {
        return Ok(b.clone());
    }
    let a_tail = a.narrow(3, ah - be, be)?;
    let b_head = b.narrow(3, 0, be)?;
    // Build per-row weight: w[y] = y / be — vectorized across the tile.
    let weights: Vec<f32> = (0..be).map(|y| y as f32 / be as f32).collect();
    let w = Tensor::from_vec(weights, (be,), a.device())?
        .to_dtype(a.dtype())?
        .reshape((1, 1, 1, be, 1))?;
    let one_minus = Tensor::ones_like(&w)?.sub(&w)?;
    let blended = a_tail.broadcast_mul(&one_minus)?.add(&b_head.broadcast_mul(&w)?)?;
    // Stitch: blended ++ b[..., be:, :]
    let b_rest = if bh > be {
        Some(b.narrow(3, be, bh - be)?)
    } else {
        None
    };
    match b_rest {
        Some(rest) => Tensor::cat(&[&blended, &rest], 3),
        None => Ok(blended),
    }
}

/// Linear blend along the width (`-1`) axis between the rightmost
/// `blend_extent` columns of `a` and the leftmost `blend_extent`
/// columns of `b`. Returns a tensor shaped like `b`. Mirrors `blend_h`.
pub fn blend_h_overlap(a: &Tensor, b: &Tensor, blend_extent: usize) -> Result<Tensor> {
    let (_, _, _, _, aw) = a.dims5()?;
    let (_, _, _, _, bw) = b.dims5()?;
    let be = blend_extent.min(aw).min(bw);
    if be == 0 {
        return Ok(b.clone());
    }
    let a_tail = a.narrow(4, aw - be, be)?;
    let b_head = b.narrow(4, 0, be)?;
    let weights: Vec<f32> = (0..be).map(|x| x as f32 / be as f32).collect();
    let w = Tensor::from_vec(weights, (be,), a.device())?
        .to_dtype(a.dtype())?
        .reshape((1, 1, 1, 1, be))?;
    let one_minus = Tensor::ones_like(&w)?.sub(&w)?;
    let blended = a_tail.broadcast_mul(&one_minus)?.add(&b_head.broadcast_mul(&w)?)?;
    let b_rest = if bw > be {
        Some(b.narrow(4, be, bw - be)?)
    } else {
        None
    };
    match b_rest {
        Some(rest) => Tensor::cat(&[&blended, &rest], 4),
        None => Ok(blended),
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
