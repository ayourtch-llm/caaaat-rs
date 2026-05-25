//! Mid-level Wan VAE building blocks.
//!
//! All blocks that contain a `WanCausalConv3d` are also cache-aware:
//! their `forward` takes `Option<&mut FeatCache>` so the encoder/decoder
//! can carry per-conv temporal state across chunks. With `cache=None`
//! the conv falls back to the unrolled causal-zero-pad path, which is
//! mathematically equivalent to the very-first chunk in cached mode.

use candle_core::{D, DType, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder, conv2d};

use super::feat_cache::{FeatCache, FeatSlot};
use super::primitives::{WanCausalConv3d, WanRMSNorm, upsample_nearest_exact_2d_2x};

// ---------------------------------------------------------------------------
// WanResidualBlock
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WanResidualBlock {
    pub in_dim: usize,
    pub out_dim: usize,
    norm1: WanRMSNorm,
    conv1: WanCausalConv3d,
    norm2: WanRMSNorm,
    conv2: WanCausalConv3d,
    /// `None` means "use the input directly" (identity shortcut when
    /// `in_dim == out_dim`); `Some` is a 1x1x1 channel-projecting causal
    /// conv. Matches the upstream `nn.Identity() vs WanCausalConv3d` choice.
    conv_shortcut: Option<WanCausalConv3d>,
}

impl WanResidualBlock {
    pub fn new(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Self> {
        // `WanRMS_norm(in_dim, images=False)` → channels-first, 5-D input
        // expects gamma shape (C, 1, 1, 1); no bias param in the upstream.
        let norm1 = WanRMSNorm::new(in_dim, true, false, false, vb.pp("norm1"))?;
        let conv1 = WanCausalConv3d::new(
            in_dim, out_dim,
            (3, 3, 3), (1, 1, 1), (1, 1, 1),
            vb.pp("conv1"),
        )?;
        let norm2 = WanRMSNorm::new(out_dim, true, false, false, vb.pp("norm2"))?;
        let conv2 = WanCausalConv3d::new(
            out_dim, out_dim,
            (3, 3, 3), (1, 1, 1), (1, 1, 1),
            vb.pp("conv2"),
        )?;
        let conv_shortcut = if in_dim != out_dim {
            Some(WanCausalConv3d::new(
                in_dim, out_dim,
                (1, 1, 1), (1, 1, 1), (0, 0, 0),
                vb.pp("conv_shortcut"),
            )?)
        } else {
            None
        };
        Ok(Self {
            in_dim,
            out_dim,
            norm1,
            conv1,
            norm2,
            conv2,
            conv_shortcut,
        })
    }

    pub fn forward(&self, x: &Tensor, cache: Option<&mut FeatCache>) -> Result<Tensor> {
        let h = match &self.conv_shortcut {
            None => x.clone(),
            Some(c) => c.forward(x)?,
        };

        let y = self.norm1.forward(x)?;
        let y = candle_nn::ops::silu(&y)?;

        // First WanCausalConv3d: optionally consume one cache slot.
        let (y, cache) = run_cached_conv(&self.conv1, &y, cache)?;

        let y = self.norm2.forward(&y)?;
        let y = candle_nn::ops::silu(&y)?;
        // No dropout in eval mode.

        let (y, _cache) = run_cached_conv(&self.conv2, &y, cache)?;

        y + h
    }
}

/// Run a `WanCausalConv3d` with the next slot of the cache if one is
/// provided. Mirrors the upstream's per-call `cache_x = x[:, :, -CACHE_T:]`
/// snapshot and slot-update dance. Returns the conv output plus the
/// (possibly-still-some) cache for chaining.
fn run_cached_conv<'a>(
    conv: &WanCausalConv3d,
    x: &Tensor,
    cache: Option<&'a mut FeatCache>,
) -> Result<(Tensor, Option<&'a mut FeatCache>)> {
    const CACHE_T: usize = 2;
    let Some(cache) = cache else {
        return Ok((conv.forward(x)?, None));
    };
    let (prev, slot_idx) = cache.next();
    let t = x.dim(2)?;
    // Snapshot the *input* (not the output): up to last CACHE_T frames.
    // If we have fewer than 2 frames AND a real previous tensor exists,
    // borrow its last frame to top us up to CACHE_T. Mirrors the upstream
    // `if cache_x.shape[2] < 2 and feat_cache[idx] is not None: ...`.
    let take = t.min(CACHE_T);
    let snapshot = x.narrow(2, t - take, take)?;
    let new_slot = if take < CACHE_T {
        if let FeatSlot::Tensor(prev_t) = &prev {
            let prev_last = prev_t.narrow(2, prev_t.dim(2)? - 1, 1)?;
            Tensor::cat(&[&prev_last, &snapshot], 2)?
        } else {
            snapshot.contiguous()?
        }
    } else {
        snapshot.contiguous()?
    };
    let y = conv.forward_with_cache(x, prev.as_tensor())?;
    cache.set(slot_idx, FeatSlot::Tensor(new_slot));
    Ok((y, Some(cache)))
}

// ---------------------------------------------------------------------------
// WanAttentionBlock — single-head spatial-only self-attention.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WanAttentionBlock {
    pub dim: usize,
    norm: WanRMSNorm,
    to_qkv: Conv2d,
    proj: Conv2d,
}

impl WanAttentionBlock {
    pub fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        // WanRMSNorm here uses `images=True` (default), so gamma shape is
        // (C, 1, 1) — channel-first 4-D input.
        let norm = WanRMSNorm::new(dim, true, true, false, vb.pp("norm"))?;
        let cfg = Conv2dConfig::default();
        let to_qkv = conv2d(dim, dim * 3, 1, cfg, vb.pp("to_qkv"))?;
        let proj = conv2d(dim, dim, 1, cfg, vb.pp("proj"))?;
        Ok(Self { dim, norm, to_qkv, proj })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        // (B, C, T, H, W) → (B*T, C, H, W) for per-frame 2-D processing.
        let x4 = x
            .permute([0, 2, 1, 3, 4])?
            .contiguous()?
            .reshape((b * t, c, h, w))?;
        // Apply RMSNorm in the channel-first 4-D shape it was constructed for.
        let n = self.norm.forward(&x4)?;
        let qkv = self.to_qkv.forward(&n)?; // (B*T, 3C, H, W)

        // (B*T, 3C, H, W) → (B*T, 1, 3C, H*W) → (B*T, 1, H*W, 3C) → split 3.
        let qkv = qkv
            .reshape((b * t, 1, c * 3, h * w))?
            .permute([0, 1, 3, 2])?
            .contiguous()?;
        let chunks: Vec<Tensor> = qkv.chunk(3, D::Minus1)?;
        let (q, k, v) = (&chunks[0], &chunks[1], &chunks[2]);

        // Default SDPA scale = 1/sqrt(head_dim) = 1/sqrt(C) (single head).
        let out = crate::modules::attention::scaled_dot_product_attention(q, k, v, c)?;
        // (B*T, 1, H*W, C) → squeeze head dim → (B*T, H*W, C) → permute → reshape.
        let out = out
            .squeeze(1)?
            .permute([0, 2, 1])?
            .contiguous()?
            .reshape((b * t, c, h, w))?;
        let out = self.proj.forward(&out)?;
        // Reshape back to (B, C, T, H, W) and add residual.
        let out = out
            .reshape((b, t, c, h, w))?
            .permute([0, 2, 1, 3, 4])?
            .contiguous()?;
        out + x
    }
}

// ---------------------------------------------------------------------------
// WanResample — 4 resampling modes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub enum WanResampleMode {
    Upsample2D,
    Upsample3D,
    Downsample2D,
    Downsample3D,
    None_,
}

#[derive(Debug, Clone)]
pub struct WanResample {
    pub dim: usize,
    pub mode: WanResampleMode,
    /// The Sequential `resample` member is the per-frame 2-D path: either
    /// upsample-then-Conv2d (up modes) or zero-pad-then-strided-Conv2d (down).
    /// `None_` mode keeps both fields as None so forward becomes identity.
    resample_conv: Option<Conv2d>,
    /// `time_conv` only present for 3-D modes.
    time_conv: Option<WanCausalConv3d>,
}

impl WanResample {
    pub fn new(
        dim: usize,
        mode: WanResampleMode,
        upsample_out_dim: Option<usize>,
        vb: VarBuilder,
    ) -> Result<Self> {
        let upsample_out_dim = upsample_out_dim.unwrap_or(dim / 2);
        let (resample_conv, time_conv) = match mode {
            WanResampleMode::Upsample2D => {
                let cfg = Conv2dConfig {
                    padding: 1,
                    ..Default::default()
                };
                // `resample` is a Sequential; index 1 is the Conv2d.
                let conv = conv2d(dim, upsample_out_dim, 3, cfg, vb.pp("resample").pp("1"))?;
                (Some(conv), None)
            }
            WanResampleMode::Upsample3D => {
                let cfg = Conv2dConfig {
                    padding: 1,
                    ..Default::default()
                };
                let conv = conv2d(dim, upsample_out_dim, 3, cfg, vb.pp("resample").pp("1"))?;
                let tconv = WanCausalConv3d::new(
                    dim, dim * 2,
                    (3, 1, 1), (1, 1, 1), (1, 0, 0),
                    vb.pp("time_conv"),
                )?;
                (Some(conv), Some(tconv))
            }
            WanResampleMode::Downsample2D => {
                let cfg = Conv2dConfig {
                    stride: 2,
                    padding: 0,
                    ..Default::default()
                };
                // `resample` is Sequential(ZeroPad2d, Conv2d) — Conv2d is index 1.
                let conv = conv2d(dim, dim, 3, cfg, vb.pp("resample").pp("1"))?;
                (Some(conv), None)
            }
            WanResampleMode::Downsample3D => {
                let cfg = Conv2dConfig {
                    stride: 2,
                    padding: 0,
                    ..Default::default()
                };
                let conv = conv2d(dim, dim, 3, cfg, vb.pp("resample").pp("1"))?;
                let tconv = WanCausalConv3d::new(
                    dim, dim,
                    (3, 1, 1), (2, 1, 1), (0, 0, 0),
                    vb.pp("time_conv"),
                )?;
                (Some(conv), Some(tconv))
            }
            WanResampleMode::None_ => (None, None),
        };
        Ok(Self {
            dim,
            mode,
            resample_conv,
            time_conv,
        })
    }

    pub fn forward(&self, x: &Tensor, cache: Option<&mut FeatCache>) -> Result<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        // Step 1: 3D up/down may run a time_conv first, expanding/contracting T.
        let (mut x, cache) = self.maybe_temporal(x, cache, b, c, t, h, w)?;

        // Step 2: per-frame 2-D path (`resample`).
        if let Some(conv) = &self.resample_conv {
            let t_now = x.dim(2)?;
            // (B, C, T, H, W) → (B*T, C, H, W).
            let flat = x
                .permute([0, 2, 1, 3, 4])?
                .contiguous()?
                .reshape((b * t_now, c, h, w))?;
            // Downsample modes also need a (right, bottom) zero-pad before the
            // stride-2 Conv2d (`nn.ZeroPad2d((0, 1, 0, 1))`).
            let conv_input = match self.mode {
                WanResampleMode::Downsample2D | WanResampleMode::Downsample3D => flat
                    .pad_with_zeros(2, 0, 1)?
                    .pad_with_zeros(3, 0, 1)?,
                WanResampleMode::Upsample2D | WanResampleMode::Upsample3D => {
                    upsample_nearest_exact_2d_2x(&flat)?
                }
                WanResampleMode::None_ => flat.clone(),
            };
            let out2d = conv.forward(&conv_input)?;
            let (h_new, w_new) = (out2d.dim(2)?, out2d.dim(3)?);
            let c_new = out2d.dim(1)?;
            x = out2d
                .reshape((b, t_now, c_new, h_new, w_new))?
                .permute([0, 2, 1, 3, 4])?
                .contiguous()?;
        }

        // Step 3: 3D down — runs a time_conv AFTER the spatial path,
        // using the cache as left-context.
        if let WanResampleMode::Downsample3D = self.mode {
            if let Some(cache) = cache {
                let (prev, slot_idx) = cache.next();
                match &prev {
                    FeatSlot::Empty => {
                        cache.set(slot_idx, FeatSlot::Tensor(x.clone()));
                    }
                    FeatSlot::Rep | FeatSlot::Tensor(_) => {
                        let prev_t = prev.as_tensor().expect("Tensor variant");
                        // cache_x for next call = current x's last frame.
                        let new_cache = x.narrow(2, x.dim(2)? - 1, 1)?.contiguous()?;
                        let prev_last = prev_t.narrow(2, prev_t.dim(2)? - 1, 1)?;
                        let concat = Tensor::cat(&[&prev_last, &x], 2)?.contiguous()?;
                        x = self
                            .time_conv
                            .as_ref()
                            .expect("downsample3d time_conv")
                            .forward(&concat)?;
                        cache.set(slot_idx, FeatSlot::Tensor(new_cache));
                    }
                }
            }
        }
        Ok(x)
    }

    fn maybe_temporal<'a>(
        &self,
        x: &Tensor,
        cache: Option<&'a mut FeatCache>,
        b: usize, c: usize, t: usize, h: usize, w: usize,
    ) -> Result<(Tensor, Option<&'a mut FeatCache>)> {
        if !matches!(self.mode, WanResampleMode::Upsample3D) {
            return Ok((x.clone(), cache));
        }
        let Some(cache) = cache else {
            return Ok((x.clone(), None));
        };
        let (prev, slot_idx) = cache.next();
        const CACHE_T: usize = 2;
        match prev {
            FeatSlot::Empty => {
                cache.set(slot_idx, FeatSlot::Rep);
                Ok((x.clone(), Some(cache)))
            }
            FeatSlot::Rep => {
                // First "real" call: time_conv with no cache (zero-pad).
                let take = t.min(CACHE_T);
                let snapshot = x.narrow(2, t - take, take)?.contiguous()?;
                // Python: when cache_x.shape[2] < 2 and slot == "Rep", a zero
                // frame is prepended so the stored cache always has CACHE_T
                // frames. We mirror that so the slot contents match upstream
                // exactly (autoencoder_kl_wan.py:280-281).
                let stored = if take < CACHE_T {
                    let zero = snapshot.zeros_like()?;
                    Tensor::cat(&[&zero, &snapshot], 2)?
                } else {
                    snapshot
                };
                let y = self
                    .time_conv
                    .as_ref()
                    .expect("upsample3d time_conv")
                    .forward(x)?;
                let y = expand_interleave_time(&y, b, c, t, h, w)?;
                cache.set(slot_idx, FeatSlot::Tensor(stored));
                Ok((y, Some(cache)))
            }
            FeatSlot::Tensor(prev_t) => {
                let take = t.min(CACHE_T);
                let snapshot = x.narrow(2, t - take, take)?;
                let new_cache = if take < CACHE_T {
                    let prev_last = prev_t.narrow(2, prev_t.dim(2)? - 1, 1)?;
                    Tensor::cat(&[&prev_last, &snapshot], 2)?
                } else {
                    snapshot.contiguous()?
                };
                let y = self
                    .time_conv
                    .as_ref()
                    .expect("upsample3d time_conv")
                    .forward_with_cache(x, Some(&prev_t))?;
                let y = expand_interleave_time(&y, b, c, t, h, w)?;
                cache.set(slot_idx, FeatSlot::Tensor(new_cache));
                Ok((y, Some(cache)))
            }
        }
    }
}

/// Reshape `(B, 2*dim, T, H, W) → (B, dim, 2T, H, W)` by interleaving the
/// two halves of the channel dim along T. Matches:
///
/// ```python
/// x = x.reshape(b, 2, c, t, h, w)
/// x = torch.stack((x[:, 0], x[:, 1]), 3)   # (b, c, t, 2, h, w)
/// x = x.reshape(b, c, t * 2, h, w)
/// ```
fn expand_interleave_time(
    x: &Tensor, b: usize, c: usize, t: usize, h: usize, w: usize,
) -> Result<Tensor> {
    // x: (B, 2*c, T, H, W)
    let r = x.reshape(&[b, 2, c, t, h, w][..])?;
    // Permute (0, 2, 3, 1, 4, 5) puts the (2)-axis next to T for interleaving.
    let r = r.permute([0, 2, 3, 1, 4, 5])?.contiguous()?; // (B, c, T, 2, H, W)
    r.reshape(&[b, c, t * 2, h, w][..])
}

// Silence the unused-imports / dead-code chatter
#[allow(dead_code)]
fn _imports_used_below() {
    let _ = DType::F32;
}
