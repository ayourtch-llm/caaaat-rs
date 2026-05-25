//! Leaf-level Wan VAE building blocks.

use candle_core::{DType, Result, Tensor};
use candle_nn::VarBuilder;

use crate::modules::conv3d::{Conv3d, Conv3dConfig};

// ---------------------------------------------------------------------------
// WanRMSNorm (L2-normalize based — NOT the mean-square RMSNorm in
// modules::blocks; the Wan VAE uses a different normalizer).
// ---------------------------------------------------------------------------

/// `F.normalize(x, dim=channel_dim) * sqrt(dim) * gamma + bias`.
///
/// `F.normalize` is `x / max(||x||₂ along dim, eps)`, where eps=1e-12.
/// Note that this is L2 normalization along the channel axis — *not* the
/// root-mean-square form used by the DiT's `RmsNormFp32`.
///
/// Shapes:
///   - 5-D input `(B, C, T, H, W)` (channel_first, "not images") with
///     `gamma`/`bias` shaped `(C, 1, 1, 1)` to broadcast.
///   - 4-D input `(B, C, H, W)` (channel_first, "images") with
///     `gamma`/`bias` shaped `(C, 1, 1)`.
///   - Channels-last with `gamma`/`bias` shaped `(C,)`.
#[derive(Debug, Clone)]
pub struct WanRMSNorm {
    gamma: Tensor,
    bias: Option<Tensor>,
    scale: f64,
    /// `1` for channel-first (PyTorch default), `Minus1` for channels-last.
    channel_dim: usize,
    is_channel_first: bool,
}

impl WanRMSNorm {
    pub fn new(
        dim: usize,
        channel_first: bool,
        images: bool,
        with_bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let gamma_shape: Vec<usize> = if channel_first {
            if images {
                vec![dim, 1, 1]
            } else {
                vec![dim, 1, 1, 1]
            }
        } else {
            vec![dim]
        };
        let gamma = vb.get(gamma_shape.as_slice(), "gamma")?;
        let bias = if with_bias {
            Some(vb.get(gamma_shape.as_slice(), "bias")?)
        } else {
            None
        };
        Ok(Self {
            gamma,
            bias,
            scale: (dim as f64).sqrt(),
            channel_dim: if channel_first { 1 } else { 0 /*unused*/ },
            is_channel_first: channel_first,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // F.normalize along channel dim. Match torch's default eps=1e-12.
        let dim = if self.is_channel_first {
            self.channel_dim
        } else {
            x.rank() - 1
        };
        let sq_sum = x.sqr()?.sum_keepdim(dim)?;
        let inv = (sq_sum + 1e-12_f64)?.sqrt()?.recip()?;
        let normed = x.broadcast_mul(&inv)?;
        let scaled = (normed * self.scale)?;
        let with_gamma = scaled.broadcast_mul(&self.gamma)?;
        match &self.bias {
            Some(b) => with_gamma.broadcast_add(b),
            None => Ok(with_gamma),
        }
    }
}

// ---------------------------------------------------------------------------
// WanCausalConv3d — Conv3d with one-sided temporal padding.
// ---------------------------------------------------------------------------

/// Wraps `Conv3d` with the upstream's `_padding = (W,W,H,H,2*pT,0)`
/// scheme: standard symmetric padding in H/W, doubled-and-left-only
/// padding in T (so each frame only sees past frames at kernel evaluation).
///
/// The cache_x feature-caching path used during sequential inference is
/// **not** ported in v1 — only the equivalent of `cache_x = None` with
/// full F.pad upfront.
#[derive(Debug, Clone)]
pub struct WanCausalConv3d {
    conv: Conv3d,
    /// `(p_w, p_w, p_h, p_h, 2*p_t, 0)` — but stored per-dim for clarity.
    pad_w: usize,
    pad_h: usize,
    pad_t_left: usize, // 2 * the original p_t
}

impl WanCausalConv3d {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        stride: (usize, usize, usize),
        padding: (usize, usize, usize),
        vb: VarBuilder,
    ) -> Result<Self> {
        // The wrapped Conv3d itself uses zero padding inside; we handle all
        // padding explicitly upstream of it.
        let conv = Conv3d::new(
            in_channels,
            out_channels,
            kernel_size,
            Conv3dConfig {
                stride,
                padding: (0, 0, 0),
            },
            vb,
        )?;
        let (p_t, p_h, p_w) = padding;
        Ok(Self {
            conv,
            pad_w: p_w,
            pad_h: p_h,
            pad_t_left: 2 * p_t,
        })
    }

    /// One-shot non-cached forward (also: cache_x=None path in Python).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_cache(x, None)
    }

    /// Forward with an optional `cache_x` — the previous chunk's last
    /// `CACHE_T` (≤2) frames along the temporal axis. The python recipe is:
    ///
    /// ```python
    /// padding = list(self._padding)
    /// if cache_x is not None and self._padding[4] > 0:
    ///     x = torch.cat([cache_x, x], dim=2)
    ///     padding[4] -= cache_x.shape[2]
    /// x = F.pad(x, padding)
    /// return super().forward(x)
    /// ```
    ///
    /// i.e. concat cache before input, then reduce the left temporal
    /// padding by how much real context the cache contributed.
    pub fn forward_with_cache(&self, x: &Tensor, cache_x: Option<&Tensor>) -> Result<Tensor> {
        let mut y = x.clone();
        if self.pad_w > 0 {
            y = y.pad_with_zeros(4, self.pad_w, self.pad_w)?;
        }
        if self.pad_h > 0 {
            y = y.pad_with_zeros(3, self.pad_h, self.pad_h)?;
        }
        let mut t_left = self.pad_t_left;
        if t_left > 0 {
            if let Some(c) = cache_x {
                let cache_t = c.dim(2)?;
                if cache_t > t_left {
                    // Python does `padding[4] -= cache_x.shape[2]`, which goes
                    // negative when the cache is larger than the causal-left
                    // budget — `F.pad` then trims the front frames. No upstream
                    // path actually exercises that; treat it as a misconfigured
                    // cache rather than silently dropping context.
                    candle_core::bail!(
                        "WanCausalConv3d: cache_t={} exceeds pad_t_left={} — \
                         caller passed a cache larger than the causal budget",
                        cache_t, t_left
                    );
                }
                // Pad H/W on the cache too so it concats cleanly with the
                // already-padded y. Python doesn't do this explicitly
                // because the cache *was* the prior frame's input — i.e.
                // unpadded along H/W — and gets the same F.pad treatment.
                let mut c_padded = c.clone();
                if self.pad_w > 0 {
                    c_padded = c_padded.pad_with_zeros(4, self.pad_w, self.pad_w)?;
                }
                if self.pad_h > 0 {
                    c_padded = c_padded.pad_with_zeros(3, self.pad_h, self.pad_h)?;
                }
                y = Tensor::cat(&[&c_padded, &y], 2)?;
                t_left -= cache_t;
            }
            if t_left > 0 {
                y = y.pad_with_zeros(2, t_left, 0)?;
            }
        }
        self.conv.forward(&y)
    }
}

// ---------------------------------------------------------------------------
// AvgDown3D — temporal/spatial 3D average pooling with channel folding.
// ---------------------------------------------------------------------------

/// Reshape-based 3D average down-sampler. After padding T to a multiple
/// of `factor_t`, the spatial-temporal patches are folded into the
/// channel dim and averaged within `group_size = (in*factor) / out`
/// groups to land at `out_channels`.
#[derive(Debug, Clone, Copy)]
pub struct AvgDown3D {
    pub in_channels: usize,
    pub out_channels: usize,
    pub factor_t: usize,
    pub factor_s: usize,
    pub group_size: usize,
}

impl AvgDown3D {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        factor_t: usize,
        factor_s: usize,
    ) -> Result<Self> {
        let factor = factor_t * factor_s * factor_s;
        if (in_channels * factor) % out_channels != 0 {
            candle_core::bail!(
                "AvgDown3D: in_channels*factor={} must be divisible by out_channels={}",
                in_channels * factor,
                out_channels
            );
        }
        Ok(Self {
            in_channels,
            out_channels,
            factor_t,
            factor_s,
            group_size: (in_channels * factor) / out_channels,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, _h, _w) = x.dims5()?;
        let pad_t = (self.factor_t - t % self.factor_t) % self.factor_t;
        let x = if pad_t > 0 {
            x.pad_with_zeros(2, pad_t, 0)?
        } else {
            x.clone()
        };
        let (_, _, t, h, w) = x.dims5()?;
        let nt = t / self.factor_t;
        let nh = h / self.factor_s;
        let nw = w / self.factor_s;

        // (B, C, Nt, fT, Nh, fS, Nw, fS) → permute (0,1,3,5,7,2,4,6) → flatten.
        let y = x
            .reshape(&[b, c, nt, self.factor_t, nh, self.factor_s, nw, self.factor_s][..])?
            .permute([0, 1, 3, 5, 7, 2, 4, 6])?
            .contiguous()?
            .reshape(&[
                b,
                c * self.factor_t * self.factor_s * self.factor_s,
                nt,
                nh,
                nw,
            ][..])?;
        // (B, C*factor, Nt, Nh, Nw) → (B, out_channels, group_size, Nt, Nh, Nw) → mean(dim=2)
        let y = y.reshape(&[b, self.out_channels, self.group_size, nt, nh, nw][..])?;
        y.mean(2)
    }
}

// ---------------------------------------------------------------------------
// DupUp3D — opposite of AvgDown3D: repeat_interleave + reshape.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct DupUp3D {
    pub in_channels: usize,
    pub out_channels: usize,
    pub factor_t: usize,
    pub factor_s: usize,
    pub repeats: usize,
}

impl DupUp3D {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        factor_t: usize,
        factor_s: usize,
    ) -> Result<Self> {
        let factor = factor_t * factor_s * factor_s;
        if (out_channels * factor) % in_channels != 0 {
            candle_core::bail!(
                "DupUp3D: out_channels*factor={} must be divisible by in_channels={}",
                out_channels * factor,
                in_channels
            );
        }
        Ok(Self {
            in_channels,
            out_channels,
            factor_t,
            factor_s,
            repeats: (out_channels * factor) / in_channels,
        })
    }

    /// `first_chunk = true` trims `factor_t - 1` frames from the front of
    /// the temporal axis — used at decode start to skip the "pre-roll".
    pub fn forward(&self, x: &Tensor, first_chunk: bool) -> Result<Tensor> {
        let (b, _, t, h, w) = x.dims5()?;
        // repeat_interleave along channels dim by `repeats`. Same idiom as
        // blocks::repeat_interleave_last but on dim=1.
        let x = x
            .unsqueeze(2)? // (B, C_in, 1, T, H, W)
            .broadcast_as(&[b, self.in_channels, self.repeats, t, h, w][..])?
            .contiguous()?
            .reshape(&[b, self.in_channels * self.repeats, t, h, w][..])?;

        // (B, out_c*factor, T, H, W) → view as (B, out_c, fT, fS, fS, T, H, W)
        let x = x.reshape(&[
            b,
            self.out_channels,
            self.factor_t,
            self.factor_s,
            self.factor_s,
            t,
            h,
            w,
        ][..])?;
        // permute (0, 1, 5, 2, 6, 3, 7, 4) → (B, out_c, T, fT, H, fS, W, fS)
        let x = x
            .permute([0, 1, 5, 2, 6, 3, 7, 4])?
            .contiguous()?
            .reshape(&[
                b,
                self.out_channels,
                t * self.factor_t,
                h * self.factor_s,
                w * self.factor_s,
            ][..])?;

        if first_chunk {
            // Drop the leading (factor_t - 1) frames.
            let trim = self.factor_t - 1;
            if trim == 0 {
                Ok(x)
            } else {
                let t_total = t * self.factor_t;
                x.narrow(2, trim, t_total - trim)
            }
        } else {
            Ok(x)
        }
    }
}

// ---------------------------------------------------------------------------
// Nearest-exact 2D upsample at scale=2 (the only WanUpsample config the
// Wan VAE uses).
// ---------------------------------------------------------------------------

/// `(B, C, H, W) → (B, C, 2H, 2W)` with PyTorch's `mode='nearest-exact'`
/// scale_factor=2. At scale=2 this is identical to `mode='nearest'`: each
/// input element is repeated twice consecutively along both spatial dims.
/// (At other integer scales the two modes diverge — extend the helper if
/// the VAE ever wants non-2x upsampling.) Math runs in fp32 then casts
/// back to the input dtype, matching `WanUpsample.forward`.
pub fn upsample_nearest_exact_2d_2x(x: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() != 4 {
        candle_core::bail!("upsample_nearest_exact_2d_2x: expected rank-4, got {:?}", dims);
    }
    let (b, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    let orig = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    // Double H by repeat-along-new-dim → reshape.
    let x = x
        .unsqueeze(3)? // (B, C, H, 1, W)
        .broadcast_as(&[b, c, h, 2, w][..])?
        .contiguous()?
        .reshape((b, c, h * 2, w))?;
    // Double W same way.
    let x = x
        .unsqueeze(4)? // (B, C, 2H, W, 1)
        .broadcast_as(&[b, c, h * 2, w, 2][..])?
        .contiguous()?
        .reshape((b, c, h * 2, w * 2))?;
    x.to_dtype(orig)
}

// We're not exposing a wider "Upsample" struct yet — the VAE always uses
// scale=2 nearest-exact, so the free function above is enough. If
// another caller wants different modes we'll add an enum.
#[allow(dead_code)]
fn _channel_dim_is_used_in_no_channel_first_path() {
    // Keep the `channel_dim` field warning at bay; the field is read only
    // when `is_channel_first=true`. Leaving for documentation.
}
