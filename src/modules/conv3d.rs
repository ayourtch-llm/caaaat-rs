//! Generic 3D convolution helper.
//!
//! candle 0.10 ships `conv1d` and `conv2d` but not `conv3d`. This file
//! implements a Conv3d (kernel ≠ stride supported) via the classic
//! "im2col" recipe: pad the input, `unfold` along T/H/W to enumerate
//! kernel windows, reshape to `(B*N_out, C*kT*kH*kW)`, matmul with the
//! reshaped weight `(C*kT*kH*kW, out_C)`, and reshape back.
//!
//! Limitations (intentional, not yet needed):
//!   - `dilation` is fixed to 1 in every dim. The Wan VAE doesn't use it.
//!     If a future layer needs it, candle's `unfold` doesn't take a step
//!     other than 1 within a window, so we'd need an index-gather path.
//!   - `groups` is fixed to 1. The Wan VAE doesn't use grouped conv.
//!
//! Weight layout matches PyTorch: `(out_channels, in_channels, kT, kH, kW)`.
//! Bias layout matches PyTorch: `(out_channels,)`.

use candle_core::{Result, Tensor};
use candle_nn::VarBuilder;

#[derive(Debug, Clone, Copy)]
pub struct Conv3dConfig {
    pub stride: (usize, usize, usize),
    pub padding: (usize, usize, usize),
}

impl Default for Conv3dConfig {
    fn default() -> Self {
        Self {
            stride: (1, 1, 1),
            padding: (0, 0, 0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Conv3d {
    weight: Tensor,
    bias: Option<Tensor>,
    in_channels: usize,
    out_channels: usize,
    kernel_size: (usize, usize, usize),
    config: Conv3dConfig,
}

impl Conv3d {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        config: Conv3dConfig,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::new_inner(in_channels, out_channels, kernel_size, config, true, vb)
    }

    pub fn new_no_bias(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        config: Conv3dConfig,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::new_inner(in_channels, out_channels, kernel_size, config, false, vb)
    }

    fn new_inner(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        config: Conv3dConfig,
        with_bias: bool,
        vb: VarBuilder,
    ) -> Result<Self> {
        let (k_t, k_h, k_w) = kernel_size;
        let weight = vb.get((out_channels, in_channels, k_t, k_h, k_w), "weight")?;
        let bias = if with_bias {
            Some(vb.get(out_channels, "bias")?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_channels,
            out_channels,
            kernel_size,
            config,
        })
    }

    /// Construct from explicit weight + optional bias (used by VAE wrappers
    /// like `WanCausalConv3d` that handle padding themselves).
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        kernel_size: (usize, usize, usize),
        config: Conv3dConfig,
    ) -> Result<Self> {
        let dims = weight.dims();
        if dims.len() != 5 {
            candle_core::bail!("Conv3d weight must be rank-5, got shape {:?}", dims);
        }
        Ok(Self {
            weight: weight.clone(),
            bias,
            in_channels: dims[1],
            out_channels: dims[0],
            kernel_size,
            config,
        })
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// `x`: `(B, C_in, T, H, W)`.  Returns `(B, C_out, T_out, H_out, W_out)`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c_in, t_in, h_in, w_in) = x.dims5()?;
        if c_in != self.in_channels {
            candle_core::bail!(
                "Conv3d: input has {c_in} channels, expected {}",
                self.in_channels
            );
        }
        let (k_t, k_h, k_w) = self.kernel_size;
        let (s_t, s_h, s_w) = self.config.stride;
        let (p_t, p_h, p_w) = self.config.padding;

        // 1. Pad (symmetric, zeros) along T, H, W.
        let mut padded = x.clone();
        if p_t > 0 {
            padded = padded.pad_with_zeros(2, p_t, p_t)?;
        }
        if p_h > 0 {
            padded = padded.pad_with_zeros(3, p_h, p_h)?;
        }
        if p_w > 0 {
            padded = padded.pad_with_zeros(4, p_w, p_w)?;
        }

        // 2. Compute output dims (no dilation).
        let t_out = (t_in + 2 * p_t).saturating_sub(k_t) / s_t + 1;
        let h_out = (h_in + 2 * p_h).saturating_sub(k_h) / s_h + 1;
        let w_out = (w_in + 2 * p_w).saturating_sub(k_w) / s_w + 1;
        if t_out == 0 || h_out == 0 || w_out == 0 {
            candle_core::bail!(
                "Conv3d: output has a zero dim ({},{},{}) for input ({},{},{}) kernel ({},{},{}) stride ({},{},{}) padding ({},{},{})",
                t_out, h_out, w_out, t_in, h_in, w_in, k_t, k_h, k_w, s_t, s_h, s_w, p_t, p_h, p_w
            );
        }

        // 3. Unfold T, H, W to enumerate kernel windows.
        let u = padded
            .unfold(2, k_t, s_t)? // (B, C, T_out, H_pad, W_pad, kT)
            .unfold(3, k_h, s_h)? // (B, C, T_out, H_out, W_pad, kT, kH)
            .unfold(4, k_w, s_w)?; // (B, C, T_out, H_out, W_out, kT, kH, kW)

        // 4. Permute to (B, T_out, H_out, W_out, C, kT, kH, kW) then flatten
        //    to (B*N, C*kT*kH*kW).
        let perm = u.permute([0, 2, 3, 4, 1, 5, 6, 7])?.contiguous()?;
        let n = b * t_out * h_out * w_out;
        let flat_in = c_in * k_t * k_h * k_w;
        let cols = perm.reshape((n, flat_in))?;

        // 5. Weight as (C*kT*kH*kW, out_c) for the matmul.
        let w_flat = self
            .weight
            .reshape((self.out_channels, flat_in))?
            .t()?
            .contiguous()?;
        let y = cols.matmul(&w_flat)?; // (N, out_c)

        // 6. Reshape to (B, T_out, H_out, W_out, out_c) → (B, out_c, T_out, H_out, W_out).
        let y = y
            .reshape((b, t_out, h_out, w_out, self.out_channels))?
            .permute([0, 4, 1, 2, 3])?
            .contiguous()?;

        // 7. Bias broadcast along (B, T_out, H_out, W_out).
        if let Some(bias) = &self.bias {
            let bias_r = bias.reshape((1, self.out_channels, 1, 1, 1))?;
            y.broadcast_add(&bias_r)
        } else {
            Ok(y)
        }
    }
}

pub fn conv3d(
    in_channels: usize,
    out_channels: usize,
    kernel_size: (usize, usize, usize),
    config: Conv3dConfig,
    vb: VarBuilder,
) -> Result<Conv3d> {
    Conv3d::new(in_channels, out_channels, kernel_size, config, vb)
}

pub fn conv3d_no_bias(
    in_channels: usize,
    out_channels: usize,
    kernel_size: (usize, usize, usize),
    config: Conv3dConfig,
    vb: VarBuilder,
) -> Result<Conv3d> {
    Conv3d::new_no_bias(in_channels, out_channels, kernel_size, config, vb)
}
