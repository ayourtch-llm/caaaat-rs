//! Avatar variant of the LongCat 3D RoPE. The avatar attention path uses
//! a 1D RoPE (this file) for the audio cross-attn positional bias and an
//! extended 3D RoPE (TODO) that prepends an arbitrary `frame_index` for
//! the reference-image latent. The base 3D RoPE in `super::super::rope_3d`
//! is unchanged and still used by the text-to-video DiT.
//!
//! Python source: `longcat_video/modules/avatar/rope_3d.py`.
//!
//! Math identical to the upstream:
//!   1. `freqs = 1 / base ** (arange(0, D, 2) / D)`   shape `(D/2,)`
//!   2. outer-product with `pos.float()`              shape `(S, D/2)`
//!   3. repeat each freq twice along D                shape `(S, D)`
//!   4. cos/sin, broadcast over `(1, 1, S, D)`
//!   5. `x * cos + rotate_half(x) * sin`              fp32, cast back

use candle_core::{D, DType, Device, Result, Tensor};

use crate::modules::rope_3d::rotate_half;

#[derive(Debug, Clone)]
pub struct RotaryPositionalEmbedding1D {
    pub head_dim: usize,
    pub base: f64,
}

impl RotaryPositionalEmbedding1D {
    pub fn new(head_dim: usize) -> Result<Self> {
        if head_dim < 2 || head_dim % 2 != 0 {
            candle_core::bail!(
                "RotaryPositionalEmbedding1D: head_dim must be even and >=2, got {head_dim}"
            );
        }
        Ok(Self {
            head_dim,
            base: 10_000.0,
        })
    }

    /// `pos_indices`: shape `(S,)`, any numeric dtype (used as f32 inside).
    /// Returns the `(S, head_dim)` rotary frequency table for use with
    /// [`Self::forward_with_freqs`]. For one-shot calls use [`Self::forward`].
    pub fn precompute_freqs_cis(&self, pos_indices: &Tensor) -> Result<Tensor> {
        let dims = pos_indices.dims();
        if dims.len() != 1 {
            candle_core::bail!(
                "RotaryPositionalEmbedding1D: pos_indices must be rank-1, got shape {:?}",
                dims
            );
        }
        let half = self.head_dim / 2;
        let device = pos_indices.device();

        // freqs_axis: 1 / base^(arange(0, D, 2) / D), length D/2 — same math
        // as the base 3D rope's axis_freqs.
        let exponents: Vec<f32> = (0..half).map(|i| (2 * i) as f32 / self.head_dim as f32).collect();
        let exponents = Tensor::from_vec(exponents, &[half], device)?;
        let scale = -(self.base.ln()) as f32;
        let freqs_axis = (exponents * scale as f64)?.exp()?; // (D/2,)

        // Outer product pos × freqs_axis → (S, D/2).
        let pos_f32 = pos_indices.to_dtype(DType::F32)?;
        let outer = pos_f32
            .unsqueeze(1)?
            .broadcast_mul(&freqs_axis.unsqueeze(0)?)?; // (S, D/2)

        // Repeat each frequency twice along the last axis → (S, D).
        // `unsqueeze + broadcast_as + reshape` mirrors `repeat(... "... n -> ... (n r)", r=2)`.
        let s = dims[0];
        outer
            .unsqueeze(D::Minus1)? // (S, D/2, 1)
            .broadcast_as(&[s, half, 2][..])? // (S, D/2, 2)
            .contiguous()?
            .reshape(&[s, self.head_dim][..])
    }

    /// One-shot forward: precompute freqs from `pos_indices` and apply.
    /// `x`: `(B, head, S, head_dim)`; `pos_indices`: `(S,)`.
    pub fn forward(&self, x: &Tensor, pos_indices: &Tensor) -> Result<Tensor> {
        let freqs = self.precompute_freqs_cis(pos_indices)?;
        self.forward_with_freqs(x, &freqs)
    }

    /// Apply 1D RoPE using a precomputed frequency table from
    /// [`Self::precompute_freqs_cis`]. `freqs`: `(S, head_dim)`,
    /// `x`: `(B, head, S, head_dim)`. Returned dtype matches `x`'s.
    pub fn forward_with_freqs(&self, x: &Tensor, freqs: &Tensor) -> Result<Tensor> {
        let x_dims = x.dims();
        if x_dims.len() != 4 {
            candle_core::bail!(
                "RotaryPositionalEmbedding1D: x must be rank-4 (B, head, S, D), got {:?}",
                x_dims
            );
        }
        if x_dims[3] != self.head_dim {
            candle_core::bail!(
                "RotaryPositionalEmbedding1D: x.last={} != head_dim={}",
                x_dims[3],
                self.head_dim
            );
        }
        let freqs_dims = freqs.dims();
        if freqs_dims != [x_dims[2], self.head_dim] {
            candle_core::bail!(
                "RotaryPositionalEmbedding1D: freqs shape {:?} != (S, D)=({}, {})",
                freqs_dims,
                x_dims[2],
                self.head_dim
            );
        }

        let orig_dtype = x.dtype();
        let x_f32 = x.to_dtype(DType::F32)?;
        let cos = freqs.cos()?.unsqueeze(0)?.unsqueeze(0)?; // (1, 1, S, D)
        let sin = freqs.sin()?.unsqueeze(0)?.unsqueeze(0)?;
        let rotated = (x_f32.broadcast_mul(&cos)? + rotate_half(&x_f32)?.broadcast_mul(&sin)?)?;
        rotated.to_dtype(orig_dtype)
    }
}

// Keep the `Device` import warning quiet on builds where forward is
// monomorphized away by dead-code elimination.
#[allow(dead_code)]
fn _device_marker(_d: &Device) {}
