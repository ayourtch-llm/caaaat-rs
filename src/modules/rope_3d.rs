//! 3D Rotary Positional Embedding.
//!
//! Port of `longcat_video/modules/rope_3d.py`. The head dimension is split
//! across the temporal, height, and width axes (`dim_t = head_dim - 4 *
//! (head_dim // 6)`, `dim_h = dim_w = 2 * (head_dim // 6)`), per-axis
//! frequencies are computed, broadcast across the (T, H, W) grid, flattened
//! to a `(T*H*W, head_dim)` table, and applied to `(B, H, S, D)` queries
//! and keys via the standard rotate-half formulation.

use candle_core::{D, DType, Device, Result, Tensor};

#[derive(Debug, Clone)]
pub struct RotaryPositionalEmbedding3D {
    pub head_dim: usize,
    pub base: f64,
}

impl RotaryPositionalEmbedding3D {
    pub fn new(head_dim: usize) -> Result<Self> {
        if head_dim % 8 != 0 {
            candle_core::bail!("head_dim must be a multiple of 8 for 3D RoPE, got {head_dim}");
        }
        Ok(Self {
            head_dim,
            base: 10_000.0,
        })
    }

    /// Precompute the `(T*H*W, head_dim)` rotary frequency table for the
    /// given grid. The returned tensor lives on `device` and is `f32`.
    pub fn precompute_freqs_cis(
        &self,
        grid_size: (usize, usize, usize),
        device: &Device,
    ) -> Result<Tensor> {
        let (t, h, w) = grid_size;
        let head_dim = self.head_dim;
        let dim_t = head_dim - 4 * (head_dim / 6);
        let dim_h = 2 * (head_dim / 6);
        let dim_w = 2 * (head_dim / 6);
        debug_assert_eq!(dim_t + dim_h + dim_w, head_dim);

        let freqs_t_axis = axis_freqs(dim_t, self.base, device)?; // (dim_t/2,)
        let freqs_h_axis = axis_freqs(dim_h, self.base, device)?;
        let freqs_w_axis = axis_freqs(dim_w, self.base, device)?;

        // grid_*: [0, 1, ..., n-1] as f32. Matches torch.linspace(0, n, n, endpoint=False).
        let grid_t = Tensor::arange(0u32, t as u32, device)?.to_dtype(DType::F32)?;
        let grid_h = Tensor::arange(0u32, h as u32, device)?.to_dtype(DType::F32)?;
        let grid_w = Tensor::arange(0u32, w as u32, device)?.to_dtype(DType::F32)?;

        // outer product per axis: (N,) ⊗ (dim/2,) -> (N, dim/2)
        let ft = grid_t
            .unsqueeze(1)?
            .broadcast_mul(&freqs_t_axis.unsqueeze(0)?)?;
        let fh = grid_h
            .unsqueeze(1)?
            .broadcast_mul(&freqs_h_axis.unsqueeze(0)?)?;
        let fw = grid_w
            .unsqueeze(1)?
            .broadcast_mul(&freqs_w_axis.unsqueeze(0)?)?;

        // repeat each freq twice along last dim: (N, dim/2) -> (N, dim).
        // Matches einops `repeat(... "... n -> ... (n r)", r=2)`.
        let ft = repeat_interleave_last(&ft, 2)?; // (T, dim_t)
        let fh = repeat_interleave_last(&fh, 2)?; // (H, dim_h)
        let fw = repeat_interleave_last(&fw, 2)?; // (W, dim_w)

        // broadcast each to (T, H, W, dim_*) then concat along last dim.
        let ft = ft
            .unsqueeze(1)?
            .unsqueeze(2)? // (T, 1, 1, dim_t)
            .broadcast_as(&[t, h, w, dim_t])?
            .contiguous()?;
        let fh = fh
            .unsqueeze(0)?
            .unsqueeze(2)? // (1, H, 1, dim_h)
            .broadcast_as(&[t, h, w, dim_h])?
            .contiguous()?;
        let fw = fw
            .unsqueeze(0)?
            .unsqueeze(0)? // (1, 1, W, dim_w)
            .broadcast_as(&[t, h, w, dim_w])?
            .contiguous()?;

        let freqs = Tensor::cat(&[&ft, &fh, &fw], D::Minus1)?; // (T, H, W, head_dim)
        freqs.reshape((t * h * w, head_dim))
    }

    /// Apply 3D RoPE to query and key tensors of shape `(B, head, seq, head_dim)`.
    /// Returns rotated `(q, k)` matching the input dtype.
    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        grid_size: (usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let device = q.device();
        let orig_dtype = q.dtype();
        let q_ = q.to_dtype(DType::F32)?;
        let k_ = k.to_dtype(DType::F32)?;

        let freqs = self.precompute_freqs_cis(grid_size, device)?; // (seq, head_dim)
        let cos = freqs.cos()?.unsqueeze(0)?.unsqueeze(0)?; // (1, 1, seq, head_dim)
        let sin = freqs.sin()?.unsqueeze(0)?.unsqueeze(0)?;

        let q_rot =
            (q_.broadcast_mul(&cos)? + rotate_half(&q_)?.broadcast_mul(&sin)?)?;
        let k_rot =
            (k_.broadcast_mul(&cos)? + rotate_half(&k_)?.broadcast_mul(&sin)?)?;

        Ok((q_rot.to_dtype(orig_dtype)?, k_rot.to_dtype(orig_dtype)?))
    }
}

/// Splits the last dim into consecutive pairs and applies `(a, b) -> (-b, a)`
/// to each pair. Equivalent to the Python:
///
/// ```python
/// x = rearrange(x, "... (d r) -> ... d r", r=2)
/// x1, x2 = x.unbind(dim=-1)
/// torch.stack((-x2, x1), dim=-1).rearrange("... d r -> ... (d r)")
/// ```
pub fn rotate_half(x: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let last = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("rotate_half: scalar tensor".into()))?;
    if last % 2 != 0 {
        candle_core::bail!("rotate_half: last dim must be even, got {last}");
    }
    let half = last / 2;

    let mut pair_shape: Vec<usize> = dims.iter().copied().collect();
    *pair_shape.last_mut().unwrap() = half;
    pair_shape.push(2);
    let paired = x.reshape(pair_shape.as_slice())?; // (..., d/2, 2)

    let x1 = paired.narrow(D::Minus1, 0, 1)?; // (..., d/2, 1)
    let x2 = paired.narrow(D::Minus1, 1, 1)?;
    let neg_x2 = x2.neg()?;
    let stacked = Tensor::cat(&[&neg_x2, &x1], D::Minus1)?; // (..., d/2, 2)
    stacked.reshape(dims)
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Per-axis frequencies: `1 / base^(arange(0, dim, 2) / dim)` of length `dim/2`.
/// Computed as `exp(-x * ln(base))` to avoid needing a tensor `pow`.
fn axis_freqs(dim: usize, base: f64, device: &Device) -> Result<Tensor> {
    let n = dim / 2;
    let exponents: Vec<f32> = (0..n).map(|i| (2 * i) as f32 / dim as f32).collect();
    let exponents = Tensor::from_vec(exponents, &[n], device)?;
    let scale = -(base.ln()) as f32;
    (exponents * scale as f64)?.exp()
}

/// `repeat_interleave` along the last dim by a factor of `r`. Each element
/// is duplicated `r` times consecutively, matching einops
/// `repeat(x, "... n -> ... (n r)", r=r)`.
fn repeat_interleave_last(x: &Tensor, r: usize) -> Result<Tensor> {
    let dims = x.dims();
    let n = *dims
        .last()
        .ok_or_else(|| candle_core::Error::Msg("repeat_interleave_last: scalar".into()))?;
    let mut expanded_shape: Vec<usize> = dims.iter().copied().collect();
    expanded_shape.push(r);
    let mut out_shape: Vec<usize> = dims.iter().copied().collect();
    *out_shape.last_mut().unwrap() = n * r;
    x.unsqueeze(D::Minus1)? // (..., n, 1)
        .broadcast_as(expanded_shape.as_slice())? // (..., n, r)
        .contiguous()?
        .reshape(out_shape.as_slice())
}
