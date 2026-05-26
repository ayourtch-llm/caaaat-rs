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
    /// given grid. The returned tensor lives on `device` and is `f32`. The
    /// table depends only on `(grid_size, head_dim, base, device)`, so a
    /// caller running a long denoising loop should cache the result and
    /// feed it into [`Self::forward_with_freqs`] rather than recomputing.
    pub fn precompute_freqs_cis(
        &self,
        grid_size: (usize, usize, usize),
        device: &Device,
    ) -> Result<Tensor> {
        self.precompute_freqs_cis_with_ref(grid_size, None, device)
    }

    /// Precompute the rotary frequency table with optional avatar-style
    /// reference-frame indexing.
    ///
    /// When `ref` is `Some((ref_img_index, num_ref_latents))` the temporal
    /// grid becomes `[ref_img_index, 0, 1, ..., T - num_ref_latents - 1]`,
    /// mirroring the upstream
    /// `avatar/rope_3d.py:precompute_freqs_cis_3d(frame_index,
    /// num_ref_latents)` path. The returned table is sized
    /// `(grid_t_len * H * W, head_dim)` where
    /// `grid_t_len = num_ref_latents + (T - num_ref_latents) = T` for the
    /// canonical `num_ref_latents=1` setting used by `generate_avc`.
    ///
    /// The Python original only constructs a single `[ref_img_index]` head
    /// entry regardless of `num_ref_latents`, so for `num_ref_latents > 1`
    /// the resulting grid is *shorter* than `T`. We replicate that quirk
    /// verbatim — pass `num_ref_latents=1` for the avatar-1.5 long-video
    /// path.
    pub fn precompute_freqs_cis_with_ref(
        &self,
        grid_size: (usize, usize, usize),
        ref_idx: Option<(usize, usize)>,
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

        let (grid_t, t_eff) = match ref_idx {
            Some((ref_img_index, num_ref_latents)) => {
                if num_ref_latents > t {
                    candle_core::bail!(
                        "rope_3d: num_ref_latents {num_ref_latents} > T {t}"
                    );
                }
                // [ref_img_index] + [0, 1, ..., t - num_ref_latents - 1]
                let mut v: Vec<f32> = Vec::with_capacity(1 + (t - num_ref_latents));
                v.push(ref_img_index as f32);
                for i in 0..(t - num_ref_latents) {
                    v.push(i as f32);
                }
                let len = v.len();
                (Tensor::from_vec(v, &[len], device)?, len)
            }
            None => (
                Tensor::arange(0u32, t as u32, device)?.to_dtype(DType::F32)?,
                t,
            ),
        };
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
        let ft = repeat_interleave_last(&ft, 2)?; // (T_eff, dim_t)
        let fh = repeat_interleave_last(&fh, 2)?; // (H, dim_h)
        let fw = repeat_interleave_last(&fw, 2)?; // (W, dim_w)

        // broadcast each to (T_eff, H, W, dim_*) then concat along last dim.
        // candle's cat copies, so the broadcasted views can be fed in directly.
        let ft = ft.unsqueeze(1)?.unsqueeze(2)?.broadcast_as(&[t_eff, h, w, dim_t])?;
        let fh = fh.unsqueeze(0)?.unsqueeze(2)?.broadcast_as(&[t_eff, h, w, dim_h])?;
        let fw = fw.unsqueeze(0)?.unsqueeze(0)?.broadcast_as(&[t_eff, h, w, dim_w])?;

        let freqs = Tensor::cat(&[&ft, &fh, &fw], D::Minus1)?; // (T_eff, H, W, head_dim)
        freqs.reshape((t_eff * h * w, head_dim))
    }

    /// Apply 3D RoPE to query and key tensors of shape `(B, head, seq, head_dim)`.
    /// Returns rotated `(q, k)` each matching its own input dtype.
    ///
    /// Convenience wrapper that recomputes the frequency table on each call;
    /// for hot paths (denoising loops), call [`Self::precompute_freqs_cis`]
    /// once and reuse via [`Self::forward_with_freqs`].
    pub fn forward(
        &self,
        q: &Tensor,
        k: &Tensor,
        grid_size: (usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let freqs = self.precompute_freqs_cis(grid_size, q.device())?;
        self.forward_with_freqs(q, k, &freqs, grid_size)
    }

    /// Forward with the avatar-style reference-frame remapping. See
    /// [`Self::precompute_freqs_cis_with_ref`] for what `ref_idx` controls.
    ///
    /// `grid_size` is `(T, H, W)` and the temporal axis of the rotated
    /// table is whatever `precompute_freqs_cis_with_ref` produced from
    /// `(grid_size, ref_idx)`. For the canonical `num_ref_latents=1` case
    /// this still has length `T*H*W` and `q`/`k` must match.
    pub fn forward_with_ref(
        &self,
        q: &Tensor,
        k: &Tensor,
        grid_size: (usize, usize, usize),
        ref_idx: Option<(usize, usize)>,
    ) -> Result<(Tensor, Tensor)> {
        let (t, h, w) = grid_size;
        let t_eff = match ref_idx {
            Some((_, n_ref)) => 1 + (t - n_ref),
            None => t,
        };
        let freqs = self.precompute_freqs_cis_with_ref(grid_size, ref_idx, q.device())?;
        self.forward_with_freqs(q, k, &freqs, (t_eff, h, w))
    }

    /// Apply 3D RoPE using a precomputed frequency table from
    /// [`Self::precompute_freqs_cis`]. Shapes:
    ///   - `q`, `k`: `(B, n_head, T*H*W, head_dim)`
    ///   - `freqs`: `(T*H*W, head_dim)`
    /// Returned tensors each match their input dtype individually.
    pub fn forward_with_freqs(
        &self,
        q: &Tensor,
        k: &Tensor,
        freqs: &Tensor,
        grid_size: (usize, usize, usize),
    ) -> Result<(Tensor, Tensor)> {
        let (t, h, w) = grid_size;
        let expected_seq = t * h * w;
        check_qk_shape(q, "q", expected_seq, self.head_dim)?;
        check_qk_shape(k, "k", expected_seq, self.head_dim)?;
        let freqs_dims = freqs.dims();
        if freqs_dims != [expected_seq, self.head_dim] {
            candle_core::bail!(
                "freqs shape {:?} does not match expected (T*H*W, head_dim)=({}, {})",
                freqs_dims,
                expected_seq,
                self.head_dim
            );
        }

        let q_dtype = q.dtype();
        let k_dtype = k.dtype();
        let q_ = q.to_dtype(DType::F32)?;
        let k_ = k.to_dtype(DType::F32)?;

        let cos = freqs.cos()?.unsqueeze(0)?.unsqueeze(0)?; // (1, 1, seq, head_dim)
        let sin = freqs.sin()?.unsqueeze(0)?.unsqueeze(0)?;

        let q_rot = (q_.broadcast_mul(&cos)? + rotate_half(&q_)?.broadcast_mul(&sin)?)?;
        let k_rot = (k_.broadcast_mul(&cos)? + rotate_half(&k_)?.broadcast_mul(&sin)?)?;

        Ok((q_rot.to_dtype(q_dtype)?, k_rot.to_dtype(k_dtype)?))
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
///
/// `contiguous()` is required: the broadcast view has zero stride along the
/// new `r` dim, and `reshape` to `(..., n*r)` needs each duplicated value
/// to occupy its own memory slot.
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

fn check_qk_shape(t: &Tensor, name: &str, expected_seq: usize, head_dim: usize) -> Result<()> {
    let dims = t.dims();
    if dims.len() != 4 {
        candle_core::bail!(
            "{name} must be rank-4 (B, head, seq, head_dim); got shape {:?}",
            dims
        );
    }
    if dims[2] != expected_seq {
        candle_core::bail!(
            "{name} seq dim {} does not match T*H*W={expected_seq}",
            dims[2]
        );
    }
    if dims[3] != head_dim {
        candle_core::bail!(
            "{name} head_dim dim {} does not match RoPE head_dim={head_dim}",
            dims[3]
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With `num_ref_latents=1, ref_img_index=10`, the resulting freqs
    /// table has the same total length as the no-ref path (T*H*W) but
    /// the temporal axis values for the first frame match what a regular
    /// table at `T = ref_img_index+1` would produce — i.e., the row for
    /// the ref frame should equal row `ref_img_index*H*W ..
    /// (ref_img_index+1)*H*W` of a table with `T = ref_img_index+1`.
    #[test]
    fn ref_remap_places_ref_row_at_ref_img_index() {
        let dev = Device::Cpu;
        let rope = RotaryPositionalEmbedding3D::new(16).unwrap();
        let t: usize = 4;
        let h: usize = 2;
        let w: usize = 2;
        let ref_img_index: usize = 10;
        let num_ref_latents: usize = 1;

        // ref-remapped freqs: temporal entries are [10, 0, 1, 2] (1+3=4 rows)
        let freqs_ref = rope
            .precompute_freqs_cis_with_ref(
                (t, h, w),
                Some((ref_img_index, num_ref_latents)),
                &dev,
            )
            .unwrap();
        assert_eq!(freqs_ref.dims(), &[t * h * w, 16]);

        // Reference table at T' = ref_img_index + 1 = 11; the row for
        // temporal index `ref_img_index` should match the first row of
        // freqs_ref (h=w=0 slot at the ref frame).
        let freqs_ref_big = rope.precompute_freqs_cis((ref_img_index + 1, h, w), &dev).unwrap();
        // First H*W slot of freqs_ref corresponds to (t=ref, h=0, w=0)
        // ... (t=ref, h=h-1, w=w-1). In freqs_ref_big the same physical
        // (t=10, h, w) entries occupy rows ref_img_index*H*W .. (ref_img_index+1)*H*W.
        let from_ref = freqs_ref.narrow(0, 0, h * w).unwrap();
        let from_big = freqs_ref_big.narrow(0, ref_img_index * h * w, h * w).unwrap();
        let diff = (from_ref - from_big).unwrap().abs().unwrap();
        let max_diff = diff.max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(max_diff < 1e-6, "ref-remap row mismatch: max diff {max_diff}");

        // Subsequent rows (frames 1..T) in freqs_ref should match the
        // standard freqs table at T - num_ref_latents = 3 frames.
        let freqs_no_ref = rope.precompute_freqs_cis((t - num_ref_latents, h, w), &dev).unwrap();
        let from_ref_tail = freqs_ref.narrow(0, h * w, (t - num_ref_latents) * h * w).unwrap();
        let diff2 = (from_ref_tail - freqs_no_ref).unwrap().abs().unwrap();
        let max_diff2 = diff2.max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(max_diff2 < 1e-6, "ref-remap tail mismatch: max diff {max_diff2}");
    }

    /// Sanity: no-ref precompute_freqs_cis_with_ref equals the original
    /// precompute_freqs_cis.
    #[test]
    fn ref_none_matches_original() {
        let dev = Device::Cpu;
        let rope = RotaryPositionalEmbedding3D::new(16).unwrap();
        let a = rope.precompute_freqs_cis((3, 2, 2), &dev).unwrap();
        let b = rope.precompute_freqs_cis_with_ref((3, 2, 2), None, &dev).unwrap();
        let diff = (a - b).unwrap().abs().unwrap();
        let max_diff = diff.max(0).unwrap().max(0).unwrap().to_scalar::<f32>().unwrap();
        assert!(max_diff < 1e-7, "no-ref drift: {max_diff}");
    }
}
