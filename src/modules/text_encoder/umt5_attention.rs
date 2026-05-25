//! UMT5 self-attention pieces: the bidirectional relative-position bucket
//! function and the `compute_bias` step that turns it into the additive
//! attention bias of shape `(1, n_heads, q_len, k_len)`.
//!
//! Mirrors `UMT5Attention._relative_position_bucket` and
//! `UMT5Attention.compute_bias` in
//! `transformers/models/umt5/modeling_umt5.py`. The encoder branch is
//! always `is_decoder = False` / bidirectional.

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use candle_nn::VarBuilder;

/// Encoder-style (bidirectional) relative-position bucketing.
///
/// Returns an `(q_len, k_len)` `i64` tensor of bucket indices in
/// `[0, num_buckets)`. Matches the Python:
///
/// ```text
/// num_buckets //= 2
/// relative_buckets += (relative_position > 0).to(torch.long) * num_buckets
/// relative_position = torch.abs(relative_position)
/// max_exact = num_buckets // 2
/// is_small = relative_position < max_exact
/// log_ratio = log(relative_position / max_exact) / log(max_distance / max_exact)
/// relative_position_if_large = max_exact + (log_ratio * (num_buckets - max_exact)).to(long)
/// relative_position_if_large = min(relative_position_if_large, num_buckets - 1)
/// relative_buckets += where(is_small, relative_position, relative_position_if_large)
/// ```
///
/// The computation is small (≤ 512×512 i64) and runs on the host;
/// callers move it onto the target device.
pub fn relative_position_bucket_bidirectional(
    query_length: usize,
    key_length: usize,
    num_buckets_total: usize,
    max_distance: usize,
) -> Vec<i64> {
    let num_buckets = num_buckets_total / 2;
    let max_exact = num_buckets / 2;
    let log_denom = ((max_distance as f64) / (max_exact as f64)).ln();
    let scale = (num_buckets - max_exact) as f64;

    let mut out = vec![0i64; query_length * key_length];
    for q in 0..query_length {
        for k in 0..key_length {
            // memory_position - context_position == k - q
            let rp = k as i64 - q as i64;
            let sign_bucket = if rp > 0 { num_buckets as i64 } else { 0 };
            let abs_rp = rp.unsigned_abs() as i64;

            let bucket = if abs_rp < max_exact as i64 {
                abs_rp
            } else {
                // log_ratio = log(abs_rp / max_exact) / log(max_distance / max_exact)
                let log_ratio = ((abs_rp as f64) / (max_exact as f64)).ln() / log_denom;
                // Python truncates toward zero via `.to(torch.long)` — matches Rust `as i64`.
                let mapped = max_exact as i64 + (log_ratio * scale) as i64;
                mapped.min(num_buckets as i64 - 1)
            };

            out[q * key_length + k] = sign_bucket + bucket;
        }
    }
    out
}

/// Owns one `relative_attention_bias` embedding table of shape
/// `(num_buckets, n_heads)` and turns a `(q_len, k_len)` index map into
/// the additive bias `(1, n_heads, q_len, k_len)`.
#[derive(Debug, Clone)]
pub struct RelativeBias {
    bias_table: Tensor, // (num_buckets, n_heads)
    num_buckets: usize,
    max_distance: usize,
    n_heads: usize,
}

impl RelativeBias {
    /// Load the `relative_attention_bias.weight` parameter from a
    /// VarBuilder pointed at the attention module. The HF state-dict
    /// key is e.g. `encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight`.
    pub fn new(
        num_buckets: usize,
        max_distance: usize,
        n_heads: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let bias_table = vb.get((num_buckets, n_heads), "relative_attention_bias.weight")?;
        Ok(Self {
            bias_table,
            num_buckets,
            max_distance,
            n_heads,
        })
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Compute the additive attention bias for a `(q_len, k_len)` window.
    ///
    /// Returns shape `(1, n_heads, q_len, k_len)` in the bias table's dtype.
    pub fn compute_bias(&self, q_len: usize, k_len: usize, device: &Device) -> Result<Tensor> {
        let buckets =
            relative_position_bucket_bidirectional(q_len, k_len, self.num_buckets, self.max_distance);
        // Flat (q_len * k_len) u32 index tensor.
        let idx_flat: Vec<u32> = buckets.iter().map(|&b| b as u32).collect();
        let idx = Tensor::from_vec(idx_flat, q_len * k_len, device)?;

        // (q_len*k_len, n_heads) via index_select on dim 0.
        let gathered = self.bias_table.index_select(&idx, 0)?;
        let reshaped = gathered.reshape((q_len, k_len, self.n_heads))?;
        // Permute (Q, K, H) -> (H, Q, K) then unsqueeze leading batch dim.
        let permuted = reshaped.permute((2, 0, 1))?.contiguous()?;
        permuted.unsqueeze(0)
    }
}

/// Suppresses the unused-import warning if the file is touched but the
/// IndexOp helper isn't referenced from this layer yet (will be wired in
/// the next commit when full attention lands).
#[allow(dead_code)]
fn _silence_unused() {
    let _ = DType::F32;
    let _ = |t: Tensor| -> Result<Tensor> { t.i((..,)) };
}
