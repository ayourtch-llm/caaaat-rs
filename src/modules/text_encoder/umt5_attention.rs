//! UMT5 self-attention pieces: the bidirectional relative-position bucket
//! function and the `compute_bias` step that turns it into the additive
//! attention bias of shape `(1, n_heads, q_len, k_len)`.
//!
//! Mirrors `UMT5Attention._relative_position_bucket` and
//! `UMT5Attention.compute_bias` in
//! `transformers/models/umt5/modeling_umt5.py`. The encoder branch is
//! always `is_decoder = False` / bidirectional.

use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear_no_bias};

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

/// UMT5 encoder self-attention. Matches `UMT5Attention` with
/// `is_decoder=False`, `has_relative_attention_bias=True`, no past_key_values,
/// no dropout (eval mode). Pre-LN is applied by `UMT5LayerSelfAttention`
/// (the caller), so this struct only owns the four projections and the
/// relative-bias table.
///
/// State-dict layout (under the SelfAttention sub-module):
///   q.weight, k.weight, v.weight, o.weight, relative_attention_bias.weight
#[derive(Debug, Clone)]
pub struct Umt5SelfAttention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    rel_bias: RelativeBias,
    n_heads: usize,
    d_kv: usize,
}

impl Umt5SelfAttention {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        d_kv: usize,
        num_buckets: usize,
        max_distance: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let inner_dim = n_heads * d_kv;
        let q = linear_no_bias(d_model, inner_dim, vb.pp("q"))?;
        let k = linear_no_bias(d_model, inner_dim, vb.pp("k"))?;
        let v = linear_no_bias(d_model, inner_dim, vb.pp("v"))?;
        let o = linear_no_bias(inner_dim, d_model, vb.pp("o"))?;
        let rel_bias = RelativeBias::new(num_buckets, max_distance, n_heads, vb)?;
        Ok(Self {
            q,
            k,
            v,
            o,
            rel_bias,
            n_heads,
            d_kv,
        })
    }

    /// `hidden_states`: `(B, T, d_model)` — already layer-normed by the caller.
    /// `attention_mask`: optional broadcastable additive mask of shape
    ///   `(B, 1, 1, K)` or `(1, 1, Q, K)` — pre-converted to additive form
    ///   (0 for keep, `~ -1e9` / `dtype.min` for mask). UMT5Stack constructs
    ///   this from the padding mask via `(1 - m) * dtype.min`.
    pub fn forward(
        &self,
        hidden_states: &Tensor,
        attention_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, t, _d_model) = hidden_states.dims3()?;
        let h = self.n_heads;
        let d = self.d_kv;
        let device = hidden_states.device();

        // (B, T, H*D) -> (B, T, H, D) -> (B, H, T, D)
        let q = self
            .q
            .forward(hidden_states)?
            .reshape((b, t, h, d))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k
            .forward(hidden_states)?
            .reshape((b, t, h, d))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v
            .forward(hidden_states)?
            .reshape((b, t, h, d))?
            .transpose(1, 2)?
            .contiguous()?;

        // scores = q @ k.T  -> (B, H, T, K)
        let k_t = k.transpose(2, 3)?.contiguous()?;
        let scores = q.matmul(&k_t)?;

        // position_bias = compute_bias(T, K), then optionally add the
        // padding-derived attention mask.
        let key_length = t; // self-attention
        let mut bias = self.rel_bias.compute_bias(t, key_length, device)?;
        if let Some(mask) = attention_mask {
            // Match Python: position_bias = position_bias + attention_mask.
            // Promote both to f32 to avoid dtype surprises with bf16/f16 callers.
            bias = bias
                .to_dtype(DType::F32)?
                .broadcast_add(&mask.to_dtype(DType::F32)?)?;
        } else {
            bias = bias.to_dtype(DType::F32)?;
        }

        // Add bias and softmax in fp32 (matches Python's `scores.float()`).
        let scores_f32 = scores.to_dtype(DType::F32)?;
        let attn_logits = scores_f32.broadcast_add(&bias)?;
        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_logits)?;

        // Back to input dtype, matmul value.
        let attn_weights = attn_weights.to_dtype(v.dtype())?;
        // out = attn @ v  -> (B, H, T, D)
        let out = attn_weights.matmul(&v)?;
        let out = out.transpose(1, 2)?.contiguous()?.reshape((b, t, h * d))?;
        self.o.forward(&out)
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }
}
