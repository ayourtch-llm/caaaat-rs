//! UMT5 building blocks: T5-style RMS LayerNorm and the gated-GELU
//! feed-forward.
//!
//! UMT5LayerNorm is RMSNorm (no bias, no mean). The activation is
//! `gelu_new` per UMT5Config defaults — i.e. the tanh-approximation
//! GELU exposed by candle as `Tensor::gelu()`.

use candle_core::{DType, Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, linear_no_bias};

/// `UMT5LayerNorm` — RMSNorm computed in fp32 (variance is fp32),
/// then result cast to weight dtype for the affine multiply.
///
/// State-dict: `weight` (shape `(d_model,)`).
#[derive(Debug, Clone)]
pub struct Umt5LayerNorm {
    weight: Tensor,
    eps: f64,
}

impl Umt5LayerNorm {
    pub fn new(d_model: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get(d_model, "weight")?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let orig = hidden_states.dtype();
        // variance is computed in fp32 per the upstream's explicit cast.
        let x32 = hidden_states.to_dtype(DType::F32)?;
        let variance = x32.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let inv_std = (variance + self.eps)?.sqrt()?.recip()?;
        let normed = x32.broadcast_mul(&inv_std)?;
        // Cast back to weight dtype before the affine multiply. For an
        // fp32 weight + fp32 input, this is a no-op; matches the
        // upstream's fp16/bf16 cast branch via `weight.dtype()`.
        let weight_dtype = self.weight.dtype();
        let normed = if weight_dtype == orig {
            normed.to_dtype(orig)?
        } else {
            normed.to_dtype(weight_dtype)?
        };
        normed.broadcast_mul(&self.weight)
    }
}

/// `UMT5DenseGatedActDense`: `wo(gelu_new(wi_0(x)) * wi_1(x))`.
///
/// State-dict: `wi_0.weight`, `wi_1.weight`, `wo.weight` (no biases).
#[derive(Debug, Clone)]
pub struct Umt5DenseGatedActDense {
    wi_0: Linear,
    wi_1: Linear,
    wo: Linear,
}

impl Umt5DenseGatedActDense {
    pub fn new(d_model: usize, d_ff: usize, vb: VarBuilder) -> Result<Self> {
        let wi_0 = linear_no_bias(d_model, d_ff, vb.pp("wi_0"))?;
        let wi_1 = linear_no_bias(d_model, d_ff, vb.pp("wi_1"))?;
        let wo = linear_no_bias(d_ff, d_model, vb.pp("wo"))?;
        Ok(Self { wi_0, wi_1, wo })
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let gated = self.wi_0.forward(hidden_states)?.gelu()?;
        let linear = self.wi_1.forward(hidden_states)?;
        let mixed = gated.mul(&linear)?;
        self.wo.forward(&mixed)
    }
}

/// `UMT5LayerFF`: pre-LN feed-forward with residual.
///
///   y = x + DenseGatedActDense(layer_norm(x))
///
/// (Dropout is identity in eval mode; not modeled.)
///
/// State-dict (relative to this struct's VarBuilder):
///   `layer_norm.weight`, `DenseReluDense.wi_0.weight`,
///   `DenseReluDense.wi_1.weight`, `DenseReluDense.wo.weight`
#[derive(Debug, Clone)]
pub struct Umt5LayerFF {
    layer_norm: Umt5LayerNorm,
    dense: Umt5DenseGatedActDense,
}

impl Umt5LayerFF {
    pub fn new(d_model: usize, d_ff: usize, layer_norm_eps: f64, vb: VarBuilder) -> Result<Self> {
        let layer_norm = Umt5LayerNorm::new(d_model, layer_norm_eps, vb.pp("layer_norm"))?;
        let dense = Umt5DenseGatedActDense::new(d_model, d_ff, vb.pp("DenseReluDense"))?;
        Ok(Self { layer_norm, dense })
    }

    pub fn forward(&self, hidden_states: &Tensor) -> Result<Tensor> {
        let normed = self.layer_norm.forward(hidden_states)?;
        let ff = self.dense.forward(&normed)?;
        hidden_states.add(&ff)
    }
}
