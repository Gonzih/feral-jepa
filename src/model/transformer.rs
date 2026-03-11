/// Transformer Block and Stack
///
/// Standard pre-norm transformer block:
///   x = x + Attention(LayerNorm(x))
///   x = x + MLP(LayerNorm(x))
///
/// MLP: Linear → GELU → Linear (expand by 4x then contract)

use burn::prelude::*;
use burn::nn::{
    Linear, LinearConfig,
    LayerNorm, LayerNormConfig,
    Dropout, DropoutConfig,
    Gelu,
};
use crate::model::attention::{MultiHeadAttention, MultiHeadAttentionConfig};

#[derive(Config, Debug)]
pub struct TransformerBlockConfig {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub mlp_ratio: usize,  // MLP hidden = embed_dim * mlp_ratio (typically 4)
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct TransformerBlock<B: Backend> {
    norm1: LayerNorm<B>,
    attn: MultiHeadAttention<B>,
    norm2: LayerNorm<B>,
    mlp_fc1: Linear<B>,
    mlp_fc2: Linear<B>,
    mlp_act: Gelu,
    dropout: Dropout,
}

impl TransformerBlockConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> TransformerBlock<B> {
        let hidden = self.embed_dim * self.mlp_ratio;
        TransformerBlock {
            norm1: LayerNormConfig::new(self.embed_dim).init(device),
            attn: MultiHeadAttentionConfig {
                embed_dim: self.embed_dim,
                num_heads: self.num_heads,
                dropout: self.dropout,
            }
            .init(device),
            norm2: LayerNormConfig::new(self.embed_dim).init(device),
            mlp_fc1: LinearConfig::new(self.embed_dim, hidden).init(device),
            mlp_fc2: LinearConfig::new(hidden, self.embed_dim).init(device),
            mlp_act: Gelu::new(),
            dropout: DropoutConfig::new(self.dropout).init(),
        }
    }
}

impl<B: Backend> TransformerBlock<B> {
    /// Forward: pre-norm transformer block
    ///
    /// Input:  [batch, seq_len, embed_dim]
    /// Output: [batch, seq_len, embed_dim]
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        // Attention with residual
        let residual = x.clone();
        let x = self.norm1.forward(x);
        let x = self.attn.forward(x);
        let x = self.dropout.forward(x) + residual;

        // MLP with residual
        let residual = x.clone();
        let x = self.norm2.forward(x);
        let x = self.mlp_fc1.forward(x);
        let x = self.mlp_act.forward(x);
        let x = self.mlp_fc2.forward(x);
        let x = self.dropout.forward(x) + residual;

        x
    }
}

/// Stack of transformer blocks
#[derive(Config, Debug)]
pub struct TransformerConfig {
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_ratio: usize,
    pub dropout: f64,
}

#[derive(Module, Debug)]
pub struct Transformer<B: Backend> {
    blocks: Vec<TransformerBlock<B>>,
}

impl TransformerConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Transformer<B> {
        let block_config = TransformerBlockConfig {
            embed_dim: self.embed_dim,
            num_heads: self.num_heads,
            mlp_ratio: self.mlp_ratio,
            dropout: self.dropout,
        };
        let blocks = (0..self.depth).map(|_| block_config.init(device)).collect();
        Transformer { blocks }
    }
}

impl<B: Backend> Transformer<B> {
    pub fn forward(&self, mut x: Tensor<B, 3>) -> Tensor<B, 3> {
        for block in &self.blocks {
            x = block.forward(x);
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    #[test]
    fn test_transformer_block_shape() {
        let device = Default::default();
        let block: TransformerBlock<B> = TransformerBlockConfig {
            embed_dim: 64,
            num_heads: 4,
            mlp_ratio: 4,
            dropout: 0.0,
        }
        .init(&device);

        let x = Tensor::ones([2, 16, 64], &device);
        let out = block.forward(x);
        assert_eq!(out.dims(), [2, 16, 64]);
    }

    #[test]
    fn test_transformer_stack() {
        let device = Default::default();
        let t: Transformer<B> = TransformerConfig {
            embed_dim: 64,
            depth: 3,
            num_heads: 4,
            mlp_ratio: 4,
            dropout: 0.0,
        }
        .init(&device);

        let x = Tensor::ones([1, 16, 64], &device);
        let out = t.forward(x);
        assert_eq!(out.dims(), [1, 16, 64]);
    }
}
