/// Vision Transformer (ViT) — core encoder for JEPA

use burn::prelude::*;
use burn::module::Param;
use burn::nn::{Linear, LinearConfig, LayerNorm, LayerNormConfig};
use crate::model::patch_embed::{PatchEmbed, PatchEmbedConfig};
use crate::model::transformer::{Transformer, TransformerConfig};

#[derive(Config, Debug)]
pub struct ViTConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub channels: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_ratio: usize,
    pub dropout: f64,
}

impl ViTConfig {
    pub fn num_patches(&self) -> usize {
        let g = self.image_size / self.patch_size;
        g * g
    }

    pub fn nano() -> Self {
        ViTConfig {
            image_size: 32,
            patch_size: 8,
            channels: 3,
            embed_dim: 64,
            depth: 4,
            num_heads: 4,
            mlp_ratio: 4,
            dropout: 0.0,
        }
    }
}

#[derive(Module, Debug)]
pub struct ViT<B: Backend> {
    pub patch_embed: PatchEmbed<B>,
    pub pos_embed: Param<Tensor<B, 2>>,  // [num_patches, embed_dim] — learnable
    pub transformer: Transformer<B>,
    pub norm: LayerNorm<B>,
    pub proj: Option<Linear<B>>,
    #[module(skip)]
    pub num_patches: usize,
    #[module(skip)]
    pub embed_dim: usize,
}

#[derive(Config, Debug)]
pub struct ViTInitConfig {
    pub vit: ViTConfig,
    pub output_dim: Option<usize>,
}

impl ViTInitConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> ViT<B> {
        let num_patches = self.vit.num_patches();

        let patch_embed = PatchEmbedConfig {
            image_size: self.vit.image_size,
            patch_size: self.vit.patch_size,
            channels: self.vit.channels,
            embed_dim: self.vit.embed_dim,
        }
        .init(device);

        let pos_embed = Param::from_tensor(Tensor::random(
            [num_patches, self.vit.embed_dim],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        ));

        let transformer = TransformerConfig {
            embed_dim: self.vit.embed_dim,
            depth: self.vit.depth,
            num_heads: self.vit.num_heads,
            mlp_ratio: self.vit.mlp_ratio,
            dropout: self.vit.dropout,
        }
        .init(device);

        let norm = LayerNormConfig::new(self.vit.embed_dim).init(device);

        let proj = self.output_dim.map(|out_dim| {
            LinearConfig::new(self.vit.embed_dim, out_dim).init(device)
        });

        ViT {
            patch_embed,
            pos_embed,
            transformer,
            norm,
            proj,
            num_patches,
            embed_dim: self.vit.embed_dim,
        }
    }
}

impl<B: Backend> ViT<B> {
    /// Forward on ALL patches: [B, C, H, W] → [B, N, E]
    pub fn forward_all(&self, images: Tensor<B, 4>) -> Tensor<B, 3> {
        let batch = images.dims()[0];
        let x = self.patch_embed.forward(images);
        let pos = self.pos_embed.val().unsqueeze::<3>(); // [1, N, E]
        let x = x + pos;
        let x = self.transformer.forward(x);
        let x = self.norm.forward(x);
        match &self.proj {
            Some(proj) => proj.forward(x),
            None => x,
        }
    }

    /// Forward on masked subset: [B, C, H, W] → [B, n_keep, E]
    pub fn forward_masked(&self, images: Tensor<B, 4>, patch_indices: &[usize]) -> Tensor<B, 3> {
        let batch = images.dims()[0];
        let n_keep = patch_indices.len();
        let embed_dim = self.embed_dim;

        let x = self.patch_embed.forward(images);
        let pos = self.pos_embed.val().unsqueeze::<3>();
        let x = x + pos;

        // Select only context patches
        let x = select_patches(x, patch_indices, batch, n_keep, embed_dim);

        let x = self.transformer.forward(x);
        let x = self.norm.forward(x);
        match &self.proj {
            Some(proj) => proj.forward(x),
            None => x,
        }
    }

    /// Select target embeddings from full output
    pub fn select_target_embeddings(
        embeddings: Tensor<B, 3>,
        target_indices: &[usize],
    ) -> Tensor<B, 3> {
        let batch = embeddings.dims()[0];
        let n_tgt = target_indices.len();
        let embed_dim = embeddings.dims()[2];
        select_patches(embeddings, target_indices, batch, n_tgt, embed_dim)
    }
}

/// Select specific patch positions from [B, N, E] → [B, n_select, E]
fn select_patches<B: Backend>(
    x: Tensor<B, 3>,
    indices: &[usize],
    batch: usize,
    n_select: usize,
    embed_dim: usize,
) -> Tensor<B, 3> {
    let mut selected = Vec::with_capacity(n_select);
    for &idx in indices {
        let patch = x.clone().slice([0..batch, idx..idx + 1, 0..embed_dim]);
        selected.push(patch);
    }
    Tensor::cat(selected, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    #[test]
    fn test_vit_forward_all() {
        let device = Default::default();
        let vit: ViT<B> = ViTInitConfig {
            vit: ViTConfig::nano(),
            output_dim: None,
        }
        .init(&device);
        let images = Tensor::zeros([2, 3, 32, 32], &device);
        let out = vit.forward_all(images);
        assert_eq!(out.dims(), [2, 16, 64]);
    }

    #[test]
    fn test_vit_forward_masked() {
        let device = Default::default();
        let vit: ViT<B> = ViTInitConfig {
            vit: ViTConfig::nano(),
            output_dim: None,
        }
        .init(&device);
        let images = Tensor::zeros([1, 3, 32, 32], &device);
        let indices: Vec<usize> = (0..12).collect();
        let out = vit.forward_masked(images, &indices);
        assert_eq!(out.dims(), [1, 12, 64]);
    }
}
