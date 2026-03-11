/// Patch Embedding Layer
///
/// Splits an image into non-overlapping patches, then linearly projects
/// each patch to the embedding dimension.
///
/// For a 32×32 image with patch_size=8:
///   Grid: 4×4 = 16 patches
///   Each patch: 8×8×3 = 192 values → projected to embed_dim
///
/// This is equivalent to a stride=patch_size convolution but implemented
/// as unfold + linear for clarity.

use burn::prelude::*;
use burn::nn::{Linear, LinearConfig};

#[derive(Config, Debug)]
pub struct PatchEmbedConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub channels: usize,
    pub embed_dim: usize,
}

impl PatchEmbedConfig {
    pub fn num_patches(&self) -> usize {
        let h = self.image_size / self.patch_size;
        let w = self.image_size / self.patch_size;
        h * w
    }

    pub fn patch_dim(&self) -> usize {
        self.patch_size * self.patch_size * self.channels
    }
}

#[derive(Module, Debug)]
pub struct PatchEmbed<B: Backend> {
    pub projection: Linear<B>,
    pub patch_size: usize,
    pub image_size: usize,
    pub num_patches: usize,
    pub channels: usize,
}

impl PatchEmbedConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> PatchEmbed<B> {
        let projection = LinearConfig::new(self.patch_dim(), self.embed_dim)
            .with_bias(true)
            .init(device);

        PatchEmbed {
            projection,
            patch_size: self.patch_size,
            image_size: self.image_size,
            num_patches: self.num_patches(),
            channels: self.channels,
        }
    }
}

impl<B: Backend> PatchEmbed<B> {
    /// Forward pass
    ///
    /// Input:  [batch, channels, height, width]
    /// Output: [batch, num_patches, embed_dim]
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 3> {
        let [batch, _channels, _height, _width] = x.dims();
        let ps = self.patch_size;
        let grid = self.image_size / ps;
        let n = self.num_patches;

        // Unfold image into patches: [batch, channels, grid_h, patch_h, grid_w, patch_w]
        // Then reshape to [batch, num_patches, patch_dim]
        //
        // burn doesn't have unfold, so we do it manually with slice + reshape

        // Reshape to extract patches
        // [B, C, H, W] -> [B, C, grid_h, ps, grid_w, ps]
        let x = x.reshape([batch, self.channels, grid, ps, grid, ps]);

        // Permute: [B, grid_h, grid_w, C, ps, ps]
        // burn Tensor permute takes dims in order
        let x = x.permute([0, 2, 4, 1, 3, 5]);

        // Reshape to [B, num_patches, patch_dim]
        let patch_dim = self.channels * ps * ps;
        let x = x.reshape([batch, n, patch_dim]);

        // Project: [B, num_patches, embed_dim]
        self.projection.forward(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    #[test]
    fn test_patch_embed_shape() {
        let device = Default::default();
        let config = PatchEmbedConfig {
            image_size: 32,
            patch_size: 8,
            channels: 3,
            embed_dim: 64,
        };
        let model: PatchEmbed<TestBackend> = config.init(&device);

        // [1, 3, 32, 32]
        let x = Tensor::zeros([1, 3, 32, 32], &device);
        let out = model.forward(x);

        // Should be [1, 16, 64]
        assert_eq!(out.dims(), [1, 16, 64]);
    }
}
