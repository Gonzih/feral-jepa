/// Image batch utilities
///
/// Convert raw f32 vectors into burn Tensors for training.

use burn::prelude::*;

/// A batch of images as a burn Tensor
pub struct ImageBatch;

impl ImageBatch {
    /// Convert flat Vec<f32> (NCHW) to Tensor<B, 4>
    pub fn from_vec<B: Backend>(
        data: Vec<f32>,
        batch_size: usize,
        channels: usize,
        height: usize,
        width: usize,
        device: &B::Device,
    ) -> Tensor<B, 4> {
        let tensor_data = burn::tensor::TensorData::new(data, [batch_size, channels, height, width]);
        Tensor::from_data(tensor_data, device)
    }

    /// Normalize to zero mean, unit variance (per-channel over batch)
    /// Simple: (x - 0.5) / 0.5 since synthetic data is in [0, 1]
    pub fn normalize<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
        let [b, c, h, w] = x.dims();
        let half = Tensor::full([b, c, h, w], 0.5_f32, &x.device());
        (x - half.clone()) / half
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    #[test]
    fn test_from_vec() {
        let device = Default::default();
        let data = vec![0.5f32; 2 * 3 * 32 * 32];
        let t: Tensor<B, 4> = ImageBatch::from_vec(data, 2, 3, 32, 32, &device);
        assert_eq!(t.dims(), [2, 3, 32, 32]);
    }

    #[test]
    fn test_normalize() {
        let device = Default::default();
        let data = vec![1.0f32; 1 * 3 * 4 * 4];
        let t: Tensor<B, 4> = ImageBatch::from_vec(data, 1, 3, 4, 4, &device);
        let normalized = ImageBatch::normalize(t);
        let vals: Vec<f32> = normalized.into_data().to_vec().unwrap();
        // (1.0 - 0.5) / 0.5 = 1.0
        for v in &vals {
            assert!((v - 1.0).abs() < 1e-5, "expected 1.0, got {}", v);
        }
    }
}
