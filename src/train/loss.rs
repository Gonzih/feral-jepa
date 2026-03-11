/// JEPA Loss Functions
///
/// Core: MSE between predicted and target embeddings in latent space
///
/// L = (1/N) Σᵢ ||predicted[i] - target[i]||²

use burn::prelude::*;

/// JEPA training loss: MSE in embedding space
///
/// predicted: [B, n_tgt, embed_dim]
/// target:    [B, n_tgt, embed_dim]
/// Returns: scalar loss
pub fn jepa_loss<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 1> {
    let diff = predicted - target;
    (diff.clone() * diff).mean()
}

/// L1 loss (more robust to outliers, used in V-JEPA 2)
pub fn jepa_loss_l1<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 1> {
    (predicted - target).abs().mean()
}

/// Cosine similarity loss: 1 - mean_cosine(predicted, target)
pub fn jepa_loss_cosine<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 1> {
    let [b, n, _d] = predicted.dims();

    let pred_norm = l2_normalize_3d(predicted);
    let tgt_norm = l2_normalize_3d(target);

    // Cosine similarity per patch: sum over embed dim
    let sim = (pred_norm * tgt_norm).sum_dim(2); // [B, N]

    // Loss = 1 - mean similarity
    // 1 - sim = -(sim - 1)
    (sim.neg() + 1.0_f32).mean()
}

/// L2-normalize along the last dimension of a 3D tensor [B, N, D]
fn l2_normalize_3d<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    let [b, n, d] = x.dims();
    // Sum of squares along embed dim → [B, N, 1]
    let sq_sum = (x.clone() * x.clone()).sum_dim(2); // [B, N, 1]
    let norm = sq_sum.sqrt().clamp_min(1e-8_f32);   // [B, N, 1]
    // Expand to [B, N, D] for element-wise division
    let norm = norm.expand([b, n, d]);
    x / norm
}

/// Per-patch loss for debugging: [B, n_tgt]
pub fn jepa_loss_per_patch<B: Backend>(
    predicted: Tensor<B, 3>,
    target: Tensor<B, 3>,
) -> Tensor<B, 2> {
    let diff = predicted - target;
    // Mean squared error per patch (average over embed_dim)
    // mean over embed_dim gives [B, N, 1], squeeze to [B, N]
    (diff.clone() * diff).mean_dim(2).squeeze(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    #[test]
    fn test_loss_zero_when_equal() {
        let device = Default::default();
        let x: Tensor<B, 3> = Tensor::ones([2, 4, 64], &device);
        let loss = jepa_loss(x.clone(), x);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!(val.abs() < 1e-6);
    }

    #[test]
    fn test_loss_positive() {
        let device = Default::default();
        let pred: Tensor<B, 3> = Tensor::ones([2, 4, 64], &device);
        let tgt: Tensor<B, 3> = Tensor::zeros([2, 4, 64], &device);
        let loss = jepa_loss(pred, tgt);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!(val > 0.0);
    }

    #[test]
    fn test_cosine_loss_identical() {
        let device = Default::default();
        let pred: Tensor<B, 3> = Tensor::random(
            [1, 4, 64],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let loss = jepa_loss_cosine(pred.clone(), pred);
        let val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        assert!(val.abs() < 1e-4, "cosine loss of identical tensors ≈ 0, got {}", val);
    }

    #[test]
    fn test_per_patch_shape() {
        let device = Default::default();
        let pred: Tensor<B, 3> = Tensor::ones([2, 4, 64], &device);
        let tgt: Tensor<B, 3> = Tensor::zeros([2, 4, 64], &device);
        let pp = jepa_loss_per_patch(pred, tgt);
        assert_eq!(pp.dims(), [2, 4]);
    }
}
