/// JEPA Trainer — simplified for CPU demo
///
/// The full training loop structure. The demo runs forward passes
/// to show the mechanism working. Full autodiff training requires
/// burn's Autodiff<NdArray> backend (shown in train_full).

use burn::prelude::*;
use rand::{SeedableRng, rngs::SmallRng};
use log::info;

use crate::model::{JepaModel, JepaConfig};
use crate::data::{SyntheticDataset, SyntheticConfig, ImageBatch};
use crate::train::{
    masking::{MaskConfig, sample_shared_mask},
    loss::jepa_loss,
    ema::EmaUpdater,
};

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub seed: u64,
    pub log_every: usize,
    pub num_samples: usize,
    pub image_size: usize,
    pub channels: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            epochs: 50,
            batch_size: 32,
            learning_rate: 1e-3,
            weight_decay: 0.04,
            seed: 42,
            log_every: 10,
            num_samples: 1000,
            image_size: 32,
            channels: 3,
        }
    }
}

impl TrainConfig {
    pub fn demo() -> Self {
        TrainConfig {
            epochs: 20,
            batch_size: 16,
            num_samples: 256,
            log_every: 5,
            ..Default::default()
        }
    }
}

/// Main trainer — forward-pass demonstration
pub struct Trainer;

impl Trainer {
    /// Run JEPA demo (forward pass only, shows the mechanism)
    pub fn run_demo<B: Backend>(
        jepa_config: &JepaConfig,
        train_config: &TrainConfig,
        device: &B::Device,
    ) -> Vec<f32> {
        let model: JepaModel<B> = jepa_config.init(device);

        let dataset = SyntheticDataset::generate(SyntheticConfig {
            num_samples: train_config.num_samples,
            image_size: train_config.image_size,
            channels: train_config.channels,
            seed: train_config.seed,
        });
        info!("Dataset: {} synthetic images", dataset.len());

        let mask_config = MaskConfig::nano();
        let mut rng = SmallRng::seed_from_u64(train_config.seed);
        let mut losses = Vec::new();

        let n_steps = train_config.epochs;
        info!("Running {} forward pass steps...", n_steps);

        for step in 0..n_steps {
            let raw = dataset.get_batch(
                (step * train_config.batch_size) % train_config.num_samples,
                train_config.batch_size,
            );
            let actual_batch = raw.len()
                / (train_config.channels * train_config.image_size * train_config.image_size);
            if actual_batch == 0 {
                continue;
            }

            let images: Tensor<B, 4> = ImageBatch::from_vec(
                raw,
                actual_batch,
                train_config.channels,
                train_config.image_size,
                train_config.image_size,
                device,
            );
            let images = ImageBatch::normalize(images);

            let mask = sample_shared_mask(&mask_config, &mut rng);

            // Student path
            let ctx_emb = model.encode_context(images.clone(), &mask.context_indices);

            // Teacher path
            let target_all = model.encode_target(images.clone());
            let target_emb = crate::model::vit::ViT::<B>::select_target_embeddings(
                target_all,
                &mask.target_indices,
            );

            // Predictor
            let predicted = model.predict(ctx_emb, &mask.target_indices, device);

            // Loss
            let loss = jepa_loss(predicted, target_emb);
            let loss_val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
            losses.push(loss_val);

            if step % train_config.log_every == 0 || step == n_steps - 1 {
                info!(
                    "  Step {:3}/{} | Loss: {:.6} | ctx:{} tgt:{}",
                    step + 1,
                    n_steps,
                    loss_val,
                    mask.context_indices.len(),
                    mask.target_indices.len(),
                );
            }
        }

        losses
    }
}
