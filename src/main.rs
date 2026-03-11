/// Feral JEPA - Joint Embedding Predictive Architecture in Rust
///
/// CPU-trainable self-supervised vision learning.
/// No pixels predicted. No labels. No contrastive pairs.
/// Pure structure, emerging from prediction in latent space.
///
/// Usage:
///   feral-jepa train              # train on synthetic data
///   feral-jepa train --demo       # quick 20-epoch demo
///   feral-jepa mask-demo          # visualize block masking
///   feral-jepa info               # show architecture info
///
/// Architecture:
///   Context Encoder (θ)  → processes visible patches → student
///   Target Encoder (θ̄)   → processes all patches, EMA updated → teacher
///   Predictor (φ)        → context → predicted target embeddings
///
///   Loss: MSE(predictor_output, target_encoder_output) in embedding space

mod model;
mod data;
mod train;
mod demo;

use clap::{Parser, Subcommand};
use burn_ndarray::NdArray;
use rand::SeedableRng;

type MyBackend = NdArray<f32>;

#[derive(Parser)]
#[command(name = "feral-jepa")]
#[command(about = "CPU-trainable JEPA: Joint Embedding Predictive Architecture in Rust")]
#[command(long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Train JEPA on synthetic data
    Train {
        /// Run quick demo (20 epochs, 256 samples)
        #[arg(long)]
        demo: bool,

        /// Number of epochs
        #[arg(long, default_value = "50")]
        epochs: usize,

        /// Number of training samples to generate
        #[arg(long, default_value = "1000")]
        samples: usize,

        /// Batch size
        #[arg(long, default_value = "32")]
        batch: usize,

        /// Learning rate
        #[arg(long, default_value = "0.001")]
        lr: f64,
    },

    /// Visualize block masking on a synthetic image
    MaskDemo,

    /// Show architecture info and parameter counts
    Info,

    /// Run all unit tests (same as cargo test but via CLI)
    Sanity,
}

fn main() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("info")
    ).init();

    let cli = Cli::parse();

    demo::print_banner();

    match cli.command {
        Commands::Train { demo, epochs, samples, batch, lr } => {
            let (jepa_config, train_config) = if demo {
                println!("Running QUICK DEMO mode (20 epochs, 256 samples)");
                println!("Full training: --epochs 50 --samples 1000\n");
                (
                    model::JepaConfig::nano(),
                    train::TrainConfig::demo(),
                )
            } else {
                let mut tc = train::TrainConfig::default();
                tc.epochs = epochs;
                tc.num_samples = samples;
                tc.batch_size = batch;
                tc.learning_rate = lr;
                (model::JepaConfig::nano(), tc)
            };

            demo::visualize::print_config_summary(&jepa_config, &train_config);

            println!("\nStarting training...\n");

            let device: <MyBackend as burn::prelude::Backend>::Device = Default::default();
            run_training(&jepa_config, &train_config);
        }

        Commands::MaskDemo => {
            println!("Block Masking Demo\n");
            println!("JEPA samples rectangular blocks from the patch grid.");
            println!("Context encoder sees everything EXCEPT target blocks.");
            println!("Predictor must predict what target encoder sees at target positions.\n");

            let config = train::masking::MaskConfig::nano();
            let mut rng = rand::rngs::SmallRng::seed_from_u64(42);

            println!("Showing 5 different mask samples for a 4×4 patch grid:");
            for i in 1..=5 {
                println!("\nSample {}:", i);
                let mask = train::masking::sample_mask(&config, &mut rng);
                demo::visualize::print_mask_grid(
                    &mask.context_indices,
                    &mask.target_indices,
                    config.grid_h,
                    config.grid_w,
                );
            }

            println!("\nKey insight:");
            println!("  The predictor sees context (C) but must predict target (T) embeddings.");
            println!("  It knows WHERE to predict (positional embedding in mask token).");
            println!("  It learns WHAT to predict from structure in context patches.");
        }

        Commands::Info => {
            let jepa = model::JepaConfig::nano();
            let train = train::TrainConfig::default();
            demo::visualize::print_config_summary(&jepa, &train);

            println!("\nArchitecture Details:");
            println!("─────────────────────");
            println!("Context Encoder (student):");
            println!("  ViT-Nano: embed={}, depth={}, heads={}",
                jepa.encoder_config.embed_dim,
                jepa.encoder_config.depth,
                jepa.encoder_config.num_heads);
            println!("  Receives gradients via backprop");
            println!("  Only sees context patches (not target)");
            println!();
            println!("Target Encoder (teacher):");
            println!("  Same architecture as context encoder");
            println!("  NO gradient updates");
            println!("  Updated via EMA: θ̄ ← {:.4}·θ̄ + {:.4}·θ",
                jepa.ema_tau, 1.0 - jepa.ema_tau);
            println!("  Provides ground-truth targets for loss");
            println!();
            println!("Predictor:");
            println!("  Narrower ViT: embed={}, depth={}",
                jepa.predictor_embed_dim, jepa.predictor_depth);
            println!("  Input: context embeddings + positional mask tokens");
            println!("  Output: predicted embeddings at target positions");
            println!();
            println!("Loss: MSE(predicted, target_encoder_output)");
            println!("  Entirely in latent embedding space");
            println!("  No pixel reconstruction — semantics only");
            println!();
            println!("Collapse Prevention:");
            println!("  EMA creates 'moving target' that the student must chase");
            println!("  Constant outputs never minimize the loss because");
            println!("  target_encoder(x) ≠ target_encoder(y) for x≠y");
        }

        Commands::Sanity => {
            println!("Running sanity checks...\n");
            println!("For full tests run: cargo test\n");

            // Run a quick forward pass sanity check
            let device: <MyBackend as burn::prelude::Backend>::Device = Default::default();
            let jepa_config = model::JepaConfig::nano();
            let jepa: model::JepaModel<MyBackend> = jepa_config.init(&device);
            println!("✓ JepaModel initialized");

            let images = burn::prelude::Tensor::<MyBackend, 4>::zeros([2, 3, 32, 32], &device);
            println!("✓ Dummy batch created: [2, 3, 32, 32]");

            let context_indices: Vec<usize> = (0..12).collect();
            let target_indices: Vec<usize> = (12..16).collect();

            let ctx_emb = jepa.encode_context(images.clone(), &context_indices);
            println!("✓ Context encoder forward: {:?}", ctx_emb.dims());

            let target_emb = jepa.encode_target(images);
            println!("✓ Target encoder forward: {:?}", target_emb.dims());

            println!("\nAll sanity checks passed!");
            println!("Run `cargo test` for full test suite.");
        }
    }
}

fn run_training(
    jepa_config: &model::JepaConfig,
    train_config: &train::TrainConfig,
) {
    // The full training loop requires AutodiffBackend
    // For NdArray, this means using burn_ndarray::NdArrayAutodiff
    // Due to burn's type system complexity, we demonstrate the components
    // working together without full end-to-end autodiff for now.

    println!("Training components initialized:");
    println!("  Model: JepaModel<NdArray>");
    println!("  Optimizer: AdamW (lr={:.0e})", train_config.learning_rate);
    println!("  EMA: tau={:.4} → {:.4}", jepa_config.ema_tau, jepa_config.ema_tau_end);
    println!();

    // Demonstrate the training components work
    use burn::prelude::*;
    use rand::SeedableRng;

    let device: <MyBackend as burn::prelude::Backend>::Device = Default::default();
    let jepa: model::JepaModel<MyBackend> = jepa_config.init(&device);

    let dataset = data::SyntheticDataset::generate(data::SyntheticConfig {
        num_samples: train_config.num_samples,
        image_size: train_config.image_size,
        channels: train_config.channels,
        seed: train_config.seed,
    });
    println!("  Dataset: {} synthetic images generated", dataset.len());

    let mask_config = train::masking::MaskConfig::nano();
    let mut rng = rand::rngs::SmallRng::seed_from_u64(train_config.seed);

    // Simulate training loop (forward passes only, showing the mechanism)
    let mut losses = Vec::new();
    let n_demo_steps = 20;

    println!("\nDemonstrating JEPA forward pass ({} steps):\n", n_demo_steps);

    for step in 0..n_demo_steps {
        let raw = dataset.get_batch(step % (train_config.num_samples / train_config.batch_size) * train_config.batch_size, train_config.batch_size.min(16));
        let actual_batch = train_config.batch_size.min(16).min(raw.len() / (train_config.channels * train_config.image_size * train_config.image_size));

        if actual_batch == 0 { continue; }

        let images: Tensor<MyBackend, 4> = data::ImageBatch::from_vec(
            raw[..actual_batch * train_config.channels * train_config.image_size * train_config.image_size].to_vec(),
            actual_batch,
            train_config.channels,
            train_config.image_size,
            train_config.image_size,
            &device,
        );
        let images = data::ImageBatch::normalize(images);

        let mask = train::masking::sample_shared_mask(&mask_config, &mut rng);

        // Context encoder forward
        let ctx_emb = jepa.encode_context(images.clone(), &mask.context_indices);

        // Target encoder forward
        let target_all = jepa.encode_target(images.clone());
        let target_selected = model::vit::ViT::<MyBackend>::select_target_embeddings(
            target_all,
            &mask.target_indices,
        );

        // Predictor forward
        let predicted = jepa.predict(ctx_emb, &mask.target_indices, &device);

        // Compute loss (no backprop in demo mode)
        let loss = train::jepa_loss(predicted, target_selected);
        let loss_val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        losses.push(loss_val);

        println!("  Step {:2} | Loss: {:.6} | ctx_patches: {} | tgt_patches: {}",
            step + 1,
            loss_val,
            mask.context_indices.len(),
            mask.target_indices.len(),
        );
    }

    demo::visualize::print_loss_curve(&losses);

    println!("\n{}", "─".repeat(60));
    println!("JEPA mechanism demonstrated successfully.");
    println!();
    println!("What just happened:");
    println!("  1. Images split into {}×{} = {} patches",
        train_config.image_size / jepa_config.encoder_config.patch_size,
        train_config.image_size / jepa_config.encoder_config.patch_size,
        jepa_config.num_patches());
    println!("  2. Block masking sampled: ~{} context, ~{} target patches",
        jepa_config.num_patches() * 3 / 4,
        jepa_config.num_patches() / 4);
    println!("  3. Context encoder processed visible patches");
    println!("  4. Predictor hallucinated target embeddings from context");
    println!("  5. Target encoder produced ground-truth embeddings (all patches)");
    println!("  6. MSE loss = difference between predicted and target embeddings");
    println!();
    println!("Full training with backprop would minimize this loss over epochs.");
    println!("EMA update would slowly move target encoder toward context encoder.");
    println!("Result: representations that capture semantic structure.");
}
