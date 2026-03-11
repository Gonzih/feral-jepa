/// Visualization utilities for terminal output
///
/// No image files — pure ASCII art + text output
/// Shows training progress, loss curves, embedding stats

/// Print an ASCII loss curve
pub fn print_loss_curve(losses: &[f32]) {
    if losses.is_empty() {
        return;
    }

    let width = 60usize;
    let height = 15usize;

    let min_loss = losses.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_loss = losses.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let range = (max_loss - min_loss).max(1e-8);

    println!("\n┌─ Training Loss ─────────────────────────────────────────┐");
    println!("│ max: {:.6}                                            │", max_loss);

    // Build the chart row by row (top to bottom)
    for row in (0..height).rev() {
        let threshold = min_loss + (row as f32 / (height - 1) as f32) * range;

        print!("│ ");
        for col in 0..width {
            let loss_idx = (col * losses.len()) / width;
            let loss_idx = loss_idx.min(losses.len() - 1);
            let loss = losses[loss_idx];

            if loss >= threshold - range / (height as f32 * 2.0) {
                print!("█");
            } else {
                print!(" ");
            }
        }
        println!(" │");
    }

    println!("│ min: {:.6}                                            │", min_loss);
    println!("│ epochs: {}→{}                                         │",
             1, losses.len());
    println!("└──────────────────────────────────────────────────────────┘");
}

/// Print embedding statistics
pub fn print_embedding_stats(embeddings: &[f32], label: &str) {
    if embeddings.is_empty() {
        return;
    }

    let n = embeddings.len() as f32;
    let mean = embeddings.iter().sum::<f32>() / n;
    let variance = embeddings.iter()
        .map(|x| (x - mean).powi(2))
        .sum::<f32>() / n;
    let std = variance.sqrt();
    let min = embeddings.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = embeddings.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    println!("\n┌─ Embedding Stats: {} ─", label);
    println!("│  mean:  {:+.6}", mean);
    println!("│  std:   {:.6}", std);
    println!("│  min:   {:+.6}", min);
    println!("│  max:   {:+.6}", max);
    println!("│  n:     {}", embeddings.len());
    println!("└────────────────────────────────────");
}

/// Print a 2D heatmap of similarity scores (ASCII art)
/// values: [rows × cols] flattened, values in [0, 1]
pub fn print_heatmap(values: &[f32], rows: usize, cols: usize, label: &str) {
    let chars = [' ', '░', '▒', '▓', '█'];

    println!("\n{}", label);
    println!("┌{}┐", "─".repeat(cols * 2));
    for r in 0..rows {
        print!("│");
        for c in 0..cols {
            let v = values[r * cols + c].clamp(0.0, 1.0);
            let idx = (v * (chars.len() - 1) as f32) as usize;
            let ch = chars[idx.min(chars.len() - 1)];
            print!("{}{}", ch, ch);
        }
        println!("│");
    }
    println!("└{}┘", "─".repeat(cols * 2));
}

/// Print mask visualization for a 4×4 grid
pub fn print_mask_grid(context: &[usize], target: &[usize], grid_h: usize, grid_w: usize) {
    let total = grid_h * grid_w;
    let ctx_set: std::collections::HashSet<_> = context.iter().cloned().collect();
    let tgt_set: std::collections::HashSet<_> = target.iter().cloned().collect();

    println!("\nMask layout (C=context, T=target, .=unused):");
    println!("┌{}┐", "──".repeat(grid_w));
    for r in 0..grid_h {
        print!("│");
        for c in 0..grid_w {
            let idx = r * grid_w + c;
            if ctx_set.contains(&idx) {
                print!("C ");
            } else if tgt_set.contains(&idx) {
                print!("T ");
            } else {
                print!(". ");
            }
        }
        println!("│");
    }
    println!("└{}┘", "──".repeat(grid_w));
    println!("  Context: {} patches, Target: {} patches", context.len(), target.len());
}

/// Print the feral banner
pub fn print_banner() {
    println!(r#"
    ╔═══════════════════════════════════════════════════════╗
    ║                                                       ║
    ║    ██████ ███████ ██████   █████  ██                  ║
    ║    ██      ██     ██   ██ ██   ██ ██                  ║
    ║    █████   █████  ██████  ███████ ██                  ║
    ║    ██      ██     ██   ██ ██   ██ ██                  ║
    ║    ██      ███████ ██   ██ ██   ██ ███████            ║
    ║                                                       ║
    ║    JEPA: Joint Embedding Predictive Architecture      ║
    ║    CPU-trainable self-supervised vision learning      ║
    ║                                                       ║
    ║    Predict the future in latent space.                ║
    ║    No pixels. No labels. No contrastive pairs.        ║
    ║    Pure structure, emerging from prediction.          ║
    ║                                                       ║
    ╚═══════════════════════════════════════════════════════╝
"#);
}

/// Print training config summary
pub fn print_config_summary(jepa: &crate::model::JepaConfig, train: &crate::train::TrainConfig) {
    let enc = &jepa.encoder_config;
    let n_patches = enc.num_patches();
    let grid = (n_patches as f64).sqrt() as usize;

    println!("\n┌─ Configuration ─────────────────────────────┐");
    println!("│  Image: {}×{}×{}                              │",
             enc.image_size, enc.image_size, enc.channels);
    println!("│  Patches: {}×{} = {} (patch_size={})          │",
             grid, grid, n_patches, enc.patch_size);
    println!("│  Encoder: dim={}, depth={}, heads={}          │",
             enc.embed_dim, enc.depth, enc.num_heads);
    println!("│  Predictor: dim={}, depth={}                  │",
             jepa.predictor_embed_dim, jepa.predictor_depth);
    println!("│  EMA tau: {:.4} → {:.4}                       │",
             jepa.ema_tau, jepa.ema_tau_end);
    println!("│  Training: {}ep, bs={}, lr={:.0e}             │",
             train.epochs, train.batch_size, train.learning_rate);
    println!("│  Samples: {}                                  │", train.num_samples);
    println!("└─────────────────────────────────────────────┘");
}

/// Simple progress bar string
pub fn progress_bar(current: usize, total: usize, width: usize) -> String {
    let filled = (current * width) / total.max(1);
    let empty = width - filled;
    format!("[{}{}] {}/{}", "█".repeat(filled), "░".repeat(empty), current, total)
}
