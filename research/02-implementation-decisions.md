# Implementation Decisions: Feral JEPA in Rust

## Goal

Trainable on CPU. Demoable. Shows the actual mechanism. No PyTorch dependency.

## Framework Choice: `burn`

After evaluating:

- **tch-rs** (PyTorch bindings): requires libtorch (~500MB), C++ under the hood, annoying linking
- **candle** (HuggingFace): lightweight, Rust-native, good for inference
- **burn** (Tracel AI): full training framework, multiple backends, autodiff built in
- **Pure ndarray**: no autodiff, would need manual backprop (too much work)

**Chosen: `burn` with `NdArray` backend**

Reasons:
- Pure Rust, no C++ deps
- CPU-native NdArray backend works everywhere
- Built-in autodiff
- Reasonable transformer support
- Can switch to WGPU (GPU) backend with one line change

## Architecture Decisions for CPU-Trainability

### Model Scale: JEPA-Nano

```
patch_size: 8          (not 16 - smaller patches = more tokens but faster per-token)
image_size: 32         (CIFAR-10 size! natural fit)
embed_dim: 64          (vs 768 for ViT-L)
encoder_depth: 4       (vs 12)
encoder_heads: 4
predictor_depth: 2
predictor_embed_dim: 32

Parameters:
  encoder: ~500K
  target encoder: ~500K (same arch, separate weights)
  predictor: ~100K
  total: ~1.1M params

Memory @ batch=32: ~50MB
Training time: ~1-2 min/epoch on modern CPU
```

### Why CIFAR-10 / Synthetic Data

- 32×32 images → 4×4 = 16 patches (tiny! fast!)
- 50K training images, well-known benchmark
- No downloading huge datasets
- Easy to visualize

For demo: also generate synthetic data (colored shapes, gradients) that takes ~100ms to generate.

### Masking for 4×4 Grid

With 16 total patches:
```
Target: 1-2 blocks of ~2-4 patches each
Context: remaining patches minus targets

Example:
  16 patches in 4×4 grid
  Target block: 2×2 = 4 patches (25% of image)
  Context: 12 patches
```

Simplified from I-JEPA's 196-patch setting but same mechanism.

## Data Flow

```
batch: [B, C, H, W]  = [32, 3, 32, 32]

patchify:
  [B, N, embed_dim] where N = (H/patch_size)² = 16

masking:
  context_patches: [B, N_ctx, embed_dim]  (N_ctx ≈ 12)
  target_positions: [B, N_tgt]            (N_tgt ≈ 4)

context_encoder:
  input:  [B, N_ctx, embed_dim]
  output: [B, N_ctx, embed_dim]

predictor:
  input:  [B, N_ctx + N_tgt, embed_dim]  (context + mask tokens)
  output: [B, N_tgt, embed_dim]          (predictions at target positions)

target_encoder (no grad):
  input:  [B, N, embed_dim]              (ALL patches)
  output: [B, N, embed_dim]
  select: [B, N_tgt, embed_dim]          (only target positions)

loss:
  MSE(predictor_output, target_encoder_selected)
  scalar
```

## Module Structure

```
src/
├── main.rs              - CLI entry point
├── lib.rs               - re-exports
├── model/
│   ├── mod.rs
│   ├── patch_embed.rs   - patch embedding layer
│   ├── attention.rs     - multi-head self-attention
│   ├── transformer.rs   - transformer block + stack
│   ├── vit.rs           - Vision Transformer
│   └── jepa.rs          - JEPA model (encoder + target + predictor + EMA)
├── data/
│   ├── mod.rs
│   ├── synthetic.rs     - synthetic dataset generator
│   └── cifar.rs         - CIFAR-10 loader (optional)
├── train/
│   ├── mod.rs
│   ├── masking.rs       - block masking engine
│   ├── loss.rs          - MSE loss in latent space
│   └── trainer.rs       - training loop
└── demo/
    ├── mod.rs
    └── visualize.rs     - print embeddings, loss curves, ASCII art
```

## Key Implementation Notes

### Transformer Block
```
x → LayerNorm → MultiHeadAttention → + residual
  → LayerNorm → MLP(expand 4x → GELU → contract) → + residual
```

### Multi-Head Attention
```
Q, K, V = linear projections of x
scores = QKᵀ / sqrt(d_k)
attn = softmax(scores)
out = attn · V
```

For CPU: no flash attention, just naive matmul. Fine for small models.

### EMA Update
```rust
// In training loop, after each optimizer step:
for (target_p, ctx_p) in target.params().zip(ctx.params()) {
    target_p = tau * target_p + (1 - tau) * ctx_p;
}
```

Must be done in no-grad context (or just detached tensor ops).

### Masking Implementation
```rust
struct Mask {
    context_indices: Vec<usize>,   // which patches are visible to context encoder
    target_indices: Vec<usize>,    // which patches are target
}

fn sample_block_mask(n_patches: usize, grid_h: usize, grid_w: usize) -> Mask {
    // 1. Sample target block top-left corner and size
    // 2. Enumerate target patches
    // 3. Context = all patches MINUS target patches
    // 4. Return Mask struct
}
```

## Training Loop

```
for epoch in 0..epochs {
    for batch in dataloader {
        // 1. Sample mask
        let mask = sample_mask(batch.shape());

        // 2. Context encoder forward (with grad)
        let ctx_emb = context_encoder.forward(batch, mask.context_indices);

        // 3. Predictor forward (with grad)
        let predicted = predictor.forward(ctx_emb, mask.target_indices);

        // 4. Target encoder forward (NO grad)
        let target_emb = no_grad(|| {
            target_encoder.forward(batch, ALL)
                .select(mask.target_indices)
        });

        // 5. Loss
        let loss = mse(predicted, target_emb);

        // 6. Backward
        loss.backward();
        optimizer.step();
        optimizer.zero_grad();

        // 7. EMA update
        update_ema(&mut target_encoder, &context_encoder, tau);
    }
    println!("epoch {}: loss = {}", epoch, epoch_loss);
}
```

## Demo Output

The demo will show:
1. Training loss curve (ASCII)
2. Embedding space visualization (PCA-reduced to 2D, ASCII scatter)
3. Patch prediction "similarity" heatmap (ASCII)

No image output needed - pure terminal demo.
