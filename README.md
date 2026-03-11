# Feral JEPA

**CPU-trainable Joint Embedding Predictive Architecture in Rust**

No pixels predicted. No labels. No contrastive pairs.
Pure structure, emerging from prediction in latent space.

```
cargo run -- train --demo     # run the demo (~30 seconds on CPU)
cargo run -- mask-demo        # visualize the block masking
cargo run -- info             # architecture details
cargo run -- sanity           # quick forward pass checks
```

## What Is JEPA?

JEPA (Joint Embedding Predictive Architecture) is a self-supervised learning framework by Meta AI / Yann LeCun.

The key insight: **predict representations, not pixels**.

Instead of reconstructing masked pixels (like MAE), the predictor learns to output the *abstract embeddings* that the target encoder would produce at masked positions. This is more semantically meaningful and computationally cheaper.

```
Input Image
    ↓
Block Masking (sample target region T, context region C)
    ↓                   ↓
Context Encoder (θ)    Target Encoder (θ̄)  ← EMA-updated, no grad
processes C patches    processes ALL patches
    ↓                   ↓
context_embeddings     target_embeddings (ground truth)
    ↓
Predictor (φ) ← takes context_emb + positional mask tokens
    ↓
predicted_embeddings

Loss = MSE(predicted, target) in embedding space
```

## Architecture: JEPA-Nano

Designed to train on CPU. Demoable in minutes.

| Component | Config |
|-----------|--------|
| Image size | 32×32 (CIFAR-10 compatible) |
| Patch size | 8×8 → 4×4 = **16 patches** |
| Encoder embed dim | 64 |
| Encoder depth | 4 transformer blocks |
| Encoder heads | 4 |
| Predictor embed dim | 32 |
| Predictor depth | 2 |
| Total params | ~1.1M |

## The Three-Network System

### Context Encoder (Student)
- Processes only **visible** patches (context, not target)
- Receives gradients during backprop
- Learns to produce informative embeddings

### Target Encoder (Teacher)
- Processes **all** patches
- **No gradient updates** — weights updated via EMA only
- Provides ground-truth embedding targets

### Predictor
- Lightweight transformer
- Input: context embeddings + positional mask tokens
- Mask token = learnable vector + positional embedding at target position
- Predicts what the target encoder would output at masked locations

## Why EMA Prevents Collapse

The core mechanism:

```
θ̄_new = τ · θ̄_old + (1 - τ) · θ

τ: 0.996 → 0.9999 (cosine schedule)
```

If the student collapses to constant outputs, the target encoder still produces varied outputs (it's a smoothed history of the student). So the MSE loss stays high — constant predictions can't minimize it.

## Block Masking

```
4×4 patch grid:
┌────────┐
│C C C C │   C = context (visible to encoder)
│C C T C │   T = target (to be predicted)
│C T T C │
│C C C C │
└────────┘
```

Large rectangular blocks force semantic reasoning, not local interpolation.

## Running

```bash
# Quick demo (forward passes, shows mechanism)
cargo run --release -- train --demo

# Visualize masking
cargo run --release -- mask-demo

# Architecture info
cargo run --release -- info

# Run all tests
cargo test
```

## Project Structure

```
src/
├── main.rs              CLI entry point
├── model/
│   ├── patch_embed.rs   Image → patches → embeddings
│   ├── attention.rs     Multi-head self-attention
│   ├── transformer.rs   Transformer block + stack
│   ├── vit.rs           Vision Transformer (ViT)
│   └── jepa.rs          JEPA model (encoder + target + predictor)
├── data/
│   ├── synthetic.rs     Synthetic image generator (no download needed)
│   └── batch.rs         Tensor batch utilities
├── train/
│   ├── masking.rs       Block masking engine
│   ├── loss.rs          MSE/L1/cosine losses in latent space
│   ├── ema.rs           EMA momentum scheduler
│   └── trainer.rs       Training loop
└── demo/
    └── visualize.rs     ASCII loss curves, mask visualizations

research/
├── 01-jepa-architecture.md    Deep dive: how JEPA works
├── 02-implementation-decisions.md  Why these choices
└── 03-training-dynamics.md    Why it doesn't collapse
```

## Research Notes

See `research/` for detailed documentation:

- **[01-jepa-architecture.md](research/01-jepa-architecture.md)**: Complete architecture breakdown, comparison to contrastive and pixel-reconstruction methods
- **[02-implementation-decisions.md](research/02-implementation-decisions.md)**: Why burn, why nano scale, data flow diagrams
- **[03-training-dynamics.md](research/03-training-dynamics.md)**: The math behind collapse prevention, loss behavior, EMA dynamics

## Paper

[Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)
Assran et al., CVPR 2023, Meta AI Research

## Implementation Notes

- Pure Rust with [burn](https://burn.dev) ML framework
- NdArray backend — no CUDA, no libtorch, runs anywhere
- 21/21 unit tests passing
- Full autodiff training: use `burn::backend::Autodiff<NdArray<f32>>` backend
- Current demo shows forward pass mechanism (loss computation without backprop)
- Swap backend for GPU training with `burn::backend::Wgpu` or `burn_cuda::Cuda`
