# JEPA Architecture: Deep Dive

## What Is JEPA?

Joint Embedding Predictive Architecture (JEPA) is a self-supervised learning framework proposed by Yann LeCun and team at Meta AI. The key insight: **predict in latent space, not pixel space**.

Instead of reconstructing masked pixels (like MAE), JEPA predicts the *abstract representations* of masked regions. This is more semantically meaningful and computationally efficient.

Paper: [I-JEPA (CVPR 2023)](https://arxiv.org/abs/2301.08243)

## The Three Components

```
Input Image
     │
     ▼
┌────────────────────────────────────┐
│     MASKING ENGINE                 │
│  sample target blocks + context    │
└──────────┬─────────────────────────┘
           │
    ┌──────┴───────┐
    │              │
    ▼              ▼
[CONTEXT]      [FULL IMAGE]
    │              │
    ▼              ▼
┌───────┐    ┌───────────┐
│Context│    │  Target   │
│Encoder│    │  Encoder  │  ← EMA-updated (no gradients!)
│  (θ)  │    │  (θ̄)      │
└───┬───┘    └─────┬─────┘
    │              │
    ▼              ▼
context_emb    target_emb (GROUND TRUTH)
    │
    ▼
┌───────────┐
│ Predictor │ ← takes context_emb + positional mask tokens
│   (φ)     │
└─────┬─────┘
      │
      ▼
predicted_emb
      │
      ▼
LOSS = MSE(predicted_emb, target_emb)  ← in LATENT space!
```

## Context Encoder

- Vision Transformer (ViT) processing ONLY visible patches
- **Receives gradients** (student network)
- Input: visible patches after masking
- Output: embeddings for visible patches

Architecture:
```
patches → patch_embed(linear) → + pos_embed → N × transformer_block → context_embeddings
```

## Target Encoder

- Same ViT architecture as context encoder
- **NO gradient updates** (zero_grad always)
- Weight update: `θ̄ ← τ·θ̄ + (1-τ)·θ`
- τ starts ~0.996, increases toward 1.0
- This creates stable but slowly-moving targets

**Why EMA prevents collapse:**
- If target is static, model collapses to constant output
- If target = student (no momentum), training oscillates
- EMA = slow-moving average = stable but not trivially copyable

## Predictor

- **Lightweight** transformer (narrower/shallower than encoders)
- Input: context embeddings + learnable mask tokens at target positions
- Output: predicted embeddings at target positions

The mask token trick:
```
mask_token[i] = learnable_vector + positional_embedding[target_patch_i]
```

This gives the predictor positional information about WHERE to predict, without giving it the content.

## Masking Strategy (I-JEPA)

```
Image: 14×14 = 196 patches (for 224×224 with patch_size=16)

Target blocks: 4 blocks
  - Scale: 15-20% of image (≈30-40 patches each)
  - Aspect ratio: 0.75 to 1.5

Context block: 1 block
  - Scale: 85-100% of image
  - Aspect ratio: 1.0
  - Minus target block positions (can't be in both)
```

**Why block masking?**
- Large contiguous blocks = semantic regions (faces, objects)
- Random patch masking = trivially inpaintable by local stats
- Block masking forces real understanding

## Loss Function

```
L = (1/M) Σᵢ ||ŝᵢ - sᵢ||²

where:
  ŝᵢ = predictor output for target patch i
  sᵢ = target encoder output for patch i
  M  = number of target patches
```

Simple MSE in embedding space. No contrastive negatives, no reconstruction.

## EMA Update Schedule

```
τ(t) = 1 - (1 - τ_start) · (cos(π·t/T) + 1) / 2

where:
  τ_start = 0.996
  t = current epoch
  T = total epochs
```

Starts at 0.996, slowly increases toward 1.0 over training.

## Comparison

| Method | Prediction Target | Loss Space | Negatives? | Augmentation |
|--------|------------------|------------|------------|--------------|
| SimCLR | Other augmented view | Embedding | YES (many) | Heavy |
| MoCo | Momentum encoder output | Embedding | YES | Moderate |
| MAE | Masked pixels | Pixel | No | Minimal |
| **JEPA** | **Momentum encoder embedding** | **Embedding** | **No** | **None** |

JEPA is the cleanest: no augmentation needed, no negatives, latent prediction only.

## Why It Works

1. **No augmentation bias**: JEPA doesn't need to know what's "invariant"
2. **Semantic targets**: Embedding space filters out pixel noise
3. **Structured masking**: Forces semantic reasoning, not interpolation
4. **Collapse prevention**: EMA target never equals context encoder exactly
