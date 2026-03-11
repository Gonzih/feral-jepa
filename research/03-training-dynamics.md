# Training Dynamics and Why JEPA Doesn't Collapse

## The Collapse Problem

All self-supervised methods face **representation collapse**: the model learns to output the same embedding for every input. This trivially minimizes any similarity-based loss.

Example: If `f(x) = constant` for all x, then `similarity(f(x), f(y)) = 1.0` always.

## Solutions by Method

### Contrastive (SimCLR/MoCo)
Push augmented views of same image together, push different images apart.
- Pro: Works well
- Con: Needs large batches, careful negative mining, sensitive to augmentation choices

### BYOL / SimSiam
No negatives, but uses stop-gradient and predictor asymmetry.
- Pro: Simpler
- Con: Tricky to tune, collapses if not careful

### MAE
Reconstruct pixels. Collapse impossible because you can't reconstruct diverse images with constant embedding.
- Pro: Can't collapse
- Con: Pixel-space target is noisy, semantically poor

### JEPA
Predict latent embeddings of target encoder.
- Pro: Can't collapse because EMA target != context encoder exactly
- Con: Need to understand WHY it can't collapse...

## Why JEPA Doesn't Collapse: The Math

Let's say collapse happens: `context_encoder(x) = c` (constant for all x)

Then:
- `predictor(c, target_positions) = p` (also constant, since input is constant)
- `target_encoder(x) = t(x)` (different for each x, because EMA ≠ context_encoder)

So `MSE(p, t(x))` is minimized by making `p ≈ E[t(x)]` (mean of target embeddings).

But this doesn't minimize the loss for all x! The loss is high when `t(x) ≠ E[t(x)]`.

The only way to minimize loss is to predict `t(x)` correctly for each x, which requires the context encoder to produce informative (non-constant) embeddings.

**Key insight**: The EMA target encoder produces varied outputs (it's a weighted average of the trained encoder, not constant), so the predictor must produce varied outputs, which forces the context encoder to produce varied inputs.

## EMA Dynamics

```
τ = 0.996  (start)

After 1 step:
  θ̄ = 0.996·θ̄_init + 0.004·θ

After 1000 steps:
  θ̄ ≈ 0.996^1000 · θ̄_init + (1 - 0.996^1000) · running_avg(θ)
     ≈ 0.018 · θ̄_init + 0.982 · recent_θ

So after ~1000 steps, target encoder ≈ EMA of recent student checkpoints.
```

The target encoder is approximately a "smoothed history" of the student. It can't collapse to the same thing as the student because the student just changed.

## Loss Behavior During Training

### Good training signal:
```
Epoch 1:   loss ≈ high (random init, predictions garbage)
Epoch 5:   loss ↓ (encoder learning structure)
Epoch 20:  loss ↓↓ (predictor learning positional reasoning)
Epoch 50:  loss stabilizes (representations converging)
Epoch 100: loss at baseline, embeddings useful
```

### Signs of trouble:
- Loss stuck at initialization value → masking too hard or lr too low
- Loss → 0 immediately → masking too easy (context includes target)
- NaN loss → lr too high or no gradient clipping

## Gradient Flow

```
loss.backward():
  - Flows through: predictor → context_encoder
  - BLOCKED at: target_encoder (stop_gradient)

optimizer.step():
  - Updates: context_encoder params, predictor params
  - DOES NOT UPDATE: target_encoder params

update_ema():
  - Updates: target_encoder params (EMA formula)
  - DOES NOT: compute gradients
```

This asymmetry is the core mechanism.

## Hyperparameter Sensitivity

### EMA tau (τ)
- Too low (e.g., 0.9): target chases student too fast → similar to no-EMA → can collapse
- Too high (e.g., 0.9999): target barely moves → effectively fixed targets → good stability but slow learning
- Sweet spot: 0.996 → 0.999 schedule

### Learning Rate
- Too high: oscillating loss, potential NaN
- Too low: slow convergence, but stable
- AdamW with lr=1e-4 to 1e-3 works for nano model

### Mask Ratio
- Context too small: not enough info to predict anything
- Context too large: trivially predicts by nearby patch interpolation
- Target too small: no real semantic structure to learn
- Target too large: task too hard, slow learning

For 16-patch grid: target=4 patches, context=12 patches works well.

## What The Embeddings Represent

After training, the context encoder embeddings should capture:
1. **Texture** (early layers)
2. **Local structure** (mid layers)
3. **Semantic content** (late layers)

Test: cluster embeddings of CIFAR-10 test images. JEPA-trained encoder should produce clusters that align with class labels (even though no labels were used in training!).

This is the proof of concept: unsupervised semantic structure emerges from the prediction task.

## CPU Training Expectations (JEPA-Nano)

```
Model: ~1.1M params
Data: CIFAR-10 or synthetic 32×32 images
Batch: 32
Hardware: Modern CPU (M1/M2/Intel Core i7+)

Expected timing:
  - Forward pass: ~10ms/batch
  - Backward pass: ~20ms/batch
  - EMA update: ~1ms/batch
  - Total: ~31ms/batch

At 1562 batches/epoch (50K/32):
  ~48 seconds/epoch

Meaningful training: 50-100 epochs
Total wall time: ~40-80 minutes on CPU

Shorter demo: 1000 synthetic samples, 10 epochs → ~1 minute
```
