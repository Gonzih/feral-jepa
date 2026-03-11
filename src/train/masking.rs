/// Block Masking Engine
///
/// JEPA uses "block masking": sample rectangular regions of the patch grid.
///
/// For I-JEPA:
///   - 4 target blocks: scale 15-20%, aspect ratio 0.75-1.5
///   - 1 context block: scale 85-100%, minus target positions
///
/// For our nano demo (4×4 = 16 patches):
///   - 1-2 target blocks: 2-4 patches each
///   - Context: remaining patches

use rand::Rng;

/// A mask for one sample
#[derive(Debug, Clone)]
pub struct BlockMask {
    /// Patch indices visible to context encoder
    pub context_indices: Vec<usize>,
    /// Patch indices that are targets (to be predicted)
    pub target_indices: Vec<usize>,
    /// Grid dimensions
    pub grid_h: usize,
    pub grid_w: usize,
}

impl BlockMask {
    pub fn num_context(&self) -> usize {
        self.context_indices.len()
    }

    pub fn num_targets(&self) -> usize {
        self.target_indices.len()
    }
}

#[derive(Debug, Clone)]
pub struct MaskConfig {
    pub grid_h: usize,             // patches along height
    pub grid_w: usize,             // patches along width
    pub num_target_blocks: usize,  // how many target blocks to sample
    pub target_scale_min: f32,     // min fraction of patches for target block
    pub target_scale_max: f32,     // max fraction of patches for target block
    pub target_aspect_min: f32,    // min aspect ratio for target block
    pub target_aspect_max: f32,    // max aspect ratio
    pub min_context_patches: usize, // ensure context has at least this many patches
}

impl MaskConfig {
    /// Nano config for 4×4 = 16 patch grid
    pub fn nano() -> Self {
        MaskConfig {
            grid_h: 4,
            grid_w: 4,
            num_target_blocks: 1,
            target_scale_min: 0.2,
            target_scale_max: 0.4,
            target_aspect_min: 0.75,
            target_aspect_max: 1.5,
            min_context_patches: 8,
        }
    }

    /// Standard config for larger patch grids (e.g., 14×14 from 224×224/16)
    pub fn standard(grid_h: usize, grid_w: usize) -> Self {
        MaskConfig {
            grid_h,
            grid_w,
            num_target_blocks: 4,
            target_scale_min: 0.15,
            target_scale_max: 0.2,
            target_aspect_min: 0.75,
            target_aspect_max: 1.5,
            min_context_patches: (grid_h * grid_w / 4).max(4),
        }
    }

    pub fn total_patches(&self) -> usize {
        self.grid_h * self.grid_w
    }

    /// Convert (row, col) grid position to flat patch index
    pub fn rc_to_idx(&self, row: usize, col: usize) -> usize {
        row * self.grid_w + col
    }
}

/// Sample a block mask for one image
///
/// Returns a BlockMask with non-overlapping context and target sets.
pub fn sample_mask<R: Rng>(config: &MaskConfig, rng: &mut R) -> BlockMask {
    let total = config.total_patches();
    let mut target_set = std::collections::HashSet::new();

    // Sample target blocks
    for _ in 0..config.num_target_blocks {
        let block = sample_block(config, rng);
        for idx in block {
            target_set.insert(idx);
        }
    }

    // Ensure we don't eat all patches
    // If too many targets, trim randomly
    while target_set.len() > total - config.min_context_patches {
        let to_remove = *target_set.iter().next().unwrap();
        target_set.remove(&to_remove);
    }

    // Context = all patches NOT in target
    let target_indices: Vec<usize> = {
        let mut v: Vec<usize> = target_set.into_iter().collect();
        v.sort();
        v
    };

    let target_set_check: std::collections::HashSet<_> = target_indices.iter().cloned().collect();
    let context_indices: Vec<usize> = (0..total)
        .filter(|i| !target_set_check.contains(i))
        .collect();

    BlockMask {
        context_indices,
        target_indices,
        grid_h: config.grid_h,
        grid_w: config.grid_w,
    }
}

/// Sample a single rectangular block
/// Returns flat patch indices in the block
fn sample_block<R: Rng>(config: &MaskConfig, rng: &mut R) -> Vec<usize> {
    let total = config.total_patches() as f32;

    // Sample target scale (fraction of total patches)
    let scale = rng.gen_range(config.target_scale_min..config.target_scale_max);
    let target_area = (total * scale) as usize;

    // Sample aspect ratio
    let aspect = rng.gen_range(config.target_aspect_min..config.target_aspect_max);

    // Compute block height and width from area and aspect ratio
    // area = h * w,  aspect = w/h  =>  h = sqrt(area/aspect), w = sqrt(area*aspect)
    let h = ((target_area as f32 / aspect).sqrt() as usize).max(1);
    let w = ((target_area as f32 * aspect).sqrt() as usize).max(1);

    // Clamp to grid
    let h = h.min(config.grid_h);
    let w = w.min(config.grid_w);

    // Sample random top-left corner
    let row_start = if config.grid_h > h {
        rng.gen_range(0..config.grid_h - h)
    } else {
        0
    };
    let col_start = if config.grid_w > w {
        rng.gen_range(0..config.grid_w - w)
    } else {
        0
    };

    // Enumerate all patches in the block
    let mut patches = Vec::with_capacity(h * w);
    for r in row_start..row_start + h {
        for c in col_start..col_start + w {
            patches.push(config.rc_to_idx(r, c));
        }
    }

    patches
}

/// Sample masks for a whole batch
/// Returns Vec of BlockMask, one per batch element
pub fn sample_batch_masks<R: Rng>(
    config: &MaskConfig,
    batch_size: usize,
    rng: &mut R,
) -> Vec<BlockMask> {
    (0..batch_size)
        .map(|_| sample_mask(config, rng))
        .collect()
}

/// Get a "canonical" mask for the whole batch:
/// all samples use the same mask positions.
/// Simpler for demo, slightly less diverse training signal.
pub fn sample_shared_mask<R: Rng>(config: &MaskConfig, rng: &mut R) -> BlockMask {
    sample_mask(config, rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    #[test]
    fn test_mask_basic() {
        let mut rng = SmallRng::seed_from_u64(42);
        let config = MaskConfig::nano();
        let mask = sample_mask(&config, &mut rng);

        let total = config.total_patches();
        assert_eq!(
            mask.context_indices.len() + mask.target_indices.len(),
            total,
            "context + target should cover all patches"
        );

        // No overlap
        let ctx_set: std::collections::HashSet<_> = mask.context_indices.iter().collect();
        for tgt in &mask.target_indices {
            assert!(!ctx_set.contains(tgt), "target index in context!");
        }
    }

    #[test]
    fn test_mask_min_context() {
        let mut rng = SmallRng::seed_from_u64(99);
        let config = MaskConfig::nano();
        for _ in 0..100 {
            let mask = sample_mask(&config, &mut rng);
            assert!(
                mask.context_indices.len() >= config.min_context_patches,
                "context too small: {} < {}",
                mask.context_indices.len(),
                config.min_context_patches
            );
        }
    }

    #[test]
    fn test_mask_indices_sorted() {
        let mut rng = SmallRng::seed_from_u64(7);
        let config = MaskConfig::nano();
        let mask = sample_mask(&config, &mut rng);

        let mut sorted = mask.context_indices.clone();
        sorted.sort();
        assert_eq!(mask.context_indices, sorted, "context indices not sorted");
    }
}
