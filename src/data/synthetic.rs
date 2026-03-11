/// Synthetic Dataset Generator
///
/// Generates simple synthetic images for CPU-trainable demo:
///   - Colored rectangles
///   - Gradients
///   - Noise patterns
///   - Simple geometric shapes
///
/// No external data download needed. Generate on the fly.
/// Each image is 32×32×3 (CIFAR-10 compatible dimensions).

use rand::Rng;
use rand::rngs::SmallRng;

/// Config for synthetic dataset generation
#[derive(Debug, Clone)]
pub struct SyntheticConfig {
    pub num_samples: usize,
    pub image_size: usize,
    pub channels: usize,
    pub seed: u64,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        SyntheticConfig {
            num_samples: 1000,
            image_size: 32,
            channels: 3,
            seed: 42,
        }
    }
}

/// A synthetic image as flat Vec<f32>
/// Values in [0, 1], shape: [channels, height, width] flattened
#[derive(Debug, Clone)]
pub struct SyntheticImage {
    pub data: Vec<f32>,        // CHW format, values in [0, 1]
    pub shape: [usize; 3],     // [C, H, W]
    pub label: u8,             // "class" (which generator was used)
}

impl SyntheticImage {
    pub fn channels(&self) -> usize { self.shape[0] }
    pub fn height(&self) -> usize { self.shape[1] }
    pub fn width(&self) -> usize { self.shape[2] }

    /// Get pixel value at (channel, row, col)
    pub fn get(&self, c: usize, r: usize, col: usize) -> f32 {
        let h = self.height();
        let w = self.width();
        self.data[c * h * w + r * w + col]
    }
}

/// Dataset: a collection of synthetic images
pub struct SyntheticDataset {
    pub images: Vec<SyntheticImage>,
    pub config: SyntheticConfig,
}

impl SyntheticDataset {
    /// Generate the dataset
    pub fn generate(config: SyntheticConfig) -> Self {
        use rand::SeedableRng;
        let mut rng = SmallRng::seed_from_u64(config.seed);

        let images = (0..config.num_samples)
            .map(|i| generate_image(&config, i, &mut rng))
            .collect();

        SyntheticDataset { images, config }
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    /// Get a batch of images as flat Vec<f32>
    /// Shape: [batch_size, channels, height, width] flattened
    pub fn get_batch(&self, start: usize, size: usize) -> Vec<f32> {
        let end = (start + size).min(self.images.len());
        let actual_size = end - start;

        let img_size = self.config.channels * self.config.image_size * self.config.image_size;
        let mut batch = Vec::with_capacity(actual_size * img_size);

        for img in &self.images[start..end] {
            batch.extend_from_slice(&img.data);
        }

        batch
    }

    /// Get shuffled batch indices for an epoch
    pub fn epoch_batches(&self, batch_size: usize, rng: &mut impl Rng) -> Vec<Vec<usize>> {
        let mut indices: Vec<usize> = (0..self.images.len()).collect();

        // Fisher-Yates shuffle
        for i in (1..indices.len()).rev() {
            let j = rng.gen_range(0..=i);
            indices.swap(i, j);
        }

        indices
            .chunks(batch_size)
            .map(|chunk| chunk.to_vec())
            .collect()
    }

    /// Get a batch by indices
    pub fn get_batch_by_indices(&self, indices: &[usize]) -> Vec<f32> {
        let img_size = self.config.channels * self.config.image_size * self.config.image_size;
        let mut batch = Vec::with_capacity(indices.len() * img_size);
        for &idx in indices {
            batch.extend_from_slice(&self.images[idx].data);
        }
        batch
    }
}

/// Generate a single synthetic image
fn generate_image(config: &SyntheticConfig, idx: usize, rng: &mut impl Rng) -> SyntheticImage {
    let h = config.image_size;
    let w = config.image_size;
    let c = config.channels;
    let n = c * h * w;

    let generator = idx % 6; // 6 types of synthetic images
    let mut data = vec![0.0f32; n];

    match generator {
        0 => gen_colored_rectangle(&mut data, h, w, c, rng),
        1 => gen_gradient(&mut data, h, w, c, rng),
        2 => gen_noise(&mut data, h, w, c, rng),
        3 => gen_checkerboard(&mut data, h, w, c, rng),
        4 => gen_radial(&mut data, h, w, c, rng),
        5 => gen_striped(&mut data, h, w, c, rng),
        _ => gen_noise(&mut data, h, w, c, rng),
    }

    SyntheticImage {
        data,
        shape: [c, h, w],
        label: generator as u8,
    }
}

fn pixel_idx(c: usize, r: usize, col: usize, h: usize, w: usize) -> usize {
    c * h * w + r * w + col
}

fn set_pixel(data: &mut [f32], c: usize, r: usize, col: usize, h: usize, w: usize, val: f32) {
    data[pixel_idx(c, r, col, h, w)] = val.clamp(0.0, 1.0);
}

/// Solid background with a bright colored rectangle
fn gen_colored_rectangle(data: &mut [f32], h: usize, w: usize, c: usize, rng: &mut impl Rng) {
    // Background color
    let bg: Vec<f32> = (0..c).map(|_| rng.gen::<f32>() * 0.3).collect();
    for ch in 0..c {
        for r in 0..h {
            for col in 0..w {
                set_pixel(data, ch, r, col, h, w, bg[ch]);
            }
        }
    }

    // Rectangle
    let r0 = rng.gen_range(0..h / 2);
    let c0 = rng.gen_range(0..w / 2);
    let rh = rng.gen_range(h / 4..h / 2);
    let rw = rng.gen_range(w / 4..w / 2);
    let color: Vec<f32> = (0..c).map(|_| 0.5 + rng.gen::<f32>() * 0.5).collect();

    for r in r0..(r0 + rh).min(h) {
        for col in c0..(c0 + rw).min(w) {
            for ch in 0..c {
                set_pixel(data, ch, r, col, h, w, color[ch]);
            }
        }
    }
}

/// Linear gradient
fn gen_gradient(data: &mut [f32], h: usize, w: usize, c: usize, rng: &mut impl Rng) {
    let start: Vec<f32> = (0..c).map(|_| rng.gen::<f32>()).collect();
    let end: Vec<f32> = (0..c).map(|_| rng.gen::<f32>()).collect();
    let horizontal = rng.gen_bool(0.5);

    for r in 0..h {
        for col in 0..w {
            let t = if horizontal {
                col as f32 / w as f32
            } else {
                r as f32 / h as f32
            };
            for ch in 0..c {
                let val = start[ch] * (1.0 - t) + end[ch] * t;
                set_pixel(data, ch, r, col, h, w, val);
            }
        }
    }
}

/// Random noise
fn gen_noise(data: &mut [f32], h: usize, w: usize, c: usize, rng: &mut impl Rng) {
    for val in data.iter_mut() {
        *val = rng.gen::<f32>();
    }
}

/// Checkerboard pattern
fn gen_checkerboard(data: &mut [f32], h: usize, w: usize, c: usize, rng: &mut impl Rng) {
    let cell_size = rng.gen_range(2usize..=8);
    let color_a: Vec<f32> = (0..c).map(|_| rng.gen::<f32>()).collect();
    let color_b: Vec<f32> = (0..c).map(|_| rng.gen::<f32>()).collect();

    for r in 0..h {
        for col in 0..w {
            let is_a = ((r / cell_size) + (col / cell_size)) % 2 == 0;
            let color = if is_a { &color_a } else { &color_b };
            for ch in 0..c {
                set_pixel(data, ch, r, col, h, w, color[ch]);
            }
        }
    }
}

/// Radial gradient from center
fn gen_radial(data: &mut [f32], h: usize, w: usize, c: usize, rng: &mut impl Rng) {
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let max_dist = (cx * cx + cy * cy).sqrt();
    let inner: Vec<f32> = (0..c).map(|_| rng.gen::<f32>()).collect();
    let outer: Vec<f32> = (0..c).map(|_| rng.gen::<f32>()).collect();

    for r in 0..h {
        for col in 0..w {
            let dx = col as f32 - cx;
            let dy = r as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let t = (dist / max_dist).min(1.0);
            for ch in 0..c {
                let val = inner[ch] * (1.0 - t) + outer[ch] * t;
                set_pixel(data, ch, r, col, h, w, val);
            }
        }
    }
}

/// Horizontal or vertical stripes
fn gen_striped(data: &mut [f32], h: usize, w: usize, c: usize, rng: &mut impl Rng) {
    let num_stripes = rng.gen_range(2usize..=8);
    let vertical = rng.gen_bool(0.5);
    let colors: Vec<Vec<f32>> = (0..num_stripes)
        .map(|_| (0..c).map(|_| rng.gen::<f32>()).collect())
        .collect();

    for r in 0..h {
        for col in 0..w {
            let stripe = if vertical {
                (col * num_stripes) / w
            } else {
                (r * num_stripes) / h
            };
            let color = &colors[stripe.min(num_stripes - 1)];
            for ch in 0..c {
                set_pixel(data, ch, r, col, h, w, color[ch]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_dataset() {
        let config = SyntheticConfig {
            num_samples: 10,
            image_size: 32,
            channels: 3,
            seed: 1,
        };
        let ds = SyntheticDataset::generate(config);
        assert_eq!(ds.len(), 10);

        for img in &ds.images {
            assert_eq!(img.data.len(), 3 * 32 * 32);
            for &v in &img.data {
                assert!(v >= 0.0 && v <= 1.0, "pixel out of range: {}", v);
            }
        }
    }

    #[test]
    fn test_batch_shape() {
        let config = SyntheticConfig { num_samples: 20, ..Default::default() };
        let ds = SyntheticDataset::generate(config);
        let batch = ds.get_batch(0, 8);
        assert_eq!(batch.len(), 8 * 3 * 32 * 32);
    }
}
