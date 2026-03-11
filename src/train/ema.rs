/// Exponential Moving Average (EMA) for the target encoder
///
/// Update rule: θ̄ ← τ·θ̄ + (1-τ)·θ
///
/// τ = 0.996 → 0.9999 over training (cosine schedule)
/// Low τ: target tracks student quickly (less stable)
/// High τ: target barely moves (very stable but slow)
///
/// This is the mechanism that prevents collapse in JEPA.

/// EMA momentum scheduler
/// Computes τ for the current training step
#[derive(Debug, Clone)]
pub struct EmaUpdater {
    pub tau_start: f64,
    pub tau_end: f64,
    pub total_steps: usize,
    pub current_step: usize,
}

impl EmaUpdater {
    pub fn new(tau_start: f64, tau_end: f64, total_steps: usize) -> Self {
        EmaUpdater {
            tau_start,
            tau_end,
            total_steps,
            current_step: 0,
        }
    }

    /// Get current tau value
    /// Cosine schedule from tau_start toward tau_end
    pub fn tau(&self) -> f64 {
        let progress = self.current_step as f64 / self.total_steps as f64;
        // Cosine warmup: tau = tau_start + (tau_end - tau_start) * (1 - cos(pi*t)) / 2
        let cosine = (std::f64::consts::PI * progress).cos();
        let blend = (1.0 - cosine) / 2.0;
        self.tau_start + (self.tau_end - self.tau_start) * blend
    }

    /// Advance one step
    pub fn step(&mut self) {
        self.current_step = (self.current_step + 1).min(self.total_steps);
    }

    /// Reset to beginning
    pub fn reset(&mut self) {
        self.current_step = 0;
    }

    /// Returns (start_tau, end_tau, current_tau, progress%)
    pub fn status(&self) -> (f64, f64, f64, f64) {
        let progress = 100.0 * self.current_step as f64 / self.total_steps as f64;
        (self.tau_start, self.tau_end, self.tau(), progress)
    }
}

/// EMA blend of two f32 slices in-place
/// target = tau * target + (1-tau) * source
pub fn ema_blend_inplace(target: &mut [f32], source: &[f32], tau: f64) {
    let tau_f = tau as f32;
    let one_minus_tau = (1.0 - tau) as f32;
    for (t, s) in target.iter_mut().zip(source.iter()) {
        *t = tau_f * (*t) + one_minus_tau * s;
    }
}

/// EMA blend to a new Vec
pub fn ema_blend(target: &[f32], source: &[f32], tau: f64) -> Vec<f32> {
    let tau_f = tau as f32;
    let one_minus_tau = (1.0 - tau) as f32;
    target
        .iter()
        .zip(source.iter())
        .map(|(t, s)| tau_f * t + one_minus_tau * s)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tau_schedule() {
        let ema = EmaUpdater::new(0.996, 0.9999, 1000);
        // At step 0, tau = tau_start (cosine = 1.0, blend = 0.0)
        assert!((ema.tau() - 0.996).abs() < 1e-6);

        let mut ema2 = EmaUpdater::new(0.996, 0.9999, 1000);
        for _ in 0..1000 {
            ema2.step();
        }
        // At step 1000 (end), tau ≈ tau_end
        let tau_end = ema2.tau();
        assert!(
            (tau_end - 0.9999).abs() < 1e-4,
            "tau should be near tau_end, got {}",
            tau_end
        );
    }

    #[test]
    fn test_tau_monotonic() {
        let mut ema = EmaUpdater::new(0.996, 0.9999, 100);
        let mut prev_tau = ema.tau();
        for _ in 0..100 {
            ema.step();
            let tau = ema.tau();
            assert!(
                tau >= prev_tau - 1e-9,
                "tau should be monotonically increasing"
            );
            prev_tau = tau;
        }
    }

    #[test]
    fn test_ema_blend() {
        let target = vec![1.0f32; 4];
        let source = vec![0.0f32; 4];
        let blended = ema_blend(&target, &source, 0.9);
        // tau=0.9: result = 0.9 * 1.0 + 0.1 * 0.0 = 0.9
        for v in &blended {
            assert!((v - 0.9).abs() < 1e-6, "expected 0.9, got {}", v);
        }
    }

    #[test]
    fn test_ema_preserves_target_initially() {
        // With tau=1.0, target should be unchanged
        let target = vec![2.0f32, 3.0, 4.0];
        let source = vec![0.0f32; 3];
        let blended = ema_blend(&target, &source, 1.0);
        for (b, t) in blended.iter().zip(target.iter()) {
            assert!((b - t).abs() < 1e-6);
        }
    }
}
