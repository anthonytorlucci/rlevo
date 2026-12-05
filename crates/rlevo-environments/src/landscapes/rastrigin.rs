//! Rastrigin function — a classical multimodal benchmark for EAs.
//!
//! `$f(x) = A \cdot n + \sum (x_i^2 - A \cos(2\pi x_i))$`, with `$A = 10$`, global minimum
//! at `$x = 0$` where `$f(0) = 0$`. Commonly evaluated over `$[-5.12, 5.12]^n$`.

use std::f64::consts::PI;

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Rastrigin function evaluator with configurable dimensionality.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Rastrigin {
    /// Number of input dimensions.
    dim: usize,
    /// Amplitude constant (canonical: `10.0`).
    pub a: f64,
}

impl Rastrigin {
    /// Creates a `dim`-dimensional Rastrigin evaluator with `A = 10`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: the `$A \cdot n$` offset collapses to `0`
    /// and the per-coordinate sum is empty, so `f` is identically `0` — the
    /// Rastrigin's global optimum — for every input.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Rastrigin";
        config::nonzero(C, "dim", dim)?;
        Ok(Self { dim, a: 10.0 })
    }

    /// Number of input dimensions.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Recommended search domain for each coordinate.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (-5.12, 5.12)
    }
}

impl Landscape for Rastrigin {
    /// Evaluate the Rastrigin function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        let sum: f64 = x
            .iter()
            .map(|xi| xi * xi - self.a * (2.0 * PI * xi).cos())
            .sum();
        self.a * self.dim as f64 + sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Rastrigin::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Rastrigin::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_origin() {
        let r = Rastrigin::new(5).expect("dim >= 1");
        assert_relative_eq!(r.evaluate(&[0.0; 5]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn positive_elsewhere() {
        let r = Rastrigin::new(3).expect("dim >= 1");
        assert!(r.evaluate(&[1.0, 2.0, 3.0]) > 0.0);
    }
}
