//! Ackley function — a classical multimodal benchmark for EAs.
//!
//! `$f(x) = -a \exp\left(-b \sqrt{\frac{1}{n} \sum x_i^2}\right) - \exp\left(\frac{1}{n} \sum \cos(c \cdot x_i)\right) + a + e$`
//! with canonical constants `a = 20`, `b = 0.2`, `$c = 2\pi$`. Global
//! minimum at `x = 0` where `f(0) = 0`. Commonly evaluated over
//! `[-32.768, 32.768]^n`; a narrower `[-5.12, 5.12]^n` window is
//! convenient when comparing against Sphere / Rastrigin on the same
//! axis.

use std::f64::consts::{E, PI};

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Ackley function evaluator with configurable dimensionality and constants.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Ackley {
    /// Number of input dimensions.
    dim: usize,
    /// Outer scaling constant (canonical: `20.0`).
    pub a: f64,
    /// Inner exponential decay constant (canonical: `0.2`).
    pub b: f64,
    /// Cosine frequency constant (canonical: `$2\pi$`).
    pub c: f64,
}

impl Ackley {
    /// Build an Ackley with Ackley's canonical constants (`a=20`, `b=0.2`, `$c = 2\pi$`).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: both mean terms divide by `n`, so
    /// a zero-dimensional instance evaluates `0.0 / 0.0` and returns `NaN`,
    /// which silently poisons every downstream fitness comparison.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Ackley";
        config::nonzero(C, "dim", dim)?;
        Ok(Self {
            dim,
            a: 20.0,
            b: 0.2,
            c: 2.0 * PI,
        })
    }

    /// Number of input dimensions.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Recommended search domain for each coordinate.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (-32.768, 32.768)
    }
}

impl Landscape for Ackley {
    /// Evaluate the Ackley function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        let n = x.len() as f64;
        let sum_sq: f64 = x.iter().map(|xi| xi * xi).sum();
        let sum_cos: f64 = x.iter().map(|xi| (self.c * xi).cos()).sum();
        -self.a * (-self.b * (sum_sq / n).sqrt()).exp() - (sum_cos / n).exp() + self.a + E
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Ackley::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Ackley::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_origin() {
        let a = Ackley::new(5).expect("dim >= 1");
        assert_relative_eq!(a.evaluate(&[0.0; 5]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn positive_elsewhere() {
        let a = Ackley::new(3).expect("dim >= 1");
        assert!(a.evaluate(&[1.0, 2.0, 3.0]) > 0.0);
    }
}
