//! Sphere function — the simplest convex unimodal benchmark for EAs.
//!
//! `$f(x) = \sum x_i^2$`, global minimum at `$x = 0$` where `$f(0) = 0$`.
//! Commonly evaluated over `[-5.12, 5.12]^n` for comparability with
//! Rastrigin / Ackley, though any symmetric domain works.

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Sphere function evaluator with configurable dimensionality.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Sphere {
    /// Number of input dimensions.
    dim: usize,
}

impl Sphere {
    /// Creates a `dim`-dimensional Sphere evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: `$f(x) = \sum x_i^2$` over an empty
    /// coordinate set is the empty sum `0`, which is exactly the Sphere's
    /// global optimum — a zero-dimensional instance would report itself solved
    /// on every evaluation.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Sphere";
        config::nonzero(C, "dim", dim)?;
        Ok(Self { dim })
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

impl Landscape for Sphere {
    /// Evaluate the Sphere function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        x.iter().map(|xi| xi * xi).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Sphere::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Sphere::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_origin() {
        let s = Sphere::new(4).expect("dim >= 1");
        assert_relative_eq!(s.evaluate(&[0.0; 4]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn positive_elsewhere() {
        let s = Sphere::new(3).expect("dim >= 1");
        assert_relative_eq!(s.evaluate(&[1.0, 2.0, 3.0]), 14.0, epsilon = 1e-12);
    }
}
