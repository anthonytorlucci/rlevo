//! Deb's function No.01 — `10^n` degenerate global minima of equal value.
//!
//! `$f(x) = -\left(\frac{1}{n}\right) \cdot \sum \sin^6(5\pi \cdot x_i)$`, global minimum
//! `$f^* = -1$` attained whenever every `$x_i \in \{-0.9, -0.7, \ldots, -0.1, 0.1, \ldots, 0.9\}$`
//! — ten optima per dimension, `10^n` in total. The function is separable and differentiable; it
//! tests whether convergence metrics and population-diversity handling cope with non-unique
//! solutions.
//!
//! Evaluated over `[-1, 1]^n`. (The CEC 2013 `[0, 1]` "Equal Maxima" variant is a
//! different function with `5^n` optima.) Because the optima count explodes,
//! meaningful benchmarking is restricted to `$n \leq 2$`. Requires `$n \geq 1$`.

use std::f64::consts::PI;

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Deb's function No.01 evaluator with configurable dimensionality.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Deb1 {
    /// Number of input dimensions.
    dim: usize,
}

impl Deb1 {
    /// Creates a `dim`-dimensional Deb No.01 evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: the `1/n` averaging factor divides
    /// the empty sum by zero, so evaluation yields `0.0 / 0.0` = `NaN` rather
    /// than a comparable fitness value.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Deb1";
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
        (-1.0, 1.0)
    }
}

impl Landscape for Deb1 {
    /// Evaluate Deb's function No.01 at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        let sum: f64 = x.iter().map(|xi| (5.0 * PI * xi).sin().powi(6)).sum();
        -sum / self.dim as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Deb1::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Deb1::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_known_location() {
        // `$x_i = 0.1 \Rightarrow \sin(\pi/2)^6 = 1$` in every dimension `$\Rightarrow f = -1$`.
        let d = Deb1::new(3).expect("dim >= 1");
        assert_relative_eq!(d.evaluate(&[0.1; 3]), -1.0, epsilon = 1e-10);
    }

    #[test]
    fn positive_or_greater_elsewhere() {
        // `$f \in [-1, 0]$`; a non-optimal point exceeds the minimum `$-1$`.
        let d = Deb1::new(1).expect("dim >= 1");
        assert!(
            d.evaluate(&[0.15]) > -1.0,
            "non-optimal point must exceed the minimum −1"
        );
    }

    #[test]
    fn global_minimum_at_sample_optima() {
        let d = Deb1::new(3).expect("dim >= 1");
        assert_relative_eq!(d.evaluate(&[0.1, 0.1, 0.1]), -1.0, epsilon = 1e-10);
        assert_relative_eq!(d.evaluate(&[-0.9, 0.3, 0.7]), -1.0, epsilon = 1e-10);
    }

    #[test]
    fn local_minimum_shallower() {
        let d = Deb1::new(1).expect("dim >= 1");
        assert!(d.evaluate(&[0.15]) > -1.0);
    }
}
