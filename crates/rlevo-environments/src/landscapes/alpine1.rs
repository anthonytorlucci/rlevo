//! Alpine function No.01 — a non-smooth n-D benchmark from absolute values.
//!
//! `$f(x) = \sum |x_i \cdot \sin(x_i) + 0.1 \cdot x_i|$`, global minimum `f* = 0` at `x = 0`.
//! Non-negative everywhere and **non-smooth**: each dimension contributes roughly eight kinks
//! across `[-10, 10]` (one at the origin plus the seven roots of `$\sin(x_i) = -0.1$`), so gradient
//! methods stall at the creases away from the optimum.
//!
//! Evaluated over `[-10, 10]^n`. Requires `$n \geq 1$`.
//!
//! Note: the canonical formula is `$|x_i \cdot \sin(x_i) + 0.1 \cdot x_i|$`; some libraries
//! (e.g. `NiaPy`) drop the leading `x_i` factor — that is a different function.

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Alpine function No.01 evaluator with configurable dimensionality.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Alpine1 {
    /// Number of input dimensions.
    dim: usize,
}

impl Alpine1 {
    /// Creates a `dim`-dimensional Alpine No.01 evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: `f` is a sum of per-coordinate
    /// absolute values, so an empty coordinate set sums to `0` — the Alpine
    /// No.01 global minimum `f* = 0` — making every evaluation look optimal.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Alpine1";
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
        (-10.0, 10.0)
    }
}

impl Landscape for Alpine1 {
    /// Evaluate the Alpine No.01 function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        // non-differentiable at zero crossings of x*sin(x) + 0.1*x
        x.iter().map(|xi| (xi * xi.sin() + 0.1 * xi).abs()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use std::f64::consts::PI;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Alpine1::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Alpine1::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_known_location() {
        let a = Alpine1::new(4).expect("dim >= 1");
        assert_relative_eq!(a.evaluate(&[0.0; 4]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn positive_or_greater_elsewhere() {
        let a = Alpine1::new(3).expect("dim >= 1");
        assert!(
            a.evaluate(&[5.0, -3.0, 7.0]) > 0.0,
            "value away from the origin must exceed the minimum 0"
        );
    }

    #[test]
    fn non_negative_everywhere() {
        let a = Alpine1::new(5).expect("dim >= 1");
        for x in [1.0, -3.7, 5.5, -9.1, 0.01_f64] {
            assert!(
                a.evaluate(&[x; 5]) >= 0.0,
                "Alpine1 is a sum of absolute values and must be non-negative"
            );
        }
    }

    #[test]
    fn known_value_at_pi() {
        // At `$x = \pi$`: `$\lvert \pi \cdot \sin(\pi) + 0.1 \cdot \pi \rvert = 0.1\pi$`.
        let a = Alpine1::new(1).expect("dim >= 1");
        let expected = (PI * PI.sin() + 0.1 * PI).abs();
        assert_relative_eq!(a.evaluate(&[PI]), expected, epsilon = 1e-10);
    }
}
