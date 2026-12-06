//! Rosenbrock function — the classical "banana" valley benchmark for EAs.
//!
//! `$f(x) = \sum_{i=1}^{n-1} [100 \cdot (x_{i+1} - x_i^2)^2 + (x_i - 1)^2]$`, global minimum
//! at `$x = (1, \ldots, 1)$` where `$f(x^*) = 0$`. The minimum lies at the bottom of a
//! long, narrow, curved valley following `$x_{i+1} = x_i^2$`; the surface is smooth
//! everywhere but the Hessian is nearly singular along the valley floor, so the
//! landscape looks deceptively flat in the render.
//!
//! Commonly evaluated over `$[-30, 30]^n$` (used here); de Jong's original used
//! `$[-2.048, 2.048]$` and the BBOB/COCO convention is `$[-5, 10]$`. For `$n \geq 4$` the
//! function has exactly two local minima — the global at `$(1, \ldots, 1)$` and a local
//! near `$(-1, 1, \ldots, 1)$` — so restartless optimizers can stall at the wrong basin.
//!
//! Requires `$n \geq 2$`; the sum is empty for `$n = 1$`.

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Rosenbrock function evaluator with configurable dimensionality.
///
/// The `100` and `1` coefficients are fixed per the canonical definition, so the
/// struct carries no tunable constants.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Rosenbrock {
    /// Number of input dimensions. Always `$\geq 2$` — enforced by [`Rosenbrock::new`].
    dim: usize,
}

impl Rosenbrock {
    /// Creates a `dim`-dimensional Rosenbrock evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim < 2`. The chained sum runs over adjacent coordinate pairs
    /// (`$i = 1..n-1$`) and is empty for a single coordinate, so `f` would be identically `0`
    /// everywhere — a constant "landscape" whose every point is a global optimum.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Rosenbrock";
        config::at_least(C, "dim", dim, 2)?;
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
        (-30.0, 30.0)
    }
}

impl Landscape for Rosenbrock {
    /// Evaluate the Rosenbrock function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        x.windows(2)
            .map(|w| {
                let (xi, xn) = (w[0], w[1]);
                100.0 * (xn - xi * xi).powi(2) + (xi - 1.0).powi(2)
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn global_minimum_at_known_location() {
        let r = Rosenbrock::new(4).expect("dim >= 2");
        assert_relative_eq!(r.evaluate(&[1.0; 4]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn positive_or_greater_elsewhere() {
        let r = Rosenbrock::new(3).expect("dim >= 2");
        assert!(
            r.evaluate(&[0.0, 0.0, 0.0]) > 0.0,
            "Rosenbrock must be positive away from (1,…,1)"
        );
    }

    #[test]
    fn minimum_at_ones() {
        // Every term vanishes: `$100 \cdot (1-1)^2 + (1-1)^2 = 0$`.
        let r = Rosenbrock::new(5).expect("dim >= 2");
        assert_relative_eq!(r.evaluate(&[1.0; 5]), 0.0, epsilon = 1e-12);
    }

    #[test]
    fn known_value_at_origin() {
        // Each of the `$n-1$` terms contributes `$100 \cdot 0 + 1 = 1$`, so `$f(0) = n-1$`.
        let r = Rosenbrock::new(4).expect("dim >= 2");
        assert_relative_eq!(r.evaluate(&[0.0; 4]), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn new_rejects_dim_one() {
        assert!(
            Rosenbrock::new(1).is_err(),
            "dim = 1 leaves the pairwise sum empty"
        );
    }

    #[test]
    fn new_rejects_dim_zero() {
        assert!(Rosenbrock::new(0).is_err(), "dim = 0 has no coordinates");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Rosenbrock::new(7).expect("dim >= 2").dim(), 7);
    }
}
