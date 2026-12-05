//! Schwefel function (Problem 2.26) — a deceptive multimodal benchmark.
//!
//! `$f(x) = -\sum x_i \cdot \sin(\sqrt{|x_i|})$`, global minimum at
//! `$x_i = 420.9687\ldots$` where `$f(x^*) = -418.9829\ldots \cdot n$`. The
//! function is deceptive: many local minima cluster near `$x_i \approx 0$`
//! while the true optimum sits at ~84% of the domain radius from the centre,
//! so an agent that converges near zero scores `$f \approx 0$` instead of
//! `$f \approx -418.98 \cdot n$`.
//!
//! Evaluated over `$[-500, 500]^n$`. The function is separable, so coordinate-wise
//! methods have a structural advantage. Differentiable except for a sign
//! discontinuity in the derivative at `$x_i = 0$`; forward evaluation is exact
//! everywhere.
//!
//! Requires `$n \geq 1$`.

/// Per-dimension optimal coordinate, `$x_i^*$`, at full `f64` precision.
//
// The certified literature value carries more decimal digits than f64 stores;
// we keep the published constant verbatim (spec principle: precise constants,
// not rounded approximations) and silence the precision lint accordingly.
#[cfg(test)]
#[allow(clippy::excessive_precision)]
const X_OPT: f64 = 420.968_746_359_982_025;
/// Per-dimension contribution to the optimum, `$|f(x^*)| / n$`, at full precision.
///
/// Used by the test suite to assert the certified global-minimum value.
#[cfg(test)]
const F_PER_DIM: f64 = 418.982_887_274_338;

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Schwefel function evaluator with configurable dimensionality.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Schwefel {
    /// Number of input dimensions.
    dim: usize,
}

impl Schwefel {
    /// Creates a `dim`-dimensional Schwefel evaluator.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: the coordinate sum is empty, so
    /// `$f = 0$`, which is also the certified optimum `$-418.9829 \cdot n$` evaluated at
    /// `$n = 0$` — the landscape would report itself solved before the search
    /// starts.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Schwefel";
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
        (-500.0, 500.0)
    }
}

impl Landscape for Schwefel {
    /// Evaluate the Schwefel function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        // `x_i.abs().sqrt()` is well-defined for all finite x_i.
        -x.iter().map(|xi| xi * xi.abs().sqrt().sin()).sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Schwefel::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Schwefel::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_known_location() {
        // Numerically certified optimum; relative tolerance per the literature floor.
        let n = 4;
        let s = Schwefel::new(n).expect("dim >= 1");
        assert_relative_eq!(
            s.evaluate(&[X_OPT; 4]),
            -F_PER_DIM * n as f64,
            epsilon = 1e-4
        );
    }

    #[test]
    fn positive_or_greater_elsewhere() {
        // f(0) = 0, which exceeds the true minimum `$-418.98n$` for any `$n \geq 1$`.
        let s = Schwefel::new(3).expect("dim >= 1");
        assert!(
            s.evaluate(&[0.0; 3]) > s.evaluate(&[X_OPT; 3]),
            "origin must score worse than the global optimum"
        );
    }

    #[test]
    fn origin_is_not_minimum() {
        let s = Schwefel::new(2).expect("dim >= 1");
        assert_relative_eq!(s.evaluate(&[0.0, 0.0]), 0.0, epsilon = 1e-12);
        assert!(s.evaluate(&[0.0, 0.0]) > s.evaluate(&[X_OPT, X_OPT]));
    }
}
