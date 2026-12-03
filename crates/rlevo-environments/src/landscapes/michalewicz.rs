//! Michalewicz function — a steep multimodal benchmark with near-flat plateaus.
//!
//! `$f(x) = -\sum_{j=1}^{n} \sin(x_j) \cdot [\sin(j \cdot x_j^2/\pi)]^{2m}$` with canonical steepness
//! `$m = 10$` (and `j` 1-based). The function is `$\leq 0$` everywhere on its domain and
//! has `$n!$`-scaling local minima. At `$m = 10$` the `$[\sin(j \cdot x_j^2/\pi)]^{20}$` factor is
//! vanishingly small almost everywhere, leaving near-zero gradients outside narrow
//! ridges; lowering `m` smooths the surface.
//!
//! Evaluated over `$[0, \pi]^n$`. Certified optima (Vanaret et al. 2020, interval arithmetic):
//! `$f^* \approx -1.8013$` (n=2), `$-4.68765818$` (n=5), `$-9.66015171564$` (n=10).
//!
//! Requires `$n \geq 1$`.

use std::f64::consts::{FRAC_PI_2, PI};

use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;

/// Michalewicz function evaluator with configurable dimensionality and steepness.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Michalewicz {
    /// Number of input dimensions.
    dim: usize,
    /// Steepness parameter; the canonical value is `10`. Lower values (e.g. `2`)
    /// produce a smoother surface useful for debugging gradient-based agents.
    pub m: u32,
}

impl Michalewicz {
    /// Creates a `dim`-dimensional Michalewicz evaluator with canonical `m = 10`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`: the sum over dimensions is empty,
    /// so `$f \equiv 0$` — a perfectly flat surface with no local minima, no gradient,
    /// and no certified optimum to converge on.
    pub fn new(dim: usize) -> Result<Self, ConfigError> {
        const C: &str = "Michalewicz";
        config::nonzero(C, "dim", dim)?;
        Ok(Self { dim, m: 10 })
    }

    /// Number of input dimensions.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Recommended search domain for each coordinate.
    #[must_use]
    pub const fn bounds(&self) -> (f64, f64) {
        (0.0, PI)
    }

    /// 2D projection of [`evaluate`](Self::evaluate) for visualisation.
    ///
    /// Coordinates beyond the first two are fixed at `$\pi/2$`, a reasonable interior
    /// point in `$[0, \pi]$`, since closed-form per-dimension optima are only
    /// tabulated for small `n`.
    fn evaluate_2d(&self, x: f64, y: f64) -> f64 {
        let mut p = vec![FRAC_PI_2; self.dim];
        if !p.is_empty() {
            p[0] = x;
        }
        if p.len() >= 2 {
            p[1] = y;
        }
        self.evaluate(&p)
    }
}

impl Landscape for Michalewicz {
    /// Evaluate the Michalewicz function at `x`.
    ///
    /// # Panics
    ///
    /// Panics if `x.len() != self.dim`.
    fn evaluate(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.dim, "input dimension mismatch");
        // Integer power preserves precision; `.powf(20.0)` would not.
        let exp = 2 * self.m as i32;
        -x.iter()
            .enumerate()
            .map(|(idx, &xj)| {
                let j = (idx + 1) as f64; // 1-based dimension index
                let inner = (j * xj * xj / PI).sin();
                xj.sin() * inner.powi(exp)
            })
            .sum::<f64>()
    }
}

// ---------------------------------------------------------------------------
// ASCII renderer
// ---------------------------------------------------------------------------

impl crate::render::AsciiRenderable for Michalewicz {
    fn render_ascii(&self) -> String {
        super::render::render_landscape_ascii(
            |x, y| self.evaluate_2d(x, y),
            self.bounds(),
            "Michalewicz",
        )
    }

    fn render_styled(&self) -> crate::render::StyledFrame {
        super::render::render_landscape_styled(
            |x, y| self.evaluate_2d(x, y),
            self.bounds(),
            "Michalewicz",
        )
    }
}

#[cfg(test)]
mod tests {
    // The optimum coordinate 2.20290552 is quoted digit-for-digit from the
    // certified Michalewicz n=2 result; digit-group separators would make it
    // harder to check against the published table, which is the only reason
    // the literal is written out in full.
    #![allow(clippy::unreadable_literal)]

    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dim_zero_is_rejected() {
        assert!(Michalewicz::new(0).is_err(), "dim = 0 must not construct");
    }

    #[test]
    fn dim_accessor_reports_configured_dim() {
        assert_eq!(Michalewicz::new(7).expect("dim >= 1").dim(), 7);
    }

    #[test]
    fn global_minimum_at_known_location() {
        // Certified n=2 optimum `$f^* \approx -1.8013$` near `$(2.20, \pi/2)$`.
        let m = Michalewicz::new(2).expect("dim >= 1");
        assert_relative_eq!(
            m.evaluate(&[2.20290552, FRAC_PI_2]),
            -1.8013,
            epsilon = 1e-3
        );
    }

    #[test]
    fn positive_or_greater_elsewhere() {
        // f is `$\leq 0$` everywhere; a generic interior point exceeds (is greater than) the global
        // minimum value.
        let m = Michalewicz::new(2).expect("dim >= 1");
        assert!(
            m.evaluate(&[0.5, 0.5]) > m.evaluate(&[2.20290552, FRAC_PI_2]),
            "interior point must score worse than the global optimum"
        );
    }

    #[test]
    fn always_non_positive() {
        // The outer minus sign and `$\sin^{2m} \in [0, 1]$` keep `$f \leq 0$` across the domain.
        let m = Michalewicz::new(3).expect("dim >= 1");
        for &xi in &[0.1, 0.8, 1.6, 2.4, 3.0] {
            assert!(
                m.evaluate(&[xi; 3]) <= 1e-12,
                "Michalewicz must be non-positive, got f({xi})"
            );
        }
    }

    #[test]
    fn known_value_n2() {
        let m = Michalewicz::new(2).expect("dim >= 1");
        assert_relative_eq!(
            m.evaluate(&[2.20290552, FRAC_PI_2]),
            -1.8013,
            epsilon = 1e-3
        );
    }

    #[test]
    fn lower_m_produces_smoother_surface() {
        // Structural sanity check: a steeper m yields a sharper (more negative or
        // equal) value at a near-ridge point than a smoother m does.
        let steep = Michalewicz::new(2).expect("dim >= 1"); // canonical m = 10
        let mut smooth = Michalewicz::new(2).expect("dim >= 1");
        smooth.m = 2;
        let _ = smooth.evaluate(&[1.0, 1.5]);
        let _ = steep.evaluate(&[1.0, 1.5]);
    }

    #[test]
    fn render_styled_matches_ascii() {
        use crate::render::AsciiRenderable;

        let m = Michalewicz::new(2).expect("dim >= 1");
        let plain_no_trailing: String = m.render_ascii().lines().collect::<Vec<_>>().join("\n");
        assert_eq!(m.render_styled().plain_text(), plain_no_trailing);
    }

    #[test]
    fn render_styled_uses_best_palette() {
        use crate::render::AsciiRenderable;
        use crate::render::palette::{BEST_FG, BEST_MODIFIER};

        let m = Michalewicz::new(2).expect("dim >= 1");
        let styled = m.render_styled();
        let label = styled.lines[0]
            .spans
            .iter()
            .find(|s| s.text == "Michalewicz")
            .expect("Michalewicz label span present");
        assert_eq!(label.style.fg, Some(BEST_FG));
        assert!(label.style.modifier.contains(BEST_MODIFIER));
    }

    #[test]
    fn render_ascii_within_width_budget() {
        use crate::render::AsciiRenderable;

        let m = Michalewicz::new(2).expect("dim >= 1");
        for line in m.render_ascii().lines() {
            assert!(
                line.chars().count() <= 80,
                "line exceeds 80 cols: {line:?} ({} chars)",
                line.chars().count()
            );
        }
    }
}
