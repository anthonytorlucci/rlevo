//! Autodiff-backed gradient local search for memetic algorithms.
//!
//! [`GradientLocalSearch`] implements
//! [`rlevo_evolution::local_search::LocalSearch`] using Burn reverse-mode
//! autodiff over a caller-supplied differentiable tensor objective
//! `Obj: Fn(Tensor<1>) -> Tensor<1> + Send + Sync`. Because `rlevo-evolution`
//! stays forward-only (`burn = ["std"]`, ADR 0093 / ADR 0120), this searcher
//! lives in `rlevo-hybrid` behind the `erl` feature and switches autodiff on
//! internally via `self.device.clone().autodiff()`.
//!
//! # Sense and fitness convention
//!
//! [`LocalSearch`] receives a canonical (maximise-space) `fitness_fn` from
//! [`MemeticWrapper`](rlevo_evolution::algorithms::memetic::MemeticWrapper),
//! while a differentiable objective (e.g. Rosenbrock cost) naturally expresses
//! its own [`ObjectiveSense`]. [`GradientLocalSearch::new`] therefore requires
//! an explicit [`ObjectiveSense`] (no default):
//!
//! - [`ObjectiveSense::Minimize`] descends `$-\nabla f(x)$`.
//! - [`ObjectiveSense::Maximize`] ascends `$+\nabla f(x)$` (by differentiating
//!   `$-f(x)$` and descending).
//!
//! Every candidate point is clamped to `bounds` and scored through the
//! supplied `fitness_fn` under a strict `max_iters` evaluation budget, so
//! monotone non-worsening, fresh fitness, dimensionality, bounds, and budget
//! invariants all hold structurally.

use burn::tensor::{Device, Tensor, TensorData};

use rlevo_core::bounds::Bounds;
use rlevo_core::objective::ObjectiveSense;
use rlevo_core::rand::Rng;
use rlevo_evolution::fitness::sanitize_fitness;
use rlevo_evolution::local_search::{BudgetedEval, LocalSearch};

/// Static configuration for [`GradientLocalSearch`].
///
/// Mirrors [`HillClimbingParams`](rlevo_evolution::local_search::HillClimbingParams):
/// fields are private; start from
/// [`default_for`](GradientLocalSearchParams::default_for) and override with
/// the fluent `with_*` setters, which reject out-of-domain values at the call
/// site.
#[derive(Debug, Clone)]
pub struct GradientLocalSearchParams {
    /// Inclusive search-space bounds `(lo, hi)`; refined genomes are clamped
    /// here after every gradient step.
    bounds: Bounds,
    /// Hard cap on the **total** number of `fitness_fn` evaluations per
    /// `refine` (including the mandatory initial evaluation on `refine`).
    /// Default `50`.
    max_iters: usize,
    /// Initial gradient step size `$\eta > 0$`. Default `0.01`.
    learning_rate: f32,
    /// Multiplicative shrink applied to `learning_rate` whenever a gradient
    /// step fails to improve `best_fitness`. `0.5` halves the step (default);
    /// `1.0` keeps the step size fixed.
    step_decay: f32,
    /// Optional L2 norm ceiling on the gradient vector before stepping.
    /// `None` disables gradient clipping (default).
    grad_clip: Option<f32>,
}

impl GradientLocalSearchParams {
    /// Default parameters for the given search-space `bounds`.
    ///
    /// Sets `max_iters = 50`, `learning_rate = 0.01`, `step_decay = 0.5`, and
    /// `grad_clip = None`.
    #[must_use]
    pub fn default_for(bounds: Bounds) -> Self {
        Self {
            bounds,
            max_iters: 50,
            learning_rate: 0.01,
            step_decay: 0.5,
            grad_clip: None,
        }
    }

    /// Overrides the search-space bounds.
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = bounds;
        self
    }

    /// Overrides the total evaluation budget per `refine`.
    ///
    /// # Panics
    ///
    /// Panics if `max_iters == 0` — a `refine` must evaluate at least the
    /// input genome once.
    #[must_use]
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        assert!(
            max_iters >= 1,
            "GradientLocalSearchParams::with_max_iters: max_iters must be >= 1"
        );
        self.max_iters = max_iters;
        self
    }

    /// Overrides the initial gradient step size `$\eta$`.
    ///
    /// # Panics
    ///
    /// Panics if `learning_rate` is not finite and strictly positive.
    #[must_use]
    pub fn with_learning_rate(mut self, learning_rate: f32) -> Self {
        assert!(
            learning_rate.is_finite() && learning_rate > 0.0,
            "GradientLocalSearchParams::with_learning_rate: learning_rate must be finite and > 0"
        );
        self.learning_rate = learning_rate;
        self
    }

    /// Overrides the multiplicative step-decay factor applied on a
    /// non-improving gradient step.
    ///
    /// Values in `(0, 1)` shrink the step size after a non-improving probe and
    /// revert the working iterate to the best point found so far (backtracking
    /// line-search style, helpful in steep narrow valleys such as Rosenbrock).
    /// `1.0` keeps the learning rate constant and advances from the latest
    /// iterate.
    ///
    /// # Panics
    ///
    /// Panics if `step_decay` is not finite or outside `(0.0, 1.0]`.
    #[must_use]
    pub fn with_step_decay(mut self, step_decay: f32) -> Self {
        assert!(
            step_decay.is_finite() && step_decay > 0.0 && step_decay <= 1.0,
            "GradientLocalSearchParams::with_step_decay: step_decay must be finite and in (0, 1]"
        );
        self.step_decay = step_decay;
        self
    }

    /// Overrides the optional L2 gradient-norm clip threshold.
    ///
    /// When `Some(max_norm)`, any gradient with `$\|g\|_2 > \text{max\_norm}$`
    /// is rescaled to norm `max_norm` before applying the step.
    ///
    /// # Panics
    ///
    /// Panics if `Some(max_norm)` is not finite and strictly positive.
    #[must_use]
    pub fn with_grad_clip(mut self, grad_clip: Option<f32>) -> Self {
        if let Some(max_norm) = grad_clip {
            assert!(
                max_norm.is_finite() && max_norm > 0.0,
                "GradientLocalSearchParams::with_grad_clip: grad_clip must be finite and > 0"
            );
        }
        self.grad_clip = grad_clip;
        self
    }

    /// Search-space bounds.
    #[must_use]
    pub const fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// Maximum number of `fitness_fn` evaluations per `refine`.
    #[must_use]
    pub const fn max_iters(&self) -> usize {
        self.max_iters
    }

    /// Initial gradient step size.
    #[must_use]
    pub const fn learning_rate(&self) -> f32 {
        self.learning_rate
    }

    /// Multiplicative step-decay factor on non-improvement.
    #[must_use]
    pub const fn step_decay(&self) -> f32 {
        self.step_decay
    }

    /// Optional L2 gradient-norm clip threshold.
    #[must_use]
    pub const fn grad_clip(&self) -> Option<f32> {
        self.grad_clip
    }
}

/// First-order autodiff local searcher implementing [`LocalSearch`].
///
/// Given a differentiable objective `objective: Obj` mapping a rank-1 genome
/// tensor `Tensor<1>` of length `$D$` to a scalar tensor `Tensor<1>` of shape
/// `[1]`, each iteration runs Burn reverse-mode autodiff on
/// `self.device.clone().autodiff()`, steps in the descent/ascent direction
/// determined by `sense`, clamps to `params.bounds()`, and scores the
/// candidate through the [`LocalSearch`] `fitness_fn` closure.
pub struct GradientLocalSearch<Obj> {
    objective: Obj,
    sense: ObjectiveSense,
    /// Stored plain (`without_autodiff`); each autodiff pass derives
    /// `self.device.clone().autodiff()` locally.
    device: Device,
}

impl<Obj> std::fmt::Debug for GradientLocalSearch<Obj> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GradientLocalSearch")
            .field("sense", &self.sense)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}

impl<Obj> GradientLocalSearch<Obj>
where
    Obj: Fn(Tensor<1>) -> Tensor<1> + Send + Sync,
{
    /// Builds a gradient local searcher for a differentiable `objective` with
    /// an explicit [`ObjectiveSense`] (no default) executing autodiff on
    /// `device`.
    ///
    /// `device` may be plain or autodiff; the searcher normalises it to plain
    /// internally and enables autodiff only during gradient evaluation
    /// (ADR 0093 / ADR 0120).
    #[must_use]
    pub fn new(objective: Obj, sense: ObjectiveSense, device: Device) -> Self {
        Self {
            objective,
            sense,
            device: device.without_autodiff(),
        }
    }

    /// The declared optimisation sense of the differentiable objective.
    #[must_use]
    pub const fn sense(&self) -> ObjectiveSense {
        self.sense
    }

    /// Evaluates the gradient of the oriented scalar loss at `point`, returning
    /// `None` if no gradient is produced or any component is non-finite.
    ///
    /// # Panics
    ///
    /// Panics if `self.objective` returns a tensor whose shape is not `[1]`.
    fn compute_descent_grad(&self, point: &[f32], ad_device: &Device) -> Option<Vec<f32>> {
        let dim = point.len();
        let x = Tensor::<1>::from_data(TensorData::new(point.to_vec(), [dim]), ad_device)
            .require_grad();
        let raw = (self.objective)(x.clone());
        assert_eq!(
            raw.dims(),
            [1],
            "GradientLocalSearch: objective must return a scalar Tensor<1> of shape [1], got {:?}",
            raw.dims()
        );
        let loss = match self.sense {
            ObjectiveSense::Minimize => raw,
            ObjectiveSense::Maximize => raw.neg(),
        };
        let grads = loss.backward();
        let grad_tensor = x.grad(&grads)?;
        let grad_vec = grad_tensor
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .ok()?;
        if grad_vec.len() != dim || !grad_vec.iter().all(|g| g.is_finite()) {
            return None;
        }
        Some(grad_vec)
    }

    fn refine_from_seed(
        &self,
        params: &GradientLocalSearchParams,
        mut current: Vec<f32>,
        seed_fitness: f32,
        budget: &mut BudgetedEval<'_>,
    ) -> (Vec<f32>, f32) {
        let mut best_x = current.clone();
        let mut best_fit = seed_fitness;

        if current.is_empty() || budget.remaining() == 0 {
            return (best_x, best_fit);
        }

        let ad_device = self.device.clone().autodiff();
        let mut lr = params.learning_rate;
        let use_backtracking = params.step_decay < 1.0;

        while budget.remaining() > 0 {
            let Some(mut grad) = self.compute_descent_grad(&current, &ad_device) else {
                break;
            };

            if let Some(max_norm) = params.grad_clip {
                let norm_sq: f64 = grad.iter().map(|&g| f64::from(g) * f64::from(g)).sum();
                let norm = norm_sq.sqrt();
                let max_norm_f64 = f64::from(max_norm);
                if norm > max_norm_f64 && norm.is_finite() {
                    // Narrowing scale factor in (0, 1) fits f32 cleanly.
                    #[allow(clippy::cast_possible_truncation)]
                    let scale = (max_norm_f64 / norm) as f32;
                    for g in &mut grad {
                        *g *= scale;
                    }
                }
            }

            let mut candidate: Vec<f32> = current
                .iter()
                .zip(grad.iter())
                .map(|(&xi, &gi)| xi - lr * gi)
                .collect();
            if !candidate.iter().all(|x| x.is_finite()) {
                break;
            }
            params.bounds.clamp_slice(&mut candidate);
            // If clamping or numerical underflow produced zero movement, further
            // step shrinking along the same gradient cannot move either; exit
            // early instead of burning remaining budget re-evaluating `current`.
            if candidate == current {
                break;
            }

            let Some(cand_fit) = budget.eval(&candidate) else {
                break;
            };

            if cand_fit > best_fit {
                best_fit = cand_fit;
                best_x.clone_from(&candidate);
                current = candidate;
            } else {
                lr *= params.step_decay;
                if use_backtracking {
                    current.clone_from(&best_x);
                } else {
                    current = candidate;
                }
                if !lr.is_finite() || lr == 0.0 {
                    break;
                }
            }
        }

        (best_x, best_fit)
    }
}

impl<Obj> LocalSearch for GradientLocalSearch<Obj>
where
    Obj: Fn(Tensor<1>) -> Tensor<1> + Send + Sync,
{
    type Params = GradientLocalSearchParams;

    /// Refines `genome` by reverse-mode autodiff gradient steps under a strict
    /// `params.max_iters()` evaluation budget.
    ///
    /// # Panics
    ///
    /// Panics if `params.max_iters() == 0` or if `self.objective` returns a
    /// tensor whose shape is not `[1]`.
    fn refine(
        &self,
        params: &Self::Params,
        mut genome: Vec<f32>,
        fitness_fn: &mut dyn FnMut(&[f32]) -> f32,
        _rng: &mut dyn Rng,
    ) -> (Vec<f32>, f32) {
        assert!(
            params.max_iters >= 1,
            "GradientLocalSearch::refine: max_iters must be >= 1"
        );
        params.bounds.clamp_slice(&mut genome);
        let mut budget = BudgetedEval::new(fitness_fn, params.max_iters);
        let seed_fit = budget
            .eval(&genome)
            .expect("budget is at least 1 after max_iters >= 1 check");
        self.refine_from_seed(params, genome, seed_fit, &mut budget)
    }

    /// Refines `genome`, seeding best-so-far with `known_fitness` instead of
    /// spending one budget unit re-evaluating the input — provided `genome` is
    /// already inside `params.bounds()`.
    ///
    /// When `genome` lies outside `params.bounds()` (for example, an unclamped
    /// `CmaEs` offspring), `known_fitness` describes the unclamped point and is
    /// discarded: the clamped point is evaluated honestly via `fitness_fn`
    /// (spending one unit of `max_iters`), upholding the fresh-fitness
    /// contract.
    ///
    /// # Panics
    ///
    /// Panics if `params.max_iters() == 0` or if `self.objective` returns a
    /// tensor whose shape is not `[1]`.
    fn refine_with_known_fitness(
        &self,
        params: &Self::Params,
        mut genome: Vec<f32>,
        known_fitness: f32,
        fitness_fn: &mut dyn FnMut(&[f32]) -> f32,
        _rng: &mut dyn Rng,
    ) -> (Vec<f32>, f32) {
        assert!(
            params.max_iters >= 1,
            "GradientLocalSearch::refine_with_known_fitness: max_iters must be >= 1"
        );
        let (lo, hi): (f32, f32) = params.bounds.into();
        let in_bounds = genome.iter().all(|&x| x >= lo && x <= hi);
        params.bounds.clamp_slice(&mut genome);
        let mut budget = BudgetedEval::new(fitness_fn, params.max_iters);
        let seed_fit = if in_bounds {
            sanitize_fitness(known_fitness)
        } else {
            budget
                .eval(&genome)
                .expect("budget is at least 1 after max_iters >= 1 check")
        };
        self.refine_from_seed(params, genome, seed_fit, &mut budget)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Device, Tensor};
    use rlevo_core::bounds::Bounds;
    use rlevo_core::objective::ObjectiveSense;
    use rlevo_core::rand::{SeedableRng, rngs::StdRng};
    use rlevo_evolution::local_search::LocalSearch;

    use super::{GradientLocalSearch, GradientLocalSearchParams};

    fn sphere_tensor(x: Tensor<1>) -> Tensor<1> {
        x.clone().mul(x).sum()
    }

    fn sphere_host_neg(x: &[f32]) -> f32 {
        -x.iter().map(|v| v * v).sum::<f32>()
    }

    fn rosenbrock_tensor(x: Tensor<1>) -> Tensor<1> {
        let d = x.dims()[0];
        // Burn's `Tensor::<1>::slice` accepts a 1-element array of ranges.
        #[allow(clippy::single_range_in_vec_init)]
        let x0 = x.clone().slice([0..d - 1]);
        // Burn's `Tensor::<1>::slice` accepts a 1-element array of ranges.
        #[allow(clippy::single_range_in_vec_init)]
        let x1 = x.slice([1..d]);
        let diff = x1 - x0.clone().mul(x0.clone());
        let term1 = diff.clone().mul(diff).mul_scalar(100.0);
        let one_minus = x0.neg().add_scalar(1.0);
        let term2 = one_minus.clone().mul(one_minus);
        (term1 + term2).sum()
    }

    fn rosenbrock_host_neg(x: &[f32]) -> f32 {
        let cost: f32 = x
            .windows(2)
            .map(|w| {
                let a = w[1] - w[0] * w[0];
                let b = 1.0 - w[0];
                100.0 * a * a + b * b
            })
            .sum();
        -cost
    }

    #[test]
    fn minimizes_sphere_and_respects_budget() {
        let device = Device::flex();
        let searcher = GradientLocalSearch::new(sphere_tensor, ObjectiveSense::Minimize, device);
        let params = GradientLocalSearchParams::default_for(Bounds::new(-5.0, 5.0))
            .with_max_iters(30)
            .with_learning_rate(0.2);

        let mut evals = 0usize;
        let mut fitness = |x: &[f32]| {
            evals += 1;
            sphere_host_neg(x)
        };
        let mut rng = StdRng::seed_from_u64(0);
        let start = vec![3.0, -4.0, 2.0];
        let start_fit = sphere_host_neg(&start);

        let (refined, fit) = searcher.refine(&params, start, &mut fitness, &mut rng);
        assert_eq!(refined.len(), 3);
        assert!(evals <= params.max_iters());
        assert!(fit > start_fit);
        assert!(
            fit > -1e-4,
            "gradient descent on sphere should reach near 0, got {fit}"
        );
        assert!((fit - sphere_host_neg(&refined)).abs() < 1e-6);
    }

    #[test]
    fn maximizes_negative_sphere_with_maximize_sense() {
        let device = Device::flex();
        let searcher = GradientLocalSearch::new(
            |x: Tensor<1>| x.clone().mul(x).sum().neg(),
            ObjectiveSense::Maximize,
            device,
        );
        let params = GradientLocalSearchParams::default_for(Bounds::new(-5.0, 5.0))
            .with_max_iters(25)
            .with_learning_rate(0.2);
        let mut fitness = sphere_host_neg;
        let mut rng = StdRng::seed_from_u64(0);

        let (refined, fit) = searcher.refine(&params, vec![2.5, -2.5], &mut fitness, &mut rng);
        assert!(
            fit > -1e-3,
            "gradient ascent with Maximize sense should approach 0, got {fit}"
        );
        assert!((fit - sphere_host_neg(&refined)).abs() < 1e-6);
    }

    #[test]
    fn descends_rosenbrock_with_backtracking_and_grad_clip() {
        let device = Device::flex();
        let searcher =
            GradientLocalSearch::new(rosenbrock_tensor, ObjectiveSense::Minimize, device);
        let params = GradientLocalSearchParams::default_for(Bounds::new(-5.0, 5.0))
            .with_max_iters(50)
            .with_learning_rate(0.05)
            .with_step_decay(0.5)
            .with_grad_clip(Some(5.0));

        let mut fitness = rosenbrock_host_neg;
        let mut rng = StdRng::seed_from_u64(0);
        let start = vec![-1.2, 1.0];
        let start_fit = rosenbrock_host_neg(&start);

        let (refined, fit) = searcher.refine(&params, start, &mut fitness, &mut rng);
        assert_eq!(refined.len(), 2);
        assert!(
            fit > start_fit + 10.0,
            "Rosenbrock cost must drop substantially: start={start_fit}, end={fit}"
        );
    }

    #[test]
    fn refine_with_known_fitness_saves_one_evaluation() {
        let device = Device::flex();
        let searcher = GradientLocalSearch::new(sphere_tensor, ObjectiveSense::Minimize, device);
        let params = GradientLocalSearchParams::default_for(Bounds::new(-5.0, 5.0))
            .with_max_iters(5)
            .with_learning_rate(0.1);

        let start = vec![2.0, -2.0];
        let known = sphere_host_neg(&start);
        let mut rng = StdRng::seed_from_u64(0);

        let mut evals_plain = 0usize;
        let (_, fit_plain) = searcher.refine(
            &params,
            start.clone(),
            &mut |x| {
                evals_plain += 1;
                sphere_host_neg(x)
            },
            &mut rng,
        );

        let mut evals_known = 0usize;
        let (_, fit_known) = searcher.refine_with_known_fitness(
            &params,
            start,
            known,
            &mut |x| {
                evals_known += 1;
                sphere_host_neg(x)
            },
            &mut rng,
        );

        assert_eq!(evals_plain, 5);
        assert_eq!(evals_known, 5);
        assert!(
            fit_known >= fit_plain,
            "known-fitness path gets one extra gradient step for the same budget: {fit_known} vs {fit_plain}"
        );
    }

    #[test]
    fn clamps_to_bounds_and_never_worsens_on_adversarial_landscape() {
        let device = Device::flex();
        // Objective points outward, while host fitness peaks at the starting point.
        let searcher =
            GradientLocalSearch::new(|x: Tensor<1>| x.sum(), ObjectiveSense::Minimize, device);
        let bounds = Bounds::new(-1.0, 1.0);
        let params = GradientLocalSearchParams::default_for(bounds)
            .with_max_iters(10)
            .with_learning_rate(5.0);

        let mut evals = 0usize;
        let mut rng = StdRng::seed_from_u64(0);
        let (refined, fit) = {
            let mut fitness = |x: &[f32]| {
                evals += 1;
                // Peak at (0, 0), worse everywhere else.
                -x.iter().map(|v| v * v).sum::<f32>()
            };
            searcher.refine(&params, vec![0.0, 0.0], &mut fitness, &mut rng)
        };
        assert!(evals <= params.max_iters());
        assert_eq!(refined, vec![0.0, 0.0]);
        assert_eq!(fit, 0.0);

        // Input outside bounds is clamped into bounds.
        let mut fitness = sphere_host_neg;
        let (clamped, _) = searcher.refine(&params, vec![10.0, -10.0], &mut fitness, &mut rng);
        assert!(clamped.iter().all(|&v| (-1.0..=1.0).contains(&v)));
    }

    #[test]
    fn stops_early_on_non_finite_gradient_without_corrupting_best() {
        let device = Device::flex();
        let searcher = GradientLocalSearch::new(
            |x: Tensor<1>| x.mul_scalar(f32::NAN).sum(),
            ObjectiveSense::Minimize,
            device,
        );
        let params =
            GradientLocalSearchParams::default_for(Bounds::new(-5.0, 5.0)).with_max_iters(10);
        let mut evals = 0usize;
        let mut fitness = |x: &[f32]| {
            evals += 1;
            sphere_host_neg(x)
        };
        let mut rng = StdRng::seed_from_u64(0);
        let (refined, fit) = searcher.refine(&params, vec![1.0, 2.0], &mut fitness, &mut rng);
        assert_eq!(
            evals, 1,
            "only seeding eval should run when gradient is NaN"
        );
        assert_eq!(refined, vec![1.0, 2.0]);
        assert_eq!(fit, -5.0);
    }

    #[test]
    fn sanitizes_nan_known_fitness_hint() {
        let device = Device::flex();
        let searcher = GradientLocalSearch::new(sphere_tensor, ObjectiveSense::Minimize, device);
        let params = GradientLocalSearchParams::default_for(Bounds::new(-5.0, 5.0))
            .with_max_iters(3)
            .with_learning_rate(0.1);
        let mut fitness = sphere_host_neg;
        let mut rng = StdRng::seed_from_u64(0);
        let (_, fit) = searcher.refine_with_known_fitness(
            &params,
            vec![1.0, 1.0],
            f32::NAN,
            &mut fitness,
            &mut rng,
        );
        assert!(
            fit.is_finite(),
            "NaN hint must be displaced by finite probe"
        );
    }

    #[test]
    #[should_panic(expected = "max_iters must be >= 1")]
    fn with_max_iters_zero_panics() {
        let _ = GradientLocalSearchParams::default_for(Bounds::new(-1.0, 1.0)).with_max_iters(0);
    }

    #[test]
    #[should_panic(expected = "learning_rate must be finite and > 0")]
    fn with_learning_rate_non_positive_panics() {
        let _ =
            GradientLocalSearchParams::default_for(Bounds::new(-1.0, 1.0)).with_learning_rate(0.0);
    }

    #[test]
    #[should_panic(expected = "step_decay must be finite and in (0, 1]")]
    fn with_step_decay_out_of_range_panics() {
        let _ = GradientLocalSearchParams::default_for(Bounds::new(-1.0, 1.0)).with_step_decay(1.5);
    }

    #[test]
    #[should_panic(expected = "grad_clip must be finite and > 0")]
    fn with_grad_clip_non_positive_panics() {
        let _ = GradientLocalSearchParams::default_for(Bounds::new(-1.0, 1.0))
            .with_grad_clip(Some(-1.0));
    }

    #[test]
    #[should_panic(expected = "shape [1]")]
    fn objective_returning_non_scalar_panics() {
        let device = Device::flex();
        let searcher = GradientLocalSearch::new(|x: Tensor<1>| x, ObjectiveSense::Minimize, device);
        let params =
            GradientLocalSearchParams::default_for(Bounds::new(-5.0, 5.0)).with_max_iters(3);
        let mut fitness = sphere_host_neg;
        let mut rng = StdRng::seed_from_u64(0);
        let _ = searcher.refine(&params, vec![1.0, 2.0], &mut fitness, &mut rng);
    }

    #[test]
    fn refine_with_known_fitness_reevaluates_out_of_bounds_genome() {
        let device = Device::flex();
        let searcher =
            GradientLocalSearch::new(rosenbrock_tensor, ObjectiveSense::Minimize, device);
        let bounds = Bounds::new(-3.0, 3.0);
        let params = GradientLocalSearchParams::default_for(bounds)
            .with_max_iters(2)
            .with_learning_rate(1e-5);

        // [2.0, 4.0] has natural Rosenbrock cost 1.0 (known_fitness = -1.0),
        // but clamping to [-3, 3] yields [2.0, 3.0] whose cost is 101.0 (-101.0).
        let start = vec![2.0, 4.0];
        let oob_known = rosenbrock_host_neg(&start);
        assert!((oob_known - (-1.0)).abs() < 1e-6);

        let mut fitness = rosenbrock_host_neg;
        let mut rng = StdRng::seed_from_u64(0);
        let (refined, fit) =
            searcher.refine_with_known_fitness(&params, start, oob_known, &mut fitness, &mut rng);
        assert!(
            refined.iter().all(|&v| (-3.0..=3.0).contains(&v)),
            "refined genome must lie inside bounds"
        );
        assert!(
            (fit - rosenbrock_host_neg(&refined)).abs() < 1e-5,
            "returned fitness {fit} must match true fitness {} of clamped genome (not stale {oob_known})",
            rosenbrock_host_neg(&refined)
        );
    }

    #[test]
    fn stops_immediately_on_zero_movement_at_optimum_and_boundary() {
        let device = Device::flex();
        let params = GradientLocalSearchParams::default_for(Bounds::new(-1.0, 1.0))
            .with_max_iters(20)
            .with_learning_rate(0.1);
        let mut rng = StdRng::seed_from_u64(0);

        // 1. Interior optimum: grad == 0 -> candidate == current -> stops after seeding eval.
        let sphere_searcher =
            GradientLocalSearch::new(sphere_tensor, ObjectiveSense::Minimize, device.clone());
        let mut evals = 0usize;
        let (refined, fit) = sphere_searcher.refine(
            &params,
            vec![0.0, 0.0],
            &mut |x| {
                evals += 1;
                sphere_host_neg(x)
            },
            &mut rng,
        );
        assert_eq!(evals, 1, "zero gradient at optimum must not burn budget");
        assert_eq!(refined, vec![0.0, 0.0]);
        assert!((fit - 0.0).abs() < 1e-6);

        // 2. Active corner: descent step points strictly outside upper bound -> clamps back.
        let corner_searcher = GradientLocalSearch::new(
            |x: Tensor<1>| x.sum().neg(),
            ObjectiveSense::Minimize,
            device,
        );
        let mut corner_evals = 0usize;
        let (corner, _) = corner_searcher.refine(
            &params,
            vec![1.0, 1.0],
            &mut |x| {
                corner_evals += 1;
                x.iter().sum()
            },
            &mut rng,
        );
        assert_eq!(
            corner_evals, 1,
            "outward-pointing step clamped back to current must not burn budget"
        );
        assert_eq!(corner, vec![1.0, 1.0]);
    }
}
