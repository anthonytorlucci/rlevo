//! Host-side local-search refinement for memetic algorithms.
//!
//! A *memetic algorithm* (MA) interleaves a population-level evolutionary
//! strategy with a per-individual **local search** that polishes promising
//! genomes between generations. This module defines the local-search seam —
//! the [`LocalSearch`] trait — together with the four reference searchers
//! ([`HillClimbing`], [`NelderMead`], [`SimulatedAnnealing`],
//! [`RandomRestart`]) that a `MemeticWrapper` can compose with any existing
//! [`Strategy`](crate::strategy::Strategy).
//!
//! # Design seam
//!
//! Local search here is **host-side and gradient-free**. Searchers operate on
//! a flat `Vec<f32>` genome and a single-member fitness closure
//! (`&mut dyn FnMut(&[f32]) -> f32`), never touching device tensors or
//! computing gradients. This keeps refinement trivially reproducible and
//! independent of the Burn backend: it is pure host arithmetic plus calls to
//! the supplied fitness function.
//!
//! # Stochasticity convention
//!
//! Every searcher takes a `&mut dyn Rng` and **all** randomness flows through
//! it. Searchers never seed the process-wide backend RNG (`Device::seed` +
//! `Tensor::random`) and never reach for `rand::rng()` / thread-local RNGs —
//! that would race the global Flex mutex under the parallel test runner and
//! destroy reproducibility (see [`crate::rng`] for the host-RNG convention).
//! A memetic wrapper derives a dedicated stream via
//! `seed_stream(base, generation, SeedPurpose::LocalSearch)` and threads it in
//! here.
//!
//! # Evaluation budget
//!
//! Each `refine` call is bounded by `Params::max_iters` **total**
//! fitness calls
//! (including the mandatory first re-evaluation of the input genome). The
//! shared `BudgetedEval` helper enforces this so the bound holds structurally
//! even on flat landscapes where no probe ever improves.
//!
//! [`refine_with_known_fitness`](LocalSearch::refine_with_known_fitness) skips
//! that seeding eval when the caller already knows the input's fitness, so the
//! same `max_iters` then buys one extra *probe* evaluation. The seeding eval
//! consumes no rng, so skipping it never shifts a searcher's random stream.

use rand::Rng;

// `sanitize_fitness` is the crate-wide fitness-hygiene primitive; it now lives in
// [`crate::fitness`]. Re-exported here so the searchers below (and existing
// `crate::fitness::sanitize_fitness` callers) keep resolving it unchanged.
pub(crate) use crate::fitness::sanitize_fitness;

pub mod hill_climbing;
pub mod nelder_mead;
pub mod random_restart;
pub mod simulated_annealing;

pub use hill_climbing::{HillClimbVariant, HillClimbing, HillClimbingParams};
pub use nelder_mead::{NelderMead, NelderMeadParams};
pub use random_restart::{RandomRestart, RandomRestartParams};
pub use simulated_annealing::{CoolingSchedule, SimulatedAnnealing, SimulatedAnnealingParams};

/// A gradient-free, host-side local search over real-valued genomes.
///
/// Implementors refine a single genome by repeatedly probing the supplied
/// fitness closure and returning the best point found, subject to a strict
/// evaluation budget. They are the *meme* in a memetic algorithm: a
/// `MemeticWrapper` invokes `refine` on selected population members between an
/// inner strategy's `ask` and `tell`.
///
/// # Contract
///
/// For an input `genome` of length `D`, `refine` **must**:
///
/// 1. **Preserve dimensionality** — the returned `Vec<f32>` has length `D`.
/// 2. **Return a fresh, honest fitness** — the returned `f32` is the actual
///    value the supplied `fitness_fn` assigns to the returned genome (never a
///    stale or estimated value). For a deterministic `fitness_fn` this is
///    exact; for a stochastic one it is the value observed on the evaluation
///    that produced the returned genome.
/// 3. **Never worsen the input** (maximise, monotone non-worsening) — the
///    returned fitness is `>=` the fitness of the *input* `genome` under the
///    same `fitness_fn`. Implementors guarantee this structurally by
///    evaluating the input genome first and tracking a best-so-far pair that is
///    updated on *every* evaluation; the returned pair is always that tracked
///    best.
/// 4. **Terminate within budget** — make at most `Params::max_iters` total
///    fitness calls, even on a perfectly flat landscape where no probe
///    ever improves.
/// 5. **Respect bounds** — every coordinate of the returned genome lies within
///    the `bounds` carried by `Params`.
///
/// Because the input genome is always evaluated once (contract item 3), a
/// `max_iters` of `0` cannot be honored honestly. Reference searchers treat
/// `max_iters == 0` as an invalid configuration and **panic**; implementors
/// should do the same rather than fabricate a fitness value. This holds on the
/// [`refine_with_known_fitness`](Self::refine_with_known_fitness) path too: the
/// reference searchers keep the `max_iters >= 1` panic even though that path
/// performs no seeding eval, so the two entry points share one budget contract.
///
/// All reference searchers in this workspace route every evaluation —
/// including the seeding eval of the input — through [`BudgetedEval`], which
/// caps total evaluations and maps a `NaN` fitness to [`f32::NEG_INFINITY`]
/// via [`sanitize_fitness`], so a `NaN` probe can never seed or displace a
/// finite best-so-far. The trait signature itself takes a raw
/// `&mut dyn FnMut(&[f32]) -> f32` and cannot enforce that wrapper, so
/// [`BudgetedEval`] is an opt-in helper rather than a type-level requirement:
/// external implementors are encouraged to wrap `fitness_fn` in
/// [`BudgetedEval::new`] at the start of `refine` (and call
/// [`sanitize_fitness`] directly on any in-bounds `known_fitness` hint in
/// `refine_with_known_fitness`), or uphold the budget and `NaN`-sanitization
/// invariants directly when probing `fitness_fn` without it.
///
/// # Example
///
/// A one-line searcher that simply re-evaluates the input (the trivial,
/// always-valid refinement) illustrates the contract:
///
/// ```
/// use rand::{rngs::StdRng, Rng, SeedableRng};
/// use rlevo_evolution::local_search::LocalSearch;
///
/// struct Identity;
/// impl LocalSearch for Identity {
///     type Params = ();
///     fn refine(
///         &self,
///         _params: &(),
///         genome: Vec<f32>,
///         fitness_fn: &mut dyn FnMut(&[f32]) -> f32,
///         _rng: &mut dyn Rng,
///     ) -> (Vec<f32>, f32) {
///         let f = fitness_fn(&genome); // fresh fitness
///         (genome, f)                  // same length, no worsening
///     }
/// }
///
/// fn sphere(x: &[f32]) -> f32 {
///     x.iter().map(|v| v * v).sum()
/// }
///
/// let searcher = Identity;
/// let mut fitness = sphere;
/// let mut rng = StdRng::seed_from_u64(0);
/// let (refined, fit) = LocalSearch::refine(
///     &searcher,
///     &(),
///     vec![3.0, 4.0],
///     &mut fitness,
///     &mut rng,
/// );
/// assert_eq!(refined.len(), 2);
/// assert_eq!(fit, 25.0);
/// ```
pub trait LocalSearch: Send + Sync {
    /// Static configuration for a refinement run (bounds, budget, step
    /// sizes, …). Cloned by a memetic wrapper once per generation.
    type Params: Clone + core::fmt::Debug + Send + Sync;

    /// Refines `genome` and returns `(refined_genome, refined_fitness)`.
    ///
    /// See the [trait-level contract](LocalSearch#contract) for the full set
    /// of invariants every implementation must uphold.
    fn refine(
        &self,
        params: &Self::Params,
        genome: Vec<f32>,
        fitness_fn: &mut dyn FnMut(&[f32]) -> f32,
        rng: &mut dyn Rng,
    ) -> (Vec<f32>, f32);

    /// Refines `genome`, seeding the best-so-far tracker with `known_fitness`
    /// instead of re-evaluating the input — saving exactly one
    /// fitness call per refinement.
    ///
    /// `known_fitness` **must** be the value `fitness_fn` assigns to `genome`
    /// (for a stochastic `fitness_fn`, a value it plausibly assigned). A `NaN`
    /// hint is sanitized to [`f32::NEG_INFINITY`] by the reference overrides, exactly
    /// as a `NaN` probe would be (see the [contract](LocalSearch#contract)). All
    /// other invariants — dimensionality, monotone non-worsening, budget, bounds
    /// — are identical to [`refine`](Self::refine); the only difference is that
    /// the seeding eval is elided, so a given `max_iters` buys one extra probe.
    ///
    /// Because the seeding eval consumes no rng, this method draws from the
    /// supplied `rng` exactly as [`refine`](Self::refine) would, leaving
    /// same-seed determinism intact.
    ///
    /// The default **ignores the hint** and delegates to
    /// [`refine`](Self::refine), preserving current behavior (and the seeding
    /// eval) for any implementor that does not override it.
    fn refine_with_known_fitness(
        &self,
        params: &Self::Params,
        genome: Vec<f32>,
        known_fitness: f32,
        fitness_fn: &mut dyn FnMut(&[f32]) -> f32,
        rng: &mut dyn Rng,
    ) -> (Vec<f32>, f32) {
        let _ = known_fitness;
        self.refine(params, genome, fitness_fn, rng)
    }
}

/// Opt-in fitness-function wrapper enforcing a hard evaluation budget and
/// `NaN` sanitization.
///
/// `BudgetedEval` decrements its `remaining` counter on every successful
/// [`eval`](Self::eval) call, sanitizes every returned score via
/// [`sanitize_fitness`], and refuses further evaluations once the budget is
/// exhausted.
///
/// # Scope and external [`LocalSearch`] implementors
///
/// [`LocalSearch::refine`] accepts a raw `&mut dyn FnMut(&[f32]) -> f32`, so
/// the trait cannot enforce `BudgetedEval` at the type level. The workspace's
/// own searchers ([`HillClimbing`], [`NelderMead`], [`SimulatedAnnealing`],
/// and `rlevo_hybrid::GradientLocalSearch`) use it by convention, and external
/// [`LocalSearch`] implementors are encouraged to do the same:
///
/// 1. **Wrap once at entry:** build `let mut budget = BudgetedEval::new(fitness_fn, max_iters);`
///    at the top of `refine` / `refine_with_known_fitness` and route every
///    subsequent probe through `budget.eval(...)` (holding the mutable borrow
///    of `fitness_fn` prevents accidental direct calls while `budget` is live).
/// 2. **Sanitize hints and check bounds separately:** `known_fitness` in
///    [`LocalSearch::refine_with_known_fitness`] does not pass through
///    `BudgetedEval`. Check whether `genome` is inside `bounds` *before*
///    clamping with [`rlevo_core::bounds::Bounds::clamp_slice`]; reuse
///    `sanitize_fitness(known_fitness)` only when the input was already in
///    bounds, and spend one `budget.eval(&genome)` call on the clamped point
///    otherwise.
/// 3. **Without `BudgetedEval`:** an implementor that probes `fitness_fn`
///    directly remains responsible for enforcing `max_iters` and calling
///    [`sanitize_fitness`] on every probe and hint so a `NaN` cannot corrupt
///    its best-so-far tracker. Downstream [`crate::strategy::Strategy::tell`]
///    sanitizes again before ranking (ADR 0034), so an unguarded searcher
///    cannot crown a `NaN` globally, but it can still overrun its budget or
///    return a worse point.
pub struct BudgetedEval<'a> {
    /// The underlying single-member fitness function.
    inner: &'a mut dyn FnMut(&[f32]) -> f32,
    /// Remaining permitted fitness calls.
    remaining: usize,
}

impl std::fmt::Debug for BudgetedEval<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BudgetedEval")
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

impl<'a> BudgetedEval<'a> {
    /// Wraps `inner` with a budget of `max_evals` total evaluations.
    #[must_use]
    pub fn new(inner: &'a mut dyn FnMut(&[f32]) -> f32, max_evals: usize) -> Self {
        Self {
            inner,
            remaining: max_evals,
        }
    }

    /// Evaluates `genome`, consuming one unit of budget.
    ///
    /// Returns `Some(fitness)` while budget remains, or `None` once the budget
    /// is exhausted (in which case no underlying evaluation is performed).
    ///
    /// A `NaN` fitness is sanitized to [`f32::NEG_INFINITY`] via
    /// [`sanitize_fitness`] before it leaves this method. When a searcher
    /// routes *all* probes — including the mandatory seeding eval of the input
    /// genome (contract item 3) — through `BudgetedEval`, this method acts as
    /// the single chokepoint keeping `NaN` out of its best-so-far tracker on
    /// the probe path; any `refine_with_known_fitness` override must still
    /// apply [`sanitize_fitness`] to an in-bounds `known_fitness` hint itself.
    /// If *every* probe is `NaN` the searcher honestly returns `$-\infty$`
    /// rather than `NaN`.
    pub fn eval(&mut self, genome: &[f32]) -> Option<f32> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        Some(sanitize_fitness((self.inner)(genome)))
    }

    /// Number of evaluations still permitted.
    #[must_use]
    pub const fn remaining(&self) -> usize {
        self.remaining
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sum of squares (sphere). Used to exercise the shared helpers in
    /// isolation.
    fn sphere(x: &[f32]) -> f32 {
        x.iter().map(|v| v * v).sum()
    }

    #[test]
    fn budgeted_eval_decrements_and_exhausts() {
        let mut sphere = sphere;
        let mut budget = BudgetedEval::new(&mut sphere, 2);
        assert_eq!(budget.remaining(), 2);
        assert_eq!(budget.eval(&[1.0, 0.0]), Some(1.0));
        assert_eq!(budget.remaining(), 1);
        assert_eq!(budget.eval(&[3.0, 4.0]), Some(25.0));
        assert_eq!(budget.remaining(), 0);
        // Budget exhausted: no further evaluation, returns None.
        assert_eq!(budget.eval(&[0.0, 0.0]), None);
    }

    /// Returns `NaN` for the origin, sphere otherwise — exercises the
    /// `BudgetedEval` NaN sanitization at the single evaluation chokepoint.
    fn nan_at_origin(x: &[f32]) -> f32 {
        let s: f32 = x.iter().map(|v| v * v).sum();
        if s == 0.0 { f32::NAN } else { s }
    }

    #[test]
    fn budgeted_eval_sanitizes_nan_to_neg_infinity() {
        let mut f = nan_at_origin;
        let mut budget = BudgetedEval::new(&mut f, 2);
        // A NaN probe is mapped to `$-\infty$` (the worst value under the maximise convention), so
        // it can never seed or displace a finite best-so-far.
        assert_eq!(budget.eval(&[0.0, 0.0]), Some(f32::NEG_INFINITY));
        // A finite probe is passed through unchanged.
        assert_eq!(budget.eval(&[3.0, 4.0]), Some(25.0));
    }
}
