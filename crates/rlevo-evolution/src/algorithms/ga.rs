//! Real-valued Genetic Algorithm.
//!
//! A canonical textbook GA over `Tensor<2>` populations:
//!
//! 1. Evaluate the current population (done externally by the loop).
//! 2. Select parents via [`crate::ops::selection::tournament_select`].
//! 3. Recombine via [`crate::ops::crossover::blx_alpha`] or
//!    [`crate::ops::crossover::uniform_crossover`].
//! 4. Mutate via [`crate::ops::mutation::gaussian_mutation`].
//! 5. Replace via [`crate::ops::replacement::elitist`] or
//!    [`crate::ops::replacement::generational`].
//!
//! Operator variants are enum-selected via the [`GaConfig`] to avoid a
//! generic explosion; custom operator mixtures can still be built
//! bottom-up against the [`Strategy`] trait directly.
//!
//! # References
//!
//! - Goldberg (1989), *Genetic Algorithms in Search, Optimization, and
//!   Machine Learning*.
//! - Deb & Agrawal (1995), *Simulated binary crossover for continuous
//!   search space*.

use burn::tensor::{Device, Tensor, TensorData};
use rand::Rng;
use rand::RngExt;

use crate::ops::{
    crossover::{blx_alpha, uniform_crossover},
    mutation::gaussian_mutation,
    replacement::{elitist, generational},
    selection::tournament_select,
};
use rlevo_core::bounds::Bounds;
use rlevo_core::config::{self, ConfigError, ConstraintKind, Validate};
use rlevo_core::probability::Probability;
use rlevo_core::rate::NonNegativeRate;

use crate::rng::{SeedPurpose, seed_stream};
use crate::strategy::{Strategy, StrategyMetrics};

/// Selection algorithm choice.
#[derive(Debug, Clone, Copy)]
pub enum GaSelection {
    /// k-tournament selection.
    Tournament { size: usize },
}

/// Crossover algorithm choice.
#[derive(Debug, Clone, Copy)]
pub enum GaCrossover {
    /// BLX-`$\alpha$` real-valued crossover. `alpha` is a non-negative expansion factor (finite,
    /// `>= 0`), valid by construction.
    BlxAlpha { alpha: NonNegativeRate },
    /// Uniform swap crossover with per-gene probability `p` (valid by
    /// construction, `[0, 1]`).
    Uniform { p: Probability },
}

/// Replacement algorithm choice.
#[derive(Debug, Clone, Copy)]
pub enum GaReplacement {
    /// Offspring replace the entire parent population.
    Generational,
    /// `elitism_k` best parents persist; the rest come from offspring.
    Elitist { elitism_k: usize },
}

/// Static configuration for a [`GeneticAlgorithm`] run.
#[derive(Debug, Clone)]
pub struct GaConfig {
    /// Number of individuals per generation.
    pub pop_size: usize,
    /// Genome dimensionality.
    pub genome_dim: usize,
    /// Lower / upper bound on initial samples and clamping.
    pub bounds: Bounds,
    /// `$\sigma$` for isotropic Gaussian mutation. A non-negative step size (finite, `>= 0`), valid
    /// by construction.
    pub mutation_sigma: NonNegativeRate,
    /// Selection operator.
    pub selection: GaSelection,
    /// Crossover operator.
    pub crossover: GaCrossover,
    /// Replacement policy.
    pub replacement: GaReplacement,
}

impl GaConfig {
    /// Sensible defaults for small-scale continuous optimization.
    ///
    /// The search domain is `[-5.12, 5.12]` in every dimension. Set `bounds`
    /// on the returned config to search another one.
    #[must_use]
    pub fn default_for(pop_size: usize, genome_dim: usize) -> Self {
        Self {
            pop_size,
            genome_dim,
            bounds: Bounds::new(-5.12, 5.12),
            mutation_sigma: NonNegativeRate::new(0.3),
            selection: GaSelection::Tournament { size: 2 },
            crossover: GaCrossover::BlxAlpha {
                alpha: NonNegativeRate::new(0.5),
            },
            replacement: GaReplacement::Elitist { elitism_k: 1 },
        }
    }
}

impl Validate for GaConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "GaConfig";
        config::at_least(C, "pop_size", self.pop_size, 1)?;
        config::nonzero(C, "genome_dim", self.genome_dim)?;
        // `mutation_sigma` is a `NonNegativeRate` (finite, `>= 0`); the
        // `GaCrossover` payloads (`alpha: NonNegativeRate`, `p: Probability`)
        // are likewise valid by construction — no scalar `in_range` checks
        // here, see ADR 0031.
        match self.selection {
            GaSelection::Tournament { size } => {
                config::at_least(C, "selection.size", size, 1)?;
                if size > self.pop_size {
                    return Err(ConfigError {
                        config: C,
                        field: "selection.size",
                        kind: ConstraintKind::Custom("tournament size must not exceed pop_size"),
                    });
                }
            }
        }
        match self.replacement {
            GaReplacement::Generational => {}
            GaReplacement::Elitist { elitism_k } => {
                if elitism_k > self.pop_size {
                    return Err(ConfigError {
                        config: C,
                        field: "replacement.elitism_k",
                        kind: ConstraintKind::Custom("elitism_k must not exceed pop_size"),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Generation-to-generation state carried by [`GeneticAlgorithm`].
#[derive(Debug, Clone)]
pub struct GaState {
    /// Current population, shape `(pop_size, genome_dim)`.
    pub population: Tensor<2>,
    /// Cached fitness for the current population. Empty on init until
    /// the first `tell` call overwrites it.
    pub fitness: Vec<f32>,
    /// Best-so-far genome, shape `(1, genome_dim)`.
    pub best_genome: Option<Tensor<2>>,
    /// Best-so-far fitness.
    pub best_fitness: f32,
    /// Completed-generation counter.
    pub generation: usize,
}

/// Real-valued canonical Genetic Algorithm.
///
/// # Example
///
/// ```no_run
/// use rlevo_core::bounds::Bounds;
/// use rlevo_core::rate::NonNegativeRate;
/// use rlevo_evolution::algorithms::ga::{
///     GaConfig, GaCrossover, GaReplacement, GaSelection, GeneticAlgorithm,
/// };
///
/// let strategy = GeneticAlgorithm::new();
/// let params = GaConfig {
///     pop_size: 64,
///     genome_dim: 10,
///     bounds: Bounds::new(-5.12, 5.12),
///     mutation_sigma: NonNegativeRate::new(0.3),
///     selection: GaSelection::Tournament { size: 2 },
///     crossover: GaCrossover::BlxAlpha { alpha: NonNegativeRate::new(0.5) },
///     replacement: GaReplacement::Elitist { elitism_k: 2 },
/// };
/// let _ = (strategy, params);
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct GeneticAlgorithm {}

impl GeneticAlgorithm {
    /// Build a new (stateless) strategy object.
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }

    fn sample_initial_population(
        params: &GaConfig,
        rng: &mut dyn Rng,
        device: &Device,
    ) -> Tensor<2> {
        let (lo, hi): (f32, f32) = params.bounds.into();
        // Host-sample the initial population from a deterministic
        // `seed_stream` rather than the process-wide Flex RNG (`Device::seed` +
        // `Tensor::random`), whose draws interleave with sibling tests under
        // the parallel runner and are not reproducible across schedules.
        let pop = params.pop_size;
        let genome_dim = params.genome_dim;
        let mut stream = seed_stream(rng.next_u64(), 0, SeedPurpose::Init);
        let mut rows = Vec::with_capacity(pop * genome_dim);
        for _ in 0..pop * genome_dim {
            rows.push(lo + (hi - lo) * stream.random::<f32>());
        }
        Tensor::<2>::from_data(TensorData::new(rows, [pop, genome_dim]), device)
    }
}

impl Strategy for GeneticAlgorithm {
    type Params = GaConfig;
    type State = GaState;
    type Genome = Tensor<2>;

    /// Build the initial state.
    ///
    /// Samples an `(pop_size, genome_dim)` real-valued population uniformly
    /// within `params.bounds` using a host RNG derived from `rng`. Sets
    /// `fitness` to empty and `best_fitness` to `f32::NEG_INFINITY` (the
    /// worst value under the maximise convention); the first
    /// [`tell`](Self::tell) call populates both.
    fn init(&self, params: &GaConfig, rng: &mut dyn Rng, device: &Device) -> GaState {
        debug_assert!(
            params.validate().is_ok(),
            "invalid GaConfig reached init: {params:?}"
        );
        let population = Self::sample_initial_population(params, rng, device);
        GaState {
            population,
            fitness: Vec::new(),
            best_genome: None,
            best_fitness: f32::NEG_INFINITY,
            generation: 0,
        }
    }

    /// Propose the next offspring population.
    ///
    /// On the very first call (before any [`tell`](Self::tell)), `state.fitness`
    /// is empty — the loop has not evaluated the seed population yet. In
    /// that case the unchanged seed population is returned so the loop can
    /// evaluate and pass it back to `tell`.
    ///
    /// On subsequent calls the method runs selection → crossover → mutation,
    /// deriving three independent host sub-streams from `rng` via
    /// [`crate::rng::seed_stream`]:
    ///
    /// - `SeedPurpose::Selection` — two independent tournament draws
    ///   (parents A and parents B);
    /// - `SeedPurpose::Crossover` — BLX-`$\alpha$` or uniform crossover;
    /// - `SeedPurpose::Mutation` — isotropic Gaussian perturbation.
    ///
    /// After mutation, offspring are clamped to `params.bounds`.
    fn ask(
        &self,
        params: &GaConfig,
        state: &GaState,
        rng: &mut dyn Rng,
        device: &Device,
    ) -> (Tensor<2>, GaState) {
        // On the first call, state.fitness is empty; the loop has not
        // evaluated anyone yet. Return the initial population unchanged.
        if state.fitness.is_empty() {
            return (state.population.clone(), state.clone());
        }

        let GaConfig {
            pop_size,
            mutation_sigma,
            selection,
            crossover,
            ..
        } = params;

        let mut crossover_rng = seed_stream(
            rng.next_u64(),
            state.generation as u64,
            SeedPurpose::Crossover,
        );
        let mut mutation_rng = seed_stream(
            rng.next_u64(),
            state.generation as u64,
            SeedPurpose::Mutation,
        );
        let mut selection_rng = seed_stream(
            rng.next_u64(),
            state.generation as u64,
            SeedPurpose::Selection,
        );

        // 1. Select two tournaments' worth of parents.
        let parents_a = match selection {
            GaSelection::Tournament { size } => tournament_select(
                &state.population,
                &state.fitness,
                *size,
                *pop_size,
                &mut selection_rng,
                device,
            ),
        };
        let parents_b = match selection {
            GaSelection::Tournament { size } => tournament_select(
                &state.population,
                &state.fitness,
                *size,
                *pop_size,
                &mut selection_rng,
                device,
            ),
        };

        // 2. Recombine. Crossover draws from the host `crossover_rng`.
        let offspring = match crossover {
            GaCrossover::BlxAlpha { alpha } => {
                blx_alpha(parents_a, parents_b, *alpha, &mut crossover_rng, device)
            }
            GaCrossover::Uniform { p } => {
                uniform_crossover(parents_a, parents_b, *p, &mut crossover_rng, device)
            }
        };

        // 3. Mutate from the host `mutation_rng`.
        let offspring = gaussian_mutation(offspring, *mutation_sigma, &mut mutation_rng, device);

        // 4. Clamp to bounds.
        let (lo, hi): (f32, f32) = params.bounds.into();
        let offspring = offspring.clamp(lo, hi);

        (offspring, state.clone())
    }

    /// Consume offspring fitness and produce the next generation's state.
    ///
    /// The first call (when `state.fitness` is empty) caches the seed
    /// population's fitness and increments the generation counter; no
    /// replacement is performed.
    ///
    /// On subsequent calls the replacement policy is applied:
    ///
    /// - [`GaReplacement::Generational`] — offspring completely replace
    ///   parents.
    /// - [`GaReplacement::Elitist`] — the `elitism_k` highest-fitness parents
    ///   survive; the remainder come from offspring.
    ///
    /// `fitness` must have shape `(pop_size,)` in the canonical maximise
    /// convention — higher is better.
    fn tell(
        &self,
        params: &GaConfig,
        population: Tensor<2>,
        fitness: Tensor<1>,
        mut state: GaState,
        _rng: &mut dyn Rng,
    ) -> (GaState, StrategyMetrics) {
        let fitness_host = fitness
            .into_data()
            .try_into_vec::<f32>()
            .expect("fitness tensor must be readable as f32");

        // First `tell` after `init`: store the evaluated population and cache
        // its fitness. Writing `state.population = population` preserves any
        // caller-side modification between `ask` and `tell` (such as ERL's
        // RL->EA actor injection or `MemeticWrapper`'s Lamarckian writeback).
        if state.fitness.is_empty() {
            state.fitness.clone_from(&fitness_host);
            state.generation += 1;
            update_best(&mut state, &population, &fitness_host);
            state.population = population;
            let m = StrategyMetrics::from_host_fitness(
                state.generation,
                &fitness_host,
                state.best_fitness,
            );
            state.best_fitness = m.best_fitness_ever();
            return (state, m);
        }

        let device = state.population.device();
        let (next_pop, next_fitness) = match params.replacement {
            GaReplacement::Generational => generational(
                state.population.clone(),
                &state.fitness,
                population.clone(),
                fitness_host.clone(),
            ),
            GaReplacement::Elitist { elitism_k } => elitist(
                state.population.clone(),
                &state.fitness,
                population.clone(),
                &fitness_host,
                elitism_k,
                &device,
            ),
        };

        update_best(&mut state, &next_pop, &next_fitness);
        state.population = next_pop;
        state.fitness.clone_from(&next_fitness);
        state.generation += 1;
        let m =
            StrategyMetrics::from_host_fitness(state.generation, &next_fitness, state.best_fitness);
        state.best_fitness = m.best_fitness_ever();
        (state, m)
    }

    /// Return the best-so-far genome and its fitness.
    ///
    /// Returns `None` before the first [`tell`](Self::tell) call.
    /// The fitness value uses the canonical maximise convention (higher is better).
    fn best(&self, state: &GaState) -> Option<(Tensor<2>, f32)> {
        state
            .best_genome
            .as_ref()
            .map(|g| (g.clone(), state.best_fitness))
    }
}

fn update_best(state: &mut GaState, pop: &Tensor<2>, fitness: &[f32]) {
    if fitness.is_empty() {
        return;
    }
    // Sanitize (NaN → `$-\infty$`) then order with `total_cmp`: the §3 correctness floor for a
    // direct (non-loop) caller. `best_fitness` seeds at `$-\infty$`, so a legitimately sanitized
    // `$-\infty$` fitness is treated as the worst, not skipped.
    let sane: Vec<f32> = fitness
        .iter()
        .map(|&f| crate::fitness::sanitize_fitness(f))
        .collect();
    let mut best_idx = 0_usize;
    let mut best_f = sane[0];
    for (i, &f) in sane.iter().enumerate().skip(1) {
        if f.total_cmp(&best_f) == std::cmp::Ordering::Greater {
            best_f = f;
            best_idx = i;
        }
    }
    if best_f.total_cmp(&state.best_fitness) == std::cmp::Ordering::Greater {
        let device = pop.device();
        #[allow(clippy::cast_possible_wrap)]
        let idx = Tensor::<1, burn::tensor::Int>::from_data(
            TensorData::new(vec![best_idx as i64], [1]),
            &device,
        );
        state.best_genome = Some(pop.clone().select(0, idx));
        state.best_fitness = best_f;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitness::FromLandscape;
    use crate::strategy::EvolutionaryLoop;
    use rlevo_core::fitness::Landscape;

    #[test]
    fn default_config_validates() {
        assert!(GaConfig::default_for(64, 10).validate().is_ok());
    }

    #[test]
    fn rejects_tournament_larger_than_pop() {
        let mut cfg = GaConfig::default_for(8, 10);
        cfg.selection = GaSelection::Tournament { size: 16 };
        assert_eq!(cfg.validate().unwrap_err().field, "selection.size");
    }

    struct Sphere;
    impl Landscape for Sphere {
        fn evaluate(&self, x: &[f64]) -> f64 {
            x.iter().map(|v| v * v).sum()
        }
    }

    #[test]
    fn ga_converges_on_sphere_d2() {
        let device = Device::flex();
        let strategy = GeneticAlgorithm::new();
        let params = GaConfig {
            pop_size: 64,
            genome_dim: 2,
            bounds: Bounds::new(-5.0, 5.0),
            mutation_sigma: NonNegativeRate::new(0.2),
            selection: GaSelection::Tournament { size: 2 },
            crossover: GaCrossover::BlxAlpha {
                alpha: NonNegativeRate::new(0.5),
            },
            replacement: GaReplacement::Elitist { elitism_k: 1 },
        };
        let fitness_fn = FromLandscape::new(Sphere);

        let mut evo_loop = EvolutionaryLoop::new(strategy, params, fitness_fn, 42, device, 200)
            .expect("valid params");
        evo_loop.reset();
        while !evo_loop.is_done() {
            evo_loop.step();
        }
        let m = evo_loop.latest_metrics().unwrap();
        assert!(
            m.best_fitness_ever() < 1e-2,
            "expected Sphere-D2 convergence, got best_fitness_ever={}",
            m.best_fitness_ever()
        );
    }

    /// §7.2 monotone-`best_fitness_ever` property: the rolling best fitness a
    /// caller reads from [`StrategyMetrics::best_fitness_ever`] must never
    /// decrease across generations. Driven on a *maximise* objective (so the
    /// user-space value is the canonical value unflipped), the elitist GA can
    /// only ever raise or hold the rolling best. (Determinism is covered in
    /// `tests/determinism.rs` — not duplicated here.)
    #[test]
    fn best_fitness_ever_is_monotone_nondecreasing() {
        use rlevo_core::objective::ObjectiveSense;

        let device = Device::flex();
        let strategy = GeneticAlgorithm::new();
        let params = GaConfig {
            pop_size: 32,
            genome_dim: 3,
            bounds: Bounds::new(-5.0, 5.0),
            mutation_sigma: NonNegativeRate::new(0.3),
            selection: GaSelection::Tournament { size: 2 },
            crossover: GaCrossover::BlxAlpha {
                alpha: NonNegativeRate::new(0.5),
            },
            replacement: GaReplacement::Elitist { elitism_k: 1 },
        };
        // Maximise sum-of-squares: the objective sense is irrelevant to the
        // property (monotonicity, not convergence), but a maximise sense makes
        // the reported user-space value equal the canonical rolling best.
        let fitness_fn = FromLandscape::with_sense(Sphere, ObjectiveSense::Maximize);

        let mut evo_loop = EvolutionaryLoop::new(strategy, params, fitness_fn, 123, device, 40)
            .expect("valid params");
        evo_loop.reset();

        let mut prev: f32 = f32::NEG_INFINITY;
        while !evo_loop.is_done() {
            evo_loop.step();
            let cur: f32 = evo_loop.latest_metrics().unwrap().best_fitness_ever();
            assert!(
                cur >= prev,
                "best_fitness_ever must be non-decreasing: {cur} >= {prev}"
            );
            prev = cur;
        }
    }

    /// Direct-`tell` regression for the `update_best` scan (ADR 0034 decision 3,
    /// `rules.md` section 3). `EvolutionaryLoop::step` sanitizes fitness before
    /// `tell`, but a direct caller does not, so a raw `NaN` can arrive at index
    /// 0. Seeding the scan with `fitness[0]` and comparing with `>` made every
    /// comparison against that `NaN` false, so the champion write was skipped
    /// while `best_fitness` still ratcheted up from the sanitizing
    /// `StrategyMetrics::from_host_fitness` — a permanent `best() == None`
    /// desync. The winner here is row 1.
    #[test]
    fn direct_tell_with_nan_at_index_zero_records_champion() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;

        let device = Device::flex();
        let (pop, dim) = (6usize, 3usize);
        let params = GaConfig::default_for(pop, dim);
        let strategy = GeneticAlgorithm::new();
        let mut rng = StdRng::seed_from_u64(0);

        // Row `i` is filled with the constant `i`, so the champion row is
        // identifiable from its contents alone.
        let rows: Vec<f32> = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0]
            .iter()
            .flat_map(|&v| vec![v; dim])
            .collect();
        let population = Tensor::<2>::from_data(TensorData::new(rows, [pop, dim]), &device);
        // Raw (unsanitized) fitness: NaN first, clear finite winner at index 1.
        let fitness = Tensor::<1>::from_data(
            TensorData::new(vec![f32::NAN, 1000.0, 1.0, 2.0, 3.0, 4.0], [pop]),
            &device,
        );
        let state = GaState {
            population: population.clone(),
            fitness: Vec::new(),
            best_genome: None,
            best_fitness: f32::NEG_INFINITY,
            generation: 0,
        };

        let (next, _m) = strategy.tell(&params, population, fitness, state, &mut rng);
        let (genome, best_f) = strategy
            .best(&next)
            .expect("a finite winner exists, so the champion must be recorded");
        approx::assert_relative_eq!(best_f, 1000.0, epsilon = 1e-6);
        let row = genome
            .into_data()
            .try_into_vec::<f32>()
            .expect("champion row host-read of a tensor this test just built");
        assert_eq!(
            row,
            vec![1.0f32; dim],
            "champion genome must be population row 1, the finite winner"
        );
    }

    #[test]
    fn test_ga_first_tell_persists_injected_population() {
        use rand::{SeedableRng, rngs::StdRng};

        let device = Device::flex();
        let pop = 4;
        let dim = 3;
        let params = GaConfig {
            replacement: GaReplacement::Elitist { elitism_k: 1 },
            ..GaConfig::default_for(pop, dim)
        };
        let strategy = GeneticAlgorithm::new();
        let mut rng = StdRng::seed_from_u64(19);
        let init_state = strategy.init(&params, &mut rng, &device);
        let (mut asked_pop, asked_state) = strategy.ask(&params, &init_state, &mut rng, &device);

        // Simulate caller-side Generation-1 injection (e.g. ERL RL->EA or
        // Lamarckian memetic writeback) overwriting row 0 with sentinel weights.
        let injected = vec![4.25_f32; dim];
        asked_pop = asked_pop.slice_assign(
            [0..1, 0..dim],
            Tensor::<2>::from_data(TensorData::new(injected.clone(), [1, dim]), &device),
        );
        let fitness =
            Tensor::<1>::from_data(TensorData::new(vec![100.0, 1.0, 2.0, 3.0], [pop]), &device);

        let (gen1_state, _) = strategy.tell(&params, asked_pop, fitness, asked_state, &mut rng);
        let stored_row0: Vec<f32> = gen1_state
            .population
            .clone()
            .slice([0..1, 0..dim])
            .into_data()
            .try_into_vec::<f32>()
            .expect("host read");
        assert_eq!(
            stored_row0, injected,
            "first tell must persist caller-modified population rows into GaState"
        );

        // On Generation 2 with worse offspring, elitism must preserve the
        // injected genome rather than a stale pre-injection random row.
        let (gen2_pop, gen2_asked) = strategy.ask(&params, &gen1_state, &mut rng, &device);
        let worse_fit = Tensor::<1>::from_data(
            TensorData::new(vec![-10.0, -20.0, -30.0, -40.0], [pop]),
            &device,
        );
        let (gen2_state, _) = strategy.tell(&params, gen2_pop, worse_fit, gen2_asked, &mut rng);
        let gen2_rows: Vec<f32> = gen2_state
            .population
            .into_data()
            .try_into_vec::<f32>()
            .expect("host read");
        assert!(
            gen2_rows
                .chunks_exact(dim)
                .any(|row| row == injected.as_slice()),
            "elitist Generation 2 must carry forward the injected genome, not a stale random row"
        );
    }
}
