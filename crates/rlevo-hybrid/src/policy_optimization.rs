//! Evolutionary Reinforcement Learning (ERL) driver.
//!
//! Couples a flat-genome evolutionary [`Strategy`] with a gradient-trained
//! off-policy RL agent (`Agent + OffPolicyLearner + ActorParams`) following
//! Khadka & Tumer (2018), *Evolution-Guided Policy Gradient in Reinforcement
//! Learning* (`NeurIPS` 2018):
//!
//! 1. **Ask & roll out:** Ask the evolutionary strategy for a population of
//!    flat policy vectors (`Tensor<2>`), unflatten each row via
//!    [`ModuleReshaper`], and evaluate each actor across `eval_episodes`
//!    (in parallel over `rayon` when `parallel` is `true`) using
//!    **per-generation Common Random Numbers (CRN)** derived from
//!    `(seed, generation, SeedPurpose::Rollout)`.
//! 2. **Shared replay ingestion:** Push every transition harvested by the
//!    population into the RL learner's replay buffer in deterministic member
//!    order (`0..pop_size`), guaranteeing bit-identical replay state between
//!    parallel and serial modes on `Flex`.
//! 3. **RL exploration & gradient updates:** Run `rl_episodes_per_gen`
//!    exploratory episodes with the RL learner, pushing their transitions into
//!    replay, then perform `rl_updates_per_gen` off-policy gradient steps.
//! 4. **Periodic synchronization (`sync_period`):**
//!    - **RL -> EA (unconditional, Khadka & Tumer Alg. 1):** Snapshot the RL
//!      actor via [`ActorParams::inference_net`], evaluate it on the same
//!      generation episode seeds (harvesting its transitions too), flatten it,
//!      and overwrite the population's worst-fitness slot (`population` row
//!      and `fitness` entry) before [`Strategy::tell`].
//!    - **EA -> RL (optional, `elite_sync_tau = Some(tau)`):** Blend the
//!      pre-injection generation elite into the RL actor in flat parameter
//!      space (`$\theta_{\text{new}} = (1 - \tau)\theta_{\text{actor}} + \tau\theta_{\text{elite}}$`)
//!      and install it via [`ActorParams::set_actor`].
//! 5. **Tell:** Hand the canonical (maximise-native, sanitised) fitness tensor
//!    and population to [`Strategy::tell`].
//!
//! # Two ways to drive [`ErlLoop`]
//!
//! Mirrors [`EvolutionaryLoop`](rlevo_evolution::EvolutionaryLoop) (ADR 0085):
//!
//! - **Hand-driven:** [`ErlLoop::reset`], [`ErlLoop::step`],
//!   [`ErlLoop::is_done`], [`ErlLoop::latest_metrics`].
//! - **Evaluation harness:** implements [`GenerationProbe`] so
//!   `Evaluator::run_trials` can run many seeded trials and emit `ea/*`
//!   (including the five-number `ea/fitness/*` fan), `erl/*`, and forwarded
//!   learner `rl/*` metrics.

use std::cmp::Ordering;
use std::marker::PhantomData;

use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use rlevo_core::agent::{Agent, Transition};
use rlevo_core::base::HostRow;
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EpisodeStatus};
use rlevo_core::evaluation::GenerationProbe;
use rlevo_core::fitness::Metric;
use rlevo_core::rand::rngs::StdRng;
use rlevo_core::rand::{Rng, SeedableRng};
use rlevo_evolution::fitness::sanitize_fitness;
use rlevo_evolution::param_reshaper::ModuleReshaper;
use rlevo_evolution::rng::{SeedPurpose, seed_stream};
use rlevo_evolution::strategy::{Strategy, StrategyMetrics};

use crate::capabilities::{ActorParams, OffPolicyLearner};

/// Configuration for an [`ErlLoop`] run.
///
/// Validated at [`ErlLoop::new`] via [`Validate::validate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErlConfig {
    /// Number of episodes evaluated per population individual (and for the RL
    /// actor on sync generations) each generation. Must be `>= 1`.
    pub eval_episodes: usize,
    /// Hard step cap per episode. An episode cut at this cap passes
    /// [`EpisodeStatus::Truncated`] to [`Agent::on_episode_end`] while its
    /// final stored [`Transition`] keeps [`EpisodeStatus::Running`]
    /// (ADR 0048 / ADR 0095). Must be `>= 1`.
    pub max_steps_per_episode: usize,
    /// Number of exploratory RL episodes run each generation (`>= 0`).
    pub rl_episodes_per_gen: usize,
    /// Number of [`OffPolicyLearner::learn`] gradient steps attempted each
    /// generation (`>= 0`).
    pub rl_updates_per_gen: usize,
    /// Generations between RL -> EA (and optional EA -> RL) parameter
    /// synchronizations. Must be `>= 1`.
    pub sync_period: usize,
    /// Optional Polyak factor `$\tau \in (0, 1]$` for blending the generation
    /// elite into the RL actor on sync generations:
    /// `$\theta_{\text{new}} = (1 - \tau)\theta_{\text{actor}} + \tau\theta_{\text{elite}}$`.
    /// `None` disables EA -> RL overwrite (classic one-way Khadka & Tumer).
    pub elite_sync_tau: Option<f32>,
    /// Whether to evaluate population members in parallel over `rayon`.
    /// Both `true` and `false` produce bit-identical replay insertion order
    /// and returns on `Flex`.
    pub parallel: bool,
}

impl Default for ErlConfig {
    fn default() -> Self {
        Self {
            eval_episodes: 1,
            max_steps_per_episode: 200,
            rl_episodes_per_gen: 1,
            rl_updates_per_gen: 64,
            sync_period: 1,
            elite_sync_tau: None,
            parallel: true,
        }
    }
}

impl Validate for ErlConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "ErlConfig";
        config::at_least(C, "eval_episodes", self.eval_episodes, 1)?;
        config::at_least(C, "max_steps_per_episode", self.max_steps_per_episode, 1)?;
        config::at_least(C, "sync_period", self.sync_period, 1)?;
        if let Some(tau) = self.elite_sync_tau {
            config::positive(C, "elite_sync_tau", f64::from(tau))?;
            config::in_range(C, "elite_sync_tau", 0.0, 1.0, f64::from(tau))?;
        }
        Ok(())
    }
}

/// Per-generation metrics produced by [`ErlLoop`].
///
/// Wraps the inner evolutionary strategy's [`StrategyMetrics`] alongside
/// ERL-specific scalars and cumulative trial counters (ADR 0097).
///
/// The associated string constants are wire format for
/// [`GenerationProbe::emit_metrics`].
#[derive(Debug, Clone)]
pub struct ErlMetrics {
    strategy: StrategyMetrics,
    rl_episode_return: Option<f32>,
    total_rl_updates: u64,
    total_env_steps: u64,
    rl_to_ea_syncs: u64,
    ea_to_rl_syncs: u64,
}

impl ErlMetrics {
    /// Metric name for the generation's mean exploratory RL episode return.
    pub const RL_RETURN: &'static str = "erl/rl_return";
    /// Metric name for cumulative off-policy RL updates applied since `begin`.
    pub const RL_UPDATES: &'static str = "erl/rl_updates";
    /// Metric name for cumulative environment steps across EA and RL rollouts
    /// since `begin`.
    pub const ENV_STEPS: &'static str = "erl/env_steps";
    /// Metric name for cumulative RL -> EA worst-slot injections since `begin`.
    pub const RL_TO_EA_SYNCS: &'static str = "erl/rl_to_ea_syncs";
    /// Metric name for cumulative EA -> RL elite Polyak syncs since `begin`.
    pub const EA_TO_RL_SYNCS: &'static str = "erl/ea_to_rl_syncs";

    /// Inner evolutionary strategy metrics for the generation that just
    /// completed.
    #[must_use]
    pub const fn strategy(&self) -> &StrategyMetrics {
        &self.strategy
    }

    /// Completed generation count (`1` after the first `step`).
    #[must_use]
    pub fn generation(&self) -> usize {
        self.strategy.generation()
    }

    /// Best (maximise-native) population fitness observed in this generation.
    #[must_use]
    pub fn best_fitness(&self) -> f32 {
        self.strategy.best_fitness()
    }

    /// Rolling best fitness observed across all completed generations.
    #[must_use]
    pub fn best_fitness_ever(&self) -> f32 {
        self.strategy.best_fitness_ever()
    }

    /// Mean population fitness observed in this generation.
    #[must_use]
    pub fn mean_fitness(&self) -> f32 {
        self.strategy.mean_fitness()
    }

    /// Mean return across the generation's exploratory RL episodes, or `None`
    /// when `rl_episodes_per_gen == 0`.
    #[must_use]
    pub const fn rl_episode_return(&self) -> Option<f32> {
        self.rl_episode_return
    }

    /// Cumulative number of applied off-policy gradient updates since `reset`.
    #[must_use]
    pub const fn total_rl_updates(&self) -> u64 {
        self.total_rl_updates
    }

    /// Cumulative number of environment steps across EA and RL rollouts since
    /// `reset`.
    #[must_use]
    pub const fn total_env_steps(&self) -> u64 {
        self.total_env_steps
    }

    /// Cumulative number of RL -> EA actor injections since `reset`.
    #[must_use]
    pub const fn rl_to_ea_syncs(&self) -> u64 {
        self.rl_to_ea_syncs
    }

    /// Cumulative number of EA -> RL elite Polyak syncs since `reset`.
    #[must_use]
    pub const fn ea_to_rl_syncs(&self) -> u64 {
        self.ea_to_rl_syncs
    }
}

/// One harvested episode from an actor rollout: its ordered transitions and the
/// episode's terminal/cap-cut status to report to [`Agent::on_episode_end`].
type HarvestedEpisode<E> = (
    Vec<Transition<<E as Environment>::ObservationType, <E as Environment>::ActionType>>,
    EpisodeStatus,
);

/// Result of evaluating one actor over a generation's episode seeds:
/// `(mean_return, harvested_episodes)`.
type ActorEvalResult<E> = (f32, Vec<HarvestedEpisode<E>>);

/// Active per-run state populated by [`ErlLoop::reset`].
struct RunState<S: Strategy, L: ActorParams<O, A>, O, A> {
    strategy_state: S::State,
    learner: L,
    reshaper: ModuleReshaper<L::Actor>,
    rng: StdRng,
    generation: usize,
    total_rl_updates: u64,
    total_env_steps: u64,
    rl_to_ea_syncs: u64,
    ea_to_rl_syncs: u64,
    latest_metrics: Option<ErlMetrics>,
}

/// Evolutionary Reinforcement Learning generation loop (Khadka & Tumer, 2018).
///
/// Drives a flat-genome [`Strategy`] (`Genome = Tensor<2>`) alongside an
/// off-policy actor-critic learner (`Agent + OffPolicyLearner + ActorParams`),
/// sharing transitions harvested from population rollouts and periodically
/// synchronizing actor weights.
///
/// Construct with [`ErlLoop::new`], supplying both a learner factory
/// `LF: Fn(u64) -> L + Send + Sync` and an environment factory
/// `EF: Fn(u64) -> E + Send + Sync` so [`reset`](Self::reset) /
/// [`GenerationProbe::begin`] always starts from a pristine learner and
/// replays bit-identically on `Flex`.
pub struct ErlLoop<S, L, E, LF, EF>
where
    S: Strategy<Genome = Tensor<2>>,
    E: Environment,
    L: ActorParams<E::ObservationType, E::ActionType>,
{
    strategy: S,
    strategy_params: S::Params,
    learner_factory: LF,
    env_factory: EF,
    erl_config: ErlConfig,
    seed: u64,
    plain_device: Device,
    max_generations: usize,
    run: Option<RunState<S, L, E::ObservationType, E::ActionType>>,
    _env: PhantomData<fn() -> E>,
}

impl<S, L, E, LF, EF> std::fmt::Debug for ErlLoop<S, L, E, LF, EF>
where
    S: Strategy<Genome = Tensor<2>>,
    E: Environment,
    L: ActorParams<E::ObservationType, E::ActionType>,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ErlLoop")
            .field("erl_config", &self.erl_config)
            .field("seed", &self.seed)
            .field("plain_device", &self.plain_device)
            .field("max_generations", &self.max_generations)
            .field("generation", &self.run.as_ref().map_or(0, |r| r.generation))
            .finish_non_exhaustive()
    }
}

impl<S, L, E, LF, EF> ErlLoop<S, L, E, LF, EF>
where
    S: Strategy<Genome = Tensor<2>>,
    S::Params: Validate,
    E: Environment,
    E::ObservationType: HostRow + Clone + Send,
    E::ActionType: Clone + Send,
    L: Agent<E::ObservationType, E::ActionType>
        + OffPolicyLearner<E::ObservationType, E::ActionType>
        + ActorParams<E::ObservationType, E::ActionType>
        + Send
        + Sync,
    LF: Fn(u64) -> L + Send + Sync,
    EF: Fn(u64) -> E + Send + Sync,
{
    /// Constructs a new [`ErlLoop`] after validating both `strategy_params`
    /// and `erl_config`.
    ///
    /// Call [`reset`](Self::reset) before stepping by hand, or hand the loop
    /// directly to `GenerationTrial` / `Evaluator::run_trials` (which calls
    /// [`GenerationProbe::begin`] automatically).
    ///
    /// `device` is normalised to a plain (non-autodiff) device for the
    /// evolutionary population tensors and [`ModuleReshaper`]; the RL learner
    /// constructed by `learner_factory` owns its own autodiff training device
    /// (ADR 0093).
    ///
    /// # Errors
    ///
    /// Returns the first [`ConfigError`] from `strategy_params.validate()` or
    /// `erl_config.validate()`.
    // Eight constructor arguments mirror `EvolutionaryLoop::new` plus the
    // learner factory and `ErlConfig` required by ERL; splitting them into an
    // extra wrapper struct would add boilerplate without narrowing invariants.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        strategy: S,
        strategy_params: S::Params,
        learner_factory: LF,
        env_factory: EF,
        erl_config: ErlConfig,
        seed: u64,
        device: Device,
        max_generations: usize,
    ) -> Result<Self, ConfigError> {
        strategy_params.validate()?;
        erl_config.validate()?;
        Ok(Self {
            strategy,
            strategy_params,
            learner_factory,
            env_factory,
            erl_config,
            seed,
            plain_device: device.without_autodiff(),
            max_generations,
            run: None,
            _env: PhantomData,
        })
    }

    /// Resets the loop to generation 0, re-seeding deterministically and
    /// constructing a fresh learner from `learner_factory`.
    pub fn reset(&mut self) {
        let mut rng = StdRng::seed_from_u64(self.seed);
        let learner_seed = rng.next_u64();
        let learner = (self.learner_factory)(learner_seed);
        let reshaper = ModuleReshaper::new(learner.inference_net());
        let strategy_state =
            self.strategy
                .init(&self.strategy_params, &mut rng, &self.plain_device);
        self.run = Some(RunState {
            strategy_state,
            learner,
            reshaper,
            rng,
            generation: 0,
            total_rl_updates: 0,
            total_env_steps: 0,
            rl_to_ea_syncs: 0,
            ea_to_rl_syncs: 0,
            latest_metrics: None,
        });
    }

    /// Advances the ERL loop by exactly one generation.
    ///
    /// Like [`EvolutionaryLoop::step`](rlevo_evolution::EvolutionaryLoop::step),
    /// this method does not consult `max_generations` (ADR 0085): check
    /// [`is_done`](Self::is_done) before calling in a hand-written loop.
    ///
    /// # Panics
    ///
    /// - Panics if called before [`reset`](Self::reset).
    /// - Panics if the strategy's genome width disagrees with the learner
    ///   actor's flat parameter count (`reshaper.num_params()`).
    /// - Panics if an environment's `reset` or `step` returns an `Err`, or if
    ///   [`OffPolicyLearner::learn`] returns a [`PolyakError`](rlevo_reinforcement_learning::target::PolyakError).
    // One cohesive generation pipeline (ask -> rollout -> harvest -> RL rollouts
    // -> RL updates -> periodic RL<->EA sync -> tell); splitting mid-step would
    // scatter borrow-checked `RunState` mutations across private helpers.
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self) {
        let run = self
            .run
            .as_mut()
            .expect("ErlLoop::step called before ErlLoop::reset");

        // 1. Ask strategy for the current generation's population.
        let (mut population, asked_state) = self.strategy.ask(
            &self.strategy_params,
            &run.strategy_state,
            &mut run.rng,
            &self.plain_device,
        );
        let [pop_size, genome_dim] = population.dims();
        assert_eq!(
            genome_dim,
            run.reshaper.num_params(),
            "ErlLoop::step: strategy genome_dim ({genome_dim}) does not match actor num_params ({})",
            run.reshaper.num_params()
        );

        // 2. Per-generation CRN episode seeds (shared across all members of this
        //    generation and the RL actor on sync generations, fresh each gen).
        let mut rollout_stream =
            seed_stream(self.seed, run.generation as u64, SeedPurpose::Rollout);
        let episode_seeds: Vec<u64> = (0..self.erl_config.eval_episodes)
            .map(|_| rollout_stream.next_u64())
            .collect();

        // 3. Unflatten each population row into a plain-device actor.
        let actors: Vec<L::Actor> = (0..pop_size)
            .map(|i| {
                let row = population
                    .clone()
                    .slice([i..i + 1, 0..genome_dim])
                    .reshape([genome_dim]);
                run.reshaper.unflatten(row)
            })
            .collect();

        // 4. Evaluate population actors (parallel or serial), harvesting transitions.
        let learner_ref: &L = &run.learner;
        let env_factory = &self.env_factory;
        let max_steps = self.erl_config.max_steps_per_episode;
        let eval_results: Vec<ActorEvalResult<E>> = if self.erl_config.parallel {
            actors
                .par_iter()
                .map(|actor| {
                    eval_actor_episodes(learner_ref, actor, env_factory, &episode_seeds, max_steps)
                })
                .collect()
        } else {
            actors
                .iter()
                .map(|actor| {
                    eval_actor_episodes(learner_ref, actor, env_factory, &episode_seeds, max_steps)
                })
                .collect()
        };

        // 5. Push harvested transitions into replay in deterministic member and
        //    episode order, flushing episode boundaries via `on_episode_end`
        //    (required for cap-cut episodes under `$n$`-step learners).
        let mut fitness_vals: Vec<f32> = Vec::with_capacity(pop_size);
        for (ret, episodes) in eval_results {
            for (transitions, end_status) in episodes {
                run.total_env_steps = run.total_env_steps.saturating_add(transitions.len() as u64);
                for transition in transitions {
                    run.learner.push_transition(transition);
                }
                run.learner.on_episode_end(end_status);
            }
            fitness_vals.push(sanitize_fitness(ret));
        }

        // 6. Exploratory RL episodes.
        let rl_episode_return = if self.erl_config.rl_episodes_per_gen > 0 {
            run.learner.set_training(true);
            let mut rl_rng = StdRng::seed_from_u64(rollout_stream.next_u64());
            let mut total_ret = 0.0_f64;
            for _ in 0..self.erl_config.rl_episodes_per_gen {
                let ep_seed = rollout_stream.next_u64();
                let (ep_ret, steps) = run_rl_episode(
                    &mut run.learner,
                    env_factory,
                    ep_seed,
                    max_steps,
                    &mut rl_rng,
                );
                total_ret += ep_ret;
                run.total_env_steps = run.total_env_steps.saturating_add(steps as u64);
            }
            // Episode counts are small positive integers well inside f64 exact range.
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            let mean_ret = (total_ret / self.erl_config.rl_episodes_per_gen as f64) as f32;
            Some(mean_ret)
        } else {
            None
        };

        // 7. Off-policy gradient updates.
        for _ in 0..self.erl_config.rl_updates_per_gen {
            let outcome = run
                .learner
                .learn(&mut run.rng)
                .expect("ErlLoop: target network parameter topology must match online network");
            if outcome.is_some() {
                run.total_rl_updates = run.total_rl_updates.saturating_add(1);
            }
        }

        // 8. Periodic RL <-> EA parameter synchronization.
        let completed_gen = run.generation + 1;
        if pop_size > 0 && completed_gen.is_multiple_of(self.erl_config.sync_period) {
            let (best_idx, worst_idx) = argmax_argmin(&fitness_vals);
            let pre_injection_best_fit = fitness_vals[best_idx];

            // Capture pre-injection EA elite before modifying `population`.
            let elite_flat = self.erl_config.elite_sync_tau.map(|_| {
                population
                    .clone()
                    .slice([best_idx..best_idx + 1, 0..genome_dim])
                    .reshape([genome_dim])
            });

            // RL -> EA worst-slot replacement (Khadka & Tumer Alg. 1).
            // When `pop_size == 1` (`best_idx == worst_idx`), overwrite the sole
            // individual only if the RL actor matches or beats it so single-
            // offspring strategies (e.g. (1+1)-ES) do not lose all EA mutations.
            let rl_actor = run.learner.inference_net();
            let (rl_eval_ret, rl_episodes) = eval_actor_episodes(
                &run.learner,
                &rl_actor,
                env_factory,
                &episode_seeds,
                max_steps,
            );
            for (transitions, end_status) in rl_episodes {
                run.total_env_steps = run.total_env_steps.saturating_add(transitions.len() as u64);
                for transition in transitions {
                    run.learner.push_transition(transition);
                }
                run.learner.on_episode_end(end_status);
            }
            let rl_eval_fit = sanitize_fitness(rl_eval_ret);
            let rl_flat = run.reshaper.flatten(&rl_actor, &self.plain_device);
            let should_inject_rl =
                pop_size > 1 || rl_eval_fit.total_cmp(&fitness_vals[worst_idx]) != Ordering::Less;
            if should_inject_rl {
                population = population.slice_assign(
                    [worst_idx..worst_idx + 1, 0..genome_dim],
                    rl_flat.clone().reshape([1, genome_dim]),
                );
                fitness_vals[worst_idx] = rl_eval_fit;
                run.rl_to_ea_syncs = run.rl_to_ea_syncs.saturating_add(1);
            }

            // Optional EA -> RL flat-vector Polyak blend. Guard against a broken
            // generation (`-inf` fitness) or non-finite elite parameters so
            // `set_actor` never poisons the live RL actor and target actor.
            if let (Some(tau), Some(elite)) = (self.erl_config.elite_sync_tau, elite_flat)
                && pre_injection_best_fit.is_finite()
                && tensor_all_finite(&elite)
            {
                // `1.0` is an exact dyadic sentinel for a hard copy (matches `polyak_update`).
                #[allow(clippy::float_cmp)]
                let blended = if tau == 1.0 {
                    elite
                } else {
                    rl_flat.mul_scalar(1.0 - tau) + elite.mul_scalar(tau)
                };
                let blended_actor = run.reshaper.unflatten(blended);
                run.learner.set_actor(blended_actor);
                run.ea_to_rl_syncs = run.ea_to_rl_syncs.saturating_add(1);
            }
        }

        // 9. Tell the strategy with canonical, sanitised fitness.
        let fitness_tensor = Tensor::<1>::from_data(
            TensorData::new(fitness_vals, [pop_size]),
            &self.plain_device,
        );
        let (next_state, strategy_metrics) = self.strategy.tell(
            &self.strategy_params,
            population,
            fitness_tensor,
            asked_state,
            &mut run.rng,
        );

        run.strategy_state = next_state;
        run.generation = completed_gen;
        run.latest_metrics = Some(ErlMetrics {
            strategy: strategy_metrics,
            rl_episode_return,
            total_rl_updates: run.total_rl_updates,
            total_env_steps: run.total_env_steps,
            rl_to_ea_syncs: run.rl_to_ea_syncs,
            ea_to_rl_syncs: run.ea_to_rl_syncs,
        });
    }

    /// Whether the configured generation budget has been reached.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.generation() >= self.max_generations
    }

    /// Number of completed generations (`0` before the first `step`).
    #[must_use]
    pub fn generation(&self) -> usize {
        self.run.as_ref().map_or(0, |r| r.generation)
    }

    /// Configured generation budget.
    #[must_use]
    pub const fn max_generations(&self) -> usize {
        self.max_generations
    }

    /// Most recent generation's metrics, or `None` before the first `step`.
    #[must_use]
    pub fn latest_metrics(&self) -> Option<&ErlMetrics> {
        self.run.as_ref().and_then(|r| r.latest_metrics.as_ref())
    }

    /// Borrows the active off-policy RL learner, or `None` before `reset`.
    #[must_use]
    pub fn learner(&self) -> Option<&L> {
        self.run.as_ref().map(|r| &r.learner)
    }

    /// Reconstructs the best evolved actor found by the evolutionary strategy
    /// so far, or `None` before the first `step` completes.
    #[must_use]
    pub fn best_actor(&self) -> Option<L::Actor> {
        let run = self.run.as_ref()?;
        let (best_genome, _fit) = self.strategy.best(&run.strategy_state)?;
        let num_params = run.reshaper.num_params();
        let flat = best_genome.reshape([num_params]);
        Some(run.reshaper.unflatten(flat))
    }
}

impl<S, L, E, LF, EF> GenerationProbe for ErlLoop<S, L, E, LF, EF>
where
    S: Strategy<Genome = Tensor<2>>,
    S::Params: Validate,
    E: Environment,
    E::ObservationType: HostRow + Clone + Send,
    E::ActionType: Clone + Send,
    L: Agent<E::ObservationType, E::ActionType>
        + OffPolicyLearner<E::ObservationType, E::ActionType>
        + ActorParams<E::ObservationType, E::ActionType>
        + Send
        + Sync,
    LF: Fn(u64) -> L + Send + Sync,
    EF: Fn(u64) -> E + Send + Sync,
{
    type Metrics = ErlMetrics;

    fn begin(&mut self) {
        self.reset();
    }

    fn advance(&mut self) -> Option<Self::Metrics> {
        if self.is_done() {
            return None;
        }
        self.step();
        self.latest_metrics().cloned()
    }

    /// Emits `ea/*` (including the `ea/fitness/*` five-number fan), `erl/*`
    /// scalars and cumulative counters (ADR 0097), plus the learner's own
    /// `rl/*` metrics. Returns empty before the first generation.
    fn emit_metrics(&self) -> Vec<Metric> {
        let Some(run) = self.run.as_ref() else {
            return Vec::new();
        };
        let Some(m) = run.latest_metrics.as_ref() else {
            return Vec::new();
        };
        let mut metrics = strategy_metrics_to_vec(&m.strategy);
        if let Some(rl_ret) = m.rl_episode_return {
            metrics.push(Metric::Scalar {
                name: ErlMetrics::RL_RETURN.to_string(),
                value: f64::from(rl_ret),
            });
        }
        metrics.push(Metric::Counter {
            name: ErlMetrics::RL_UPDATES.to_string(),
            count: m.total_rl_updates,
        });
        metrics.push(Metric::Counter {
            name: ErlMetrics::ENV_STEPS.to_string(),
            count: m.total_env_steps,
        });
        metrics.push(Metric::Counter {
            name: ErlMetrics::RL_TO_EA_SYNCS.to_string(),
            count: m.rl_to_ea_syncs,
        });
        metrics.push(Metric::Counter {
            name: ErlMetrics::EA_TO_RL_SYNCS.to_string(),
            count: m.ea_to_rl_syncs,
        });
        metrics.extend(run.learner.emit_metrics());
        metrics
    }
}

/// Evaluates a frozen plain-device `actor` across `episode_seeds`, returning
/// `(mean_return, harvested_episodes)` with each episode's final status
/// (`Truncated` when cut at `max_steps`, while the last stored transition keeps
/// `Running` per ADR 0048 / ADR 0095).
fn eval_actor_episodes<L, E, EF>(
    learner: &L,
    actor: &L::Actor,
    env_factory: &EF,
    episode_seeds: &[u64],
    max_steps: usize,
) -> ActorEvalResult<E>
where
    E: Environment,
    E::ObservationType: Clone,
    E::ActionType: Clone,
    L: ActorParams<E::ObservationType, E::ActionType>,
    EF: Fn(u64) -> E,
{
    let mut episodes = Vec::with_capacity(episode_seeds.len());
    let mut total_return = 0.0_f64;

    for &ep_seed in episode_seeds {
        let mut env = env_factory(ep_seed);
        let mut snap = env
            .reset()
            .expect("ErlLoop: environment reset failed during actor evaluation");
        let mut transitions = Vec::with_capacity(max_steps);
        let mut ep_return = 0.0_f64;

        for _ in 0..max_steps {
            if snap.status.is_done() {
                break;
            }
            let obs = snap.observation;
            let action = learner.act_with(actor, &obs);
            let next = env
                .step(action.clone())
                .expect("ErlLoop: environment step failed during actor evaluation");
            let reward = next.reward.value();
            ep_return += f64::from(reward);
            transitions.push(Transition {
                obs,
                action,
                reward,
                next_obs: next.observation.clone(),
                status: next.status,
            });
            snap = next;
        }
        let end_status = if snap.status.is_done() {
            snap.status
        } else {
            EpisodeStatus::Truncated
        };
        episodes.push((transitions, end_status));
        total_return += ep_return;
    }

    // Episode count is validated >= 1 and small relative to f64 exact integer range.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let mean_return = (total_return / episode_seeds.len() as f64) as f32;
    (mean_return, episodes)
}

/// Runs one exploratory RL episode, pushing transitions directly into the
/// learner's replay buffer and notifying `on_episode_end` per ADR 0095.
fn run_rl_episode<L, E, EF>(
    learner: &mut L,
    env_factory: &EF,
    ep_seed: u64,
    max_steps: usize,
    rng: &mut dyn Rng,
) -> (f64, usize)
where
    E: Environment,
    E::ObservationType: Clone,
    E::ActionType: Clone,
    L: Agent<E::ObservationType, E::ActionType>
        + OffPolicyLearner<E::ObservationType, E::ActionType>,
    EF: Fn(u64) -> E,
{
    let mut env = env_factory(ep_seed);
    let mut snap = env
        .reset()
        .expect("ErlLoop: environment reset failed during RL episode");
    let mut ep_return = 0.0_f64;
    let mut steps = 0usize;

    for _ in 0..max_steps {
        if snap.status.is_done() {
            break;
        }
        let obs = snap.observation;
        let action = learner.act(&obs, rng);
        let next = env
            .step(action.clone())
            .expect("ErlLoop: environment step failed during RL episode");
        let reward = next.reward.value();
        ep_return += f64::from(reward);
        steps += 1;
        learner.push_transition(Transition {
            obs,
            action,
            reward,
            next_obs: next.observation.clone(),
            status: next.status,
        });
        snap = next;
    }

    let final_status = if snap.status.is_done() {
        snap.status
    } else {
        EpisodeStatus::Truncated
    };
    learner.on_episode_end(final_status);
    (ep_return, steps)
}

/// Returns `(argmax_idx, argmin_idx)` over a non-empty slice of sanitised
/// fitness values using `f32::total_cmp`.
///
/// Ties for `best_idx` favour the lowest index while ties for `worst_idx`
/// favour the highest index, guaranteeing `best_idx != worst_idx` whenever
/// `values.len() >= 2` (even when all members tie).
fn argmax_argmin(values: &[f32]) -> (usize, usize) {
    let mut best_idx = 0usize;
    let mut worst_idx = 0usize;
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v.total_cmp(&values[best_idx]) == Ordering::Greater {
            best_idx = i;
        }
        if matches!(
            v.total_cmp(&values[worst_idx]),
            Ordering::Less | Ordering::Equal
        ) {
            worst_idx = i;
        }
    }
    (best_idx, worst_idx)
}

/// Returns `true` iff every element in the 1-D flat parameter tensor is finite.
fn tensor_all_finite(t: &Tensor<1>) -> bool {
    t.clone()
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .is_ok_and(|vals| vals.iter().all(|v| v.is_finite()))
}

/// Converts [`StrategyMetrics`] to the exact `ea/*` scalar list emitted by
/// `EvolutionaryLoop`'s [`GenerationProbe`] impl so `RerunSink` draws the
/// five-number fan and overlays ERL runs beside pure EA baselines.
// Generation and population counts stay far below f64's 2^53 exact-integer limit.
#[allow(clippy::cast_precision_loss)]
fn strategy_metrics_to_vec(m: &StrategyMetrics) -> Vec<Metric> {
    fn scalar(name: &str, value: f64) -> Metric {
        Metric::Scalar {
            name: name.to_string(),
            value,
        }
    }
    vec![
        scalar(StrategyMetrics::GENERATION, m.generation() as f64),
        scalar(StrategyMetrics::POPULATION_SIZE, m.population_size() as f64),
        scalar(StrategyMetrics::BEST_FITNESS, f64::from(m.best_fitness())),
        scalar(
            StrategyMetrics::BEST_FITNESS_EVER,
            f64::from(m.best_fitness_ever()),
        ),
        scalar(StrategyMetrics::MEAN_FITNESS, f64::from(m.mean_fitness())),
        scalar(StrategyMetrics::WORST_FITNESS, f64::from(m.worst_fitness())),
        scalar(StrategyMetrics::BROKEN_COUNT, m.broken_count() as f64),
        scalar(
            StrategyMetrics::FITNESS_WHISKER_LO,
            f64::from(m.fitness_whisker_lo()),
        ),
        scalar(StrategyMetrics::FITNESS_Q25, f64::from(m.fitness_q25())),
        scalar(
            StrategyMetrics::FITNESS_MEDIAN,
            f64::from(m.fitness_median()),
        ),
        scalar(StrategyMetrics::FITNESS_Q75, f64::from(m.fitness_q75())),
        scalar(
            StrategyMetrics::FITNESS_WHISKER_HI,
            f64::from(m.fitness_whisker_hi()),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use burn::module::{Module, ModuleMapper, Param};
    use burn::tensor::{Device, Tensor, TensorData};
    use rlevo_core::config::Validate;
    use rlevo_core::evaluation::GenerationProbe;
    use rlevo_core::fitness::Metric;
    use rlevo_core::rand::rngs::StdRng;
    use rlevo_core::rand::{RngExt, SeedableRng};
    use rlevo_environments::classic::pendulum::{
        Pendulum, PendulumAction, PendulumConfig, PendulumObservation,
    };
    use rlevo_evolution::algorithms::ga::{GaConfig, GeneticAlgorithm};
    use rlevo_evolution::param_reshaper::ModuleReshaper;
    use rlevo_evolution::strategy::StrategyMetrics;
    use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_model::{
        MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig,
    };
    use rlevo_reinforcement_learning::algorithms::td3::td3_agent::Td3Agent;
    use rlevo_reinforcement_learning::algorithms::td3::td3_config::Td3TrainingConfig;

    use super::{ErlConfig, ErlLoop, ErlMetrics};

    type PendulumTd3 = Td3Agent<MlpActor, MlpCritic, PendulumObservation, PendulumAction, 2>;

    /// Deterministic host-RNG parameter initialiser so parallel test threads
    /// never race on Burn Flex's process-wide `Device::seed` mutex.
    struct SeededInit(StdRng);

    impl ModuleMapper for SeededInit {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let shape = param.dims();
            let count: usize = shape.iter().product();
            let data: Vec<f32> = (0..count)
                .map(|_| self.0.random_range(-0.2_f32..0.2_f32))
                .collect();
            param.map(move |t| Tensor::from_data(TensorData::new(data, shape), &t.device()))
        }
    }

    fn seeded_pendulum(seed: u64) -> Pendulum {
        Pendulum::with_config(PendulumConfig {
            seed,
            ..PendulumConfig::default()
        })
        .expect("valid pendulum config")
    }

    fn make_td3(seed: u64, device: &Device) -> PendulumTd3 {
        let mut init = SeededInit(StdRng::seed_from_u64(seed));
        let actor = MlpActorConfig {
            obs_dim: 3,
            hidden: vec![8],
            action_dim: 1,
            action_scale: 2.0,
        }
        .try_init(device)
        .expect("actor")
        .map(&mut init);
        let critic_1 = MlpCriticConfig {
            obs_dim: 3,
            action_dim: 1,
            hidden: vec![8],
        }
        .try_init(device)
        .expect("critic 1")
        .map(&mut init);
        let critic_2 = MlpCriticConfig {
            obs_dim: 3,
            action_dim: 1,
            hidden: vec![8],
        }
        .try_init(device)
        .expect("critic 2")
        .map(&mut init);
        let cfg = Td3TrainingConfig {
            replay_buffer_capacity: 512,
            batch_size: 8,
            learning_starts: 8,
            policy_frequency: 1,
            ..Td3TrainingConfig::default()
        };
        Td3Agent::new(actor, critic_1, critic_2, cfg, device.clone()).expect("valid td3 config")
    }

    fn actor_param_count(device: &Device) -> usize {
        let actor = MlpActorConfig {
            obs_dim: 3,
            hidden: vec![8],
            action_dim: 1,
            action_scale: 2.0,
        }
        .try_init(device)
        .expect("actor");
        ModuleReshaper::new(actor).num_params()
    }

    #[test]
    fn erl_config_default_valid_and_rejects_bad_fields() {
        assert!(ErlConfig::default().validate().is_ok());

        let bad = ErlConfig {
            eval_episodes: 0,
            ..ErlConfig::default()
        };
        assert_eq!(bad.validate().unwrap_err().field, "eval_episodes");

        let bad = ErlConfig {
            max_steps_per_episode: 0,
            ..ErlConfig::default()
        };
        assert_eq!(bad.validate().unwrap_err().field, "max_steps_per_episode");

        let bad = ErlConfig {
            sync_period: 0,
            ..ErlConfig::default()
        };
        assert_eq!(bad.validate().unwrap_err().field, "sync_period");

        for tau in [0.0_f32, -0.1, 1.5, f32::NAN, f32::INFINITY] {
            let bad = ErlConfig {
                elite_sync_tau: Some(tau),
                ..ErlConfig::default()
            };
            assert_eq!(bad.validate().unwrap_err().field, "elite_sync_tau");
        }

        let ok = ErlConfig {
            elite_sync_tau: Some(1.0),
            ..ErlConfig::default()
        };
        assert!(ok.validate().is_ok());
    }

    #[test]
    #[should_panic(expected = "ErlLoop::step called before ErlLoop::reset")]
    fn step_before_reset_panics() {
        let device = Device::flex();
        let dim = actor_param_count(&device);
        let ga_cfg = GaConfig::default_for(4, dim);
        let d_clone = device.clone();
        let mut erl = ErlLoop::new(
            GeneticAlgorithm::new(),
            ga_cfg,
            move |s| make_td3(s, &d_clone),
            seeded_pendulum,
            ErlConfig::default(),
            42,
            device,
            2,
        )
        .expect("valid");
        erl.step();
    }

    #[test]
    fn parallel_and_serial_replay_bit_identically_and_probe_exhausts_cleanly() {
        let device = Device::flex();
        let dim = actor_param_count(&device);

        let build = |parallel: bool| {
            let ga_cfg = GaConfig::default_for(4, dim);
            let erl_cfg = ErlConfig {
                eval_episodes: 1,
                max_steps_per_episode: 10,
                rl_episodes_per_gen: 1,
                rl_updates_per_gen: 2,
                sync_period: 1,
                elite_sync_tau: Some(0.5),
                parallel,
            };
            let d = device.clone();
            ErlLoop::new(
                GeneticAlgorithm::new(),
                ga_cfg,
                move |s| make_td3(s, &d),
                seeded_pendulum,
                erl_cfg,
                123,
                device.clone(),
                3,
            )
            .expect("valid")
        };

        let mut par_loop = build(true);
        let mut ser_loop = build(false);

        assert!(par_loop.emit_metrics().is_empty(), "empty before begin");

        par_loop.begin();
        ser_loop.begin();

        let mut par_bests = Vec::new();
        let mut ser_bests = Vec::new();
        while let Some(pm) = par_loop.advance() {
            let sm = ser_loop.advance().expect("serial matches parallel length");
            assert_eq!(pm.best_fitness().to_bits(), sm.best_fitness().to_bits());
            assert_eq!(pm.mean_fitness().to_bits(), sm.mean_fitness().to_bits());
            assert_eq!(pm.total_env_steps(), sm.total_env_steps());
            assert_eq!(pm.total_rl_updates(), sm.total_rl_updates());
            assert_eq!(pm.rl_to_ea_syncs(), sm.rl_to_ea_syncs());
            assert_eq!(pm.ea_to_rl_syncs(), sm.ea_to_rl_syncs());
            par_bests.push(pm.best_fitness().to_bits());
            ser_bests.push(sm.best_fitness().to_bits());
        }
        assert!(ser_loop.advance().is_none(), "exhaustion is a no-op");
        assert!(par_loop.advance().is_none(), "exhaustion is a no-op");
        assert_eq!(par_bests.len(), 3);
        assert!(par_loop.best_actor().is_some());

        // Verify emitted metric names include ea/*, ea/fitness/* fan, erl/*, and rl/*.
        let emitted = par_loop.emit_metrics();
        let names: Vec<&str> = emitted
            .iter()
            .map(|m| match m {
                Metric::Scalar { name, .. } | Metric::Counter { name, .. } => name.as_str(),
                Metric::Histogram { .. } => "",
            })
            .collect();
        for required in [
            StrategyMetrics::BEST_FITNESS,
            StrategyMetrics::FITNESS_WHISKER_LO,
            StrategyMetrics::FITNESS_Q25,
            StrategyMetrics::FITNESS_MEDIAN,
            StrategyMetrics::FITNESS_Q75,
            StrategyMetrics::FITNESS_WHISKER_HI,
            ErlMetrics::RL_RETURN,
            ErlMetrics::RL_UPDATES,
            ErlMetrics::ENV_STEPS,
            ErlMetrics::RL_TO_EA_SYNCS,
            ErlMetrics::EA_TO_RL_SYNCS,
        ] {
            assert!(
                names.contains(&required),
                "missing expected metric {required} in {names:?}"
            );
        }
        assert!(
            names.iter().any(|n| n.starts_with("rl/")),
            "expected forwarded rl/* metrics from learner, got {names:?}"
        );

        // Second begin()-to-exhaustion run on the same loop replays bit-identically.
        par_loop.begin();
        let mut replay_bests = Vec::new();
        while let Some(m) = par_loop.advance() {
            replay_bests.push(m.best_fitness().to_bits());
        }
        assert_eq!(replay_bests, par_bests);
    }

    #[test]
    fn one_way_khadka_tumer_never_triggers_ea_to_rl_sync() {
        let device = Device::flex();
        let dim = actor_param_count(&device);
        let ga_cfg = GaConfig::default_for(4, dim);
        let erl_cfg = ErlConfig {
            eval_episodes: 1,
            max_steps_per_episode: 8,
            rl_episodes_per_gen: 1,
            rl_updates_per_gen: 2,
            sync_period: 2,
            elite_sync_tau: None,
            parallel: false,
        };
        let d = device.clone();
        let mut erl = ErlLoop::new(
            GeneticAlgorithm::new(),
            ga_cfg,
            move |s| make_td3(s, &d),
            seeded_pendulum,
            erl_cfg,
            77,
            device,
            4,
        )
        .expect("valid");
        erl.reset();
        while !erl.is_done() {
            erl.step();
        }
        let m = erl.latest_metrics().expect("ran 4 generations");
        assert_eq!(m.generation(), 4);
        assert_eq!(m.rl_to_ea_syncs(), 2);
        assert_eq!(m.ea_to_rl_syncs(), 0);
        assert!(m.total_rl_updates() > 0);
        assert!(m.total_env_steps() > 0);
    }

    #[test]
    #[should_panic(expected = "does not match actor num_params")]
    fn step_mismatched_genome_dim_panics() {
        let device = Device::flex();
        let dim = actor_param_count(&device);
        let ga_cfg = GaConfig::default_for(4, dim + 1);
        let d_clone = device.clone();
        let mut erl = ErlLoop::new(
            GeneticAlgorithm::new(),
            ga_cfg,
            move |s| make_td3(s, &d_clone),
            seeded_pendulum,
            ErlConfig::default(),
            42,
            device,
            2,
        )
        .expect("valid");
        erl.reset();
        erl.step();
    }

    #[test]
    fn argmax_argmin_breaks_ties_for_distinct_best_and_worst() {
        use super::argmax_argmin;

        assert_eq!(argmax_argmin(&[0.0, 0.0, 0.0]), (0, 2));
        assert_eq!(argmax_argmin(&[-1.0, 5.0, 5.0, -1.0]), (1, 3));
        assert_eq!(argmax_argmin(&[7.0]), (0, 0));
    }

    #[test]
    fn erl_cma_es_small_sigma_stays_finite_on_rl_injection() {
        use rlevo_evolution::algorithms::cma_es::{CmaEs, CmaEsConfig};

        let device = Device::flex();
        let dim = actor_param_count(&device);
        let mut cma_cfg = CmaEsConfig::with_pop_size(4, dim);
        cma_cfg.initial_sigma = 1e-4;
        let erl_cfg = ErlConfig {
            eval_episodes: 1,
            max_steps_per_episode: 8,
            rl_episodes_per_gen: 1,
            rl_updates_per_gen: 2,
            sync_period: 1,
            elite_sync_tau: None,
            parallel: false,
        };
        let d = device.clone();
        let mut erl = ErlLoop::new(
            CmaEs::new(),
            cma_cfg,
            move |s| make_td3(s, &d),
            seeded_pendulum,
            erl_cfg,
            99,
            device,
            3,
        )
        .expect("valid cma-es erl");
        erl.reset();
        while !erl.is_done() {
            erl.step();
            let m = erl.latest_metrics().expect("metrics after step");
            assert!(
                m.best_fitness().is_finite(),
                "ErlLoop<CmaEs> must stay finite across small-sigma RL injections"
            );
        }
    }
}
