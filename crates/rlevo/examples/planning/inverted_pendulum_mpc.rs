//! Receding-horizon evolutionary MPC on `InvertedPendulum` using `CmaEs` and
//! `PhysicsSnapshot` checkpoint/rewind.
//!
//! At every decision step, the planner captures a deterministic
//! [`PhysicsSnapshot`] via [`InvertedPendulum::checkpoint`], searches over
//! horizon-length action sequences with [`CmaEs`] inside [`EvolutionaryLoop`],
//! executes the first action of the best plan, and warm-starts the next step's
//! search distribution via [`WarmStartStrategy::warm_start`] (`shift = 1`) and
//! [`EvolutionaryLoop::with_initial_state`] (ADR 0090 Decision 6, ADR 0121).
//!
//! # Running
//!
//! ```text
//! cargo run --release -p rlevo --features locomotion --example inverted_pendulum_mpc
//! ```

use std::time::Instant;

use rlevo::burn::tensor::{Device, Tensor, TensorData};
use rlevo::core::bounds::Bounds;
use rlevo::core::objective::ObjectiveSense;
use rlevo::core::rand::SeedableRng;
use rlevo::core::rand::rngs::StdRng;
use rlevo::core::util::seed::SeedStream;
use rlevo::envs::locomotion::inverted_pendulum::{
    InvertedPendulum, InvertedPendulumAction, InvertedPendulumConfig, PhysicsSnapshot,
};
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig, CmaEsState};
use rlevo::evo::fitness::BatchFitnessFn;
use rlevo::evo::strategy::{EvolutionaryLoop, WarmStartStrategy};
use rlevo::prelude::{ContinuousAction, Environment};

/// Number of seeded evaluation episodes run on unmodified default `InvertedPendulum`.
const NUM_EPISODES: usize = 5;
/// Top-level seed fanning out to per-episode and per-step streams.
const BASE_SEED: u64 = 2026;

/// Receding-horizon MPC parameters (calibrated on Flex CPU across 20 seeds
/// for `max_steps = 1000`).
const HORIZON: usize = 12;
const POP_SIZE: usize = 20;
const GENERATIONS_PER_STEP: usize = 6;
const INITIAL_SIGMA: f32 = 0.25;
/// Action limit matching `InvertedPendulumConfig::default().action_clip = [-3.0, 3.0]`.
const ACTION_LIMIT: f32 = 3.0;

/// Maps an unbounded CMA-ES genome coordinate smoothly into `(-ACTION_LIMIT, ACTION_LIMIT)`.
fn squash_action(raw: f32) -> f32 {
    ACTION_LIMIT * raw.tanh()
}

/// Evaluates a batch of candidate action sequences by rewinding a reusable
/// scratch [`InvertedPendulum`] to the current live [`PhysicsSnapshot`].
///
/// Every healthy step earns `1.0 + posture_bonus / (HORIZON + 1)` with
/// `posture_bonus ∈ (0, 1]`. Because the sum of posture bonuses over at most
/// `HORIZON` steps is strictly `< 1.0`, surviving `k + 1` steps unconditionally
/// outscores surviving `<= k` steps regardless of cart position or velocity.
struct MpcRolloutFitness<'a> {
    sim: &'a mut InvertedPendulum,
    root: &'a PhysicsSnapshot,
    horizon: usize,
}

impl BatchFitnessFn<Tensor<2>> for MpcRolloutFitness<'_> {
    fn evaluate_batch(&mut self, population: &Tensor<2>, device: &Device) -> Tensor<1> {
        let dims = population.dims();
        let pop_size = dims[0];
        let genome_dim = dims[1];
        debug_assert_eq!(genome_dim, self.horizon);

        let flat = population
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("CMA-ES population tensor must be readable as f32");

        // Horizon H = 12 fits exactly in f32 mantissa.
        #[allow(clippy::cast_precision_loss)]
        let bonus_scale = 1.0_f32 / (self.horizon as f32 + 1.0_f32);
        let mut scores = Vec::with_capacity(pop_size);

        for row_idx in 0..pop_size {
            let row = &flat[row_idx * genome_dim..(row_idx + 1) * genome_dim];
            if !row.iter().all(|v| v.is_finite()) {
                scores.push(f32::NEG_INFINITY);
                continue;
            }

            self.sim.rewind(self.root);
            let mut total = 0.0_f32;
            for &raw_u in row {
                let action = InvertedPendulumAction::new(squash_action(raw_u));
                if let Ok(snap) = self.sim.step(action) {
                    if snap.status.is_terminated() {
                        // Unhealthy or diverged termination earns zero for
                        // this step and all remaining horizon steps.
                        break;
                    }
                    let obs = snap.observation;
                    let angle = obs.pole_angle();
                    let angvel = obs.pole_angular_velocity();
                    let cart_x = obs.cart_position();
                    let posture_bonus = 1.0
                        / (1.0
                            + 10.0 * angle * angle
                            + 1.0 * angvel * angvel
                            + 0.01 * cart_x * cart_x);
                    total += snap.reward.value() + posture_bonus * bonus_scale;
                    if snap.status.is_done() {
                        // `EpisodeStatus::Truncated` at `max_steps`: keep the
                        // healthy reward earned on this step and stop cleanly.
                        break;
                    }
                } else {
                    total = f32::NEG_INFINITY;
                    break;
                }
            }
            scores.push(total);
        }

        Tensor::<1>::from_data(TensorData::new(scores, [pop_size]), device)
    }

    fn sense(&self) -> ObjectiveSense {
        ObjectiveSense::Maximize
    }
}

/// Runs one episode with a zero-action baseline on the exact same episode seed.
fn run_zero_baseline(env_seed: u64) -> Result<(f32, usize), String> {
    let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
        seed: env_seed,
        ..InvertedPendulumConfig::default()
    })
    .map_err(|e| format!("invalid baseline config: {e}"))?;
    env.reset()
        .map_err(|e| format!("baseline reset failed: {e}"))?;

    let mut total_return = 0.0_f32;
    let mut steps = 0usize;
    loop {
        let snap = env
            .step(InvertedPendulumAction::new(0.0))
            .map_err(|e| format!("baseline step failed: {e}"))?;
        total_return += snap.reward.value();
        steps += 1;
        if snap.status.is_done() {
            return Ok((total_return, steps));
        }
    }
}

/// Extracts the first squashed action from the completed CMA-ES loop, falling
/// back cleanly to the distribution mean (or `0.0`) if every candidate failed.
fn extract_first_action(evo_loop: &EvolutionaryLoop<CmaEs, MpcRolloutFitness<'_>>) -> f32 {
    if let Some((best_genome, _)) = evo_loop.best()
        && let Ok(values) = best_genome.into_data().try_into_vec::<f32>()
        && let Some(&first) = values.first()
        && first.is_finite()
    {
        return squash_action(first);
    }

    evo_loop
        .state()
        .and_then(|state| state.mean().first().copied())
        .filter(|v| v.is_finite())
        .map_or(0.0, squash_action)
}

/// Runs one unmodified `InvertedPendulum` episode under warm-started CMA-ES MPC.
fn run_mpc_episode(
    episode_idx: usize,
    env_seed: u64,
    device: &Device,
) -> Result<(f32, usize), String> {
    let cfg = InvertedPendulumConfig {
        seed: env_seed,
        ..InvertedPendulumConfig::default()
    };
    let mut env = InvertedPendulum::with_config(cfg.clone())
        .map_err(|e| format!("invalid live config: {e}"))?;
    let mut scratch_sim =
        InvertedPendulum::with_config(cfg).map_err(|e| format!("invalid scratch config: {e}"))?;
    env.reset().map_err(|e| format!("live reset failed: {e}"))?;

    let strategy = CmaEs::new();
    let mut cma_cfg = CmaEsConfig::with_pop_size(POP_SIZE, HORIZON);
    // Keep cold-start step 0 inside the linear region of `tanh`.
    cma_cfg.bounds = Bounds::new(-0.5, 0.5);
    cma_cfg.initial_sigma = INITIAL_SIGMA;

    let step_seeds = SeedStream::new(BASE_SEED ^ 0x51A7_E001);
    let mut warm_rng = StdRng::seed_from_u64(step_seeds.agent_seed(env_seed));
    let mut warm_state: Option<CmaEsState> = None;

    let mut total_return = 0.0_f32;
    let mut steps = 0usize;

    loop {
        let root = env.checkpoint();
        let fitness = MpcRolloutFitness {
            sim: &mut scratch_sim,
            root: &root,
            horizon: HORIZON,
        };
        let loop_seed = step_seeds.trial_seed(episode_idx, steps);
        let mut evo_loop = EvolutionaryLoop::new(
            strategy,
            cma_cfg.clone(),
            fitness,
            loop_seed,
            device.clone(),
            GENERATIONS_PER_STEP,
        )
        .map_err(|e| format!("invalid CMA-ES config: {e}"))?;

        if let Some(initial) = warm_state.take() {
            evo_loop = evo_loop.with_initial_state(initial);
        }

        evo_loop.reset();
        while !evo_loop.is_done() {
            evo_loop.step();
        }

        let action = extract_first_action(&evo_loop);
        if let Some(final_state) = evo_loop.state() {
            warm_state = Some(strategy.warm_start(
                &cma_cfg,
                final_state,
                InvertedPendulumAction::COMPONENTS,
                &mut warm_rng,
                device,
            ));
        }

        let snap = env
            .step(InvertedPendulumAction::new(action))
            .map_err(|e| format!("live step failed: {e}"))?;
        total_return += snap.reward.value();
        steps += 1;

        if snap.status.is_done() {
            return Ok((total_return, steps));
        }
    }
}

fn main() -> Result<(), String> {
    let device = Device::flex();
    let max_steps = InvertedPendulumConfig::default().max_steps;
    let seeds = SeedStream::new(BASE_SEED);
    let started = Instant::now();

    println!(
        "InvertedPendulum (default, max_steps={max_steps}) — warm-started CMA-ES MPC \
         (H={HORIZON}, lambda={POP_SIZE}, gens={GENERATIONS_PER_STEP})"
    );
    println!();
    println!("| episode | seed | zero_return | mpc_return | mpc_steps | solved |");
    println!("|---:|---:|---:|---:|---:|---|");

    let mut sum_return = 0.0_f64;
    let mut min_return = f64::INFINITY;
    let mut solved = 0usize;

    for ep in 0..NUM_EPISODES {
        let trial_seed = seeds.trial_seed(0, ep);
        let env_seed = seeds.env_seed(trial_seed);

        let (zero_ret, _zero_steps) = run_zero_baseline(env_seed)?;
        let (mpc_ret, mpc_steps) = run_mpc_episode(ep, env_seed, &device)?;
        let is_solved = mpc_steps >= max_steps;
        if is_solved {
            solved += 1;
        }
        let r = f64::from(mpc_ret);
        sum_return += r;
        min_return = min_return.min(r);

        println!(
            "| {} | {} | {:.1} | {:.1} | {} | {} |",
            ep,
            env_seed,
            zero_ret,
            mpc_ret,
            mpc_steps,
            if is_solved { "yes" } else { "no" }
        );
    }

    // NUM_EPISODES = 5 fits exactly in f64 mantissa.
    #[allow(clippy::cast_precision_loss)]
    let mean_return = sum_return / NUM_EPISODES as f64;
    let elapsed = started.elapsed().as_secs_f64();
    println!();
    println!("Elapsed: {elapsed:.2}s on Flex CPU");
    println!(
        "RESULT inverted_pendulum_mpc mean_return={mean_return:.1} min_return={min_return:.1} \
         solved={solved}/{NUM_EPISODES} max_steps={max_steps}"
    );
    Ok(())
}
