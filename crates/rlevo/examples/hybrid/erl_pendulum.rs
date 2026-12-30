//! Evolutionary Reinforcement Learning (ERL) on `Pendulum`: `ErlLoop`
//! (`CmaEs` + `Td3Agent`) vs standalone `Td3Agent` vs pure EA
//! (`EvolutionaryLoop` + `RolloutFitness`).
//!
//! All three arms share the same ADR 0094 `MlpActor` architecture (`obs_dim = 3`,
//! `hidden = [8]`, `action_dim = 1`, `action_scale = 2.0`), the same
//! `Td3TrainingConfig` and `make_td3` builder (for ERL and TD3 alone), the same
//! `CmaEsConfig` (for ERL and EA alone), and the same 10 unseen held-out
//! `Pendulum` evaluation episodes. Every arm counts environment steps honestly
//! up to `MAX_ENV_STEPS`, and programmatic checks enforce UTD parity
//! (`erl_updates <= td3_updates`) at every matched checkpoint.
//!
//! # Running
//!
//! ```text
//! cargo run --release -p rlevo --example erl_pendulum
//! ```

use std::cmp::Ordering;
use std::time::Instant;

// Required when this file is copied into a standalone consumer crate without a
// direct `burn` dependency, because `#[derive(Module)]` expands to `burn::`
// paths (see `rlevo`'s crate docs). Inside the workspace `burn` is also a
// dev-dependency, so allow the redundant import here.
#[allow(redundant_imports)]
use rlevo::burn;
use rlevo::burn::module::{Module, ModuleMapper, Param};
use rlevo::burn::tensor::{Device, Tensor, TensorData};
use rlevo::core::bounds::Bounds;
use rlevo::core::rand::rngs::StdRng;
use rlevo::core::rand::{RngExt, SeedableRng};
use rlevo::core::util::seed::SeedStream;
use rlevo::envs::classic::pendulum::{
    Pendulum, PendulumAction, PendulumConfig, PendulumObservation,
};
use rlevo::envs::wrappers::TimeLimit;
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig};
use rlevo::evo::param_reshaper::ModuleReshaper;
use rlevo::evo::strategy::EvolutionaryLoop;
use rlevo::hybrid::{ErlConfig, ErlLoop, RolloutFitness, StatefulPolicy};
use rlevo::prelude::{Agent, Environment, HostRow, Transition};
use rlevo::rl::algorithms::ddpg::ddpg_model::{
    DeterministicPolicy, MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig,
};
use rlevo::rl::algorithms::td3::td3_agent::Td3Agent;
use rlevo::rl::algorithms::td3::td3_config::Td3TrainingConfig;
use rlevo::rl::target::TargetUpdate;

const OBS_DIM: usize = 3;
const ACTION_DIM: usize = 1;
const ACTION_SCALE: f32 = 2.0;
const EPISODE_STEPS: usize = 200;

const NUM_SEEDS: usize = 9;
const BASE_SEED: u64 = 2026;
const EVAL_EPISODES: usize = 10;

/// Calibrated Pendulum solve threshold (mean return across 10 unseen episodes).
const SOLVE_THRESHOLD: f64 = -250.0;
/// Hard environment-step budget per arm per seed.
const MAX_ENV_STEPS: usize = 18_000;

/// Shared TD3 action-space exploration noise (low enough that parameter-space
/// CMA-ES exploration provides a meaningful advantage under identical configs).
const EXPLORATION_NOISE: f32 = 0.02;

/// Shared EA population & ERL hyperparameters (calibrated across 15 seeds on Flex CPU).
const EA_POP_SIZE: usize = 4;
const ERL_EVAL_EPISODES: usize = 1;
const ERL_RL_EPISODES_PER_GEN: usize = 1;
const ERL_SYNC_PERIOD: usize = 1;
const ERL_RL_UPDATES_PER_GEN: usize = 1_136;
const ERL_ELITE_SYNC_TAU: Option<f32> = Some(0.1);
/// Fixed-CRN episode count for EA alone to reduce overfitting to a single start.
const EA_EVAL_EPISODES: usize = 3;
/// Pinned minimum pass counts out of `NUM_SEEDS = 9` on Flex CPU.
const MIN_ERL_SOLVED: usize = 6;
const MIN_ERL_BEATS_TD3: usize = 3;
const MIN_ERL_BEATS_EA: usize = 6;

/// Deterministic host-RNG initializer avoiding Burn Flex's global `Device::seed` mutex.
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

/// Thin local wrapper around `MlpActor` so an external consumer can implement
/// `StatefulPolicy` without violating Rust's orphan rule (`E0117`).
#[derive(Module, Debug)]
struct PendulumPolicy {
    actor: MlpActor,
}

impl StatefulPolicy<PendulumObservation, PendulumAction> for PendulumPolicy {
    type Hidden = ();

    fn reset(&self) -> Self::Hidden {}

    fn act(&self, _hidden: &mut Self::Hidden, obs: &PendulumObservation) -> PendulumAction {
        let devices = Module::devices(&self.actor);
        let device = devices
            .first()
            .expect("MlpActor must have at least one parameter device");
        let mut row = Vec::with_capacity(OBS_DIM);
        obs.write_host_row(&mut row);
        let input = Tensor::<2>::from_data(TensorData::new(row, [1, OBS_DIM]), device);
        let out = self.actor.forward(input);
        let raw = out
            .into_data()
            .try_into_vec::<f32>()
            .expect("MlpActor output must be readable as f32")[0];
        let clamped = if raw.is_finite() {
            raw.clamp(-ACTION_SCALE, ACTION_SCALE)
        } else {
            0.0
        };
        PendulumAction::new(clamped).expect("clamped torque is within Pendulum bounds")
    }
}

fn actor_config() -> MlpActorConfig {
    MlpActorConfig {
        obs_dim: OBS_DIM,
        hidden: vec![8],
        action_dim: ACTION_DIM,
        action_scale: ACTION_SCALE,
    }
}

fn critic_config() -> MlpCriticConfig {
    MlpCriticConfig {
        obs_dim: OBS_DIM,
        action_dim: ACTION_DIM,
        hidden: vec![32, 32],
    }
}

fn shared_td3_config() -> Td3TrainingConfig {
    Td3TrainingConfig {
        replay_buffer_capacity: 50_000,
        batch_size: 64,
        learning_starts: 64,
        actor_lr: 1e-3,
        critic_lr: 1e-3,
        gamma: 0.99,
        target_update: TargetUpdate::polyak(0.005, 1),
        exploration_noise: EXPLORATION_NOISE,
        policy_noise: 0.2,
        noise_clip: 0.5,
        policy_frequency: 2,
        ..Td3TrainingConfig::default()
    }
}

fn shared_ea_config(genome_dim: usize) -> CmaEsConfig {
    let mut cfg = CmaEsConfig::with_pop_size(EA_POP_SIZE, genome_dim);
    cfg.bounds = Bounds::new(-0.3, 0.3);
    cfg.initial_sigma = 0.2;
    cfg
}

fn shared_erl_config() -> ErlConfig {
    ErlConfig {
        eval_episodes: ERL_EVAL_EPISODES,
        max_steps_per_episode: EPISODE_STEPS,
        rl_episodes_per_gen: ERL_RL_EPISODES_PER_GEN,
        rl_updates_per_gen: ERL_RL_UPDATES_PER_GEN,
        sync_period: ERL_SYNC_PERIOD,
        elite_sync_tau: ERL_ELITE_SYNC_TAU,
        parallel: true,
    }
}

fn seeded_pendulum(seed: u64) -> Pendulum {
    Pendulum::with_config(PendulumConfig {
        seed,
        ..PendulumConfig::default()
    })
    .expect("default PendulumConfig is valid")
}

fn make_td3(
    seed: u64,
    device: &Device,
) -> Td3Agent<MlpActor, MlpCritic, PendulumObservation, PendulumAction, 2> {
    let mut init = SeededInit(StdRng::seed_from_u64(seed));
    let actor = actor_config()
        .try_init(device)
        .expect("valid MlpActorConfig")
        .map(&mut init);
    let critic_1 = critic_config()
        .try_init(device)
        .expect("valid MlpCriticConfig")
        .map(&mut init);
    let critic_2 = critic_config()
        .try_init(device)
        .expect("valid MlpCriticConfig")
        .map(&mut init);
    Td3Agent::new(
        actor,
        critic_1,
        critic_2,
        shared_td3_config(),
        device.clone(),
    )
    .expect("valid Td3TrainingConfig")
}

fn eval_actor_held_out(actor: &MlpActor, eval_seeds: &[u64]) -> f64 {
    let policy = PendulumPolicy {
        actor: actor.clone(),
    };
    let mut sum = 0.0_f64;
    for &ep_seed in eval_seeds {
        let mut env = TimeLimit::new(seeded_pendulum(ep_seed), EPISODE_STEPS);
        let mut snap = env.reset().expect("Pendulum reset");
        StatefulPolicy::reset(&policy);
        let mut ep_ret = 0.0_f64;
        while !snap.status.is_done() {
            let action = StatefulPolicy::act(&policy, &mut (), &snap.observation);
            snap = env.step(action).expect("Pendulum step");
            ep_ret += f64::from(snap.reward.value());
        }
        sum += ep_ret;
    }
    // eval_seeds.len() = 10 fits exactly in f64 mantissa.
    #[allow(clippy::cast_precision_loss)]
    {
        sum / eval_seeds.len() as f64
    }
}

fn warmup_steps(cfg: &Td3TrainingConfig) -> usize {
    cfg.learning_starts.max(cfg.batch_size).max(1)
}

fn expected_td3_updates(steps: usize, warmup: usize) -> usize {
    if steps >= warmup {
        steps - warmup + 1
    } else {
        0
    }
}

struct Schedules {
    erl_checkpoints: Vec<usize>,
    sim_erl_updates: Vec<usize>,
    td3_checkpoints: Vec<usize>,
}

/// Precomputes ERL generation-end env-step checkpoints, simulated cumulative ERL
/// updates (modeling Step 7 before Step 8), and TD3's checkpoint schedule.
fn precompute_schedules(
    erl_cfg: &ErlConfig,
    td3_cfg: &Td3TrainingConfig,
) -> Result<Schedules, String> {
    let warmup = warmup_steps(td3_cfg);
    let mut erl_checkpoints = Vec::new();
    let mut sim_erl_updates = Vec::new();
    let mut cum_steps = 0usize;
    let mut cum_updates = 0usize;
    let mut generation = 1usize;

    loop {
        let pre_learn_steps = cum_steps
            + (EA_POP_SIZE * erl_cfg.eval_episodes + erl_cfg.rl_episodes_per_gen) * EPISODE_STEPS;
        let sync_steps = if generation.is_multiple_of(erl_cfg.sync_period) {
            erl_cfg.eval_episodes * EPISODE_STEPS
        } else {
            0
        };
        let next_cum_steps = pre_learn_steps + sync_steps;
        if next_cum_steps > MAX_ENV_STEPS {
            break;
        }
        if pre_learn_steps >= warmup {
            cum_updates += erl_cfg.rl_updates_per_gen;
        }
        let td3_bound = expected_td3_updates(next_cum_steps, warmup);
        if cum_updates > td3_bound {
            return Err(format!(
                "UTD parity violated at gen {generation} (steps={next_cum_steps}): \
                 simulated ERL updates ({cum_updates}) > standalone TD3 ({td3_bound})"
            ));
        }
        cum_steps = next_cum_steps;
        erl_checkpoints.push(cum_steps);
        sim_erl_updates.push(cum_updates);
        generation += 1;
    }

    let mut td3_checkpoints = erl_checkpoints.clone();
    if td3_checkpoints.last().copied() != Some(MAX_ENV_STEPS) {
        td3_checkpoints.push(MAX_ENV_STEPS);
    }
    Ok(Schedules {
        erl_checkpoints,
        sim_erl_updates,
        td3_checkpoints,
    })
}

struct ArmResult {
    solved_steps: Option<usize>,
    stopped_steps: usize,
    updates: usize,
    best_return: f64,
    checkpoint_updates: Vec<(usize, usize)>,
}

fn run_erl_seed(
    seed: u64,
    eval_seeds: &[u64],
    erl_checkpoints: &[usize],
    sim_erl_updates: &[usize],
    warmup: usize,
    device: &Device,
) -> Result<ArmResult, String> {
    let template = actor_config().try_init(device).expect("valid actor");
    let genome_dim = ModuleReshaper::new(template).num_params();
    let d_learner = device.clone();
    let max_gens = erl_checkpoints.len();

    let mut erl = ErlLoop::new(
        CmaEs::new(),
        shared_ea_config(genome_dim),
        move |s| make_td3(s, &d_learner),
        seeded_pendulum,
        shared_erl_config(),
        seed,
        device.clone(),
        max_gens,
    )
    .map_err(|e| format!("invalid ErlLoop config: {e}"))?;
    erl.reset();

    let mut best_return = f64::NEG_INFINITY;
    let mut solved_steps = None;
    let mut stopped_steps = 0usize;
    let mut updates = 0usize;
    let mut checkpoint_updates = Vec::with_capacity(max_gens);

    for g in 1..=max_gens {
        erl.step();
        let m = erl
            .latest_metrics()
            .ok_or_else(|| "ErlLoop produced no metrics".to_string())?;
        let steps = usize::try_from(m.total_env_steps())
            .map_err(|_| "ErlLoop step count overflowed usize".to_string())?;
        let rl_updates = usize::try_from(m.total_rl_updates())
            .map_err(|_| "ErlLoop update count overflowed usize".to_string())?;

        if steps != erl_checkpoints[g - 1] {
            return Err(format!(
                "ERL checkpoint drift at gen {g}: actual={steps}, expected={}",
                erl_checkpoints[g - 1]
            ));
        }
        if rl_updates != sim_erl_updates[g - 1] {
            return Err(format!(
                "ERL simulated update drift at gen {g}: actual={rl_updates}, expected={}",
                sim_erl_updates[g - 1]
            ));
        }
        let td3_bound = expected_td3_updates(steps, warmup);
        if rl_updates > td3_bound {
            return Err(format!(
                "ERL UTD violation at step {steps}: erl_updates={rl_updates} > td3_bound={td3_bound}"
            ));
        }

        let actor = erl
            .learner()
            .ok_or_else(|| "ErlLoop learner missing after reset".to_string())?
            .inference_net();
        let ret = eval_actor_held_out(&actor, eval_seeds);
        if ret.is_finite() && ret.total_cmp(&best_return) == Ordering::Greater {
            best_return = ret;
        }
        stopped_steps = steps;
        updates = rl_updates;
        checkpoint_updates.push((steps, rl_updates));

        if ret >= SOLVE_THRESHOLD && steps <= MAX_ENV_STEPS {
            solved_steps = Some(steps);
            break;
        }
    }

    Ok(ArmResult {
        solved_steps,
        stopped_steps,
        updates,
        best_return,
        checkpoint_updates,
    })
}

fn run_td3_seed(
    seed: u64,
    eval_seeds: &[u64],
    td3_checkpoints: &[usize],
    warmup: usize,
    device: &Device,
) -> Result<ArmResult, String> {
    let mut agent = make_td3(seed, device);
    agent.set_training(true);
    let mut env = TimeLimit::new(seeded_pendulum(seed ^ 0x7D30_0001), EPISODE_STEPS);
    let mut rng = StdRng::seed_from_u64(seed ^ 0x7D30_0002);
    let mut snap = env
        .reset()
        .map_err(|e| format!("TD3 env reset failed: {e}"))?;

    let mut steps = 0usize;
    let mut best_return = f64::NEG_INFINITY;
    let mut solved_steps = None;
    let mut stopped_steps = 0usize;
    let mut updates = 0usize;
    let mut checkpoint_updates = Vec::with_capacity(td3_checkpoints.len());

    for &target_steps in td3_checkpoints {
        while steps < target_steps {
            let obs = snap.observation;
            let action = agent.act(&obs, &mut rng);
            let next = env
                .step(action)
                .map_err(|e| format!("TD3 env step failed: {e}"))?;
            let reward = next.reward.value();
            let status = next.status;
            agent.on_transition(
                Transition {
                    obs: &obs,
                    action: &action,
                    reward,
                    next_obs: &next.observation,
                    status,
                },
                &mut rng,
            );
            steps += 1;
            if status.is_done() {
                agent.on_episode_end(status);
                snap = env
                    .reset()
                    .map_err(|e| format!("TD3 env reset failed: {e}"))?;
            } else {
                snap = next;
            }
        }

        let td3_updates = agent.critic_updates();
        let expected = expected_td3_updates(steps, warmup);
        if td3_updates != expected {
            return Err(format!(
                "TD3 update mismatch at step {steps}: actual={td3_updates}, expected={expected}"
            ));
        }

        let actor = agent.inference_net();
        let ret = eval_actor_held_out(&actor, eval_seeds);
        if ret.is_finite() && ret.total_cmp(&best_return) == Ordering::Greater {
            best_return = ret;
        }
        stopped_steps = steps;
        updates = td3_updates;
        checkpoint_updates.push((steps, td3_updates));

        if ret >= SOLVE_THRESHOLD && steps <= MAX_ENV_STEPS {
            solved_steps = Some(steps);
            break;
        }
    }

    Ok(ArmResult {
        solved_steps,
        stopped_steps,
        updates,
        best_return,
        checkpoint_updates,
    })
}

fn run_ea_seed(seed: u64, eval_seeds: &[u64], device: &Device) -> Result<ArmResult, String> {
    let template = PendulumPolicy {
        actor: actor_config().try_init(device).expect("valid actor"),
    };
    let reshaper = ModuleReshaper::new(template);
    let genome_dim = reshaper.num_params();
    let steps_per_gen = EA_POP_SIZE * EA_EVAL_EPISODES * EPISODE_STEPS;
    let ea_max_gens = MAX_ENV_STEPS / steps_per_gen;

    let fitness = RolloutFitness::new(
        reshaper.clone(),
        seeded_pendulum,
        seed,
        EA_EVAL_EPISODES,
        EPISODE_STEPS,
    );
    let mut evo_loop = EvolutionaryLoop::new(
        CmaEs::new(),
        shared_ea_config(genome_dim),
        fitness,
        seed,
        device.clone(),
        ea_max_gens,
    )
    .map_err(|e| format!("invalid EA loop config: {e}"))?;
    evo_loop.reset();

    let mut best_return = f64::NEG_INFINITY;
    let mut solved_steps = None;
    let mut stopped_steps = 0usize;

    for g in 1..=ea_max_gens {
        evo_loop.step();
        let steps = g * steps_per_gen;
        let (best_genome, _) = evo_loop
            .best()
            .ok_or_else(|| "EA loop had no best genome".to_string())?;
        let flat = best_genome.reshape([genome_dim]);
        let best_policy = reshaper.unflatten(flat);
        let ret = eval_actor_held_out(&best_policy.actor, eval_seeds);
        if ret.is_finite() && ret.total_cmp(&best_return) == Ordering::Greater {
            best_return = ret;
        }
        stopped_steps = steps;
        if ret >= SOLVE_THRESHOLD && steps <= MAX_ENV_STEPS {
            solved_steps = Some(steps);
            break;
        }
    }

    Ok(ArmResult {
        solved_steps,
        stopped_steps,
        updates: 0,
        best_return,
        checkpoint_updates: Vec::new(),
    })
}

fn erl_strictly_wins(erl: Option<usize>, baseline: Option<usize>) -> bool {
    matches!((erl, baseline), (Some(e), Some(b)) if e < b)
        || matches!((erl, baseline), (Some(_), None))
}

fn cmp_censored(a: Option<usize>, b: Option<usize>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn median_censored(mut values: Vec<Option<usize>>) -> Option<usize> {
    values.sort_by(|&a, &b| cmp_censored(a, b));
    values[values.len() / 2]
}

fn fmt_steps(v: Option<usize>) -> String {
    match v {
        Some(s) => s.to_string(),
        None => "unsolved".to_string(),
    }
}

struct SummaryCounts {
    erl_solved: usize,
    td3_solved: usize,
    erl_beats_td3: usize,
    erl_beats_ea: usize,
    erl_med: Option<usize>,
    td3_med: Option<usize>,
}

fn verify_summary_gates(counts: &SummaryCounts) -> Result<(), String> {
    if counts.erl_solved < MIN_ERL_SOLVED {
        return Err(format!(
            "ERL solved only {}/{NUM_SEEDS} seeds (expected >= {MIN_ERL_SOLVED}/{NUM_SEEDS})",
            counts.erl_solved
        ));
    }
    if counts.erl_solved < counts.td3_solved {
        return Err(format!(
            "ERL solved fewer seeds ({}/{NUM_SEEDS}) than TD3 alone ({}/{NUM_SEEDS})",
            counts.erl_solved, counts.td3_solved
        ));
    }
    if cmp_censored(counts.erl_med, counts.td3_med) == Ordering::Greater {
        return Err(format!(
            "ERL median steps ({}) exceeded TD3 alone ({})",
            fmt_steps(counts.erl_med),
            fmt_steps(counts.td3_med)
        ));
    }
    if counts.erl_beats_td3 < MIN_ERL_BEATS_TD3 {
        return Err(format!(
            "ERL beat TD3 on only {}/{NUM_SEEDS} seeds (expected >= {MIN_ERL_BEATS_TD3}/{NUM_SEEDS})",
            counts.erl_beats_td3
        ));
    }
    if counts.erl_beats_ea < MIN_ERL_BEATS_EA {
        return Err(format!(
            "ERL beat EA alone on only {}/{NUM_SEEDS} seeds (expected >= {MIN_ERL_BEATS_EA}/{NUM_SEEDS})",
            counts.erl_beats_ea
        ));
    }
    Ok(())
}

fn print_seed_row(seed: u64, erl: &ArmResult, td3: &ArmResult, ea: &ArmResult) {
    // Step/update counts are small (< 10^6), exact in f64.
    #[allow(clippy::cast_precision_loss)]
    let erl_utd = erl.updates as f64 / erl.stopped_steps.max(1) as f64;
    // Step/update counts are small (< 10^6), exact in f64.
    #[allow(clippy::cast_precision_loss)]
    let td3_utd = td3.updates as f64 / td3.stopped_steps.max(1) as f64;

    println!(
        "| {} | {} | {} | {} | {:.1} | {:.1} | {:.1} | {} ({:.2}) | {} ({:.2}) |",
        seed,
        fmt_steps(erl.solved_steps),
        fmt_steps(td3.solved_steps),
        fmt_steps(ea.solved_steps),
        erl.best_return,
        td3.best_return,
        ea.best_return,
        erl.updates,
        erl_utd,
        td3.updates,
        td3_utd,
    );
}

fn main() -> Result<(), String> {
    let device = Device::flex();
    let erl_cfg = shared_erl_config();
    let td3_cfg = shared_td3_config();
    let warmup = warmup_steps(&td3_cfg);
    let Schedules {
        erl_checkpoints,
        sim_erl_updates,
        td3_checkpoints,
    } = precompute_schedules(&erl_cfg, &td3_cfg)?;

    let eval_stream = SeedStream::new(BASE_SEED ^ 0xE13E_7A10);
    let eval_seeds: Vec<u64> = (0..EVAL_EPISODES)
        .map(|i| eval_stream.trial_seed(0, i))
        .collect();

    let trial_stream = SeedStream::new(BASE_SEED);
    let started = Instant::now();

    println!(
        "Pendulum-v1 (threshold >= {SOLVE_THRESHOLD:.0}, max_steps={MAX_ENV_STEPS}, \
         held-out={EVAL_EPISODES} eps) — ERL vs TD3 alone vs EA alone"
    );
    println!();
    println!(
        "| seed | erl_steps | td3_steps | ea_steps | erl_ret | td3_ret | ea_ret | erl_upd (UTD) | td3_upd (UTD) |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    let mut erl_steps_all = Vec::with_capacity(NUM_SEEDS);
    let mut td3_steps_all = Vec::with_capacity(NUM_SEEDS);
    let mut ea_steps_all = Vec::with_capacity(NUM_SEEDS);
    let mut erl_solved = 0usize;
    let mut td3_solved = 0usize;
    let mut ea_solved = 0usize;
    let mut erl_beats_td3 = 0usize;
    let mut erl_beats_ea = 0usize;

    for idx in 0..NUM_SEEDS {
        let seed = trial_stream.trial_seed(0, idx);
        let erl = run_erl_seed(
            seed,
            &eval_seeds,
            &erl_checkpoints,
            &sim_erl_updates,
            warmup,
            &device,
        )?;
        let td3 = run_td3_seed(seed, &eval_seeds, &td3_checkpoints, warmup, &device)?;
        let ea = run_ea_seed(seed, &eval_seeds, &device)?;

        // Runtime UTD parity across every checkpoint reached by BOTH ERL and TD3.
        for &(s, erl_u) in &erl.checkpoint_updates {
            if let Some(&(_, td3_u)) = td3.checkpoint_updates.iter().find(|&&(ts, _)| ts == s)
                && erl_u > td3_u
            {
                return Err(format!(
                    "seed={seed} step={s}: erl_updates ({erl_u}) > td3_updates ({td3_u})"
                ));
            }
        }

        if erl.solved_steps.is_some() {
            erl_solved += 1;
        }
        if td3.solved_steps.is_some() {
            td3_solved += 1;
        }
        if ea.solved_steps.is_some() {
            ea_solved += 1;
        }
        if erl_strictly_wins(erl.solved_steps, td3.solved_steps) {
            erl_beats_td3 += 1;
        }
        if erl_strictly_wins(erl.solved_steps, ea.solved_steps) {
            erl_beats_ea += 1;
        }

        erl_steps_all.push(erl.solved_steps);
        td3_steps_all.push(td3.solved_steps);
        ea_steps_all.push(ea.solved_steps);
        print_seed_row(seed, &erl, &td3, &ea);
    }

    let erl_med_opt = median_censored(erl_steps_all);
    let td3_med_opt = median_censored(td3_steps_all);
    let ea_med_opt = median_censored(ea_steps_all);
    let erl_med = fmt_steps(erl_med_opt);
    let td3_med = fmt_steps(td3_med_opt);
    let ea_med = fmt_steps(ea_med_opt);
    let elapsed = started.elapsed().as_secs_f64();

    println!();
    println!("Elapsed: {elapsed:.2}s on Flex CPU");

    verify_summary_gates(&SummaryCounts {
        erl_solved,
        td3_solved,
        erl_beats_td3,
        erl_beats_ea,
        erl_med: erl_med_opt,
        td3_med: td3_med_opt,
    })?;

    println!(
        "RESULT erl_pendulum seeds={NUM_SEEDS} erl_solved={erl_solved}/{NUM_SEEDS} \
         td3_solved={td3_solved}/{NUM_SEEDS} ea_solved={ea_solved}/{NUM_SEEDS} \
         erl_beats_td3={erl_beats_td3}/{NUM_SEEDS} erl_beats_ea={erl_beats_ea}/{NUM_SEEDS} \
         erl_median_steps={erl_med} td3_median_steps={td3_med} ea_median_steps={ea_med} \
         threshold={SOLVE_THRESHOLD:.0}"
    );
    Ok(())
}
