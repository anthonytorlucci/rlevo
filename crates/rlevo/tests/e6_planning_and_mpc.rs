//! Cross-crate integration tests for E6: `TransitionDynamics` lookahead planning
//! on `FrozenLake` and warm-started CMA-ES MPC over `InvertedPendulum`
//! `PhysicsSnapshot` checkpoint/rewind.

use std::collections::HashMap;

use rlevo::burn::tensor::{Device, Tensor, TensorData};
use rlevo::core::bounds::Bounds;
use rlevo::core::dynamics::{ModelStep, TransitionDynamics};
use rlevo::core::objective::ObjectiveSense;
use rlevo::core::rand::SeedableRng;
use rlevo::core::rand::rngs::StdRng;
use rlevo::core::util::seed::SeedStream;
use rlevo::envs::locomotion::inverted_pendulum::{
    InvertedPendulum, InvertedPendulumAction, InvertedPendulumConfig, PhysicsSnapshot,
};
use rlevo::envs::toy_text::frozen_lake::{
    FrozenLake, FrozenLakeAction, FrozenLakeConfig, FrozenLakeObservation, FrozenMapSpec,
    FrozenPreset,
};
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig, CmaEsState};
use rlevo::evo::fitness::BatchFitnessFn;
use rlevo::evo::strategy::{EvolutionaryLoop, WarmStartStrategy};
use rlevo::prelude::{Agent, ContinuousAction, DiscreteAction, Environment, Rng, ScalarReward};

// ── Part 1: FrozenLake TransitionDynamics lookahead ──────────────────────────

const MAP_4X4: [&str; 4] = ["SFFF", "FHFH", "FFFH", "HFFG"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tile {
    Frozen,
    Hole,
    Goal,
}

struct FrozenLake4x4Model {
    tiles: [Tile; 16],
}

impl FrozenLake4x4Model {
    fn new() -> Self {
        let mut tiles = [Tile::Frozen; 16];
        for (r, row) in MAP_4X4.iter().enumerate() {
            for (c, ch) in row.chars().enumerate() {
                tiles[r * 4 + c] = match ch {
                    'H' => Tile::Hole,
                    'G' => Tile::Goal,
                    _ => Tile::Frozen,
                };
            }
        }
        Self { tiles }
    }

    fn is_terminal(&self, state: u16) -> bool {
        matches!(
            self.tiles.get(usize::from(state)),
            None | Some(Tile::Hole | Tile::Goal)
        )
    }
}

impl TransitionDynamics<u16, FrozenLakeAction> for FrozenLake4x4Model {
    fn step(
        &mut self,
        state: &u16,
        action: &FrozenLakeAction,
        _rng: &mut dyn Rng,
    ) -> ModelStep<u16> {
        if self.is_terminal(*state) {
            return ModelStep::terminated(*state, ScalarReward::new(0.0));
        }
        let idx = usize::from(*state);
        let (r, c) = (idx / 4, idx % 4);
        let (nr, nc) = match action {
            FrozenLakeAction::Left => (r, c.saturating_sub(1)),
            FrozenLakeAction::Down => ((r + 1).min(3), c),
            FrozenLakeAction::Right => (r, (c + 1).min(3)),
            FrozenLakeAction::Up => (r.saturating_sub(1), c),
        };
        let next = u16::try_from(nr * 4 + nc).expect("4x4 grid index fits in u16");
        let reward = self.reward(state, action, &next);
        if self.is_terminal(next) {
            ModelStep::terminated(next, reward)
        } else {
            ModelStep::running(next, reward)
        }
    }

    fn reward(&self, state: &u16, _action: &FrozenLakeAction, next_state: &u16) -> ScalarReward {
        if self.is_terminal(*state) {
            return ScalarReward::new(0.0);
        }
        if matches!(self.tiles.get(usize::from(*next_state)), Some(Tile::Goal)) {
            ScalarReward::new(1.0)
        } else {
            ScalarReward::new(0.0)
        }
    }
}

struct LookaheadAgent<M> {
    model: M,
    depth: usize,
    discount: f32,
}

impl<M: TransitionDynamics<u16, FrozenLakeAction>> LookaheadAgent<M> {
    fn value(
        &mut self,
        state: u16,
        rem: usize,
        memo: &mut HashMap<(u16, usize), f32>,
        rng: &mut dyn Rng,
    ) -> f32 {
        if rem == 0 {
            return 0.0;
        }
        if let Some(&v) = memo.get(&(state, rem)) {
            return v;
        }
        let mut best = f32::NEG_INFINITY;
        for i in 0..FrozenLakeAction::ACTION_COUNT {
            let act = FrozenLakeAction::from_index(i);
            let step = self.model.step(&state, &act, rng);
            let future = if step.status.is_done() {
                0.0
            } else {
                self.value(step.next_state, rem - 1, memo, rng)
            };
            let q = step.reward.value() + self.discount * future;
            if q.total_cmp(&best).is_gt() {
                best = q;
            }
        }
        memo.insert((state, rem), best);
        best
    }
}

impl<M: TransitionDynamics<u16, FrozenLakeAction>> Agent<FrozenLakeObservation, FrozenLakeAction>
    for LookaheadAgent<M>
{
    fn act(&mut self, obs: &FrozenLakeObservation, rng: &mut dyn Rng) -> FrozenLakeAction {
        let mut memo = HashMap::new();
        let mut best_act = FrozenLakeAction::from_index(0);
        let mut best_q = f32::NEG_INFINITY;
        for i in 0..FrozenLakeAction::ACTION_COUNT {
            let act = FrozenLakeAction::from_index(i);
            let step = self.model.step(&obs.state_id, &act, rng);
            let future = if step.status.is_done() || self.depth <= 1 {
                0.0
            } else {
                self.value(step.next_state, self.depth - 1, &mut memo, rng)
            };
            let q = step.reward.value() + self.discount * future;
            if q.total_cmp(&best_q).is_gt() {
                best_q = q;
                best_act = act;
            }
        }
        best_act
    }
}

#[test]
fn frozen_lake_lookahead_reaches_goal_in_optimal_six_steps() {
    let mut env = FrozenLake::with_config(FrozenLakeConfig {
        map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
        is_slippery: false,
        seed: 0,
        ..Default::default()
    })
    .expect("valid FrozenLake config");
    let mut agent = LookaheadAgent {
        model: FrozenLake4x4Model::new(),
        depth: 8,
        discount: 0.99,
    };
    let mut rng = StdRng::seed_from_u64(0);

    let mut snap = env.reset().expect("reset");
    let mut total_reward = 0.0_f32;
    let mut steps = 0usize;
    while !snap.status.is_done() && steps < 20 {
        let action = agent.act(&snap.observation, &mut rng);
        snap = env.step(action).expect("step");
        total_reward += snap.reward.value();
        steps += 1;
    }

    assert!(
        snap.status.is_terminated(),
        "episode must terminate at goal"
    );
    assert_eq!(steps, 6, "shortest 4x4 FrozenLake path must take 6 steps");
    assert!(
        (total_reward - 1.0).abs() < 1e-6,
        "optimal undiscounted return must be +1.0, got {total_reward}"
    );
}

// ── Part 2: InvertedPendulum warm-started CMA-ES MPC ─────────────────────────

const MPC_HORIZON: usize = 12;
const MPC_POP_SIZE: usize = 12;
const MPC_GENS: usize = 3;

fn squash(raw: f32) -> f32 {
    3.0 * raw.tanh()
}

struct CompactMpcFitness<'a> {
    sim: &'a mut InvertedPendulum,
    root: &'a PhysicsSnapshot,
    horizon: usize,
}

impl BatchFitnessFn<Tensor<2>> for CompactMpcFitness<'_> {
    fn evaluate_batch(&mut self, population: &Tensor<2>, device: &Device) -> Tensor<1> {
        let dims = population.dims();
        let (pop, dim) = (dims[0], dims[1]);
        let flat = population
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("population readable as f32");
        // Compact test horizon (12) fits exactly in f32 mantissa.
        #[allow(clippy::cast_precision_loss)]
        let bonus_scale = 1.0_f32 / (self.horizon as f32 + 1.0_f32);
        let mut scores = Vec::with_capacity(pop);

        for row_idx in 0..pop {
            let row = &flat[row_idx * dim..(row_idx + 1) * dim];
            if !row.iter().all(|v| v.is_finite()) {
                scores.push(f32::NEG_INFINITY);
                continue;
            }
            self.sim.rewind(self.root);
            let mut total = 0.0_f32;
            for &u in row {
                if let Ok(snap) = self.sim.step(InvertedPendulumAction::new(squash(u))) {
                    if snap.status.is_terminated() {
                        break;
                    }
                    let o = snap.observation;
                    let bonus = 1.0
                        / (1.0
                            + 10.0 * o.pole_angle().powi(2)
                            + 1.0 * o.pole_angular_velocity().powi(2)
                            + 0.01 * o.cart_position().powi(2));
                    total += snap.reward.value() + bonus * bonus_scale;
                    if snap.status.is_done() {
                        break;
                    }
                } else {
                    total = f32::NEG_INFINITY;
                    break;
                }
            }
            scores.push(total);
        }

        Tensor::<1>::from_data(TensorData::new(scores, [pop]), device)
    }

    fn sense(&self) -> ObjectiveSense {
        ObjectiveSense::Maximize
    }
}

fn run_compact_mpc(
    env_cfg: InvertedPendulumConfig,
    seed: u64,
    step_limit: usize,
) -> (Vec<f32>, f32, usize) {
    let device = Device::flex();
    let mut env = InvertedPendulum::with_config(env_cfg.clone()).expect("valid env config");
    let mut scratch = InvertedPendulum::with_config(env_cfg).expect("valid scratch config");
    env.reset().expect("reset");

    let strategy = CmaEs::new();
    let mut cma_cfg = CmaEsConfig::with_pop_size(MPC_POP_SIZE, MPC_HORIZON);
    cma_cfg.bounds = Bounds::new(-0.5, 0.5);
    cma_cfg.initial_sigma = 0.3;

    let seeds = SeedStream::new(seed);
    let mut warm_rng = StdRng::seed_from_u64(seeds.agent_seed(seed));
    let mut warm_state: Option<CmaEsState> = None;

    let mut actions = Vec::new();
    let mut total_return = 0.0_f32;
    let mut steps = 0usize;

    while steps < step_limit {
        let root = env.checkpoint();
        let fitness = CompactMpcFitness {
            sim: &mut scratch,
            root: &root,
            horizon: MPC_HORIZON,
        };
        let mut evo_loop = EvolutionaryLoop::new(
            strategy,
            cma_cfg.clone(),
            fitness,
            seeds.trial_seed(0, steps),
            device.clone(),
            MPC_GENS,
        )
        .expect("valid CMA-ES config");
        if let Some(state) = warm_state.take() {
            evo_loop = evo_loop.with_initial_state(state);
        }
        evo_loop.reset();
        while !evo_loop.is_done() {
            evo_loop.step();
        }

        let act = evo_loop
            .best()
            .and_then(|(g, _)| g.into_data().try_into_vec::<f32>().ok())
            .and_then(|v| v.first().copied())
            .filter(|v| v.is_finite())
            .map_or_else(
                || {
                    evo_loop
                        .state()
                        .and_then(|s| s.mean().first().copied())
                        .filter(|v| v.is_finite())
                        .map_or(0.0, squash)
                },
                squash,
            );

        if let Some(final_state) = evo_loop.state() {
            warm_state = Some(strategy.warm_start(
                &cma_cfg,
                final_state,
                InvertedPendulumAction::COMPONENTS,
                &mut warm_rng,
                &device,
            ));
        }

        actions.push(act);
        let snap = env.step(InvertedPendulumAction::new(act)).expect("step");
        total_return += snap.reward.value();
        steps += 1;
        if snap.status.is_done() {
            break;
        }
    }

    (actions, total_return, steps)
}

#[test]
fn warm_started_mpc_replays_bit_identically_on_flex() {
    let cfg = InvertedPendulumConfig {
        seed: 7,
        reset_noise_scale: 0.08,
        max_steps: 200,
        ..Default::default()
    };
    let (actions_a, return_a, steps_a) = run_compact_mpc(cfg.clone(), 1234, 12);
    let (actions_b, return_b, steps_b) = run_compact_mpc(cfg, 1234, 12);

    assert_eq!(
        steps_a, 12,
        "replay test must exercise step 0 + 11 warm-started steps"
    );
    assert_eq!(steps_a, steps_b);
    assert_eq!(
        actions_a, actions_b,
        "warm-started CMA-ES MPC must produce bit-identical actions on Flex"
    );
    assert_eq!(
        return_a.to_bits(),
        return_b.to_bits(),
        "warm-started CMA-ES MPC must produce bit-identical returns on Flex"
    );
}

#[test]
fn warm_started_mpc_outperforms_zero_action_baseline() {
    let cfg = InvertedPendulumConfig {
        seed: 19,
        reset_noise_scale: 0.12,
        max_steps: 150,
        ..Default::default()
    };

    // Zero-action baseline must fall well below max_steps so the margin is meaningful.
    let mut baseline = InvertedPendulum::with_config(cfg.clone()).expect("valid config");
    baseline.reset().expect("reset");
    let mut baseline_steps = 0usize;
    loop {
        let snap = baseline
            .step(InvertedPendulumAction::new(0.0))
            .expect("baseline step");
        baseline_steps += 1;
        if snap.status.is_done() {
            break;
        }
    }
    assert!(
        baseline_steps < 60,
        "zero-action baseline must terminate well below max_steps=150, got {baseline_steps}"
    );

    let (_actions, mpc_return, mpc_steps) = run_compact_mpc(cfg, 2026, 150);
    assert!(
        mpc_steps > baseline_steps * 2,
        "warm-started MPC ({mpc_steps} steps, return={mpc_return}) must far exceed \
         zero-action baseline ({baseline_steps} steps)"
    );
}
