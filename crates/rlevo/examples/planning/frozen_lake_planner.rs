//! Model-based depth-limited lookahead planner on deterministic 4×4 `FrozenLake`.
//!
//! Demonstrates implementing [`TransitionDynamics`] for a discrete MDP and
//! plugging any conforming model into a generic, memoized depth-limited
//! lookahead [`Agent`] evaluated through [`Evaluator::run_suite`].
//!
//! On the deterministic 4×4 preset (`is_slippery = false`), the shortest path
//! from `S` (state `0`) to `G` (state `15`) is 6 steps, yielding an exact
//! undiscounted return of `+1.0` on every episode.
//!
//! # Running
//!
//! ```text
//! cargo run --release -p rlevo --example frozen_lake_planner
//! ```

use std::collections::HashMap;

use rlevo::core::dynamics::{ModelStep, TransitionDynamics};
use rlevo::envs::toy_text::frozen_lake::{
    FrozenLake, FrozenLakeAction, FrozenLakeConfig, FrozenLakeObservation, FrozenMapSpec,
    FrozenPreset,
};
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::metrics::RETURN_MEAN;
use rlevo::harness::sink::logging::LoggingSink;
use rlevo::harness::suite::Suite;
use rlevo::prelude::{Agent, DiscreteAction, Rng, ScalarReward};

/// Number of rows and columns in the canonical 4×4 `FrozenLake` preset.
const NROW: usize = 4;
const NCOL: usize = 4;
const NUM_STATES: usize = NROW * NCOL;

/// Canonical 4×4 `FrozenLake` layout (`S` start, `F` frozen, `H` hole, `G` goal).
const MAP_4X4: [&str; NROW] = ["SFFF", "FHFH", "FFFH", "HFFG"];

/// Lookahead depth (must be `>= 6`, the shortest path length from `S` to `G`).
const LOOKAHEAD_DEPTH: usize = 8;
/// Discount factor preferring shorter paths to the goal over detours.
const DISCOUNT: f32 = 0.99;

/// Evaluation trials and episodes per trial.
const NUM_TRIALS: usize = 2;
const EPISODES_PER_TRIAL: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TileKind {
    Frozen,
    Hole,
    Goal,
}

/// Deterministic tabular transition model of the 4×4 `FrozenLake` map.
///
/// Implements [`TransitionDynamics<u16, FrozenLakeAction>`] with absorbing
/// zero-reward self-loops on terminal tiles (`Hole`, `Goal`) and out-of-range
/// state ids so both `step` and `reward` are total and mutually consistent.
#[derive(Debug, Clone)]
struct FrozenLakeModel {
    tiles: [TileKind; NUM_STATES],
}

impl FrozenLakeModel {
    fn four_by_four() -> Self {
        let mut tiles = [TileKind::Frozen; NUM_STATES];
        for (r, row) in MAP_4X4.iter().enumerate() {
            for (c, ch) in row.chars().enumerate() {
                tiles[r * NCOL + c] = match ch {
                    'H' => TileKind::Hole,
                    'G' => TileKind::Goal,
                    _ => TileKind::Frozen,
                };
            }
        }
        Self { tiles }
    }

    fn tile(&self, state_id: u16) -> Option<TileKind> {
        self.tiles.get(usize::from(state_id)).copied()
    }

    fn is_terminal(&self, state_id: u16) -> bool {
        matches!(
            self.tile(state_id),
            None | Some(TileKind::Hole | TileKind::Goal)
        )
    }
}

impl TransitionDynamics<u16, FrozenLakeAction> for FrozenLakeModel {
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
        let row = idx / NCOL;
        let col = idx % NCOL;
        let (nr, nc) = match action {
            FrozenLakeAction::Left => (row, col.saturating_sub(1)),
            FrozenLakeAction::Down => ((row + 1).min(NROW - 1), col),
            FrozenLakeAction::Right => (row, (col + 1).min(NCOL - 1)),
            FrozenLakeAction::Up => (row.saturating_sub(1), col),
        };
        let next_id = u16::try_from(nr * NCOL + nc).expect("4x4 grid index fits in u16");
        let reward = self.reward(state, action, &next_id);

        if self.is_terminal(next_id) {
            ModelStep::terminated(next_id, reward)
        } else {
            ModelStep::running(next_id, reward)
        }
    }

    fn reward(&self, state: &u16, _action: &FrozenLakeAction, next_state: &u16) -> ScalarReward {
        if self.is_terminal(*state) {
            return ScalarReward::new(0.0);
        }
        if matches!(self.tile(*next_state), Some(TileKind::Goal)) {
            ScalarReward::new(1.0)
        } else {
            ScalarReward::new(0.0)
        }
    }
}

/// Generic depth-limited lookahead planner over any [`TransitionDynamics`] model.
///
/// Memoizes value backups strictly by `(state_id, remaining_depth)` and stops
/// recursion immediately on `step.status.is_done()`. Implements [`Agent`] with
/// `act` only — no learning hooks needed.
struct LookaheadPlanner<M> {
    model: M,
    depth: usize,
    discount: f32,
}

impl<M> LookaheadPlanner<M>
where
    M: TransitionDynamics<u16, FrozenLakeAction>,
{
    fn new(model: M, depth: usize, discount: f32) -> Self {
        Self {
            model,
            depth,
            discount,
        }
    }

    fn value(
        &mut self,
        state: u16,
        remaining_depth: usize,
        memo: &mut HashMap<(u16, usize), f32>,
        rng: &mut dyn Rng,
    ) -> f32 {
        if remaining_depth == 0 {
            return 0.0;
        }
        if let Some(&cached) = memo.get(&(state, remaining_depth)) {
            return cached;
        }

        let mut best = f32::NEG_INFINITY;
        for idx in 0..FrozenLakeAction::ACTION_COUNT {
            let action = FrozenLakeAction::from_index(idx);
            let step = self.model.step(&state, &action, rng);
            let future = if step.status.is_done() {
                0.0
            } else {
                self.value(step.next_state, remaining_depth - 1, memo, rng)
            };
            let q = step.reward.value() + self.discount * future;
            if q.total_cmp(&best).is_gt() {
                best = q;
            }
        }
        memo.insert((state, remaining_depth), best);
        best
    }
}

impl<M> Agent<FrozenLakeObservation, FrozenLakeAction> for LookaheadPlanner<M>
where
    M: TransitionDynamics<u16, FrozenLakeAction>,
{
    fn act(&mut self, obs: &FrozenLakeObservation, rng: &mut dyn Rng) -> FrozenLakeAction {
        let mut memo = HashMap::new();
        let mut best_action = FrozenLakeAction::from_index(0);
        let mut best_q = f32::NEG_INFINITY;

        for idx in 0..FrozenLakeAction::ACTION_COUNT {
            let action = FrozenLakeAction::from_index(idx);
            let step = self.model.step(&obs.state_id, &action, rng);
            let future = if step.status.is_done() || self.depth <= 1 {
                0.0
            } else {
                self.value(step.next_state, self.depth - 1, &mut memo, rng)
            };
            let q = step.reward.value() + self.discount * future;
            if q.total_cmp(&best_q).is_gt() {
                best_q = q;
                best_action = action;
            }
        }
        best_action
    }
}

fn deterministic_frozen_lake(seed: u64) -> FrozenLake {
    FrozenLake::with_config(FrozenLakeConfig {
        map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
        is_slippery: false,
        seed,
        ..FrozenLakeConfig::default()
    })
    .expect("deterministic 4x4 FrozenLake config is valid")
}

fn main() -> Result<(), String> {
    let suite =
        Suite::new("frozen-lake-planner").with_env("FrozenLake-4x4-det", deterministic_frozen_lake);

    let cfg = EvaluatorConfig {
        num_episodes: EPISODES_PER_TRIAL,
        train_steps: 0,
        num_trials_per_env: NUM_TRIALS,
        max_steps: 100,
        base_seed: 2026,
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    };

    let evaluator = Evaluator::new(cfg);
    let mut sink = LoggingSink::new();
    let summary = evaluator.run_suite(
        &suite,
        |_seed| LookaheadPlanner::new(FrozenLakeModel::four_by_four(), LOOKAHEAD_DEPTH, DISCOUNT),
        &mut sink,
    );

    println!("FrozenLake 4x4 (deterministic) — depth-{LOOKAHEAD_DEPTH} lookahead planner");
    println!();
    println!("| trial | episodes | mean_return | mean_length |");
    println!("|---:|---:|---:|---:|");

    let mut total_episodes = 0usize;
    let mut sum_returns = 0.0_f64;
    let mut min_return = f64::INFINITY;

    for trial in &summary.trials {
        if trial.errored {
            let msg = trial.error_message.as_deref().unwrap_or("unknown error");
            return Err(format!("trial {} errored: {msg}", trial.key.trial_idx));
        }
        let trial_mean = trial.scalars.get(RETURN_MEAN).copied().unwrap_or(0.0);
        // Episode counts and lengths are tiny (<= 100), exact in f64.
        #[allow(clippy::cast_precision_loss)]
        let trial_len = if trial.episodes.is_empty() {
            0.0
        } else {
            trial
                .episodes
                .iter()
                .map(|ep| ep.length as f64)
                .sum::<f64>()
                / trial.episodes.len() as f64
        };
        println!(
            "| {} | {} | {:.3} | {:.1} |",
            trial.key.trial_idx,
            trial.episodes.len(),
            trial_mean,
            trial_len
        );
        for ep in &trial.episodes {
            let r = ep.return_value;
            if !r.is_finite() {
                return Err(format!(
                    "non-finite episode return {r} in trial {}",
                    trial.key.trial_idx
                ));
            }
            sum_returns += r;
            if r.total_cmp(&min_return).is_lt() {
                min_return = r;
            }
            total_episodes += 1;
        }
    }

    if total_episodes == 0 {
        return Err("no episodes were evaluated".to_string());
    }

    // Total episode count is 10, exact in f64.
    #[allow(clippy::cast_precision_loss)]
    let mean_return = sum_returns / total_episodes as f64;
    if !min_return.is_finite() || (min_return - 1.0).abs() > 1e-6 {
        return Err(format!(
            "expected optimal undiscounted return 1.000 on every episode, got min={min_return:.3}"
        ));
    }

    println!();
    println!(
        "RESULT frozen_lake_planner mean_return={mean_return:.3} min_return={min_return:.3} episodes={total_episodes}"
    );
    Ok(())
}
