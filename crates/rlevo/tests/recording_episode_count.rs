//! Regression test for the training-loop "phantom episode" off-by-one.
//!
//! Every algorithm's training loop once called `env.reset()` on *every*
//! terminal step before checking whether the step budget was exhausted. When
//! the final step of training is also a terminal step, that trailing reset
//! opens a fresh episode the loop never steps.
//!
//! There are two distinct boundary shapes and this test pins both through
//! [`Evaluator::run_suite`] (which drives the harness's `train` loop and
//! delivers completed episodes to [`Reporter::on_episode`]):
//!
//! 1. **Budget ends exactly on a terminal step** (`5 * EP_LEN` steps). The old
//!    loop issued a trailing `reset()` after the final terminal step, opening
//!    a phantom episode that was never stepped. The current loop resets only
//!    when remaining budget can step a new episode, so `reset()` runs 5 times
//!    and `on_episode` receives 5 completed training episodes.
//! 2. **Budget ends mid-episode** (`5 * EP_LEN + EP_LEN / 2` steps). A sixth
//!    episode is legitimately opened because budget remains, and stopped
//!    mid-episode when the step budget hits zero: `reset()` runs 6 times,
//!    every budgeted step is taken, and `on_episode` receives only the 5
//!    completed training episodes (incomplete budget-cut fragments are not
//!    emitted as finished episodes).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use burn::tensor::Device;

use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::report::{BenchmarkReport, EpisodeSummary, Phase, TrialReport};
use rlevo::harness::reporter::Reporter;
use rlevo::harness::suite::{Suite, SuiteInfo, TrialInfo};
use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus, Snapshot};
use rlevo_core::reward::ScalarReward;

use rlevo_environments::classic::cartpole::{CartPoleAction, CartPoleObservation};

use rlevo_reinforcement_learning::algorithms::dqn::dqn_agent::DqnAgent;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::{MlpQNetwork, MlpQNetworkConfig};

use rlevo_test_support::flex::{flex_guard, seeded_device};

// ---------------------------------------------------------------------------
// Deterministic fixed-length environment with reset / step counters.
//
// Every episode terminates after exactly `EP_LEN` steps, regardless of the
// action. This makes episode boundaries independent of the agent's behaviour,
// so we can pick `total_steps` to land the final step either on a terminal
// step or mid-episode. It reuses CartPole's observation / action types purely
// to inherit their `Observation` / `Action` / `HostRow` impls — no CartPole
// physics is involved.
// ---------------------------------------------------------------------------

const EP_LEN: usize = 10;

#[derive(Debug)]
struct FixedLenEnv {
    t: usize,
    resets: Arc<AtomicUsize>,
    steps: Arc<AtomicUsize>,
}

impl FixedLenEnv {
    fn new(resets: Arc<AtomicUsize>, steps: Arc<AtomicUsize>) -> Self {
        Self {
            t: 0,
            resets,
            steps,
        }
    }

    fn obs() -> CartPoleObservation {
        CartPoleObservation {
            cart_pos: 0.0,
            cart_vel: 0.0,
            pole_angle: 0.0,
            pole_ang_vel: 0.0,
        }
    }
}

impl Environment for FixedLenEnv {
    type ObservationType = CartPoleObservation;
    type ActionType = CartPoleAction;

    fn reset(&mut self) -> Result<Snapshot<CartPoleObservation>, EnvironmentError> {
        self.resets.fetch_add(1, Ordering::Relaxed);
        self.t = 0;
        Ok(Snapshot::running(Self::obs(), ScalarReward::new(1.0)))
    }

    fn step(
        &mut self,
        _action: CartPoleAction,
    ) -> Result<Snapshot<CartPoleObservation>, EnvironmentError> {
        self.steps.fetch_add(1, Ordering::Relaxed);
        self.t += 1;
        let reward = ScalarReward::new(1.0);
        if self.t >= EP_LEN {
            Ok(Snapshot::terminated(Self::obs(), reward))
        } else {
            Ok(Snapshot::running(Self::obs(), reward))
        }
    }
}

/// Reporter that collects every episode delivered to [`Reporter::on_episode`].
#[derive(Debug, Default)]
struct CountingReporter {
    episodes: Vec<EpisodeSummary>,
}

impl Reporter for CountingReporter {
    fn on_suite_start(&mut self, _suite: &SuiteInfo) {}

    fn on_trial_start(&mut self, _trial: &TrialInfo) {}

    fn on_episode(&mut self, _trial: &TrialInfo, ep: &EpisodeSummary) {
        self.episodes.push(ep.clone());
    }

    fn wants_metrics(&self) -> bool {
        false
    }

    fn on_trial_end(&mut self, _trial: &TrialInfo, _report: &TrialReport) {}

    fn on_suite_end(&mut self, _report: &BenchmarkReport) {}
}

// ---------------------------------------------------------------------------
// Minimal Q-network, kept in its pre-learning window for the whole run so the
// test exercises only the harness's episode bookkeeping.
// ---------------------------------------------------------------------------

fn q_network(device: &Device) -> MlpQNetwork {
    MlpQNetworkConfig {
        obs_dim: 4,
        hidden: vec![32],
        num_actions: 2,
    }
    .try_init(device)
    .expect("valid Q-network config")
}

struct RunCounts {
    resets: usize,
    steps: usize,
    delivered: Vec<EpisodeSummary>,
}

/// Drive a DQN agent with [`Evaluator::run_suite`] against [`FixedLenEnv`] for
/// `total_steps` training steps and zero evaluation episodes, returning the
/// observed `reset()` / `step()` counts and every episode delivered to
/// [`Reporter::on_episode`].
fn run_training_suite(total_steps: usize) -> RunCounts {
    let _guard = flex_guard();

    let resets = Arc::new(AtomicUsize::new(0));
    let steps = Arc::new(AtomicUsize::new(0));

    let resets_env = Arc::clone(&resets);
    let steps_env = Arc::clone(&steps);
    let suite = Suite::new("episode-count").with_env("fixed-len", move |_seed| {
        FixedLenEnv::new(Arc::clone(&resets_env), Arc::clone(&steps_env))
    });

    let evaluator = Evaluator::new(EvaluatorConfig {
        num_episodes: 0,
        train_steps: total_steps,
        num_trials_per_env: 1,
        max_steps: usize::MAX,
        base_seed: 42,
        num_threads: Some(1),
        ..Default::default()
    });

    let mut reporter = CountingReporter::default();
    let report = evaluator.run_suite(
        &suite,
        move |agent_seed| {
            let device = seeded_device(agent_seed);
            let config = DqnTrainingConfig {
                batch_size: 8,
                // Keep the whole run in the pre-learning window: no gradient
                // updates or target syncs, just episode bookkeeping.
                learning_starts: total_steps + 1,
                replay_buffer_capacity: 1_000,
                ..Default::default()
            };
            let model = q_network(&device);
            let agent: DqnAgent<MlpQNetwork, CartPoleObservation, CartPoleAction, 2> =
                DqnAgent::new(model, config, device).expect("valid config");
            agent
        },
        &mut reporter,
    );

    assert_eq!(report.trials.len(), 1);
    assert!(
        !report.trials[0].errored,
        "trial errored: {:?}",
        report.trials[0].error_message
    );
    assert!(
        report.trials[0].episodes.is_empty(),
        "num_episodes is 0 so no evaluation episodes should be recorded"
    );

    RunCounts {
        resets: resets.load(Ordering::Relaxed),
        steps: steps.load(Ordering::Relaxed),
        delivered: reporter.episodes,
    }
}

fn assert_completed_training_episodes(delivered: &[EpisodeSummary], expected: usize) {
    assert_eq!(
        delivered.len(),
        expected,
        "expected {expected} completed training episodes via Reporter::on_episode, got {}",
        delivered.len()
    );
    for (idx, ep) in delivered.iter().enumerate() {
        assert_eq!(ep.phase, Phase::Training);
        assert_eq!(ep.episode_idx, idx);
        assert_eq!(ep.length, EP_LEN);
        assert_eq!(ep.status, Some(EpisodeStatus::Terminated));
    }
}

/// Case 1: the step budget lands exactly on a terminal step (50 steps = 5
/// whole episodes). The training loop must not issue a trailing `reset()`
/// after the final terminal step, so `resets == 5` and `on_episode` sees all
/// 5 completed episodes.
#[test]
fn training_loop_ending_on_done_has_no_phantom_reset() {
    let counts = run_training_suite(5 * EP_LEN);
    assert_eq!(counts.steps, 5 * EP_LEN);
    assert_eq!(
        counts.resets, 5,
        "trailing reset after final terminal step would open a phantom episode"
    );
    assert_completed_training_episodes(&counts.delivered, 5);
}

/// Case 2: the step budget ends mid-episode (55 steps = 5 whole episodes + a
/// 5-step fragment). The sixth episode is legitimately started (`resets == 6`)
/// and stepped until the budget runs out (`steps == 55`), while `on_episode`
/// receives only the 5 episodes that reached completion.
#[test]
fn training_loop_ending_mid_episode_opens_sixth_without_emitting_partial() {
    let counts = run_training_suite(5 * EP_LEN + EP_LEN / 2);
    assert_eq!(counts.steps, 5 * EP_LEN + EP_LEN / 2);
    assert_eq!(
        counts.resets, 6,
        "budget remaining after episode 5 should open episode 6"
    );
    assert_completed_training_episodes(&counts.delivered, 5);
}
