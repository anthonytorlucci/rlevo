//! Cross-crate integration test verifying rank-5 (`BOR = 5`) RL compatibility
//! of [`FrameStack<MemoryEnv, 4>`] with [`DqnAgent`] and [`MlpQNetwork`] through
//! [`Evaluator::run_suite`] and [`Suite::with_scene`].
//!
//! `MemoryEnv` emits `[7, 7, 3]` observations (`GridObservation`). Stacking
//! `K = 4` frames along the leading axis produces `[4, 7, 7, 3]` (rank 4), so
//! batched tensors uploaded to `MlpQNetwork` have rank `BOR = 5`
//! (`[batch, 4, 7, 7, 3]`). This test empirically verifies Burn 0.22 `Flex`
//! rank-5 `upload_one` / `upload_rows`, `flatten(1, 4)`, autodiff backward,
//! `HostRow::row_is_finite` admission, and `SceneSource` forwarding end to end.

use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::sink::{Frame, RunSink};
use rlevo::harness::suite::{Suite, SuiteInfo, TrialInfo};
use rlevo::harness::summary::{EpisodeSummary, SuiteSummary, TrialSummary};
use rlevo_core::action::DiscreteAction;
use rlevo_core::base::Observation;
use rlevo_core::render::SceneSource;
use rlevo_environments::grids::core::action::GridAction;
use rlevo_environments::grids::core::observation::{GridObservation, OBS_CHANNELS, VIEW_SIZE};
use rlevo_environments::grids::memory::{MemoryConfig, MemoryEnv};
use rlevo_environments::wrappers::{FrameStack, FrameStackObservation};
use rlevo_reinforcement_learning::algorithms::dqn::dqn_agent::DqnAgent;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::{MlpQNetwork, MlpQNetworkConfig};
use rlevo_reinforcement_learning::target::TargetUpdate;
use rlevo_test_support::flex::{flex_guard, seeded_device};

const STACK_DEPTH: usize = 4;
const BOR: usize = 5;

type StackedObs = FrameStackObservation<GridObservation, STACK_DEPTH>;
type StackedEnv = FrameStack<MemoryEnv, STACK_DEPTH>;
type StackedDqn = DqnAgent<MlpQNetwork, StackedObs, GridAction, BOR>;

/// Test-local sink that opts into frame delivery (`wants_frames() == true`)
/// so [`Suite::with_scene`] actually invokes [`FrameStack::scene`].
#[derive(Debug, Default)]
struct FrameCaptureSink {
    captured_frames: usize,
    empty_scenes: usize,
}

impl RunSink for FrameCaptureSink {
    fn on_suite_start(&mut self, _suite: &SuiteInfo) {}

    fn on_trial_start(&mut self, _trial: &TrialInfo) {}

    fn on_episode(&mut self, _trial: &TrialInfo, _ep: &EpisodeSummary) {}

    fn on_frame(&mut self, _trial: &TrialInfo, frame: &Frame<'_>) {
        if let Some(scene) = frame.scene {
            self.captured_frames += 1;
            if scene.is_empty() {
                self.empty_scenes += 1;
            }
        }
    }

    fn wants_frames(&self) -> bool {
        true
    }

    fn on_trial_end(&mut self, _trial: &TrialInfo, _summary: &TrialSummary) {}

    fn on_suite_end(&mut self, _summary: &SuiteSummary) {}
}

fn build_dqn_agent(agent_seed: u64, obs_dim: usize) -> StackedDqn {
    let device = seeded_device(agent_seed);
    let model = MlpQNetworkConfig {
        obs_dim,
        hidden: vec![32],
        num_actions: GridAction::ACTION_COUNT,
    }
    .try_init(&device)
    .expect("valid MlpQNetworkConfig");
    let config = DqnTrainingConfig {
        batch_size: 8,
        gamma: 0.99,
        target_update: TargetUpdate::polyak(0.05, 1),
        learning_rate: 1e-3,
        epsilon_start: 0.5,
        epsilon_end: 0.1,
        epsilon_decay: 0.99,
        learning_starts: 16,
        train_frequency: 4,
        replay_buffer_capacity: 256,
        double_q: false,
        ..Default::default()
    };
    DqnAgent::new(model, config, device).expect("valid DqnTrainingConfig")
}

#[test]
fn test_dqn_bor5_trains_and_evaluates_on_frame_stacked_memory_env() {
    let _guard = flex_guard();

    assert_eq!(
        StackedObs::SHAPE,
        &[STACK_DEPTH, VIEW_SIZE, VIEW_SIZE, OBS_CHANNELS],
        "stacked MemoryEnv observation must have shape [4, 7, 7, 3]"
    );
    assert_eq!(
        StackedObs::SHAPE.len() + 1,
        BOR,
        "batched rank BOR must equal stacked observation rank + 1"
    );

    let obs_dim: usize = StackedObs::SHAPE.iter().product();
    assert_eq!(obs_dim, 588);

    let suite = Suite::new("frame-stack-memory-dqn")
        .with_env("memory-s11-k4", |seed| {
            let env = MemoryEnv::with_config(MemoryConfig::new(11, 40, seed), false)
                .expect("valid MemoryConfig");
            StackedEnv::new(env)
        })
        .with_scene(SceneSource::scene);

    let evaluator = Evaluator::new(EvaluatorConfig {
        num_episodes: 2,
        train_steps: 48,
        num_trials_per_env: 1,
        max_steps: 20,
        base_seed: 7,
        num_threads: Some(1),
        ..Default::default()
    });

    let mut sink = FrameCaptureSink::default();
    let summary = evaluator.run_suite(
        &suite,
        move |seed| build_dqn_agent(seed, obs_dim),
        &mut sink,
    );

    assert_eq!(summary.trials.len(), 1, "suite must execute one trial");
    let trial = &summary.trials[0];
    assert!(
        !trial.errored,
        "trial must succeed without error, got {:?}",
        trial.error_message
    );
    assert!(
        trial
            .counters
            .get("rl/gradient_updates")
            .copied()
            .unwrap_or(0)
            > 0,
        "DQN at BOR=5 must execute at least one gradient update; counters = {:?}",
        trial.counters
    );
    for zero_counter in [
        "rl/dropped_observations",
        "rl/skipped_updates",
        "rl/degenerate_action_selections",
    ] {
        assert_eq!(
            trial.counters.get(zero_counter).copied().unwrap_or(0),
            0,
            "counter `{zero_counter}` must be zero on valid stacked MemoryEnv rollouts"
        );
    }
    assert!(
        !trial.episodes.is_empty() && trial.episodes.iter().all(|ep| ep.return_value.is_finite()),
        "all evaluation episode returns must be finite"
    );
    assert!(
        sink.captured_frames > 0,
        "Suite::with_scene + FrameCaptureSink must receive forwarded scenes from FrameStack"
    );
    assert_eq!(
        sink.empty_scenes, 0,
        "every forwarded MemoryEnv scene must be non-empty"
    );
}
