//! Headless PPO training on [`CartPole`] recorded to a Rerun `.rrd` archive
//! with per-update RL diagnostics and 2-D episode playback.
//!
//! PPO logs per-update statistics (`policy_loss`, `value_loss`, `entropy`,
//! `approx_kl`, `clip_frac`, `explained_variance`, `learning_rate`) through
//! `tracing` at [`UPDATE_TARGET`]. Installing [`UpdateLayer`] routes those
//! events straight into each trial's `.rrd` file alongside training/evaluation
//! return curves and sampled evaluation scenes from [`SceneSource`].
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_ppo_cartpole \
//!     --features rerun --release
//! ```
//!
//! `--release` matters: PPO is much slower in debug builds. Recordings are
//! written under `runs/` (or `$RLEVO_RUNS_DIR` when set), and the program
//! prints the `rerun` viewer command on exit.

use std::path::PathBuf;

use burn::grad_clipping::GradientClippingConfig;
use burn::tensor::Device;
use tracing_subscriber::Layer;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use rlevo_core::fitness::UPDATE_TARGET;
use rlevo_core::render::SceneSource;
use rlevo_environments::classic::cartpole::{CartPole, CartPoleConfig, CartPoleObservation};
use rlevo_environments::wrappers::TimeLimit;
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::suite::Suite;
use rlevo_reinforcement_learning::algorithms::ppo::policies::{
    CategoricalPolicyHead, CategoricalPolicyHeadConfig,
};
use rlevo_reinforcement_learning::algorithms::ppo::ppo_agent::PpoAgent;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_config::PpoTrainingConfig;
use rlevo_reinforcement_learning::algorithms::ppo::ppo_value::{MlpValue, MlpValueConfig};
use rlevo_rerun::{RerunConfig, RerunSink, UpdateLayer};

/// Enough timesteps for PPO with `num_steps = 128` to climb toward the 500-step
/// ceiling on `CartPole` while staying fast under `--release`.
const TOTAL_TIMESTEPS: usize = 50_000;

/// Number of greedy evaluation episodes played (and drawn) after training.
const EVAL_EPISODES: usize = 5;

/// Deterministic base seed for the suite.
pub const SEED: u64 = 42;
/// Rollout horizon per PPO update.
pub const NUM_STEPS: usize = 128;
/// Episodes are truncated at this length via [`TimeLimit`].
pub const EPISODE_TIME_LIMIT: usize = 500;

const HIDDEN: usize = 64;
const OBS_DIM: usize = 4;
const NUM_ACTIONS: usize = 2;

/// Concrete PPO agent type driven by this example: a categorical policy head
/// paired with `MlpValue`, both using two `HIDDEN`-wide `tanh` layers.
pub type CartPoleAgent = PpoAgent<CategoricalPolicyHead, MlpValue, CartPoleObservation, 2>;

/// Builds a fresh PPO agent with this example's hyperparameters.
///
/// `total_timesteps` sizes the linear learning-rate and clip annealing
/// schedule (`total_iterations = total_timesteps / batch_size`).
///
/// # Panics
///
/// Panics if the hard-coded network or PPO hyperparameters are rejected as
/// invalid.
#[must_use]
pub fn build_agent(total_timesteps: usize) -> CartPoleAgent {
    let device = Device::flex();

    let policy = CategoricalPolicyHeadConfig {
        obs_dim: OBS_DIM,
        hidden: HIDDEN,
        num_actions: NUM_ACTIONS,
    }
    .try_init(&device)
    .expect("valid head config");
    let value = MlpValueConfig {
        obs_dim: OBS_DIM,
        hidden: vec![HIDDEN, HIDDEN],
    }
    .try_init(&device)
    .expect("valid value network config");

    let config = PpoTrainingConfig {
        num_envs: 1,
        num_steps: NUM_STEPS,
        num_minibatches: 4,
        update_epochs: 4,
        learning_rate: 2.5e-4,
        clip_coef: 0.2,
        entropy_coef: 0.01,
        value_coef: 0.5,
        gamma: 0.99,
        gae_lambda: 0.95,
        clip_grad: Some(GradientClippingConfig::Norm(0.5)),
        ..Default::default()
    };

    let total_iterations = total_timesteps / config.batch_size().max(1);
    PpoAgent::new(policy, value, config, device, total_iterations).expect("valid config")
}

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::registry()
        .with(UpdateLayer::new().with_filter(filter_fn(|meta| {
            meta.target() == UPDATE_TARGET || (meta.is_span() && meta.name() == "trial")
        })))
        .try_init()?;

    let suite = Suite::new("cartpole-ppo")
        .with_task("cartpole", CartPoleConfig::default(), |cfg, seed| {
            let env = CartPole::with_config(CartPoleConfig {
                seed,
                ..cfg.clone()
            })
            .expect("valid config");
            TimeLimit::new(env, EPISODE_TIME_LIMIT)
        })?
        .with_scene(SceneSource::scene);

    let cfg = EvaluatorConfig {
        num_episodes: EVAL_EPISODES,
        train_steps: TOTAL_TIMESTEPS,
        num_trials_per_env: 1,
        max_steps: EPISODE_TIME_LIMIT,
        base_seed: SEED,
        success_threshold: Some(195.0),
        ..EvaluatorConfig::default()
    };

    let mut sink = RerunSink::new(RerunConfig::new(runs_dir(), "ppo"))?;
    let report = Evaluator::new(cfg).run_suite(&suite, |_| build_agent(TOTAL_TIMESTEPS), &mut sink);

    println!(
        "completed {} trial(s); {} file(s) written (unattributed updates: {})",
        report.trials.len(),
        sink.files().len(),
        sink.unattributed_updates(),
    );
    if let Some(instructions) = sink.viewer_instructions() {
        println!("{instructions}");
    }
    Ok(())
}
