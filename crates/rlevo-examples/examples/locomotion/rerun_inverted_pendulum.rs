//! [`InvertedPendulum`] (locomotion family) recorded to a Rerun `.rrd` archive
//! through [`RerunSink`] and [`SceneSource`].
//!
//! A random forcing policy (uniform force in `[-2.0, 2.0]`) plays
//! [`NUM_EPISODES`] episodes capped at [`MAX_STEPS_PER_EPISODE`] steps each.
//! Sagittal-plane cart-and-pole scenes stream into the trial `.rrd` file under
//! `runs/` (or `$RLEVO_RUNS_DIR` when set).
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_inverted_pendulum \
//!     --features locomotion,rerun
//! ```

use std::path::PathBuf;

use rand::Rng;
use rand_distr::{Distribution, Uniform};

use rlevo_core::agent::Agent;
use rlevo_core::render::SceneSource;
use rlevo_environments::locomotion::inverted_pendulum::{
    InvertedPendulum, InvertedPendulumAction, InvertedPendulumConfig, InvertedPendulumObservation,
};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::suite::Suite;
use rlevo_rerun::{RerunConfig, RerunSink};

const SEED: u64 = 2026;
const NUM_EPISODES: usize = 4;
const MAX_STEPS_PER_EPISODE: usize = 200;

struct RandomForceAgent {
    dist: Uniform<f32>,
}

impl RandomForceAgent {
    fn new() -> Self {
        Self {
            dist: Uniform::new(-2.0_f32, 2.0_f32).expect("valid force range"),
        }
    }
}

impl Agent<InvertedPendulumObservation, InvertedPendulumAction> for RandomForceAgent {
    fn act(
        &mut self,
        _obs: &InvertedPendulumObservation,
        rng: &mut dyn Rng,
    ) -> InvertedPendulumAction {
        InvertedPendulumAction::new(self.dist.sample(rng))
    }
}

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let suite = Suite::new("inverted-pendulum")
        .with_env("inverted_pendulum", |seed| {
            InvertedPendulum::with_config(InvertedPendulumConfig {
                seed,
                ..InvertedPendulumConfig::default()
            })
            .expect("valid config")
        })
        .with_scene(SceneSource::scene);

    let cfg = EvaluatorConfig {
        num_episodes: NUM_EPISODES,
        num_trials_per_env: 1,
        max_steps: MAX_STEPS_PER_EPISODE,
        base_seed: SEED,
        ..EvaluatorConfig::default()
    };

    let mut sink = RerunSink::new(RerunConfig::new(runs_dir(), "random"))?;
    let report = Evaluator::new(cfg).run_suite(&suite, |_| RandomForceAgent::new(), &mut sink);

    println!(
        "completed {} trial(s); {} file(s) written",
        report.trials.len(),
        sink.files().len(),
    );
    if let Some(instructions) = sink.viewer_instructions() {
        println!("{instructions}");
    }
    Ok(())
}
