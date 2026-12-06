//! [`EmptyEnv`] (grids family) recorded to a Rerun `.rrd` archive through
//! [`RerunSink`] and [`SceneSource`].
//!
//! A uniformly random agent plays [`NUM_EPISODES`] episodes on a
//! [`GRID_SIZE`]`$\times$`[`GRID_SIZE`] [`EmptyEnv`]. The harness samples
//! scenes through [`Suite::with_scene`] and writes per-trial `.rrd` files plus
//! a `.rbl` blueprint under `runs/` (or `$RLEVO_RUNS_DIR` when set).
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_grids --features rerun
//! ```

use std::path::PathBuf;

use rand::Rng;
use rand_distr::{Distribution, Uniform};

use rlevo_core::action::DiscreteAction;
use rlevo_core::agent::Agent;
use rlevo_core::render::SceneSource;
use rlevo_environments::grids::core::observation::GridObservation;
use rlevo_environments::grids::{EmptyConfig, EmptyEnv, GridAction};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::suite::Suite;
use rlevo_rerun::{RerunConfig, RerunSink};

const SEED: u64 = 2026;
const NUM_EPISODES: usize = 5;
const GRID_SIZE: usize = 6;
const MAX_STEPS_PER_EPISODE: usize = 200;

struct RandomGridAgent {
    dist: Uniform<usize>,
}

impl RandomGridAgent {
    fn new() -> Self {
        Self {
            dist: Uniform::new(0, GridAction::ACTION_COUNT).expect("non-empty action set"),
        }
    }
}

impl Agent<GridObservation, GridAction> for RandomGridAgent {
    fn act(&mut self, _obs: &GridObservation, rng: &mut dyn Rng) -> GridAction {
        GridAction::from_index(self.dist.sample(rng))
    }
}

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let suite = Suite::new("empty-grid")
        .with_env("empty", |seed| {
            EmptyEnv::with_config(
                EmptyConfig::new(GRID_SIZE, MAX_STEPS_PER_EPISODE, seed),
                false,
            )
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
    let report = Evaluator::new(cfg).run_suite(&suite, |_| RandomGridAgent::new(), &mut sink);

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
