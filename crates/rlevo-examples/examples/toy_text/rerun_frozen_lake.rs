//! [`FrozenLake`] (`toy_text` family) recorded to a Rerun `.rrd` archive
//! through [`RerunSink`] and [`SceneSource`].
//!
//! A uniformly random agent plays [`NUM_EPISODES`] episodes on the
//! non-slippery 4`$\times$`4 [`FrozenLake`] preset. Recordings and the
//! blueprint are written under `runs/` (or `$RLEVO_RUNS_DIR` when set).
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_frozen_lake --features rerun
//! ```

use std::path::PathBuf;

use rand::Rng;
use rand_distr::{Distribution, Uniform};

use rlevo_core::action::DiscreteAction;
use rlevo_core::agent::Agent;
use rlevo_core::render::SceneSource;
use rlevo_environments::toy_text::frozen_lake::{
    FrozenLake, FrozenLakeAction, FrozenLakeConfig, FrozenLakeObservation, FrozenMapSpec,
    FrozenPreset,
};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::suite::Suite;
use rlevo_rerun::{RerunConfig, RerunSink};

const SEED: u64 = 2026;
const NUM_EPISODES: usize = 8;
const MAX_STEPS_PER_EPISODE: usize = 100;

struct RandomFrozenLakeAgent {
    dist: Uniform<usize>,
}

impl RandomFrozenLakeAgent {
    fn new() -> Self {
        Self {
            dist: Uniform::new(0, FrozenLakeAction::ACTION_COUNT).expect("non-empty action set"),
        }
    }
}

impl Agent<FrozenLakeObservation, FrozenLakeAction> for RandomFrozenLakeAgent {
    fn act(&mut self, _obs: &FrozenLakeObservation, rng: &mut dyn Rng) -> FrozenLakeAction {
        FrozenLakeAction::from_index(self.dist.sample(rng))
    }
}

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let suite = Suite::new("frozen-lake")
        .with_env("frozen_lake", |seed| {
            FrozenLake::with_config(FrozenLakeConfig {
                map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
                is_slippery: false,
                seed,
                ..FrozenLakeConfig::default()
            })
            .expect("FrozenLake construction with preset map cannot fail")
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
    let report = Evaluator::new(cfg).run_suite(&suite, |_| RandomFrozenLakeAgent::new(), &mut sink);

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
