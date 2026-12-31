//! Evolutionary optimisation on the 2-D [`Sphere`] landscape recorded to a
//! Rerun `.rrd` archive through [`RerunSink`].
//!
//! Runs [`NUM_TRIALS`] seeded trials of [`GeneticAlgorithm`] inside an
//! [`EvolutionaryLoop`] via [`Evaluator::run_trials`]. Each trial records
//! `ea/best_fitness`, `ea/best_fitness_ever`, and the five-member
//! `ea/fitness/*` population fan (`whisker_lo`, `q25`, `median`, `q75`,
//! `whisker_hi`) on the `generation` timeline, alongside cross-seed bands and
//! trial 0's 3-D Sphere heightfield + population cloud (`LandscapeScene`) with
//! a 10-generation `VisibleTimeRanges` trail in the generated `.rbl` blueprint.
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_sphere_landscape \
//!     --features rerun
//! ```

use std::path::PathBuf;
use std::sync::Arc;

use burn::tensor::Device;

use rlevo_core::bounds::Bounds;
use rlevo_core::rate::NonNegativeRate;
use rlevo_environments::landscapes::sphere::Sphere;
use rlevo_evolution::algorithms::ga::{
    GaConfig, GaCrossover, GaReplacement, GaSelection, GeneticAlgorithm,
};
use rlevo_evolution::fitness::FromLandscape;
use rlevo_evolution::scene::LandscapeScene;
use rlevo_evolution::strategy::EvolutionaryLoop;
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo_harness::suite::TrialUnit;
use rlevo_rerun::{RerunConfig, RerunSink};

const SEED: u64 = 2026;
const NUM_TRIALS: usize = 3;
const GENERATIONS: usize = 60;
const DIM: usize = 2;

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sphere = Sphere::new(DIM).expect("dim >= 1");
    let bounds = Bounds::new(-5.0, 5.0);
    let landscape_scene = Arc::new(LandscapeScene::new(&sphere, bounds, bounds)?);
    let unit = TrialUnit::with_task("sphere-d2", &sphere)?;

    let cfg = EvaluatorConfig {
        num_trials_per_env: NUM_TRIALS,
        max_generations: GENERATIONS,
        base_seed: SEED,
        ..EvaluatorConfig::default()
    };

    let mut sink = RerunSink::new(RerunConfig::new(runs_dir(), "ga"))?;
    let report = Evaluator::new(cfg).run_trials(
        "sphere-landscape",
        &[unit],
        |key, seed, _agent| {
            let evo_loop = EvolutionaryLoop::new(
                GeneticAlgorithm::new(),
                GaConfig {
                    pop_size: 24,
                    genome_dim: DIM,
                    bounds,
                    mutation_sigma: NonNegativeRate::new(0.3),
                    selection: GaSelection::Tournament { size: 2 },
                    crossover: GaCrossover::BlxAlpha {
                        alpha: NonNegativeRate::new(0.5),
                    },
                    replacement: GaReplacement::Elitist { elitism_k: 1 },
                },
                FromLandscape::new(Sphere::new(DIM).expect("dim >= 1")),
                seed,
                Device::flex(),
                GENERATIONS,
            )
            .expect("valid GA parameters");
            let trial = GenerationTrial::new(evo_loop);
            if key.trial_idx == 0 {
                let scene = Arc::clone(&landscape_scene);
                trial.with_scene(move |l| scene.scene(l), 1)
            } else {
                trial
            }
        },
        &mut sink,
    );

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
