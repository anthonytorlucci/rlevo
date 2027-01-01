//! High-dimensional evolutionary optimisation (`10-D` [`Rastrigin`]) recorded
//! to a Rerun `.rrd` archive through [`RerunSink`] with a 3-D projected genome
//! cloud ([`Scene::with_valued_points3d`]).
//!
//! Runs [`NUM_TRIALS`] seeded trials of [`CmaEs`] inside an
//! [`EvolutionaryLoop`] via [`Evaluator::run_trials`]. On trial 0, a fixed
//! seeded Gaussian random projection (`$P \in \mathbb{R}^{D \times 3}$`,
//! entries `$\mathcal{N}(0, 1) / \sqrt{D}$`) projects each generation's 10-D
//! population tensor into a stationary 3-D coordinate frame (`Points3D`)
//! coloured by natural-sense Rastrigin cost via Rerun's Plasma colormap and
//! rendered with a 10-generation `VisibleTimeRanges` ghost trail.
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_genome_cloud \
//!     --features rerun --release
//! ```

use std::path::PathBuf;
use std::sync::Arc;

use burn::tensor::Device;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;

use rlevo_core::render::{Point3, Scene};
use rlevo_environments::landscapes::rastrigin::Rastrigin;
use rlevo_evolution::algorithms::cma_es::{CmaEs, CmaEsConfig};
use rlevo_evolution::fitness::FromLandscape;
use rlevo_evolution::strategy::EvolutionaryLoop;
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo_harness::suite::TrialUnit;
use rlevo_rerun::{RerunConfig, RerunSink};

const SEED: u64 = 2026;
const PROJECTION_SEED: u64 = 42;
const NUM_TRIALS: usize = 3;
const GENERATIONS: usize = 80;
const DIM: usize = 10;

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

/// Fixed `$1/\sqrt{D}$` Gaussian random projection (`$\mathbb{R}^D \to \mathbb{R}^3$`)
/// keeping the 3-D axes stationary while scrubbing generations.
struct GaussianProjection {
    dim: usize,
    basis: Vec<[f64; 3]>,
}

impl GaussianProjection {
    fn new(dim: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let dim_u32 = u32::try_from(dim).expect("genome dimension fits in u32");
        let scale = 1.0 / f64::from(dim_u32).sqrt();
        let basis = (0..dim)
            .map(|_| {
                let x: f64 = rng.sample(StandardNormal);
                let y: f64 = rng.sample(StandardNormal);
                let z: f64 = rng.sample(StandardNormal);
                [x * scale, y * scale, z * scale]
            })
            .collect();
        Self { dim, basis }
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "projected 3-D coordinates narrow to f32 for Point3"
    )]
    fn build_scene(&self, evo_loop: &EvolutionaryLoop<CmaEs, FromLandscape<Rastrigin>>) -> Scene {
        let (Some(pop), Some(fit)) = (evo_loop.latest_population(), evo_loop.latest_fitness())
        else {
            return Scene::new();
        };
        let pop_vals = pop
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("population tensor is f32");
        let fit_vals = fit
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("fitness tensor is f32");

        let points = pop_vals
            .chunks_exact(self.dim)
            .zip(&fit_vals)
            .filter_map(|(row, &cost)| {
                let mut acc = [0.0_f64; 3];
                for (&v, w) in row.iter().zip(&self.basis) {
                    let vf = f64::from(v);
                    acc[0] += vf * w[0];
                    acc[1] += vf * w[1];
                    acc[2] += vf * w[2];
                }
                let p = Point3::new(acc[0] as f32, acc[1] as f32, acc[2] as f32);
                (p.x.is_finite() && p.y.is_finite() && p.z.is_finite()).then_some((p, cost))
            });

        Scene::new().with_valued_points3d("population", points)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rastrigin = Rastrigin::new(DIM).expect("dim >= 1");
    let projection = Arc::new(GaussianProjection::new(DIM, PROJECTION_SEED));
    let unit = TrialUnit::with_task("rastrigin-d10", &rastrigin)?;

    let cfg = EvaluatorConfig {
        num_trials_per_env: NUM_TRIALS,
        max_generations: GENERATIONS,
        base_seed: SEED,
        ..EvaluatorConfig::default()
    };

    let mut sink = RerunSink::new(RerunConfig::new(runs_dir(), "cma-es"))?;
    let report = Evaluator::new(cfg).run_trials(
        "rastrigin-genome-cloud",
        &[unit],
        |key, seed, _agent| {
            let evo_loop = EvolutionaryLoop::new(
                CmaEs::new(),
                CmaEsConfig::default_for(DIM),
                FromLandscape::new(Rastrigin::new(DIM).expect("dim >= 1")),
                seed,
                Device::flex(),
                GENERATIONS,
            )
            .expect("valid CMA-ES parameters");
            let trial = GenerationTrial::new(evo_loop);
            if key.trial_idx == 0 {
                let proj = Arc::clone(&projection);
                trial.with_scene(move |l| proj.build_scene(l), 1)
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
