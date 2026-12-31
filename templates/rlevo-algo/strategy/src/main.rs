//! Runs your strategy through rlevo's evaluation harness on a shipped
//! landscape, the sphere, beside the shipped CMA-ES, and prints the result
//! as a Markdown table.
//!
//! Each row is an `EvolutionaryLoop`, which owns the run's generator, its
//! generation budget and the objective's direction, driven as a
//! `GenerationTrial` under the one configuration in `config`.

mod strategy;

use rlevo::burn::tensor::{Device, Tensor};
use rlevo::core::config::Validate;
use rlevo::envs::landscapes::sphere::Sphere;
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig};
use rlevo::evo::fitness::FromLandscape;
use rlevo::evo::strategy::{EvolutionaryLoop, Strategy, StrategyMetrics};
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo::harness::sink::logging::LoggingSink;
use rlevo::harness::summary::SuiteSummary;

use strategy::{MyConfig, MyStrategy};

/// Coordinates in a point on the sphere.
const DIM: usize = 10;
/// Generations each loop runs.
const GENERATIONS: usize = 100;
/// Points each generation proposes: CMA-ES's default for ten coordinates,
/// so both rows score the same number of points.
const POPULATION: usize = 10;

/// The configuration every row runs under.
fn config() -> EvaluatorConfig {
    EvaluatorConfig {
        // Independent trials per strategy, each from its own seed.
        num_trials_per_env: 3,
        // The harness's cap on generations: at the loops' own budget, so it
        // never cuts one short.
        max_generations: GENERATIONS,
        base_seed: 2026,
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    }
}

fn sphere() -> Sphere {
    Sphere::new(DIM).expect("a positive dimension")
}

/// `strategy` on the sphere, one loop per trial, seeded by the trial.
fn on_sphere<S>(strategy: S, params: &S::Params) -> SuiteSummary
where
    S: Strategy<Genome = Tensor<2>> + Clone,
    S::Params: Validate,
{
    let mut sink = LoggingSink::new();
    Evaluator::new(config()).run_trials(
        "sphere",
        &["sphere".into()],
        |_key, seed, _agent_seed| {
            GenerationTrial::new(
                EvolutionaryLoop::new(
                    strategy.clone(),
                    params.clone(),
                    FromLandscape::new(sphere()),
                    seed,
                    Device::flex(),
                    GENERATIONS,
                )
                .expect("the parameters are valid"),
            )
        },
        &mut sink,
    )
}

/// One row of the table: the best cost each strategy found, averaged over
/// its trials. The sphere's minimum is 0.
fn row(name: &str, summary: &SuiteSummary) -> Result<String, String> {
    let mut best = 0.0;
    for trial in &summary.trials {
        if trial.errored {
            let why = trial.error_message.as_deref().unwrap_or("no message");
            return Err(format!("{name}: a trial errored: {why}"));
        }
        best += trial.scalars[StrategyMetrics::BEST_FITNESS_EVER];
    }
    #[allow(clippy::cast_precision_loss)]
    let trials = summary.trials.len() as f64;
    Ok(format!(
        "| {name} | {:.3e} | {GENERATIONS} | {} |",
        best / trials,
        summary.trials.len()
    ))
}

fn main() -> Result<(), String> {
    let (low, high) = sphere().bounds();
    #[allow(clippy::cast_possible_truncation)]
    let params = MyConfig {
        dim: DIM,
        low: low as f32,
        high: high as f32,
        population: POPULATION,
    };
    params.validate().map_err(|e| e.to_string())?;

    println!("| strategy | best cost | generations | trials |");
    println!("|---|---:|---:|---:|");
    println!("{}", row("MyStrategy", &on_sphere(MyStrategy, &params))?);
    let cma_es = CmaEsConfig::with_pop_size(POPULATION, DIM);
    println!("{}", row("CmaEs", &on_sphere(CmaEs::new(), &cma_es))?);
    Ok(())
}
