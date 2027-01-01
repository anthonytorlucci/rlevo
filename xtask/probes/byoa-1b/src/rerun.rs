//! Step 8 (`stream-rerun`): run both `HillClimber` and `Null` on `Sphere`
//! through `MultiSink` with `JsonSink` and `RerunSink` so
//! `tests/verify.rs` can verify `ea/best_fitness_ever`, `ea/best_fitness`, the
//! five-member population fan, and the generated blueprint's fan views.

use rlevo::burn::tensor::{Device, Tensor};
use rlevo::evo::fitness::FromLandscape;
use rlevo::evo::strategy::{EvolutionaryLoop, Strategy};
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo::harness::sink::MultiSink;
use rlevo::harness::sink::json::JsonSink;
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::harness::{BASE_SEED, BUDGET, TRIALS, params, sphere};
use crate::hill_climber::{HillClimber, HillClimberParams};
use crate::null::Null;

/// Unit identifier registered for the 4-D Sphere landscape.
pub const UNIT_ID: &str = "sphere-d4";

fn stream_strategy<S>(strategy: S, out_dir: &str, label: &str) -> Result<(), String>
where
    S: Strategy<Params = HillClimberParams, Genome = Tensor<2>> + Copy,
{
    std::fs::create_dir_all(out_dir).map_err(|e| format!("could not create {out_dir}: {e}"))?;
    let config = EvaluatorConfig {
        num_trials_per_env: TRIALS,
        max_generations: BUDGET,
        base_seed: BASE_SEED,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let json = JsonSink::new(format!("{out_dir}/report.json"));
    let rerun = RerunSink::new(RerunConfig::new(out_dir, label))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut sink = MultiSink::new(vec![Box::new(json), Box::new(rerun)]);
    let _summary = Evaluator::new(config).run_trials(
        "byoa-1b",
        &[UNIT_ID.into()],
        |_key, seed, _agent_seed| {
            GenerationTrial::new(
                EvolutionaryLoop::new(
                    strategy,
                    params(),
                    FromLandscape::new(sphere()),
                    seed,
                    Device::flex(),
                    BUDGET,
                )
                .expect("valid parameters"),
            )
        },
        &mut sink,
    );
    Ok(())
}

/// Streams both `HillClimber` and `Null` runs on `Sphere` to JSON and Rerun
/// under `rerun-out/` for `tests/verify.rs` to verify.
///
/// # Errors
///
/// Returns an error if an output directory cannot be created or
/// [`RerunSink::new`] fails.
pub fn run() -> Result<(), String> {
    stream_strategy(HillClimber, "rerun-out/hill-climber", "hill-climber")?;
    stream_strategy(Null, "rerun-out/null", "null")?;
    Ok(())
}
