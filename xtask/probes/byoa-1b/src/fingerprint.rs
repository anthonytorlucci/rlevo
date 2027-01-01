//! Step 9 (`same-task-proof`): fingerprint the shipped `Sphere` landscape
//! directly through `TrialUnit::with_task` (requiring no `serde` dependency in
//! the consumer crate) and stream both JSON and `.rrd` artefacts.

use rlevo::burn::tensor::Device;
use rlevo::evo::fitness::FromLandscape;
use rlevo::evo::strategy::EvolutionaryLoop;
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo::harness::sink::MultiSink;
use rlevo::harness::sink::json::JsonSink;
use rlevo::harness::suite::TrialUnit;
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::harness::{params, sphere};
use crate::hill_climber::HillClimber;

/// Unit identifier registered for the fingerprinted 4-D Sphere task.
pub const UNIT_ID: &str = "sphere-d4";
/// Run label attached to the fingerprinted `RerunSink` recordings.
pub const LABEL: &str = "hill-climber";

/// Runs one fingerprinted `Sphere` suite into `out_dir` under `base_seed`.
///
/// # Errors
///
/// Returns an error if `out_dir` cannot be created, `TrialUnit::with_task`
/// fails to fingerprint the landscape, or [`RerunSink::new`] fails.
pub fn run_one(out_dir: &str, base_seed: u64) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("could not create {out_dir}: {e}"))?;
    let landscape = sphere();
    let unit = TrialUnit::with_task(UNIT_ID, &landscape)
        .map_err(|e| format!("TrialUnit::with_task failed: {e}"))?;
    let config = EvaluatorConfig {
        num_trials_per_env: 2,
        max_generations: 2,
        base_seed,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let json = JsonSink::new(format!("{out_dir}/report.json"));
    let rerun = RerunSink::new(RerunConfig::new(out_dir, LABEL))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut sink = MultiSink::new(vec![Box::new(json), Box::new(rerun)]);
    let _summary = Evaluator::new(config).run_trials(
        "byoa-1b-task",
        &[unit],
        |_key, seed, _agent_seed| {
            GenerationTrial::new(
                EvolutionaryLoop::new(
                    HillClimber,
                    params(),
                    FromLandscape::new(sphere()),
                    seed,
                    Device::flex(),
                    2,
                )
                .expect("valid parameters"),
            )
        },
        &mut sink,
    );
    Ok(())
}

/// Writes the two-seed pair (`seed-a` and `seed-b`) for `tests/verify.rs`.
///
/// # Errors
///
/// Propagates any failure from [`run_one`].
pub fn run() -> Result<(), String> {
    run_one("fingerprint-out/seed-a", 2026)?;
    run_one("fingerprint-out/seed-b", 9001)?;
    Ok(())
}
