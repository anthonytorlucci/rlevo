//! Step 7 (`export-json`): run BYOE-1's suite with `JsonSink` alone — JSON
//! reporting lives under `rlevo::harness`'s default `json` feature and needs
//! no `rlevo-rerun`.

use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::sink::json::JsonSink;
use rlevo::harness::suite::Suite;

use crate::policy::BangBang;
use crate::thermostat::{ENV_ID, HORIZON, Thermostat};

const EPISODES: usize = 3;
const TRIALS: usize = 2;

/// Output JSON written by step 7 for `tests/verify.rs`.
pub const JSON_PATH: &str = "json-out/report.json";

/// Runs the thermostat suite with `JsonSink` alone and writes the
/// `SuiteSummary` JSON to [`JSON_PATH`].
///
/// # Errors
///
/// Returns an error if [`JsonSink::write_error`] reports a write failure.
pub fn run() -> Result<(), String> {
    let config = EvaluatorConfig {
        num_episodes: EPISODES,
        num_trials_per_env: TRIALS,
        max_steps: HORIZON + 2,
        base_seed: 2026,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let suite = Suite::new("byoe-1").with_env(ENV_ID, Thermostat::with_seed);
    let mut sink = JsonSink::new(JSON_PATH);
    let _summary = Evaluator::new(config).run_suite(&suite, |_seed| BangBang, &mut sink);
    if let Some(error) = sink.write_error() {
        return Err(format!("JsonSink failed to write {JSON_PATH}: {error}"));
    }
    Ok(())
}
