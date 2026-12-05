//! Step 8 (`stream-rerun`) and Step 9 (`viewer`): run the tank-farm suite
//! through `MultiReporter` with `JsonReporter` and `RerunSink`, drawing the
//! tanks through `Suite::with_scene(crate::harness::scene)`.

use rlevo::envs::wrappers::TimeLimit;
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::reporter::MultiReporter;
use rlevo::harness::reporter::json::JsonReporter;
use rlevo::harness::suite::Suite;
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::TIME_LIMIT;
use crate::policy::Proportional;
use crate::tank_farm::{ENV_ID, TankFarm};

const EPISODES: usize = 3;
const TRIALS: usize = 2;

/// Output directory holding the JSON report, `.rrd` files, and `.rbl` blueprint.
pub const OUT_DIR: &str = "rerun-out";
/// Path to the written `BenchmarkReport` JSON document.
pub const JSON_PATH: &str = "rerun-out/report.json";
/// Run label attached to the `RerunSink` recording.
pub const LABEL: &str = "proportional";

/// Runs the tank-farm suite with `JsonReporter`, `RerunSink`, and
/// `Suite::with_scene`, writing artefacts into [`OUT_DIR`] for
/// `tests/verify.rs` to verify.
///
/// # Errors
///
/// Returns an error if [`OUT_DIR`] cannot be created or [`RerunSink::new`]
/// fails.
pub fn run() -> Result<(), String> {
    std::fs::create_dir_all(OUT_DIR).map_err(|e| format!("could not create {OUT_DIR}: {e}"))?;
    let config = EvaluatorConfig {
        num_episodes: EPISODES,
        num_trials_per_env: TRIALS,
        max_steps: TIME_LIMIT + 4,
        base_seed: 2026,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let suite = Suite::new("byoe-1")
        .with_env(ENV_ID, |seed| {
            TimeLimit::new(TankFarm::with_seed(seed), TIME_LIMIT)
        })
        .with_scene(crate::harness::scene);
    let json = JsonReporter::new(JSON_PATH);
    let sink = RerunSink::new(RerunConfig::new(OUT_DIR, LABEL))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut reporter = MultiReporter::new(vec![Box::new(json), Box::new(sink)]);
    let _report = Evaluator::new(config).run_suite(&suite, |_seed| Proportional, &mut reporter);
    Ok(())
}
