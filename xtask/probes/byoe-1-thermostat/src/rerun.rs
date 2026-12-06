//! Step 8 (`stream-rerun`) and Step 9 (`rrd-contents`): run the thermostat
//! suite through `MultiSink` with `JsonSink` and `RerunSink`, drawing
//! the room through `Thermostat`'s `SceneSource` implementation.

use rlevo::core::render::SceneSource;
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::sink::MultiSink;
use rlevo::harness::sink::json::JsonSink;
use rlevo::harness::suite::Suite;
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::policy::BangBang;
use crate::thermostat::{ENV_ID, HORIZON, Thermostat};

const EPISODES: usize = 3;
const TRIALS: usize = 2;

/// Output directory holding the JSON report, `.rrd` files, and `.rbl` blueprint.
pub const OUT_DIR: &str = "rerun-out";
/// Path to the written `SuiteSummary` JSON document.
pub const JSON_PATH: &str = "rerun-out/report.json";
/// Run label attached to the `RerunSink` recording.
pub const LABEL: &str = "bang-bang";

/// Runs the thermostat suite with `JsonSink`, `RerunSink`, and
/// `Thermostat::scene`, writing artefacts into [`OUT_DIR`] for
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
        max_steps: HORIZON + 2,
        base_seed: 2026,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let suite = Suite::new("byoe-1")
        .with_env(ENV_ID, Thermostat::with_seed)
        .with_scene(Thermostat::scene);
    let json = JsonSink::new(JSON_PATH);
    let rerun = RerunSink::new(RerunConfig::new(OUT_DIR, LABEL))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut sink = MultiSink::new(vec![Box::new(json), Box::new(rerun)]);
    let _summary = Evaluator::new(config).run_suite(&suite, |_seed| BangBang, &mut sink);
    Ok(())
}
