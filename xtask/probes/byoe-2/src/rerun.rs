//! Steps 7 & 8 (`stream-rerun`, `landscape-scene`): run the well-siting
//! landscape through `Evaluator::run_trials` and `GenerationTrial` with
//! `MultiSink` (`JsonSink` + `RerunSink`), recording `ea/best_fitness`, the
//! five-member population fitness fan emitted by `StrategyMetrics`, and trial
//! 0's 3-D heightfield landscape + population `Scene` (`LandscapeScene`) on
//! `generation`.

use std::sync::Arc;

use rlevo::core::bounds::Bounds;
use rlevo::evo::scene::LandscapeScene;
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo::harness::sink::MultiSink;
use rlevo::harness::sink::json::JsonSink;
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::strategy::evo_loop;
use crate::well_siting::WellSiting;

const TRIALS: usize = 2;
const BUDGET: usize = 30;
const BASE_SEED: u64 = 2026;

/// Output directory holding the JSON report, `.rrd` files, and `.rbl` blueprint.
pub const OUT_DIR: &str = "rerun-out";
/// Path to the written `SuiteSummary` JSON document.
pub const JSON_PATH: &str = "rerun-out/report.json";
/// Unit identifier registered for the well-siting landscape.
pub const UNIT_ID: &str = "well-siting";
/// Run label attached to the `RerunSink` recording.
pub const LABEL: &str = "cma-es";

/// Runs the well-siting generation suite with `JsonSink` and `RerunSink`,
/// writing artefacts into [`OUT_DIR`] for `tests/verify.rs` to verify.
///
/// # Errors
///
/// Returns an error if [`OUT_DIR`] cannot be created, `LandscapeScene::new`
/// fails, or [`RerunSink::new`] fails.
pub fn run() -> Result<(), String> {
    std::fs::create_dir_all(OUT_DIR).map_err(|e| format!("could not create {OUT_DIR}: {e}"))?;
    let bounds = Bounds::new(-5.12, 5.12);
    let landscape_scene = Arc::new(
        LandscapeScene::new(&WellSiting, bounds, bounds)
            .map_err(|e| format!("LandscapeScene::new failed: {e}"))?,
    );
    let config = EvaluatorConfig {
        num_trials_per_env: TRIALS,
        max_generations: BUDGET,
        base_seed: BASE_SEED,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let json = JsonSink::new(JSON_PATH);
    let rerun = RerunSink::new(RerunConfig::new(OUT_DIR, LABEL))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut sink = MultiSink::new(vec![Box::new(json), Box::new(rerun)]);
    let _summary = Evaluator::new(config).run_trials(
        "byoe-2",
        &[UNIT_ID.into()],
        |key, seed, _agent_seed| {
            let trial = GenerationTrial::new(evo_loop(seed, BUDGET).expect("checked at build-loop"));
            if key.trial_idx == 0 {
                let scene = Arc::clone(&landscape_scene);
                trial.with_scene(move |l| scene.scene(l), 1)
            } else {
                trial
            }
        },
        &mut sink,
    );
    Ok(())
}
