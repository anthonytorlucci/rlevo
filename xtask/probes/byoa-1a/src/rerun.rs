//! Step 7 (`stream-rerun`) and Step 8 (`custom-metrics`): run the FrozenLake
//! learner through `MultiReporter` with `JsonReporter`, `RerunSink`, and a
//! lightweight episode collector so `tests/verify.rs` can verify that every
//! completed training episode and every `emit_metrics` read landed in the
//! `.rrd` file.

use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError};

use rlevo::harness::evaluator::Evaluator;
use rlevo::harness::report::{BenchmarkReport, EpisodeSummary, Phase, TrialReport};
use rlevo::harness::reporter::json::JsonReporter;
use rlevo::harness::reporter::{MultiReporter, Reporter};
use rlevo::harness::suite::{Suite, SuiteInfo, TrialInfo};
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::frozen_lake::{ENV_ID, lake, learner};
use crate::learn::config;

/// Output directory holding the JSON report, `.rrd` recording, and episode log.
pub const OUT_DIR: &str = "rerun-out";
/// Path to the written `BenchmarkReport` JSON document.
pub const JSON_PATH: &str = "rerun-out/report.json";
/// Tab-separated log of completed training episodes `(idx, return, length)`.
pub const TRAIN_EPISODES_PATH: &str = "rerun-out/train-episodes.txt";
/// Run label attached to the `RerunSink` recording.
pub const LABEL: &str = "q-learner";

/// Records every completed training episode delivered to `Reporter::on_episode`
/// so `tests/verify.rs` can compare the harness's event stream against the
/// `.rrd` file's `episode_return/train` series.
struct EpisodeCollector {
    seen: Arc<Mutex<Vec<(usize, f64, usize)>>>,
}

impl Reporter for EpisodeCollector {
    fn on_suite_start(&mut self, _suite: &SuiteInfo) {}

    fn on_trial_start(&mut self, _trial: &TrialInfo) {}

    fn on_episode(&mut self, _trial: &TrialInfo, ep: &EpisodeSummary) {
        if ep.phase == Phase::Training {
            self.seen
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((ep.episode_idx, ep.return_value, ep.length));
        }
    }

    fn wants_metrics(&self) -> bool {
        false
    }

    fn on_trial_end(&mut self, _trial: &TrialInfo, _report: &TrialReport) {}

    fn on_suite_end(&mut self, _report: &BenchmarkReport) {}
}

/// Runs the FrozenLake suite with `JsonReporter`, `RerunSink`, and an episode
/// collector, writing the JSON report, `.rrd` recording, and training-episode
/// log into [`OUT_DIR`] for `tests/verify.rs` to read back.
///
/// # Errors
///
/// Returns an error if [`OUT_DIR`] cannot be created, [`RerunSink::new`] fails,
/// or [`TRAIN_EPISODES_PATH`] cannot be written.
pub fn run() -> Result<(), String> {
    std::fs::create_dir_all(OUT_DIR).map_err(|e| format!("could not create {OUT_DIR}: {e}"))?;
    let seen = Arc::new(Mutex::new(Vec::new()));
    let collector = EpisodeCollector {
        seen: Arc::clone(&seen),
    };
    let json = JsonReporter::new(JSON_PATH);
    let sink = RerunSink::new(RerunConfig::new(OUT_DIR, LABEL))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut reporter =
        MultiReporter::new(vec![Box::new(collector), Box::new(json), Box::new(sink)]);
    let suite = Suite::new("byoa-1a").with_env(ENV_ID, lake);
    let _report = Evaluator::new(config()).run_suite(&suite, |_seed| learner(), &mut reporter);

    let episodes = seen.lock().unwrap_or_else(PoisonError::into_inner);
    let mut text = String::new();
    for (idx, ret, len) in episodes.iter() {
        let _ = writeln!(text, "{idx}\t{ret:.17}\t{len}");
    }
    std::fs::write(TRAIN_EPISODES_PATH, text)
        .map_err(|e| format!("could not write {TRAIN_EPISODES_PATH}: {e}"))?;
    Ok(())
}
