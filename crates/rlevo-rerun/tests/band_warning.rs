//! The warning a resumed run gives when it cannot write an environment's
//! band. A binary of its own, with one test under a global subscriber: a
//! capture scoped to one test passes or fails with the order tests run in.

use std::sync::{Arc, Mutex};

use rlevo_harness::metrics::Metric;
use rlevo_harness::report::{BenchmarkReport, TrialReport};
use rlevo_harness::reporter::{Boundary, Reporter};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_rerun::{RerunConfig, RerunSink};
use tracing::field::{Field, Visit};
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;

/// Keeps each warning's message and its `env` field.
#[derive(Clone, Default)]
struct Warnings(Arc<Mutex<Vec<(String, String)>>>);

#[derive(Default)]
struct Fields {
    message: String,
    env: String,
}

impl Visit for Fields {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "env" {
            self.env = value.to_string();
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "message" => self.message = format!("{value:?}"),
            "env" => self.env = format!("{value:?}"),
            _ => {}
        }
    }
}

impl<S: tracing::Subscriber> Layer<S> for Warnings {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        if *event.metadata().level() == tracing::Level::WARN {
            let mut fields = Fields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push((fields.message, fields.env));
        }
    }
}

/// Trial 0 of `part` was checkpointed by an earlier process: one warning
/// names `part`, and none names `whole`, which this process recorded whole.
#[test]
fn a_band_not_written_on_resume_is_warned_of() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let warnings = Warnings::default();
    tracing_subscriber::registry().with(warnings.clone()).init();

    let dir = tempfile::tempdir().expect("a directory");
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "band".to_string(),
        vec!["part".to_string(), "whole".to_string()],
        3,
        None,
        "00000000000000b6".to_string(),
    ));
    let mut report = BenchmarkReport::new("band".to_string(), 0);
    for (env_idx, env, idx) in [
        (0, "part", 0),
        (0, "part", 1),
        (0, "part", 2),
        (1, "whole", 0),
        (1, "whole", 1),
    ] {
        let key = TrialKey {
            env_idx,
            trial_idx: idx,
        };
        let trial = TrialReport::new(key, env.to_string(), idx as u64);
        if (env_idx, idx) != (0, 0) {
            let info = TrialInfo::new(key, env.to_string(), idx as u64);
            sink.on_trial_start(&info);
            for (index, step) in [0_u64, 5].into_iter().enumerate() {
                let loss = Metric::Scalar {
                    name: "loss".to_string(),
                    value: f64::from(u32::try_from(step).expect("small")),
                };
                let at = Boundary::TrainingEpisode { index, step };
                sink.on_metrics(&info, at, &[loss]);
            }
            sink.on_trial_end(&info, &trial);
        }
        report.trials.push(trial);
    }
    sink.on_suite_end(&report);

    let seen = warnings.0.lock().unwrap().clone();
    let about = |env: &str| {
        seen.iter()
            .filter(|(message, named)| named == env && message.contains("band"))
            .count()
    };
    assert_eq!(about("part"), 1, "{seen:?}");
    assert_eq!(about("whole"), 0, "{seen:?}");
}
