//! Tracing-backed [`RunSink`] with no additional dependencies.
//!
//! [`LoggingSink`] emits one `INFO`-level tracing event per lifecycle
//! callback under the `rlevo_harness` target, except training episodes, which
//! it logs at `DEBUG`. It is always compiled; no feature flag is required.
//!
//! [`RunSink`]: crate::sink::RunSink

use tracing::{debug, info};

use crate::sink::RunSink;
use crate::suite::{SuiteInfo, TrialInfo};
use crate::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};

/// [`RunSink`] that emits a structured `INFO` tracing event at each lifecycle boundary.
///
/// Events are tagged with `target: "rlevo_harness"` so they can be
/// filtered independently of other `rlevo` spans. The struct carries no
/// state; it is cheaply cloneable via its [`Default`] derivation.
///
/// [`RunSink`]: crate::sink::RunSink
#[derive(Debug, Default)]
pub struct LoggingSink;

impl LoggingSink {
    /// Creates a new `LoggingSink`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl RunSink for LoggingSink {
    fn on_suite_start(&mut self, suite: &SuiteInfo) {
        info!(
            target: "rlevo_harness",
            suite = %suite.name,
            num_envs = suite.env_ids.len(),
            trials_per_env = suite.num_trials_per_env,
            "suite start"
        );
    }

    fn on_trial_start(&mut self, trial: &TrialInfo) {
        info!(
            target: "rlevo_harness",
            env = %trial.env_id,
            env_idx = trial.key.env_idx,
            trial_idx = trial.key.trial_idx,
            seed = trial.trial_seed,
            "trial start"
        );
    }

    /// Evaluation episodes at `info`; training episodes at `debug`, since a
    /// training run can play many thousands.
    fn on_episode(&mut self, trial: &TrialInfo, ep: &EpisodeSummary) {
        match ep.phase {
            Phase::Evaluation => info!(
                target: "rlevo_harness",
                env = %trial.env_id,
                trial_idx = trial.key.trial_idx,
                episode = ep.episode_idx,
                ret = ep.return_value,
                length = ep.length,
                status = ?ep.status,
                "episode end"
            ),
            Phase::Training => debug!(
                target: "rlevo_harness",
                env = %trial.env_id,
                trial_idx = trial.key.trial_idx,
                episode = ep.episode_idx,
                ret = ep.return_value,
                length = ep.length,
                status = ?ep.status,
                "training episode end"
            ),
        }
    }

    /// Logs no metrics, so the trial need not read them.
    fn wants_metrics(&self) -> bool {
        false
    }

    fn on_trial_end(&mut self, trial: &TrialInfo, summary: &TrialSummary) {
        info!(
            target: "rlevo_harness",
            env = %trial.env_id,
            trial_idx = trial.key.trial_idx,
            episodes = summary.episodes.len(),
            scalars = summary.scalars.len(),
            errored = summary.errored,
            "trial end"
        );
    }

    fn on_suite_end(&mut self, summary: &SuiteSummary) {
        info!(
            target: "rlevo_harness",
            suite = %summary.suite_name,
            trials = summary.trials.len(),
            "suite end"
        );
    }
}
