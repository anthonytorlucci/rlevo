//! Step 9 (`same-task-proof`): build the FrozenLake suite with
//! `Suite::with_task` so `BenchmarkReport::tasks`, each trial's `task_hash`,
//! and each `.rrd` file's `task_hash` property carry a stable task fingerprint.

use rlevo::envs::toy_text::frozen_lake::FrozenLake;
use rlevo::envs::wrappers::TimeLimit;
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo::harness::reporter::MultiReporter;
use rlevo::harness::reporter::json::JsonReporter;
use rlevo::harness::suite::Suite;
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::frozen_lake::{CAP, ENV_ID, config as lake_config, learner};

/// Run label attached to the fingerprinted `RerunSink` recordings.
pub const LABEL: &str = "q-learner";

/// Runs one fingerprinted FrozenLake suite into `out_dir` under `base_seed`.
///
/// # Errors
///
/// Returns an error if `out_dir` cannot be created, `Suite::with_task` fails
/// to fingerprint the config, or [`RerunSink::new`] fails.
pub fn run_one(out_dir: &str, base_seed: u64) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("could not create {out_dir}: {e}"))?;
    let task_cfg = lake_config(0);
    let suite = Suite::new("byoa-1a-task")
        .with_task(ENV_ID, task_cfg, |cfg, seed| {
            let mut per_trial = cfg.clone();
            per_trial.seed = seed;
            let lake = FrozenLake::with_config(per_trial).expect("the 4×4 preset builds");
            TimeLimit::new(lake, CAP)
        })
        .map_err(|e| format!("Suite::with_task failed: {e}"))?;
    let eval_cfg = EvaluatorConfig {
        num_episodes: 2,
        train_steps: 200,
        num_trials_per_env: 1,
        max_steps: 100,
        base_seed,
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    };
    let json_path = format!("{out_dir}/report.json");
    let json = JsonReporter::new(&json_path);
    let sink = RerunSink::new(RerunConfig::new(out_dir, LABEL))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut reporter = MultiReporter::new(vec![Box::new(json), Box::new(sink)]);
    let _report = Evaluator::new(eval_cfg).run_suite(&suite, |_seed| learner(), &mut reporter);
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
