//! The cross-seed band, read back from its file: the mean and spread at a
//! grid step for episodic trials and at each generation for generation
//! trials, which trials it leaves out, and when it is not written.

mod common;

use std::path::{Path, PathBuf};

use rand::Rng;
use rlevo_core::agent::Agent;
use rlevo_environments::classic::cartpole::{
    CartPole, CartPoleAction, CartPoleConfig, CartPoleObservation,
};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::metrics::Metric;
use rlevo_harness::sink::{Boundary, Frame, RunSink};
use rlevo_harness::suite::{Suite, SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{Phase, SuiteSummary, TrialSummary};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{
    assert_views_match_data, blueprint_file, f32_values, path, read, read_blueprint, trial_file,
    trial_files,
};

const RUN_ID: &str = "00000000000000b5";

/// Where the sink writes environment `env_idx`'s band, by the documented
/// rule.
fn band_file(dir: &Path, env_idx: usize, env: &str) -> PathBuf {
    dir.join(RUN_ID)
        .join(format!("ppo.{env_idx}-{env}.band.rrd"))
}

/// A run driven by hand through the sink's `RunSink` calls.
struct Run {
    sink: RerunSink,
    report: SuiteSummary,
}

impl Run {
    fn start(dir: &Path, envs: &[&str], trials: usize) -> Self {
        let sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("a sink");
        Self::on(sink, envs, trials)
    }

    /// A run on `sink`, whatever it recorded before.
    fn on(mut sink: RerunSink, envs: &[&str], trials: usize) -> Self {
        sink.on_suite_start(&SuiteInfo::new(
            "band".to_string(),
            envs.iter().map(ToString::to_string).collect(),
            trials,
            None,
            RUN_ID.to_string(),
        ));
        Self {
            sink,
            report: SuiteSummary::new("band".to_string(), 0),
        }
    }

    /// Runs one trial that logs `loss` at each `(step or generation,
    /// value)`, on training-episode boundaries or generation boundaries.
    fn trial(&mut self, env: (usize, &str), idx: usize, at: &[(u64, f64)], how: How) {
        let key = TrialKey {
            env_idx: env.0,
            trial_idx: idx,
        };
        let info = TrialInfo::new(key, env.1.to_string(), 1000 + idx as u64);
        self.sink.on_trial_start(&info);
        for (index, &(time, value)) in at.iter().enumerate() {
            let boundary = match how {
                How::Episodes | How::Errors => Boundary::TrainingEpisode { index, step: time },
                How::Generations => Boundary::Generation {
                    generation: usize::try_from(time).expect("small"),
                },
            };
            let loss = Metric::Scalar {
                name: "loss".to_string(),
                value,
            };
            self.sink.on_metrics(&info, boundary, &[loss]);
        }
        let mut report = TrialSummary::new(key, env.1.to_string(), 1000 + idx as u64);
        report.errored = matches!(how, How::Errors);
        self.sink.on_trial_end(&info, &report);
        self.report.trials.push(report);
    }

    /// Puts a trial in the report that this process did not record, as a
    /// resumed run's checkpointed trial is.
    fn checkpointed(&mut self, env: (usize, &str), idx: usize) {
        self.checkpointed_as(env, idx, false);
    }

    fn checkpointed_as(&mut self, env: (usize, &str), idx: usize, errored: bool) {
        let key = TrialKey {
            env_idx: env.0,
            trial_idx: idx,
        };
        let mut report = TrialSummary::new(key, env.1.to_string(), 1000 + idx as u64);
        report.errored = errored;
        self.report.trials.push(report);
    }

    fn end(mut self) -> RerunSink {
        self.sink.on_suite_end(&self.report);
        self.sink
    }
}

#[derive(Clone, Copy)]
enum How {
    Episodes,
    Generations,
    Errors,
}

/// Three seeds with no step in common.
fn three_seeds(run: &mut Run, env: (usize, &str)) {
    run.trial(env, 0, &[(0, 0.0), (10, 10.0)], How::Episodes);
    run.trial(env, 1, &[(4, 4.0), (8, 8.0), (12, 0.0)], How::Episodes);
    run.trial(env, 2, &[(2, 0.0), (5, 2.0), (9, 2.0)], How::Episodes);
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

/// The name a band line is given in the legend.
fn legend(rec: &common::Recorded, entity: &str) -> Vec<String> {
    common::frame_strings(
        rec,
        &path(entity),
        rerun::SeriesLines::descriptor_names().component,
    )
}

/// Row 13. The seeds' common span is steps 4 to 9. At step 5 seed 0's line
/// is at 5, seed 1's at 5 and seed 2 has a row at 2: a mean of 4 and a
/// population standard deviation of √2.
#[test]
fn an_episodic_band_is_the_mean_of_the_lines_at_a_grid_step() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["env"], 3);
    three_seeds(&mut run, (0, "env"));
    run.end();

    let rec = read(&band_file(dir.path(), 0, "env"));
    let line =
        |name: &str| rec.series(&path(&format!("/metrics/loss/env/ppo/band/{name}")), "step");
    let mean = line("mean");
    assert_eq!(
        mean.iter().map(|r| r.0).collect::<Vec<_>>(),
        [4, 5, 6, 7, 8, 9]
    );
    let at5 = |rows: &[(i64, f64)]| rows.iter().find(|r| r.0 == 5).expect("step 5").1;
    let sd = 2.0_f64.sqrt();
    assert!(close(at5(&mean), 4.0), "{mean:?}");
    assert!(close(at5(&line("lo")), 4.0 - sd));
    assert!(close(at5(&line("hi")), 4.0 + sd));
    assert_eq!(
        rec.timelines(&path("/metrics/loss/env/ppo/band/mean")),
        ["step".to_string()].into(),
        "on step alone"
    );
    // Merged into the run in the viewer: the trials' application and
    // recording.
    let trial = read(&trial_file(dir.path(), RUN_ID, "ppo", 0, "env", 0));
    assert_eq!(rec.application_id, trial.application_id);
    assert_eq!(rec.recording_id, RUN_ID);

    let props = path("/__properties/band/env/ppo");
    assert_eq!(rec.text(&props, "band_seeds").as_deref(), Some("3"));
    assert_eq!(rec.text(&props, "band_left_out").as_deref(), Some("0"));
    assert_eq!(rec.text(&props, "env_id").as_deref(), Some("env"));
    assert_eq!(
        legend(&rec, "/metrics/loss/env/ppo/band/mean"),
        ["ppo mean (3 seeds)"]
    );
    assert_eq!(legend(&rec, "/metrics/loss/env/ppo/band/lo"), ["ppo − sd"]);
    assert_eq!(legend(&rec, "/metrics/loss/env/ppo/band/hi"), ["ppo + sd"]);
    assert_eq!(rec.text(&props, "run_id").as_deref(), Some(RUN_ID));
}

/// Row 14. Generations line up as they stand; one a seed lacks is no point.
#[test]
fn a_generation_band_is_the_mean_at_each_generation() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["sphere"], 3);
    let env = (0, "sphere");
    run.trial(env, 0, &[(1, 1.0), (2, 2.0), (3, 3.0)], How::Generations);
    run.trial(env, 1, &[(1, 3.0), (3, 5.0)], How::Generations);
    run.trial(env, 2, &[(1, 5.0), (2, 4.0), (3, 7.0)], How::Generations);
    run.end();

    let rec = read(&band_file(dir.path(), 0, "sphere"));
    let entity = path("/metrics/loss/sphere/ppo/band/mean");
    let mean = rec.series(&entity, "generation");
    assert_eq!(mean.iter().map(|r| r.0).collect::<Vec<_>>(), [1, 3]);
    assert!(close(mean[0].1, 3.0) && close(mean[1].1, 5.0), "{mean:?}");
    assert_eq!(rec.timelines(&entity), ["generation".to_string()].into());
    let hi = rec.series(&path("/metrics/loss/sphere/ppo/band/hi"), "generation");
    assert!(close(hi[1].1, 5.0 + (8.0_f64 / 3.0).sqrt()), "{hi:?}");
}

/// An errored trial would cut every span to where it stopped: it is left
/// out, and the file says so.
#[test]
fn an_errored_trial_is_left_out() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["env"], 3);
    let env = (0, "env");
    run.trial(env, 0, &[(0, 1.0), (100, 1.0)], How::Episodes);
    run.trial(env, 1, &[(0, 1_000.0), (3, 1_000.0)], How::Errors);
    run.trial(env, 2, &[(0, 3.0), (100, 3.0)], How::Episodes);
    run.end();

    let rec = read(&band_file(dir.path(), 0, "env"));
    let mean = rec.series(&path("/metrics/loss/env/ppo/band/mean"), "step");
    assert_eq!(
        mean.last().map(|r| r.0),
        Some(100),
        "the errored trial's end is not the span's"
    );
    assert!(mean.iter().all(|r| close(r.1, 2.0)), "{mean:?}");
    let props = path("/__properties/band/env/ppo");
    assert_eq!(rec.text(&props, "band_seeds").as_deref(), Some("2"));
    assert_eq!(rec.text(&props, "band_left_out").as_deref(), Some("1"));
}

/// One seed, or two of which one errored, is no band and no file.
#[test]
fn fewer_than_two_good_trials_write_no_band() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["one", "two"], 2);
    run.trial((0, "one"), 0, &[(0, 1.0), (5, 2.0)], How::Episodes);
    run.trial((1, "two"), 0, &[(0, 1.0), (5, 2.0)], How::Episodes);
    run.trial((1, "two"), 1, &[(0, 1.0), (5, 2.0)], How::Errors);
    run.end();
    assert!(!band_file(dir.path(), 0, "one").exists());
    assert!(!band_file(dir.path(), 1, "two").exists());
}

/// A resumed run that recorded trials 1 and 2 of three has not the values
/// of trial 0, so that environment gets no band; another it recorded whole
/// gets its own.
#[test]
fn an_environment_not_recorded_whole_gets_no_band() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["part", "whole"], 3);
    run.checkpointed((0, "part"), 0);
    run.trial((0, "part"), 1, &[(0, 1.0), (5, 2.0)], How::Episodes);
    run.trial((0, "part"), 2, &[(0, 3.0), (5, 4.0)], How::Episodes);
    three_seeds(&mut run, (1, "whole"));
    run.end();
    assert!(!band_file(dir.path(), 0, "part").exists());
    assert!(band_file(dir.path(), 1, "whole").exists());
}

/// A frame's rows are a sample, not a curve: no band, even when every trial
/// drew frames. And the band lies inside the blueprint's views.
#[test]
fn frame_rows_have_no_band_and_the_band_is_in_the_views() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "band".to_string(),
        vec!["env".to_string()],
        2,
        None,
        RUN_ID.to_string(),
    ));
    let mut report = SuiteSummary::new("band".to_string(), 0);
    let none = std::collections::BTreeMap::new();
    for idx in 0..2 {
        let key = TrialKey {
            env_idx: 0,
            trial_idx: idx,
        };
        let info = TrialInfo::new(key, "env".to_string(), idx as u64);
        sink.on_trial_start(&info);
        for (index, step) in [0_u64, 1, 2, 3].into_iter().enumerate() {
            let frame = Frame::new(Phase::Training, 0, 0, step, Some(1.0), &none, None);
            sink.on_frame(&info, &frame);
            let loss = Metric::Scalar {
                name: "loss".to_string(),
                value: f64::from(u32::try_from(step).expect("small")),
            };
            sink.on_metrics(&info, Boundary::TrainingEpisode { index, step }, &[loss]);
        }
        let trial = TrialSummary::new(key, "env".to_string(), idx as u64);
        sink.on_trial_end(&info, &trial);
        report.trials.push(trial);
    }
    sink.on_suite_end(&report);

    let rec = read(&band_file(dir.path(), 0, "env"));
    let entities = rec.entities();
    assert!(
        entities.contains("/metrics/loss/env/ppo/band/mean"),
        "{entities:?}"
    );
    assert!(
        !entities.iter().any(|e| e.starts_with("/metrics/env/")),
        "{entities:?}"
    );
    // Two trial files, one band file, and one summary file.
    assert_eq!(trial_files(&dir.path().join(RUN_ID)).len(), 4);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
}

/// Pushes left and right in turn.
struct Alternating(u64);

impl Agent<CartPoleObservation, CartPoleAction> for Alternating {
    fn act(&mut self, _obs: &CartPoleObservation, _rng: &mut dyn Rng) -> CartPoleAction {
        self.0 += 1;
        if self.0.is_multiple_of(2) {
            CartPoleAction::Left
        } else {
            CartPoleAction::Right
        }
    }
}

/// Through the harness: three seeds of `CartPole`, trained and evaluated in
/// parallel. The band's mean of the training return lies within the seeds'
/// values, and the evaluation return has its own band after training ends.
#[test]
fn a_real_run_writes_a_band_within_its_seeds() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let suite = Suite::new("cartpole-suite").with_env("cartpole", |seed| {
        CartPole::with_config(CartPoleConfig {
            seed,
            ..CartPoleConfig::default()
        })
        .expect("valid config")
    });
    let cfg = EvaluatorConfig {
        num_episodes: 4,
        train_steps: 400,
        num_trials_per_env: 3,
        max_steps: 60,
        num_threads: Some(3),
        ..EvaluatorConfig::default()
    };
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "alt")).expect("a sink");
    let report = Evaluator::new(cfg).run_suite(&suite, |_| Alternating(0), &mut sink);
    let run_id = report.run_id.as_deref().expect("a run ID");
    let file = dir.path().join(run_id).join("alt.0-cartpole.band.rrd");
    let band = read(&file);
    let mean = band.series(
        &path("/metrics/episode_return/train/cartpole/alt/band/mean"),
        "step",
    );
    assert!(mean.len() > 10, "{mean:?}");
    let seeds: Vec<f64> = (0..3)
        .flat_map(|idx| {
            read(&trial_file(dir.path(), run_id, "alt", 0, "cartpole", idx))
                .series(
                    &path(&format!("/metrics/episode_return/train/cartpole/alt/{idx}")),
                    "step",
                )
                .into_iter()
                .map(|r| r.1)
        })
        .collect();
    let least = seeds.iter().copied().fold(f64::INFINITY, f64::min);
    let most = seeds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        mean.iter().all(|r| (least..=most).contains(&r.1)),
        "{mean:?} outside {least}..={most}"
    );
    let eval = band.series(
        &path("/metrics/episode_return/eval/cartpole/alt/band/mean"),
        "step",
    );
    assert!(
        eval.first().is_some_and(|r| r.0 >= 400),
        "evaluation starts after training: {eval:?}"
    );
    let props = path("/__properties/band/cartpole/alt");
    assert_eq!(band.text(&props, "band_seeds").as_deref(), Some("3"));
}

/// The band is computed in trial order, whatever order the trials ended
/// in: the same bit for bit.
#[test]
fn the_order_trials_end_in_moves_no_bit() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let rows = [
        vec![(0, 0.1), (7, 0.7), (13, 1.3)],
        vec![(2, 2.0), (9, -1.0), (15, 0.5)],
        vec![(1, 0.3), (6, 0.6), (14, 1.4)],
    ];
    let mut bands = Vec::new();
    for order in [[0, 1, 2], [2, 0, 1]] {
        let dir = tempfile::tempdir().expect("a directory");
        let mut run = Run::start(dir.path(), &["env"], 3);
        for idx in order {
            run.trial((0, "env"), idx, &rows[idx], How::Episodes);
        }
        run.end();
        let rec = read(&band_file(dir.path(), 0, "env"));
        let mean = rec.series(&path("/metrics/loss/env/ppo/band/hi"), "step");
        bands.push(
            mean.into_iter()
                .map(|(at, v)| (at, v.to_bits()))
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(bands[0], bands[1]);
}

/// A resumed run that re-runs one trial of an environment whose band an
/// earlier process wrote removes that band: it averaged trials that have
/// since changed.
#[test]
fn a_stale_band_is_removed_when_it_cannot_be_rewritten() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut first = Run::start(dir.path(), &["env"], 3);
    three_seeds(&mut first, (0, "env"));
    first.end();
    let file = band_file(dir.path(), 0, "env");
    assert!(file.exists());

    let mut resumed = Run::start(dir.path(), &["env"], 3);
    resumed.checkpointed((0, "env"), 0);
    resumed.checkpointed((0, "env"), 1);
    resumed.trial((0, "env"), 2, &[(0, 9.0), (5, 9.0)], How::Episodes);
    resumed.end();
    assert!(!file.exists(), "the earlier band is gone");
}

/// An environment this process ran nothing of keeps its earlier band.
#[test]
fn an_environment_not_run_again_keeps_its_band() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut first = Run::start(dir.path(), &["kept", "rerun"], 3);
    three_seeds(&mut first, (0, "kept"));
    three_seeds(&mut first, (1, "rerun"));
    first.end();

    let mut resumed = Run::start(dir.path(), &["kept", "rerun"], 3);
    for idx in 0..3 {
        resumed.checkpointed((0, "kept"), idx);
    }
    resumed.checkpointed((1, "rerun"), 0);
    resumed.checkpointed((1, "rerun"), 1);
    resumed.trial((1, "rerun"), 2, &[(0, 9.0), (5, 9.0)], How::Episodes);
    resumed.end();
    assert!(band_file(dir.path(), 0, "kept").exists());
    assert!(!band_file(dir.path(), 1, "rerun").exists());
}

/// A checkpointed trial that errored is left out, as a trial run here that
/// errored is, and does not stop the band.
#[test]
fn a_checkpointed_errored_trial_is_left_out() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["env"], 3);
    run.checkpointed_as((0, "env"), 0, true);
    run.trial((0, "env"), 1, &[(0, 1.0), (5, 1.0)], How::Episodes);
    run.trial((0, "env"), 2, &[(0, 3.0), (5, 3.0)], How::Episodes);
    run.end();
    let rec = read(&band_file(dir.path(), 0, "env"));
    let props = path("/__properties/band/env/ppo");
    assert_eq!(rec.text(&props, "band_seeds").as_deref(), Some("2"));
    assert_eq!(rec.text(&props, "band_left_out").as_deref(), Some("1"));
}

/// A trial that errored before its first episode ends with no kind of its
/// own and is written at the suite's end: it is still left out, and
/// counted.
#[test]
fn a_kindless_errored_trial_is_counted_as_left_out() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["env"], 3);
    run.trial((0, "env"), 0, &[], How::Errors);
    run.trial((0, "env"), 1, &[(0, 1.0), (5, 1.0)], How::Episodes);
    run.trial((0, "env"), 2, &[(0, 3.0), (5, 3.0)], How::Episodes);
    run.end();
    let rec = read(&band_file(dir.path(), 0, "env"));
    let props = path("/__properties/band/env/ppo");
    assert_eq!(rec.text(&props, "band_left_out").as_deref(), Some("1"));
    assert_eq!(rec.text(&props, "band_seeds").as_deref(), Some("2"));
}

/// Through the sink, a seed whose values are all `NaN` is no seed of that
/// series, and the band's legend says how many it averages.
#[test]
fn a_seed_with_no_finite_value_is_not_averaged() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["env"], 3);
    run.trial((0, "env"), 0, &[(0, 1.0), (5, 1.0)], How::Episodes);
    run.trial((0, "env"), 1, &[(0, 3.0), (5, 3.0)], How::Episodes);
    run.trial(
        (0, "env"),
        2,
        &[(0, f64::NAN), (5, f64::NAN)],
        How::Episodes,
    );
    run.end();
    let rec = read(&band_file(dir.path(), 0, "env"));
    let mean = rec.series(&path("/metrics/loss/env/ppo/band/mean"), "step");
    assert!(mean.iter().all(|r| close(r.1, 2.0)), "{mean:?}");
    assert_eq!(
        legend(&rec, "/metrics/loss/env/ppo/band/mean"),
        ["ppo mean (2 seeds)"]
    );
}

/// Two environments under one ID are `<index>-<ID>` in paths, each with a
/// band of its own; an environment the suite's list does not cover is
/// named by its trials' ID.
#[test]
fn environments_are_named_as_the_trials_name_them() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["a", "a"], 2);
    for env in [(0, "a"), (1, "a"), (2, "extra")] {
        run.trial(env, 0, &[(0, 1.0), (5, 1.0)], How::Episodes);
        run.trial(env, 1, &[(0, 3.0), (5, 3.0)], How::Episodes);
    }
    run.end();
    for (idx, name, id) in [(0, "0-a", "a"), (1, "1-a", "a"), (2, "extra", "extra")] {
        let rec = read(&band_file(dir.path(), idx, id));
        let entity = format!("/metrics/loss/{name}/ppo/band/mean");
        assert!(rec.entities().contains(&entity), "{:?}", rec.entities());
    }
}

/// A trial whose file cannot be opened has no values here: its environment
/// gets no band.
#[test]
fn a_trial_whose_file_cannot_open_stops_the_band() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut run = Run::start(dir.path(), &["env"], 3);
    // A directory where trial 1's file would go.
    std::fs::create_dir_all(trial_file(dir.path(), RUN_ID, "ppo", 0, "env", 1)).expect("a dir");
    three_seeds(&mut run, (0, "env"));
    run.end();
    assert!(!band_file(dir.path(), 0, "env").exists());
}

/// A sink handed a new run before the last one ended starts its band from
/// nothing: the abandoned run's values are not averaged in.
#[test]
fn a_new_run_forgets_an_abandoned_ones_values() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut abandoned = Run::start(dir.path(), &["env"], 3);
    for idx in 0..3 {
        abandoned.trial((0, "env"), idx, &[(0, 100.0), (20, 100.0)], How::Episodes);
    }
    let mut run = Run::on(abandoned.sink, &["env"], 3);
    run.trial((0, "env"), 0, &[(0, 1.0), (20, 1.0)], How::Episodes);
    run.trial((0, "env"), 1, &[(0, 3.0), (20, 3.0)], How::Episodes);
    run.end();
    let rec = read(&band_file(dir.path(), 0, "env"));
    let mean = rec.series(&path("/metrics/loss/env/ppo/band/mean"), "step");
    assert!(
        !mean.is_empty() && mean.iter().all(|r| close(r.1, 2.0)),
        "{mean:?}"
    );
    let props = path("/__properties/band/env/ppo");
    assert_eq!(rec.text(&props, "band_seeds").as_deref(), Some("2"));
}

/// A resumed run that re-runs every trial of an environment and finds too
/// few good ones for a band removes the earlier band too.
#[test]
fn a_stale_band_is_removed_when_no_band_is_left() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut first = Run::start(dir.path(), &["env"], 2);
    first.trial((0, "env"), 0, &[(0, 1.0), (5, 1.0)], How::Episodes);
    first.trial((0, "env"), 1, &[(0, 3.0), (5, 3.0)], How::Episodes);
    first.end();
    let file = band_file(dir.path(), 0, "env");
    assert!(file.exists());

    let mut again = Run::start(dir.path(), &["env"], 2);
    again.trial((0, "env"), 0, &[(0, 1.0), (5, 1.0)], How::Episodes);
    again.trial((0, "env"), 1, &[(0, 3.0)], How::Errors);
    again.end();
    assert!(!file.exists(), "a band of one seed is no band");
}

/// Every colour a band line entity holds, as packed RGBA.
fn band_colours(rec: &common::Recorded, entity: &str) -> Vec<u32> {
    let entity = path(entity);
    let component = rerun::SeriesLines::descriptor_colors().component;
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<u32>(component)
                .flat_map(<[_]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Two runs with different labels get label-prefixed legends and distinct
/// deterministic band hues so overlaid bands stay legible.
#[test]
fn two_labels_get_prefixed_legends_and_distinct_band_colours() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let record = |label: &str| {
        let sink = RerunSink::new(RerunConfig::new(dir.path(), label)).expect("a sink");
        let mut run = Run::on(sink, &["env"], 2);
        run.trial((0, "env"), 0, &[(0, 1.0), (5, 1.0)], How::Episodes);
        run.trial((0, "env"), 1, &[(0, 3.0), (5, 3.0)], How::Episodes);
        run.end();
        read(
            &dir.path()
                .join(RUN_ID)
                .join(format!("{label}.0-env.band.rrd")),
        )
    };

    let ppo = record("ppo");
    let sac = record("sac");
    assert_eq!(
        legend(&ppo, "/metrics/loss/env/ppo/band/mean"),
        ["ppo mean (2 seeds)"]
    );
    assert_eq!(
        legend(&sac, "/metrics/loss/env/sac/band/mean"),
        ["sac mean (2 seeds)"]
    );
    assert_eq!(legend(&sac, "/metrics/loss/env/sac/band/lo"), ["sac − sd"]);
    assert_eq!(legend(&sac, "/metrics/loss/env/sac/band/hi"), ["sac + sd"]);

    let ppo_mean = band_colours(&ppo, "/metrics/loss/env/ppo/band/mean");
    let ppo_lo = band_colours(&ppo, "/metrics/loss/env/ppo/band/lo");
    let ppo_hi = band_colours(&ppo, "/metrics/loss/env/ppo/band/hi");
    let sac_mean = band_colours(&sac, "/metrics/loss/env/sac/band/mean");
    assert_eq!((ppo_mean.len(), ppo_lo.len(), ppo_hi.len()), (1, 1, 1));
    let mean_rgba = rerun::Color::from_u32(ppo_mean[0]).to_array();
    let lo_rgba = rerun::Color::from_u32(ppo_lo[0]).to_array();
    let hi_rgba = rerun::Color::from_u32(ppo_hi[0]).to_array();
    assert_eq!(
        mean_rgba[..3],
        lo_rgba[..3],
        "mean and lo share the run label's RGB hue"
    );
    assert_eq!(
        mean_rgba[..3],
        hi_rgba[..3],
        "mean and hi share the run label's RGB hue"
    );
    assert_eq!(mean_rgba[3], 255, "mean is full opacity");
    assert_eq!(lo_rgba[3], 110, "lo bound uses reduced alpha");
    assert_eq!(hi_rgba[3], 110, "hi bound uses reduced alpha");

    let width_comp = rerun::SeriesLines::descriptor_widths().component;
    for (line, expected_width) in [("mean", 2.5_f32), ("lo", 1.0_f32), ("hi", 1.0_f32)] {
        let widths = f32_values(
            &ppo,
            &path(&format!("/metrics/loss/env/ppo/band/{line}")),
            width_comp,
        );
        assert_eq!(widths.len(), 1, "{line}: {widths:?}");
        assert!(
            (widths[0] - expected_width).abs() < 1e-6,
            "{line}: expected {expected_width}, got {}",
            widths[0]
        );
    }

    assert_eq!(sac_mean.len(), 1);
    assert_ne!(ppo_mean, sac_mean, "two labels get distinct band hues");
}
