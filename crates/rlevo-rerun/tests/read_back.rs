//! What the sink writes, read back from the files.
//!
//! Each test drives a [`RerunSink`] (by hand through the `Reporter` calls, or
//! through a real `Evaluator` run), then opens the `.rrd` files with rerun's
//! own reader and checks what is in them. Nothing here trusts what the sink
//! says it wrote.

mod common;

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rerun::external::re_log_types::{EntityPath, EntityPathPart};

use common::{path, read, read_as_written, trial_file};

use rlevo_core::environment::EpisodeStatus;
use rlevo_harness::metrics::Metric;
use rlevo_harness::report::{BenchmarkReport, EpisodeSummary, Phase, Provenance, TrialReport};
use rlevo_harness::reporter::{Boundary, Reporter};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_rerun::{RerunConfig, RerunSink};

// ── Driving the sink by hand ────────────────────────────────────────────────

const RUN_ID: &str = "00000000000000a7";

fn suite(env_ids: &[&str]) -> SuiteInfo {
    suite_of_run(RUN_ID, env_ids)
}

fn suite_of_run(run_id: &str, env_ids: &[&str]) -> SuiteInfo {
    WRITING.with_borrow_mut(|w| w.2 = run_id.to_string());
    SuiteInfo::new(
        "suite".to_string(),
        env_ids.iter().map(ToString::to_string).collect(),
        1,
        None,
        run_id.to_string(),
    )
}

fn suite_end(sink: &mut RerunSink) {
    sink.on_suite_end(&BenchmarkReport::new("suite".to_string(), 0));
}

fn errored(trial: &TrialInfo, message: &str) -> TrialReport {
    let mut report = report(trial);
    report.errored = true;
    report.error_message = Some(message.to_string());
    report
}

/// The status entry of `rec`'s trial, if it has one.
fn status(rec: &common::Recorded, entity: &str) -> Option<String> {
    let text = rerun::TextDocument::descriptor_text().component;
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == path(entity))
        .flat_map(|chunk| {
            chunk
                .iter_slices::<String>(text)
                .flatten()
                .map(|t| t.to_string())
                .collect::<Vec<_>>()
        })
        .next()
}

fn trial(env_idx: usize, trial_idx: usize, env_id: &str) -> TrialInfo {
    TrialInfo::new(
        TrialKey { env_idx, trial_idx },
        env_id.to_string(),
        1000 + trial_idx as u64,
    )
}

fn report(trial: &TrialInfo) -> TrialReport {
    let mut report = TrialReport::new(trial.key, trial.env_id.clone(), trial.trial_seed);
    report.provenance = Some(Provenance::this_build());
    report
}

thread_local! {
    /// The directory and label of the sink this test built, and the run it
    /// last started: what a trial's file is named from. Each test runs on a
    /// thread of its own.
    static WRITING: RefCell<(PathBuf, String, String)> = RefCell::default();
}

fn sink(dir: &Path, label: &str) -> RerunSink {
    WRITING.with_borrow_mut(|w| {
        w.0 = dir.to_path_buf();
        w.1 = label.replace(' ', "_");
    });
    RerunSink::new(RerunConfig::new(dir, label)).expect("the directory can be created")
}

/// The file the sink writes `trial` to, by the documented rule. The names
/// in these tests need no cleaning beyond a space.
fn file_of(trial: &TrialInfo) -> PathBuf {
    WRITING.with_borrow(|(dir, label, run_id)| {
        trial_file(
            dir,
            run_id,
            label,
            trial.key.env_idx,
            &trial.env_id.replace([' ', '/'], "_"),
            trial.key.trial_idx,
        )
    })
}

fn scalar(name: &str, value: f64) -> Metric {
    Metric::Scalar {
        name: name.to_string(),
        value,
    }
}

fn counter(name: &str, count: u64) -> Metric {
    Metric::Counter {
        name: name.to_string(),
        count,
    }
}

/// Ends `trial` and returns the path its file is, or will be, at.
fn end(sink: &mut RerunSink, trial: &TrialInfo, report: &TrialReport) -> PathBuf {
    sink.on_trial_end(trial, report);
    file_of(trial)
}

/// Three training episodes then two evaluation ones, each followed by a
/// metrics read, as an episodic trial delivers them. Lengths and returns
/// differ, so no two rows can be swapped unseen.
fn play_episodic(sink: &mut RerunSink, trial: &TrialInfo) {
    let mut step = 0_u64;
    for (index, (length, ret)) in [(5_usize, 1.5), (7, -2.0), (3, 4.25)]
        .into_iter()
        .enumerate()
    {
        step += length as u64;
        sink.on_episode(
            trial,
            &EpisodeSummary::new(
                Phase::Training,
                index,
                ret,
                length,
                EpisodeStatus::Terminated,
            ),
        );
        sink.on_metrics(
            trial,
            Boundary::TrainingEpisode { index, step },
            &[counter("rl/env_steps", step), scalar("rl/loss", ret * 10.0)],
        );
    }
    for (index, (length, ret)) in [(4_usize, 9.0), (6, 8.0)].into_iter().enumerate() {
        step += length as u64;
        sink.on_episode(
            trial,
            &EpisodeSummary::new(
                Phase::Evaluation,
                index,
                ret,
                length,
                EpisodeStatus::Truncated,
            ),
        );
        sink.on_metrics(
            trial,
            Boundary::EvaluationEpisode { index, step },
            &[counter("rl/env_steps", step)],
        );
    }
}

fn names(list: &[&str]) -> BTreeSet<String> {
    list.iter().map(ToString::to_string).collect()
}

// ── Tests ───────────────────────────────────────────────────────────────────

/// Rows 6, 7, 8 and 10: every episode's return and length, training and
/// evaluation apart, each on its episode timeline and on `step`, and on no
/// other; the agent's metrics at each read. No wall-clock timeline.
#[test]
fn an_episodic_trial_reads_back_episode_by_episode() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    let trial = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&trial);
    play_episodic(&mut sink, &trial);
    let file = end(&mut sink, &trial, &report(&trial));

    let rec = read(&file);
    assert_eq!(rec.application_id, "rlevo-episodic:cartpole");
    assert_eq!(rec.recording_id, RUN_ID);

    let train = path("/metrics/episode_return/train/cartpole/ppo/0");
    assert_eq!(
        rec.series(&train, "episode"),
        [(0, 1.5), (1, -2.0), (2, 4.25)]
    );
    assert_eq!(
        rec.series(&train, "step"),
        [(5, 1.5), (12, -2.0), (15, 4.25)]
    );
    assert_eq!(rec.timelines(&train), names(&["episode", "step"]));

    let eval = path("/metrics/episode_return/eval/cartpole/ppo/0");
    assert_eq!(rec.series(&eval, "eval_episode"), [(0, 9.0), (1, 8.0)]);
    assert_eq!(rec.series(&eval, "step"), [(19, 9.0), (25, 8.0)]);
    assert_eq!(rec.timelines(&eval), names(&["eval_episode", "step"]));

    let length = path("/metrics/episode_length/train/cartpole/ppo/0");
    assert_eq!(
        rec.series(&length, "episode"),
        [(0, 5.0), (1, 7.0), (2, 3.0)]
    );
    let length = path("/metrics/episode_length/eval/cartpole/ppo/0");
    assert_eq!(rec.series(&length, "step"), [(19, 4.0), (25, 6.0)]);

    // The counter is read in both phases; the loss only while training.
    let steps = path("/metrics/rl/env_steps/cartpole/ppo/0");
    assert_eq!(
        rec.series(&steps, "episode"),
        [(0, 5.0), (1, 12.0), (2, 15.0)]
    );
    assert_eq!(rec.series(&steps, "eval_episode"), [(0, 19.0), (1, 25.0)]);
    assert_eq!(
        rec.series(&steps, "step"),
        [(5, 5.0), (12, 12.0), (15, 15.0), (19, 19.0), (25, 25.0)]
    );
    let loss = path("/metrics/rl/loss/cartpole/ppo/0");
    assert_eq!(
        rec.series(&loss, "step"),
        [(5, 15.0), (12, -20.0), (15, 42.5)]
    );
    assert_eq!(rec.timelines(&loss), names(&["episode", "step"]));

    assert!(
        rec.entities().iter().all(|e| !e.starts_with("/status")),
        "a trial that did not error has no status entry: {:?}",
        rec.entities()
    );
}

/// Rows 1 and 2: the trial's identity, task and build, as properties under
/// the trial's own name, and the rerun version that wrote the file.
///
/// Uses a synthetic [`Provenance`] distinct from [`Provenance::this_build`]
/// so a sink that logs its own build instead of the report's fails, and
/// includes a training episode in `report.episodes` beside two evaluation
/// ones so `eval_episodes` is checked against the phase filter.
#[test]
fn a_trials_properties_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    let trial = trial(1, 2, "cartpole");
    sink.on_suite_start(&suite(&["other", "cartpole"]));
    sink.on_trial_start(&trial);
    play_episodic(&mut sink, &trial);
    let mut report = report(&trial);
    report.task_hash = Some("fnv1a64-canon-v1:0123".to_string());
    let mut synthetic = Provenance::this_build();
    synthetic.rlevo_version = "9.9.9-synthetic".to_string();
    synthetic.git_commit = Some("deadbeef00000000000000000000000000000001".to_string());
    synthetic.git_dirty = Some(false);
    synthetic.rustc_version = Some("rustc 1.99.0-synthetic".to_string());
    synthetic.platform = "synthetic-arch".to_string();
    report.provenance = Some(synthetic);
    report.episodes = vec![
        EpisodeSummary::new(Phase::Training, 0, 0.5, 1, EpisodeStatus::Terminated),
        EpisodeSummary::new(Phase::Evaluation, 0, 1.0, 1, EpisodeStatus::Terminated),
        EpisodeSummary::new(Phase::Evaluation, 1, 2.0, 2, EpisodeStatus::Truncated),
    ];
    let file = end(&mut sink, &trial, &report);

    let rec = read(&file);
    let props = path("/__properties/trial/cartpole/ppo/2");
    let get = |name: &'static str| rec.text(&props, name);
    assert_eq!(get("env_id").as_deref(), Some("cartpole"));
    assert_eq!(get("env_idx").as_deref(), Some("1"));
    assert_eq!(get("trial_idx").as_deref(), Some("2"));
    assert_eq!(get("seed").as_deref(), Some("1002"));
    assert_eq!(get("run_label").as_deref(), Some("ppo"));
    assert_eq!(get("run_id").as_deref(), Some(RUN_ID));
    assert_eq!(get("task_hash").as_deref(), Some("fnv1a64-canon-v1:0123"));
    assert_eq!(get("errored").as_deref(), Some("false"));
    assert_eq!(get("eval_episodes").as_deref(), Some("2"));
    assert_eq!(get("rlevo_version").as_deref(), Some("9.9.9-synthetic"));
    assert_eq!(get("platform").as_deref(), Some("synthetic-arch"));
    assert_eq!(
        get("git_commit").as_deref(),
        Some("deadbeef00000000000000000000000000000001")
    );
    assert_eq!(get("git_dirty").as_deref(), Some("false"));
    assert_eq!(
        get("rustc_version").as_deref(),
        Some("rustc 1.99.0-synthetic")
    );
    let sdk = get("rerun_version").expect("the file names the rerun that wrote it");
    assert!(
        sdk.starts_with("0.") && sdk.split('.').count() == 3,
        "the SDK version is a release number: {sdk}"
    );
    assert_eq!(
        file.file_name().and_then(|n| n.to_str()),
        Some("ppo.1-cartpole.2.rrd")
    );
}

/// Rows 11 and 12: a generation trial's metrics, one row per generation, on
/// `generation` alone, under the generation application ID.
#[test]
fn a_generation_trial_reads_back_generation_by_generation() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "cmaes");
    let trial = trial(0, 0, "sphere");
    sink.on_suite_start(&suite(&["sphere"]));
    sink.on_trial_start(&trial);
    for (generation, best) in [(1_usize, 10.0), (2, 5.0), (3, 2.5), (4, 1.25)] {
        sink.on_metrics(
            &trial,
            Boundary::Generation { generation },
            &[
                scalar("ea/best_fitness", best),
                scalar("coea/best_fitness_a", -best),
            ],
        );
    }
    let file = end(&mut sink, &trial, &report(&trial));

    let rec = read(&file);
    assert_eq!(rec.application_id, "rlevo-generation:sphere");
    assert_eq!(rec.recording_id, RUN_ID);
    let best = path("/metrics/ea/best_fitness/sphere/cmaes/0");
    assert_eq!(
        rec.series(&best, "generation"),
        [(1, 10.0), (2, 5.0), (3, 2.5), (4, 1.25)]
    );
    assert_eq!(rec.timelines(&best), names(&["generation"]));
    let coea = path("/metrics/coea/best_fitness_a/sphere/cmaes/0");
    assert_eq!(rec.series(&coea, "generation").len(), 4);
}

/// Row 4: a trial that errored before its first episode still has a file,
/// with a status entry carrying the error and its properties.
#[test]
fn an_errored_trial_has_a_status_entry() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    let trial = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&trial);
    let report = errored(&trial, "reset failed: no such device");
    let file = end(&mut sink, &trial, &report);
    suite_end(&mut sink);

    let rec = read(&file);
    assert_eq!(
        status(&rec, "/status/cartpole/ppo/0").as_deref(),
        Some("errored: reset failed: no such device")
    );
    let props = path("/__properties/trial/cartpole/ppo/0");
    assert_eq!(rec.text(&props, "errored").as_deref(), Some("true"));
}

/// A trial that errors before its first generation says nothing of its
/// kind, and may end before any sibling has said. Its file waits for the
/// suite's end and is filed with the run: under the application ID its
/// siblings have, which with the recording ID is what makes one recording.
/// Opened at once as an episodic trial, it would sit outside the run.
#[test]
fn a_trial_that_errors_before_any_boundary_is_filed_with_its_run() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ga");
    let (early, late) = (trial(0, 0, "sphere"), trial(0, 1, "sphere"));
    sink.on_suite_start(&suite(&["sphere"]));
    sink.on_trial_start(&early);
    sink.on_trial_start(&late);

    // The first trial errors and ends before the second reaches a generation.
    let early_file = end(&mut sink, &early, &errored(&early, "bad genome"));
    assert!(
        !early_file.exists(),
        "nothing says yet what kind of run this is"
    );
    assert_eq!(sink.files(), Vec::<PathBuf>::new());

    for generation in 1..=2_usize {
        sink.on_metrics(
            &late,
            Boundary::Generation { generation },
            &[scalar("ea/best_fitness", 1.0)],
        );
    }
    let late_file = end(&mut sink, &late, &report(&late));
    suite_end(&mut sink);
    assert_eq!(sink.files(), [late_file.clone(), early_file.clone()]);

    let (early_rec, late_rec) = (read(&early_file), read(&late_file));
    assert_eq!(late_rec.application_id, "rlevo-generation:sphere");
    assert_eq!(early_rec.application_id, late_rec.application_id);
    assert_eq!(early_rec.recording_id, late_rec.recording_id);
    assert_eq!(
        status(&early_rec, "/status/sphere/ga/0").as_deref(),
        Some("errored: bad genome")
    );
}

/// A sink handed to a second run starts afresh: the second run's files are
/// its own, and the first run's kind does not decide how a trial of the
/// second is filed.
#[test]
fn what_a_sink_knows_of_one_run_does_not_reach_the_next() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "x");

    // A generation run.
    let first = trial(0, 0, "sphere");
    sink.on_suite_start(&suite_of_run("00000000000000a1", &["sphere"]));
    sink.on_trial_start(&first);
    sink.on_metrics(
        &first,
        Boundary::Generation { generation: 1 },
        &[scalar("ea/best_fitness", 1.0)],
    );
    let first_file = end(&mut sink, &first, &report(&first));
    suite_end(&mut sink);
    assert_eq!(sink.files(), std::slice::from_ref(&first_file));

    // Then a run whose only trial errors at once.
    let second = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite_of_run("00000000000000a2", &["cartpole"]));
    assert_eq!(sink.files(), Vec::<PathBuf>::new());
    sink.on_trial_start(&second);
    let file = end(&mut sink, &second, &errored(&second, "reset failed"));
    suite_end(&mut sink);

    assert_eq!(sink.files(), std::slice::from_ref(&file));
    // Each run has a directory of its own, so the second, of the same label,
    // environment index and trial, did not write over the first.
    assert_ne!(file.parent(), first_file.parent());
    assert_eq!(read(&first_file).recording_id, "00000000000000a1");
    let rec = read(&file);
    assert_eq!(rec.recording_id, "00000000000000a2");
    assert_eq!(
        rec.application_id, "rlevo-episodic:cartpole",
        "no trial of this run said its kind, so the earlier run's does not stand in"
    );
}

/// An environment or a run named with free text: the name is one path part,
/// whatever it contains, and the file name is safe.
#[test]
fn free_text_names_are_escaped_in_paths_and_cleaned_in_file_names() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "my run");
    let trial = trial(0, 3, "Cart Pole/v1");
    sink.on_suite_start(&suite(&["Cart Pole/v1"]));
    sink.on_trial_start(&trial);
    sink.on_episode(
        &trial,
        &EpisodeSummary::new(Phase::Evaluation, 0, 2.0, 1, EpisodeStatus::Terminated),
    );
    sink.on_metrics(
        &trial,
        Boundary::EvaluationEpisode { index: 0, step: 1 },
        &[],
    );
    let file = end(&mut sink, &trial, &report(&trial));

    assert_eq!(
        file.file_name().and_then(|n| n.to_str()),
        Some("my_run.0-Cart_Pole_v1.3.rrd")
    );
    let rec = read(&file);
    let entity = EntityPath::new(
        [
            "metrics",
            "episode_return",
            "eval",
            "Cart Pole/v1",
            "my run",
            "3",
        ]
        .into_iter()
        .map(EntityPathPart::new)
        .collect(),
    );
    assert_eq!(rec.series(&entity, "eval_episode"), [(0, 2.0)]);
}

/// A histogram holds every sample since the trial began, so it is not
/// logged at each read; the metrics beside it are.
#[test]
fn a_histogram_is_left_out_and_its_neighbours_are_kept() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    let trial = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&trial);
    sink.on_metrics(
        &trial,
        Boundary::TrainingEpisode { index: 0, step: 3 },
        &[
            Metric::Histogram {
                name: "rl/td_errors".to_string(),
                values: vec![1.0, 2.0],
            },
            scalar("rl/loss", 0.5),
        ],
    );
    let file = end(&mut sink, &trial, &report(&trial));

    let rec = read(&file);
    assert_eq!(
        rec.series(&path("/metrics/rl/loss/cartpole/ppo/0"), "step"),
        [(3, 0.5)]
    );
    assert!(
        rec.entities().iter().all(|e| !e.contains("td_errors")),
        "{:?}",
        rec.entities()
    );
}

/// Two trials open at once, their calls interleaved as parallel trials'
/// are: each file holds its own trial's rows only, and both share the run's
/// recording ID.
#[test]
fn interleaved_trials_keep_their_rows_apart() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    let (a, b) = (trial(0, 0, "cartpole"), trial(0, 1, "cartpole"));
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&a);
    sink.on_trial_start(&b);
    for (index, ret) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        for (trial, sign) in [(&a, 1.0), (&b, -1.0)] {
            sink.on_episode(
                trial,
                &EpisodeSummary::new(
                    Phase::Evaluation,
                    index,
                    sign * ret,
                    2,
                    EpisodeStatus::Terminated,
                ),
            );
        }
    }
    // No metrics read followed these episodes (as with a sink that wants
    // none), so each is logged without a step when the next arrives, and
    // the last when its trial ends.
    let file_a = end(&mut sink, &a, &report(&a));
    let file_b = end(&mut sink, &b, &report(&b));
    assert_ne!(file_a, file_b);
    assert_eq!(sink.files(), [file_a.clone(), file_b.clone()]);

    let (rec_a, rec_b) = (read(&file_a), read(&file_b));
    assert_eq!(rec_a.recording_id, rec_b.recording_id);
    let of = |idx: usize| path(&format!("/metrics/episode_return/eval/cartpole/ppo/{idx}"));
    assert_eq!(
        rec_a.series(&of(0), "eval_episode"),
        [(0, 1.0), (1, 2.0), (2, 3.0)]
    );
    assert_eq!(
        rec_b.series(&of(1), "eval_episode"),
        [(0, -1.0), (1, -2.0), (2, -3.0)]
    );
    assert_eq!(rec_a.series(&of(1), "eval_episode"), []);
    assert_eq!(rec_b.series(&of(0), "eval_episode"), []);
    assert_eq!(rec_a.timelines(&of(0)), names(&["eval_episode"]));
}

/// Rows logged a while apart are still written together. rerun's default
/// writes every 200 ms, which made nearly every row a chunk of its own and a
/// trial's file many times the size of its data.
#[test]
fn rows_logged_a_while_apart_share_a_chunk() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    let trial = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&trial);
    for (index, step) in [(0_usize, 3_u64), (1, 6), (2, 9)] {
        sink.on_metrics(
            &trial,
            Boundary::TrainingEpisode { index, step },
            &[scalar("rl/loss", 1.0)],
        );
        // Longer than rerun's default interval between writes.
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
    let file = end(&mut sink, &trial, &report(&trial));

    let rec = read_as_written(&file);
    let loss = path("/metrics/rl/loss/cartpole/ppo/0");
    assert_eq!(rec.series(&loss, "step").len(), 3);
    assert_eq!(rec.chunks(&loss), 1);
}

/// The instructions name the directory, the version that wrote the files,
/// and a viewer bound to this machine; there are none before a trial ends.
#[test]
fn viewer_instructions_name_the_version_and_bind_locally() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    assert_eq!(sink.viewer_instructions(), None);
    let trial = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&trial);
    let file = end(&mut sink, &trial, &report(&trial));
    suite_end(&mut sink);
    let sdk = read(&file)
        .text(&path("/__properties/trial/cartpole/ppo/0"), "rerun_version")
        .expect("the file names the rerun that wrote it");

    let how = sink.viewer_instructions().expect("a trial has ended");
    assert!(
        how.contains(&format!("cargo binstall rerun-cli@{sdk}")),
        "{how}"
    );
    assert!(
        how.contains(&format!(
            "cargo install rerun-cli --version ={sdk} --locked"
        )),
        "{how}"
    );
    // A directory whose name needs no quoting is given as it is.
    assert!(
        how.ends_with(&format!(
            "rerun --bind 127.0.0.1 {}/*.rrd",
            dir.path().join(RUN_ID).display()
        )),
        "the instructions open the run's own directory: {how}"
    );
}

/// A suite may have one environment ID more than once (one environment at
/// two configurations). Each of those is named with its index in paths, so
/// the two do not log to one entity or share a trial's properties; an ID the
/// suite has once stays as it is.
#[test]
fn environments_under_one_id_have_paths_of_their_own() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(&["cartpole", "pendulum", "cartpole"]));
    let trials = [
        trial(0, 0, "cartpole"),
        trial(1, 0, "pendulum"),
        trial(2, 0, "cartpole"),
    ];
    let mut files = Vec::new();
    for (trial, value) in trials.iter().zip([1.0, 2.0, 3.0]) {
        sink.on_trial_start(trial);
        sink.on_metrics(
            trial,
            Boundary::TrainingEpisode { index: 0, step: 1 },
            &[scalar("rl/loss", value)],
        );
        files.push(end(&mut sink, trial, &report(trial)));
    }

    let loss = |env: &str| path(&format!("/metrics/rl/loss/{env}/ppo/0"));
    let seed = |file: &Path, env: &str| {
        read(file).text(
            &path(&format!("/__properties/trial/{env}/ppo/0")),
            "env_idx",
        )
    };
    for (file, env, value, idx) in [
        (&files[0], "0-cartpole", 1.0, "0"),
        (&files[1], "pendulum", 2.0, "1"),
        (&files[2], "2-cartpole", 3.0, "2"),
    ] {
        let rec = read(file);
        assert_eq!(rec.series(&loss(env), "step"), [(1, value)], "{env}");
        assert_eq!(seed(file, env).as_deref(), Some(idx), "{env}");
        assert_eq!(rec.series(&loss("cartpole"), "step"), [], "{env}");
    }
}

/// Once one trial of a run has shown its kind, a trial that ends before its
/// own first episode is written as it ends, not held for the suite's end: a
/// run that is killed later still has the errored trial's file.
#[test]
fn a_trial_that_errors_after_a_sibling_has_played_is_written_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(&["cartpole"]));
    let (played, failed) = (trial(0, 0, "cartpole"), trial(0, 1, "cartpole"));
    sink.on_trial_start(&played);
    sink.on_trial_start(&failed);
    sink.on_metrics(
        &played,
        Boundary::TrainingEpisode { index: 0, step: 1 },
        &[scalar("rl/loss", 1.0)],
    );

    let file = end(&mut sink, &failed, &errored(&failed, "reset failed"));

    // No suite end, and the sibling is still running.
    assert_eq!(sink.files(), std::slice::from_ref(&file));
    let rec = read(&file);
    assert_eq!(rec.application_id, "rlevo-episodic:cartpole");
    assert_eq!(
        status(&rec, "/status/cartpole/ppo/1").as_deref(),
        Some("errored: reset failed")
    );
}

/// The command that opens a run is one a shell reads as written: a
/// directory with a space in its name is quoted, and a run with no label
/// still has files a `*.rrd` matches.
#[test]
fn the_open_command_survives_a_space_and_an_empty_label() {
    let parent = tempfile::tempdir().unwrap();
    let dir = parent.path().join("my runs");
    let mut sink = RerunSink::new(RerunConfig::new(&dir, "")).expect("a sink");
    let trial = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&trial);
    sink.on_trial_end(&trial, &report(&trial));
    suite_end(&mut sink);

    let run_dir = dir.join(RUN_ID);
    assert_eq!(sink.files(), [run_dir.join("_.0-cartpole.0.rrd")]);
    let how = sink.viewer_instructions().expect("a trial has ended");
    assert!(
        how.ends_with(&format!(
            "rerun --bind 127.0.0.1 '{}'/*.rrd",
            run_dir.display()
        )),
        "{how}"
    );
    assert!(how.starts_with("wrote 1 recordings to "), "{how}");
}

/// Row 18: a 50,000-episode series stays compact on disk, preserves a sparse
/// spike, and carries `AggregationPolicy::MinMax` so the viewer does not
/// average the spike away when zoomed out.
#[test]
fn a_fifty_thousand_episode_series_is_compact_and_min_max() {
    const EPISODES: usize = 50_000;
    const SPIKE_IDX: usize = 25_000;

    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    let trial = trial(0, 0, "cartpole");
    sink.on_suite_start(&suite(&["cartpole"]));
    sink.on_trial_start(&trial);
    for index in 0..EPISODES {
        let step = (index as u64) + 1;
        let ret = if index == SPIKE_IDX { 100.0 } else { 1.0 };
        sink.on_episode(
            &trial,
            &EpisodeSummary::new(Phase::Training, index, ret, 1, EpisodeStatus::Terminated),
        );
        sink.on_metrics(&trial, Boundary::TrainingEpisode { index, step }, &[]);
    }
    let file = end(&mut sink, &trial, &report(&trial));
    suite_end(&mut sink);

    let size_bytes = std::fs::metadata(&file).expect("written file").len();
    assert!(
        size_bytes < 5 * 1024 * 1024,
        "50,000 episodes should stay compact: {size_bytes} bytes"
    );

    let rec = read_as_written(&file);
    let entity = path("/metrics/episode_return/train/cartpole/ppo/0");
    let rows = rec.series(&entity, "step");
    assert_eq!(rows.len(), EPISODES);
    assert_eq!(
        rows[SPIKE_IDX],
        (i64::try_from(SPIKE_IDX).unwrap() + 1, 100.0)
    );
    assert!(
        rec.chunks(&entity) < 64,
        "batched into few chunks: {}",
        rec.chunks(&entity)
    );

    let policy = rerun::SeriesLines::descriptor_aggregation_policy().component;
    let policies: Vec<u8> = rec
        .store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity && chunk.is_static())
        .flat_map(|chunk| {
            chunk
                .iter_slices::<u8>(policy)
                .flat_map(<[u8]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        policies,
        [rerun::components::AggregationPolicy::MinMax as u8]
    );
}
