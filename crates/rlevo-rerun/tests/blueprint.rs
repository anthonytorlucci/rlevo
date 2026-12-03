//! The run's blueprint, read back from its file.
//!
//! Each test drives a [`RerunSink`] by hand through the `Reporter` calls,
//! then opens the `.rbl` with rerun's own reader and holds it to the trial
//! files beside it. The file's path comes from the documented rule; nothing
//! hands it over.

mod common;

use std::path::{Path, PathBuf};

use rerun::external::re_log_types::{EntityPath, EntityPathPart};

use common::{
    Layout, assert_views_match_data, blueprint_file, metric_parents, read, read_blueprint,
};

use rlevo_core::environment::EpisodeStatus;
use rlevo_harness::metrics::Metric;
use rlevo_harness::report::{BenchmarkReport, EpisodeSummary, Phase, TrialReport};
use rlevo_harness::reporter::{Boundary, Reporter};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_rerun::{RerunConfig, RerunSink};

// ── Driving the sink by hand ────────────────────────────────────────────────

const RUN_ID: &str = "00000000000000b1";

fn suite(run_id: &str, env_ids: &[&str]) -> SuiteInfo {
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

fn trial(env_idx: usize, trial_idx: usize, env_id: &str) -> TrialInfo {
    TrialInfo::new(
        TrialKey { env_idx, trial_idx },
        env_id.to_string(),
        1000 + trial_idx as u64,
    )
}

fn report(trial: &TrialInfo) -> TrialReport {
    TrialReport::new(trial.key, trial.env_id.clone(), trial.trial_seed)
}

fn sink(dir: &Path, label: &str) -> RerunSink {
    RerunSink::new(RerunConfig::new(dir, label)).expect("the directory can be created")
}

fn scalar(name: &str, value: f64) -> Metric {
    Metric::Scalar {
        name: name.to_string(),
        value,
    }
}

/// Two training episodes then one evaluation episode, each followed by a
/// metrics read: both phases of episode return and length, a metric read in
/// both phases, and one read only while training.
fn play_episodic(sink: &mut RerunSink, trial: &TrialInfo) {
    let mut step = 0_u64;
    for index in 0..2_usize {
        step += 5;
        sink.on_episode(
            trial,
            &EpisodeSummary::new(Phase::Training, index, 1.0, 5, EpisodeStatus::Terminated),
        );
        sink.on_metrics(
            trial,
            Boundary::TrainingEpisode { index, step },
            &[scalar("rl/env_steps", 1.0), scalar("rl/loss", 0.5)],
        );
    }
    step += 4;
    sink.on_episode(
        trial,
        &EpisodeSummary::new(Phase::Evaluation, 0, 2.0, 4, EpisodeStatus::Truncated),
    );
    sink.on_metrics(
        trial,
        Boundary::EvaluationEpisode { index: 0, step },
        &[scalar("rl/env_steps", 2.0)],
    );
}

/// Run `run_id` through `sink`: a suite of `env_ids` with `trials` trials
/// each, every one played and ended, then the suite's end.
fn record_episodic(sink: &mut RerunSink, run_id: &str, env_ids: &[&str], trials: usize) {
    sink.on_suite_start(&suite(run_id, env_ids));
    for (env_idx, env_id) in env_ids.iter().enumerate() {
        for trial_idx in 0..trials {
            let trial = trial(env_idx, trial_idx, env_id);
            sink.on_trial_start(&trial);
            play_episodic(sink, &trial);
            sink.on_trial_end(&trial, &report(&trial));
        }
    }
    suite_end(sink);
}

/// [`record_episodic`] with a new sink, under [`RUN_ID`]. Returns the run's
/// directory.
fn run_episodic(dir: &Path, label: &str, env_ids: &[&str], trials: usize) -> PathBuf {
    let mut sink = sink(dir, label);
    record_episodic(&mut sink, RUN_ID, env_ids, trials);
    dir.join(RUN_ID)
}

/// Run `run_id` through `sink` with one trial that ends before any episode:
/// its file is written, and nothing says the run's kind.
fn record_kindless(sink: &mut RerunSink, run_id: &str) {
    sink.on_suite_start(&suite(run_id, &["cartpole"]));
    let trial = trial(0, 0, "cartpole");
    sink.on_trial_start(&trial);
    sink.on_trial_end(&trial, &report(&trial));
    suite_end(sink);
}

/// The command on the "open the run" line of `sink`'s instructions, the
/// line's label and padding left out.
fn open_command(sink: &RerunSink) -> String {
    let how = sink.viewer_instructions().expect("a trial has ended");
    let line = how.lines().last().expect("the instructions have lines");
    line.strip_prefix("open the run:")
        .unwrap_or_else(|| panic!("the last line opens the run: {how}"))
        .trim_start()
        .to_string()
}

fn parts(parts: &[&str]) -> EntityPath {
    EntityPath::new(parts.iter().copied().map(EntityPathPart::new).collect())
}

/// The grids under the root, in order: the root's children when it is tabs.
fn grids(layout: &Layout) -> Vec<&common::Container> {
    let root = layout.root();
    assert_eq!(root.kind, "Tabs", "{layout:#?}");
    root.contents.iter().map(|c| layout.container(c)).collect()
}

// ── Tests ───────────────────────────────────────────────────────────────────

/// Rules 1 and 2: every metric entity of every trial file is under exactly
/// one view, and every view shows something.
#[test]
fn every_recorded_metric_has_one_view_and_no_view_is_empty() {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = run_episodic(dir.path(), "ppo", &["cartpole", "pendulum"], 3);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    assert_views_match_data(&layout, &run_dir);
    // Six metrics, two environments.
    assert_eq!(layout.views.len(), 12, "{layout:#?}");
    // Three trials under each view, and the band's three lines.
    let parents = metric_parents(&run_dir);
    for view in &layout.views {
        let (band, trials): (Vec<_>, Vec<_>) = parents
            .iter()
            .filter(|(_, p)| *p == view.origin)
            .partition(|(e, _)| e.to_string().contains("/band/"));
        assert_eq!((trials.len(), band.len()), (3, 3), "{view:?}");
    }
}

/// Rule 3: episode return logged in both phases has a view per phase, each
/// rooted where that phase's values are.
#[test]
fn a_phase_has_its_own_view() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let train = layout.titled("episode_return (train)");
    let eval = layout.titled("episode_return (eval)");
    assert_eq!((train.len(), eval.len()), (1, 1), "{layout:#?}");
    assert_ne!(train[0].origin, eval[0].origin);
    assert_eq!(
        train[0].origin,
        parts(&["metrics", "episode_return", "train", "cartpole"]).to_string()
    );
    assert_eq!(
        eval[0].origin,
        parts(&["metrics", "episode_return", "eval", "cartpole"]).to_string()
    );
    assert!(layout.titled("episode_return").is_empty());
}

/// Within an environment, episode return and length come first, training
/// before evaluation, then the rest by name.
#[test]
fn a_grid_shows_episodes_first_then_the_rest_by_name() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let titles: Vec<&str> = layout
        .root()
        .contents
        .iter()
        .map(|view| layout.view(view).title.as_str())
        .collect();
    assert_eq!(
        titles,
        [
            "episode_return (train)",
            "episode_return (eval)",
            "episode_length (train)",
            "episode_length (eval)",
            "rl/env_steps",
            "rl/loss",
        ]
    );
}

/// Rule 5, two environments: a tab each, a grid named for its environment,
/// holding that environment's views.
#[test]
fn two_environments_are_two_named_grids_under_tabs() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole", "pendulum"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let grids = grids(&layout);
    let names: Vec<_> = grids.iter().map(|g| g.name.as_deref()).collect();
    assert_eq!(names, [Some("cartpole"), Some("pendulum")]);
    for grid in &grids {
        assert_eq!(grid.kind, "Grid");
        let env = grid.name.as_deref().unwrap();
        assert_eq!(grid.contents.len(), 6);
        for view in &grid.contents {
            let origin = &layout.view(view).origin;
            assert!(origin.ends_with(&format!("/{env}")), "{env}: {origin}");
        }
    }
    assert_eq!(layout.containers.len(), 3, "{layout:#?}");
}

/// Rule 5, one environment: its grid is the root, and there are no tabs.
#[test]
fn one_environment_is_a_grid_at_the_root() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 2);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let root = layout.root();
    assert_eq!(root.kind, "Grid");
    assert_eq!(root.name.as_deref(), Some("cartpole"));
    assert_eq!(root.contents.len(), 6);
    assert!(
        layout.containers.iter().all(|c| c.kind != "Tabs"),
        "{layout:#?}"
    );
    assert_eq!(layout.containers.len(), 1);
}

/// Rule 6: a suite that has one ID twice names those environments with
/// their indices, and so do their grids and views.
#[test]
fn a_repeated_id_keeps_its_views_apart() {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = run_episodic(dir.path(), "ppo", &["cartpole", "pendulum", "cartpole"], 2);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let names: Vec<_> = grids(&layout).iter().map(|g| g.name.clone()).collect();
    assert_eq!(
        names,
        [
            Some("0-cartpole".to_string()),
            Some("pendulum".to_string()),
            Some("2-cartpole".to_string())
        ]
    );
    assert_views_match_data(&layout, &run_dir);
}

/// Rule 7, an episodic run: the `step` timeline, the episodic application.
#[test]
fn an_episodic_run_opens_on_step() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    assert_eq!(layout.timeline.as_deref(), Some("step"));
    assert_eq!(layout.application_id, "rlevo-episodic:cartpole");
}

/// Rule 7, a generation run: the `generation` timeline, the generation
/// application, and the trials' application ID is the blueprint's.
#[test]
fn a_generation_run_opens_on_generation() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "cmaes");
    sink.on_suite_start(&suite(RUN_ID, &["sphere"]));
    for trial_idx in 0..2 {
        let trial = trial(0, trial_idx, "sphere");
        sink.on_trial_start(&trial);
        for generation in 1..=3_usize {
            sink.on_metrics(
                &trial,
                Boundary::Generation { generation },
                &[scalar("ea/best_fitness", 1.0)],
            );
        }
        sink.on_trial_end(&trial, &report(&trial));
    }
    suite_end(&mut sink);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "cmaes"));

    assert_eq!(layout.timeline.as_deref(), Some("generation"));
    assert_eq!(layout.application_id, "rlevo-generation:sphere");
    assert_eq!(read(&sink.files()[0]).application_id, layout.application_id);
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
    assert_eq!(layout.titled("ea/best_fitness").len(), 1);
}

/// Rule 8: a label and an environment ID with a space and a `/` are one
/// path part each in a view's origin, as in the trials' paths, and the
/// file's name is cleaned.
#[test]
fn free_text_is_escaped_once() {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = run_episodic(dir.path(), "my run/a", &["Cart Pole/v1", "b"], 1);
    let file = blueprint_file(dir.path(), RUN_ID, "my_run_a");
    assert!(file.exists(), "{}", file.display());
    let layout = read_blueprint(&file);

    assert_views_match_data(&layout, &run_dir);
    let loss = layout
        .views
        .iter()
        .find(|v| v.title == "rl/loss" && v.origin.contains("Cart"))
        .expect("a loss view for the free-text environment");
    assert_eq!(
        loss.origin,
        parts(&["metrics", "rl", "loss", "Cart Pole/v1"]).to_string()
    );
    let names: Vec<_> = grids(&layout).iter().map(|g| g.name.clone()).collect();
    assert_eq!(
        names,
        [Some("Cart Pole/v1".to_string()), Some("b".to_string())]
    );
}

/// Rule 9: a run whose only trial ended before any episode says nothing of
/// its kind, so its trial is written and no blueprint is.
#[test]
fn a_run_with_no_kind_has_no_blueprint() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(RUN_ID, &["cartpole"]));
    let trial = trial(0, 0, "cartpole");
    sink.on_trial_start(&trial);
    sink.on_trial_end(&trial, &report(&trial));
    suite_end(&mut sink);

    assert_eq!(sink.files().len(), 1, "the trial is written");
    assert!(sink.files()[0].exists());
    assert!(!blueprint_file(dir.path(), RUN_ID, "ppo").exists());
}

/// Rule 9: a run whose trials logged no metric has a kind and nothing to
/// lay out. A blueprint of empty grids would replace the viewer's own
/// layout with less, so none is written.
#[test]
fn a_run_that_logged_no_metric_has_no_blueprint() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ga");
    sink.on_suite_start(&suite(RUN_ID, &["sphere"]));
    let trial = trial(0, 0, "sphere");
    sink.on_trial_start(&trial);
    // A generation boundary, so the run has a kind, with nothing read.
    sink.on_metrics(&trial, Boundary::Generation { generation: 1 }, &[]);
    sink.on_trial_end(&trial, &report(&trial));
    suite_end(&mut sink);

    assert_eq!(sink.files().len(), 1, "the trial is written");
    assert_eq!(
        read(&sink.files()[0]).application_id,
        "rlevo-generation:sphere"
    );
    assert!(!blueprint_file(dir.path(), RUN_ID, "ga").exists());
}

/// Rule 9: a second run through the same sink that writes no trial writes
/// no blueprint, whether it is a run of its own or the first run resumed,
/// and the first run's blueprint is left as it was.
#[test]
fn a_run_that_writes_no_trial_writes_no_blueprint() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(RUN_ID, &["cartpole"]));
    let first = trial(0, 0, "cartpole");
    sink.on_trial_start(&first);
    play_episodic(&mut sink, &first);
    sink.on_trial_end(&first, &report(&first));
    suite_end(&mut sink);
    let first_file = blueprint_file(dir.path(), RUN_ID, "ppo");
    let bytes = std::fs::read(&first_file).expect("the first run's blueprint");

    // Each run reaches an episode, so its kind is known, and ends with its
    // trial still open: nothing of it is written.
    for run_id in ["00000000000000b2", RUN_ID] {
        sink.on_suite_start(&suite(run_id, &["cartpole"]));
        let trial = trial(0, 1, "cartpole");
        sink.on_trial_start(&trial);
        play_episodic(&mut sink, &trial);
        suite_end(&mut sink);
        assert!(sink.files().is_empty(), "{run_id}");
        if run_id != RUN_ID {
            assert!(!blueprint_file(dir.path(), run_id, "ppo").exists());
        }
        assert_eq!(
            std::fs::read(&first_file).expect("the first run's blueprint"),
            bytes,
            "{run_id}"
        );
    }
}

/// Rule 10: after a run that wrote a blueprint, the open command pipes the
/// trial files and then the blueprint, at the path the documented rule
/// gives with the label cleaned, to the viewer's standard input. As
/// arguments the viewer's catalog loads them, and whether the layout then
/// applies is a matter of timing. The temporary directory needs no quoting,
/// so neither path is quoted.
#[test]
fn the_open_command_names_the_blueprint() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "my run/a");
    record_episodic(&mut sink, RUN_ID, &["cartpole"], 1);

    let blueprint = blueprint_file(dir.path(), RUN_ID, "my_run_a");
    assert!(blueprint.exists(), "{}", blueprint.display());
    assert_eq!(
        open_command(&sink),
        format!(
            "rerun rrd route {}/*.rrd {} | rerun --bind 127.0.0.1 -",
            dir.path().join(RUN_ID).display(),
            blueprint.display()
        )
    );
}

/// Rule 10: after a run that wrote no blueprint (no trial said its kind),
/// the open command is the trial files alone.
#[test]
fn with_no_blueprint_the_open_command_is_the_trial_files_alone() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    record_kindless(&mut sink, RUN_ID);

    assert_eq!(sink.files().len(), 1, "the trial is written");
    assert!(!blueprint_file(dir.path(), RUN_ID, "ppo").exists());
    let command = open_command(&sink);
    assert_eq!(
        command,
        format!(
            "rerun --bind 127.0.0.1 {}/*.rrd",
            dir.path().join(RUN_ID).display()
        )
    );
    assert!(!command.contains(".rbl"), "{command}");
}

/// Rule 10, a directory with a space in its name: the directory is quoted
/// with `/*.rrd` outside the quotes, so the shell still expands it, and the
/// blueprint, which has no glob, is quoted whole.
#[test]
fn the_open_command_quotes_a_spaced_directory_and_the_blueprint_whole() {
    let parent = tempfile::tempdir().unwrap();
    let dir = parent.path().join("my runs");
    let mut sink = sink(&dir, "my run");
    record_episodic(&mut sink, RUN_ID, &["cartpole"], 1);

    let blueprint = blueprint_file(&dir, RUN_ID, "my_run");
    assert!(blueprint.exists(), "{}", blueprint.display());
    assert_eq!(
        open_command(&sink),
        format!(
            "rerun rrd route '{}'/*.rrd '{}' | rerun --bind 127.0.0.1 -",
            dir.join(RUN_ID).display(),
            blueprint.display()
        )
    );
}

/// Rule 10, a sink reused: a second run that writes a trial and no
/// blueprint does not name the first run's, which is still on disk.
#[test]
fn a_second_run_does_not_name_the_first_runs_blueprint() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    record_episodic(&mut sink, RUN_ID, &["cartpole"], 1);
    // The first run names its own.
    assert_eq!(
        open_command(&sink),
        format!(
            "rerun rrd route {}/*.rrd {} | rerun --bind 127.0.0.1 -",
            dir.path().join(RUN_ID).display(),
            blueprint_file(dir.path(), RUN_ID, "ppo").display()
        )
    );

    let second = "00000000000000b2";
    record_kindless(&mut sink, second);

    assert!(blueprint_file(dir.path(), RUN_ID, "ppo").exists());
    assert!(!blueprint_file(dir.path(), second, "ppo").exists());
    let command = open_command(&sink);
    assert_eq!(
        command,
        format!(
            "rerun --bind 127.0.0.1 {}/*.rrd",
            dir.path().join(second).display()
        )
    );
    assert!(!command.contains(".rbl"), "{command}");
}

/// Rule 11: the blueprint is the application's default, not made active,
/// so a layout the viewer has kept stands.
#[test]
fn the_blueprint_is_the_default_and_not_active() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    assert!(!layout.make_active);
    assert!(layout.make_default);
}

/// Every view shows the whole run. Left to the viewer, a time-series view
/// whose data spans more than 2,000 steps opens on the 1,000 either side of
/// the time cursor: a run that trains and then evaluates opens with every
/// training curve empty. So each view names its own range, in a run long
/// enough for the viewer's rule to apply and in one that is not.
#[test]
fn every_view_shows_the_whole_run() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(RUN_ID, &["cartpole", "pendulum"]));
    for (env_idx, env) in ["cartpole", "pendulum"].into_iter().enumerate() {
        let trial = trial(env_idx, 0, env);
        sink.on_trial_start(&trial);
        for (index, step) in [(0_usize, 10_u64), (1, 4_000), (2, 9_000)] {
            sink.on_metrics(
                &trial,
                Boundary::TrainingEpisode { index, step },
                &[scalar("rl/loss", 1.0)],
            );
        }
        sink.on_trial_end(&trial, &report(&trial));
    }
    suite_end(&mut sink);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_eq!(layout.views.len(), 2);
    for view in &layout.views {
        assert_eq!(
            view.time_ranges,
            [rerun::external::re_types_core::encodings::TimeRange::EVERYTHING],
            "{view:?}"
        );
    }
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
}

/// Two runs on the same environment with different run labels share the same
/// scoped application ID, the same grid and metric-view IDs, and metric view
/// origins that cover both runs' trials and bands automatically.
#[test]
fn two_labels_on_one_env_share_application_id_origins_and_view_ids() {
    let dir = tempfile::tempdir().unwrap();
    let mut ppo = sink(dir.path(), "ppo");
    record_episodic(&mut ppo, "00000000000000c1", &["cartpole"], 2);
    let mut sac = sink(dir.path(), "sac");
    record_episodic(&mut sac, "00000000000000c2", &["cartpole"], 2);

    let ppo_layout = read_blueprint(&blueprint_file(dir.path(), "00000000000000c1", "ppo"));
    let sac_layout = read_blueprint(&blueprint_file(dir.path(), "00000000000000c2", "sac"));

    assert_eq!(ppo_layout.application_id, "rlevo-episodic:cartpole");
    assert_eq!(sac_layout.application_id, ppo_layout.application_id);
    assert_eq!(ppo_layout.root, sac_layout.root);

    let ppo_views: Vec<(&str, &str, &str)> = ppo_layout
        .views
        .iter()
        .map(|v| (v.entity.as_str(), v.title.as_str(), v.origin.as_str()))
        .collect();
    let sac_views: Vec<(&str, &str, &str)> = sac_layout
        .views
        .iter()
        .map(|v| (v.entity.as_str(), v.title.as_str(), v.origin.as_str()))
        .collect();
    assert_eq!(ppo_views, sac_views);

    // Every metric and band entity from `sac` sits under `ppo`'s view origins.
    assert_views_match_data(&ppo_layout, &dir.path().join("00000000000000c2"));
}

/// Two runs on different environment sets get distinct application IDs so
/// viewer layout edits on one never bleed into the other.
#[test]
fn different_environments_get_distinct_application_ids() {
    let dir = tempfile::tempdir().unwrap();
    let mut a = sink(dir.path(), "ppo");
    record_episodic(&mut a, "00000000000000d1", &["cartpole"], 1);
    let mut b = sink(dir.path(), "ppo");
    record_episodic(&mut b, "00000000000000d2", &["pendulum"], 1);
    let mut c = sink(dir.path(), "ppo");
    record_episodic(&mut c, "00000000000000d3", &["cartpole", "pendulum"], 1);

    let la = read_blueprint(&blueprint_file(dir.path(), "00000000000000d1", "ppo"));
    let lb = read_blueprint(&blueprint_file(dir.path(), "00000000000000d2", "ppo"));
    let lc = read_blueprint(&blueprint_file(dir.path(), "00000000000000d3", "ppo"));
    assert_eq!(la.application_id, "rlevo-episodic:cartpole");
    assert_eq!(lb.application_id, "rlevo-episodic:pendulum");
    assert_eq!(lc.application_id, "rlevo-episodic:cartpole:pendulum");
}
