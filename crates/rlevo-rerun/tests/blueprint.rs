//! The run's blueprint, read back from its file.
//!
//! Each test drives a [`RerunSink`] by hand through the `RunSink` calls,
//! then opens the `.rbl` with rerun's own reader and holds it to the trial
//! files beside it. The file's path comes from the documented rule; nothing
//! hands it over.

mod common;

use std::path::{Path, PathBuf};

use rerun::external::re_log_types::{EntityPath, EntityPathPart};

use common::{
    Layout, assert_metric_views_match_data, assert_views_match_data, blueprint_file,
    metric_parents, read, read_blueprint,
};

use rlevo_core::environment::EpisodeStatus;
use rlevo_harness::metrics::Metric;
use rlevo_harness::sink::{Boundary, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};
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
    sink.on_suite_end(&SuiteSummary::new("suite".to_string(), 0));
}

fn trial(env_idx: usize, trial_idx: usize, env_id: &str) -> TrialInfo {
    TrialInfo::new(
        TrialKey { env_idx, trial_idx },
        env_id.to_string(),
        1000 + trial_idx as u64,
    )
}

fn report(trial: &TrialInfo) -> TrialSummary {
    TrialSummary::new(trial.key, trial.env_id.clone(), trial.trial_seed)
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

/// The top-level environment containers under the root `Tabs` (excluding the
/// trailing `Summary` `TextDocument` view).
fn env_containers(layout: &Layout) -> Vec<&common::Container> {
    let root = layout.root();
    assert_eq!(root.kind, "Tabs", "{layout:#?}");
    root.contents
        .iter()
        .filter(|c| c.starts_with("/container/"))
        .map(|c| layout.container(c))
        .collect()
}

/// Every view transitively contained under `container`.
fn views_under<'a>(layout: &'a Layout, container: &common::Container) -> Vec<&'a common::View> {
    let mut out = Vec::new();
    for item in &container.contents {
        if item.starts_with("/view/") {
            out.push(layout.view(item));
        } else if item.starts_with("/container/") {
            out.extend(views_under(layout, layout.container(item)));
        }
    }
    out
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
    // Six metrics across two environments, plus one suite-wide Summary view.
    let series_views: Vec<_> = layout
        .views
        .iter()
        .filter(|v| v.class == "TimeSeries")
        .collect();
    assert_eq!(series_views.len(), 12, "{layout:#?}");
    assert_eq!(
        layout
            .views
            .iter()
            .filter(|v| v.class == "TextDocument")
            .count(),
        1,
        "{layout:#?}"
    );
    // Three trials under each series view, and the band's three lines.
    let parents = metric_parents(&run_dir);
    for view in &series_views {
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

/// Within an environment, episode return and length sit in `Overview`
/// (training before evaluation), RL metrics sit in `Diagnostics` in name
/// order, and `Summary` trails the single-environment tabs.
#[test]
fn a_grid_shows_episodes_first_then_the_rest_by_name() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let root = layout.root();
    assert_eq!(root.kind, "Tabs", "{layout:#?}");
    assert_eq!(root.name.as_deref(), Some("cartpole"));
    assert_eq!(root.contents.len(), 3, "{root:?}");

    let overview = layout.container(&root.contents[0]);
    assert_eq!(overview.kind, "Grid");
    assert_eq!(overview.name.as_deref(), Some("Overview"));
    let overview_titles: Vec<&str> = overview
        .contents
        .iter()
        .map(|view| layout.view(view).title.as_str())
        .collect();
    assert_eq!(
        overview_titles,
        [
            "episode_return (train)",
            "episode_return (eval)",
            "episode_length (train)",
            "episode_length (eval)",
        ]
    );

    let diagnostics = layout.container(&root.contents[1]);
    assert_eq!(diagnostics.kind, "Grid");
    assert_eq!(diagnostics.name.as_deref(), Some("Diagnostics"));
    let diag_titles: Vec<&str> = diagnostics
        .contents
        .iter()
        .map(|view| layout.view(view).title.as_str())
        .collect();
    assert_eq!(diag_titles, ["rl/env_steps", "rl/loss"]);

    let summary = layout.view(&root.contents[2]);
    assert_eq!(summary.class, "TextDocument");
    assert_eq!(summary.title, "Summary");
}

/// Rule 5, two environments: a tab each carrying its environment name, plus
/// a top-level `Summary` sibling tab; each environment's metric tabs stay
/// scoped to that environment.
#[test]
fn two_environments_are_two_named_tabs_plus_top_level_summary() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole", "pendulum"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let root = layout.root();
    assert_eq!(root.kind, "Tabs");
    assert_eq!(root.contents.len(), 3, "two envs + top-level Summary");
    let envs = env_containers(&layout);
    let names: Vec<_> = envs.iter().map(|c| c.name.as_deref()).collect();
    assert_eq!(names, [Some("cartpole"), Some("pendulum")]);
    for env_c in &envs {
        assert_eq!(env_c.kind, "Tabs");
        let env = env_c.name.as_deref().unwrap();
        let views = views_under(&layout, env_c);
        assert_eq!(views.len(), 6);
        for view in views {
            assert!(
                view.origin.ends_with(&format!("/{env}")),
                "{env}: {}",
                view.origin
            );
        }
    }
    let summary = layout.view(root.contents.last().unwrap());
    assert_eq!(summary.class, "TextDocument");
    assert_eq!(summary.title, "Summary");
}

/// Rule 5, one environment: its metric `Tabs` (carrying the environment name
/// and trailing `Summary` tab) sits directly at the root with no extra outer
/// tab strip.
#[test]
fn one_environment_has_single_tabs_container_at_the_root() {
    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 2);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let root = layout.root();
    assert_eq!(root.kind, "Tabs");
    assert_eq!(root.name.as_deref(), Some("cartpole"));
    // Overview, Diagnostics, Summary — no double-nested Tabs container.
    assert_eq!(
        layout
            .containers
            .iter()
            .filter(|c| c.kind == "Tabs")
            .count(),
        1,
        "{layout:#?}"
    );
    assert_eq!(views_under(&layout, root).len(), 7);
}

/// Rule 6: a suite that has one ID twice names those environments with
/// their indices, and so do their tabs and views.
#[test]
fn a_repeated_id_keeps_its_views_apart() {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = run_episodic(dir.path(), "ppo", &["cartpole", "pendulum", "cartpole"], 2);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    let names: Vec<_> = env_containers(&layout)
        .iter()
        .map(|g| g.name.clone())
        .collect();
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
    let names: Vec<_> = env_containers(&layout)
        .iter()
        .map(|g| g.name.clone())
        .collect();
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
    let series: Vec<_> = layout
        .views
        .iter()
        .filter(|v| v.class == "TimeSeries")
        .collect();
    assert_eq!(series.len(), 2);
    for view in &series {
        assert_eq!(
            view.time_ranges,
            [rerun::external::re_types_core::encodings::TimeRange::EVERYTHING],
            "{view:?}"
        );
    }
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
}

/// Two runs on the same environment with different run labels share the same
/// scoped application ID, the same label-free root and metric container IDs,
/// and the same `TimeSeries` metric view IDs and origins, while `Summary`
/// stays scoped to each run's label.
#[test]
fn two_labels_on_one_env_share_application_id_origins_and_view_ids() {
    fn series_key(layout: &Layout) -> Vec<(&str, &str, &str)> {
        layout
            .views
            .iter()
            .filter(|v| v.class == "TimeSeries")
            .map(|v| (v.entity.as_str(), v.title.as_str(), v.origin.as_str()))
            .collect()
    }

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

    assert_eq!(series_key(&ppo_layout), series_key(&sac_layout));

    let ppo_sum = ppo_layout
        .views
        .iter()
        .find(|v| v.class == "TextDocument")
        .expect("ppo summary");
    let sac_sum = sac_layout
        .views
        .iter()
        .find(|v| v.class == "TextDocument")
        .expect("sac summary");
    assert_eq!(ppo_sum.origin, "/summary/ppo");
    assert_eq!(sac_sum.origin, "/summary/sac");
    assert_ne!(ppo_sum.entity, sac_sum.entity);

    // Every metric and band entity from `sac` sits under `ppo`'s TimeSeries origins.
    assert_metric_views_match_data(&ppo_layout, &dir.path().join("00000000000000c2"));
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

/// Per-environment metric isolation: metrics logged only by `alpha` never
/// create empty views inside `beta`'s tab, and vice versa.
#[test]
fn multi_env_metrics_stay_scoped_to_their_own_environment() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(RUN_ID, &["alpha", "beta"]));

    let a = trial(0, 0, "alpha");
    sink.on_trial_start(&a);
    sink.on_metrics(
        &a,
        Boundary::TrainingEpisode { index: 0, step: 5 },
        &[scalar("rl/alpha_only", 1.0), scalar("env/sensor_a", 2.0)],
    );
    sink.on_trial_end(&a, &report(&a));

    let b = trial(1, 0, "beta");
    sink.on_trial_start(&b);
    sink.on_metrics(
        &b,
        Boundary::TrainingEpisode { index: 0, step: 5 },
        &[scalar("rl/beta_only", 3.0), scalar("env/sensor_b", 4.0)],
    );
    sink.on_trial_end(&b, &report(&b));

    suite_end(&mut sink);
    let run_dir = dir.path().join(RUN_ID);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &run_dir);

    let envs = env_containers(&layout);
    assert_eq!(envs.len(), 2);
    let a_titles: Vec<&str> = views_under(&layout, envs[0])
        .into_iter()
        .map(|v| v.title.as_str())
        .collect();
    let b_titles: Vec<&str> = views_under(&layout, envs[1])
        .into_iter()
        .map(|v| v.title.as_str())
        .collect();
    assert_eq!(a_titles, ["rl/alpha_only", "env/sensor_a"]);
    assert_eq!(b_titles, ["rl/beta_only", "env/sensor_b"]);
}

/// Multi-environment single-tab unwrapping: when an environment logs metrics
/// in only one tab category (and `Summary` is top-level), its container
/// unwraps directly to a `Grid` carrying `display_name = env.name` rather
/// than a 1-tab `Tabs` wrapper or a category name.
#[test]
fn multi_env_single_non_empty_metric_tab_unwraps_to_env_named_grid() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(RUN_ID, &["env_a", "env_b"]));

    for (idx, env_id, metric) in [(0, "env_a", "rl/loss"), (1, "env_b", "env/temp")] {
        let t = trial(idx, 0, env_id);
        sink.on_trial_start(&t);
        sink.on_metrics(
            &t,
            Boundary::TrainingEpisode { index: 0, step: 3 },
            &[scalar(metric, 1.0)],
        );
        sink.on_trial_end(&t, &report(&t));
    }
    suite_end(&mut sink);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let envs = env_containers(&layout);
    assert_eq!(envs.len(), 2);
    assert_eq!(envs[0].kind, "Grid");
    assert_eq!(envs[0].name.as_deref(), Some("env_a"));
    assert_eq!(envs[1].kind, "Grid");
    assert_eq!(envs[1].name.as_deref(), Some("env_b"));
    assert_eq!(
        layout
            .containers
            .iter()
            .filter(|c| c.kind == "Tabs")
            .count(),
        1,
        "only the top-level Tabs container exists: {layout:#?}"
    );
}

/// Empty-env filtering and frames-only environments: an environment with zero
/// views is omitted, and a frames-only environment in a multi-env suite wraps
/// its 2-D view in a `Grid` carrying `display_name = env.name` (no bare view
/// or empty right pane).
#[test]
fn empty_env_is_skipped_and_frames_only_env_wraps_in_named_grid() {
    use rlevo_core::render::{Point2, Scene};
    use rlevo_harness::sink::Frame;
    use std::collections::BTreeMap;

    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "ppo");
    sink.on_suite_start(&suite(RUN_ID, &["drawn", "empty", "scored"]));

    // Env 0 (`drawn`): draws a scene with `reward = None` and no metrics.
    let t0 = trial(0, 0, "drawn");
    sink.on_trial_start(&t0);
    let scene = Scene::new().with_points("agent", [Point2::new(0.0, 0.0)]);
    let none = BTreeMap::new();
    sink.on_frame(
        &t0,
        &Frame::new(Phase::Evaluation, 0, 0, 0, None, &none, Some(&scene)),
    );
    sink.on_trial_end(&t0, &report(&t0));

    // Env 1 (`empty`): starts and ends without logging anything.
    let t1 = trial(1, 0, "empty");
    sink.on_trial_start(&t1);
    sink.on_trial_end(&t1, &report(&t1));

    // Env 2 (`scored`): logs a single metric.
    let t2 = trial(2, 0, "scored");
    sink.on_trial_start(&t2);
    sink.on_metrics(
        &t2,
        Boundary::TrainingEpisode { index: 0, step: 1 },
        &[scalar("rl/loss", 0.5)],
    );
    sink.on_trial_end(&t2, &report(&t2));

    suite_end(&mut sink);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let envs = env_containers(&layout);
    let names: Vec<_> = envs.iter().map(|c| c.name.as_deref()).collect();
    assert_eq!(names, [Some("drawn"), Some("scored")]);
    assert_eq!(envs[0].kind, "Grid");
    assert_eq!(envs[0].contents.len(), 1);
    assert_eq!(layout.view(&envs[0].contents[0]).class, "2D");
}

/// Resumed multi-environment runs recover checkpointed environments' final
/// generation/evaluation metrics from `SuiteSummary` — even when this process
/// ran only an errored trial of that checkpointed environment.
#[test]
fn resumed_multi_env_recovers_checkpointed_metrics_even_after_errored_sibling() {
    let dir = tempfile::tempdir().unwrap();

    // Process 1 finishes env 0 (`sphere`), trial 0 with `ea/best_fitness`
    // and its `ea/fitness/*` population fan.
    let fan_members = [
        "ea/fitness/whisker_lo",
        "ea/fitness/q25",
        "ea/fitness/median",
        "ea/fitness/q75",
        "ea/fitness/whisker_hi",
    ];
    let mut first = sink(dir.path(), "cmaes");
    first.on_suite_start(&suite(RUN_ID, &["sphere", "rosen"]));
    let s0 = trial(0, 0, "sphere");
    first.on_trial_start(&s0);
    let mut s0_metrics = vec![scalar("ea/best_fitness", 0.1)];
    s0_metrics.extend(fan_members.iter().map(|m| scalar(m, 0.2)));
    first.on_metrics(&s0, Boundary::Generation { generation: 1 }, &s0_metrics);
    let mut s0_report = report(&s0);
    s0_report.scalars.insert("ea/best_fitness".to_string(), 0.1);
    for m in fan_members {
        s0_report.scalars.insert(m.to_string(), 0.2);
    }
    first.on_trial_end(&s0, &s0_report);
    drop(first);

    // Process 2 resumes: trial 1 of `sphere` errors immediately with no
    // metrics, while trial 0 of `rosen` succeeds with no fans at all
    // (`self.fan_views` is empty in Process 2).
    let mut resumed = sink(dir.path(), "cmaes");
    resumed.on_suite_start(&suite(RUN_ID, &["sphere", "rosen"]));

    let s1 = trial(0, 1, "sphere");
    resumed.on_trial_start(&s1);
    let mut s1_report = report(&s1);
    s1_report.errored = true;
    s1_report.error_message = Some("failed before gen 1".to_string());
    resumed.on_trial_end(&s1, &s1_report);

    let r0 = trial(1, 0, "rosen");
    resumed.on_trial_start(&r0);
    resumed.on_metrics(
        &r0,
        Boundary::Generation { generation: 1 },
        &[scalar("ea/best_fitness", 0.5)],
    );
    let mut r0_report = report(&r0);
    r0_report.scalars.insert("ea/best_fitness".to_string(), 0.5);
    resumed.on_trial_end(&r0, &r0_report);

    let mut summary = SuiteSummary::new("suite".to_string(), 0);
    summary.trials = vec![s0_report, s1_report, r0_report];
    resumed.on_suite_end(&summary);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "cmaes"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
    let names: Vec<_> = env_containers(&layout)
        .iter()
        .map(|c| c.name.as_deref())
        .collect();
    assert_eq!(names, [Some("sphere"), Some("rosen")]);
    assert_eq!(
        layout.titled("ea/fitness, trial 0").len(),
        1,
        "checkpointed fan is recovered even when Process 2 logged zero fans"
    );
    assert!(
        layout.titled("ea/fitness, trial 1").is_empty(),
        "errored sibling trial gets no fabricated fan"
    );
}

/// Panel defaults & `PlotLegend`: Selection Panel starts collapsed, Blueprint
/// and Time panels start expanded, `PlotLegend` pins to `RightBottom`, and
/// `TimeAxis` uses `TimeRange::EVERYTHING` with independent axes.
#[test]
fn panels_collapse_selection_keep_blueprint_and_time_open_and_pin_legend() {
    use rerun::blueprint::components::{Corner2D, LinkAxis, PanelState};

    let dir = tempfile::tempdir().unwrap();
    run_episodic(dir.path(), "ppo", &["cartpole"], 1);
    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));

    assert_eq!(layout.selection_panel, Some(PanelState::Collapsed));
    assert_eq!(layout.blueprint_panel, Some(PanelState::Expanded));
    assert_eq!(layout.time_panel_state, Some(PanelState::Expanded));
    assert!(layout.make_default);
    assert!(!layout.make_active);

    let series: Vec<_> = layout
        .views
        .iter()
        .filter(|v| v.class == "TimeSeries")
        .collect();
    assert!(!series.is_empty());
    for view in series {
        assert_eq!(
            view.plot_legend,
            Some((Some(Corner2D::RightBottom), Some(true))),
            "{view:?}"
        );
        assert_ne!(
            view.time_axis_link,
            Some(LinkAxis::LinkToGlobal),
            "{view:?}"
        );
    }
}

/// Generation and `CoEA` metrics group into Overview (including all `coea/*`
/// headlines), Population (fans), Diagnostics (`ea/*` non-headlines,
/// `coea/hof_size_a`, custom metrics), Environment (`env/*`), and Summary.
#[test]
fn generation_and_coea_metrics_group_into_overview_population_diagnostics_environment() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = sink(dir.path(), "coea");
    sink.on_suite_start(&suite(RUN_ID, &["arena"]));
    let t = trial(0, 0, "arena");
    sink.on_trial_start(&t);
    sink.on_metrics(
        &t,
        Boundary::Generation { generation: 1 },
        &[
            scalar("ea/best_fitness", 1.0),
            scalar("ea/best_fitness_ever", 1.0),
            scalar("ea/mean_fitness", 0.8),
            scalar("ea/worst_fitness", 0.2),
            scalar("coea/binding_fitness", 0.9),
            scalar("coea/best_fitness_a", 1.1),
            scalar("coea/best_fitness_b", 0.9),
            scalar("coea/mean_fitness_a", 0.7),
            scalar("coea/mean_fitness_b", 0.6),
            scalar("coea/hof_size_a", 4.0),
            scalar("custom/novelty", 0.3),
            scalar("env/arena_temp", 21.0),
            scalar("coea/fitness_a/whisker_lo", 0.1),
            scalar("coea/fitness_a/q25", 0.4),
            scalar("coea/fitness_a/median", 0.7),
            scalar("coea/fitness_a/q75", 0.9),
            scalar("coea/fitness_a/whisker_hi", 1.1),
        ],
    );
    sink.on_trial_end(&t, &report(&t));
    suite_end(&mut sink);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "coea"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let root = layout.root();
    assert_eq!(root.kind, "Tabs");
    assert_eq!(root.contents.len(), 5, "{root:?}");

    let overview = layout.container(&root.contents[0]);
    assert_eq!(overview.name.as_deref(), Some("Overview"));
    let overview_titles: Vec<&str> = overview
        .contents
        .iter()
        .map(|v| layout.view(v).title.as_str())
        .collect();
    assert_eq!(
        overview_titles,
        [
            "ea/best_fitness",
            "ea/best_fitness_ever",
            "ea/mean_fitness",
            "ea/worst_fitness",
            "coea/binding_fitness",
            "coea/best_fitness_a",
            "coea/best_fitness_b",
            "coea/mean_fitness_a",
            "coea/mean_fitness_b",
        ]
    );

    let population = layout.container(&root.contents[1]);
    assert_eq!(population.name.as_deref(), Some("Population"));
    assert_eq!(
        layout.view(&population.contents[0]).title,
        "coea/fitness_a, trial 0"
    );

    let diagnostics = layout.container(&root.contents[2]);
    assert_eq!(diagnostics.name.as_deref(), Some("Diagnostics"));
    let diag_titles: Vec<&str> = diagnostics
        .contents
        .iter()
        .map(|v| layout.view(v).title.as_str())
        .collect();
    assert_eq!(diag_titles, ["coea/hof_size_a", "custom/novelty"]);

    let env_tab = layout.container(&root.contents[3]);
    assert_eq!(env_tab.name.as_deref(), Some("Environment"));
    assert_eq!(layout.view(&env_tab.contents[0]).title, "env/arena_temp");

    let summary = layout.view(&root.contents[4]);
    assert_eq!(summary.class, "TextDocument");
    assert_eq!(summary.title, "Summary");
}

/// Resumed multi-environment runs recover checkpointed fans directly from
/// `SuiteSummary::trials` without leaking another environment's fans or
/// fabricating fans for errored checkpointed trials.
#[test]
fn resumed_multi_env_recovers_checkpointed_fans_without_leaking_across_envs() {
    let dir = tempfile::tempdir().unwrap();
    let fan_members = [
        "ea/fitness/whisker_lo",
        "ea/fitness/q25",
        "ea/fitness/median",
        "ea/fitness/q75",
        "ea/fitness/whisker_hi",
    ];
    let coea_members = [
        "coea/fitness_a/whisker_lo",
        "coea/fitness_a/q25",
        "coea/fitness_a/median",
        "coea/fitness_a/q75",
        "coea/fitness_a/whisker_hi",
    ];

    // Process 1 writes:
    // - env 0 (`sphere`), trial 0: `ea/best_fitness` + `ea/fitness/*` fan
    // - env 0 (`sphere`), trial 1: errored before gen 1 (empty scalars)
    // - env 1 (`plain`), trial 0: `ea/best_fitness` only (no fan)
    let mut first = sink(dir.path(), "cmaes");
    first.on_suite_start(&suite(RUN_ID, &["sphere", "plain", "coea_arena"]));

    let s0 = trial(0, 0, "sphere");
    first.on_trial_start(&s0);
    let mut s0_metrics = vec![scalar("ea/best_fitness", 0.2)];
    s0_metrics.extend(fan_members.iter().map(|m| scalar(m, 0.5)));
    first.on_metrics(&s0, Boundary::Generation { generation: 1 }, &s0_metrics);
    let mut s0_report = report(&s0);
    s0_report.scalars.insert("ea/best_fitness".to_string(), 0.2);
    for m in fan_members {
        s0_report.scalars.insert(m.to_string(), 0.5);
    }
    first.on_trial_end(&s0, &s0_report);

    let s1 = trial(0, 1, "sphere");
    first.on_trial_start(&s1);
    let mut s1_report = report(&s1);
    s1_report.errored = true;
    s1_report.error_message = Some("errored before gen 1".to_string());
    first.on_trial_end(&s1, &s1_report);

    let p0 = trial(1, 0, "plain");
    first.on_trial_start(&p0);
    first.on_metrics(
        &p0,
        Boundary::Generation { generation: 1 },
        &[scalar("ea/best_fitness", 0.3)],
    );
    let mut p0_report = report(&p0);
    p0_report.scalars.insert("ea/best_fitness".to_string(), 0.3);
    first.on_trial_end(&p0, &p0_report);
    drop(first);

    // Process 2 resumes and runs only env 2 (`coea_arena`), trial 0, with
    // `coea/fitness_a/*` fans. Neither `sphere` nor `plain` runs here.
    let mut resumed = sink(dir.path(), "cmaes");
    resumed.on_suite_start(&suite(RUN_ID, &["sphere", "plain", "coea_arena"]));

    let c0 = trial(2, 0, "coea_arena");
    resumed.on_trial_start(&c0);
    let mut c0_metrics = vec![scalar("coea/binding_fitness", 0.9)];
    c0_metrics.extend(coea_members.iter().map(|m| scalar(m, 0.8)));
    resumed.on_metrics(&c0, Boundary::Generation { generation: 1 }, &c0_metrics);
    let mut c0_report = report(&c0);
    c0_report
        .scalars
        .insert("coea/binding_fitness".to_string(), 0.9);
    for m in coea_members {
        c0_report.scalars.insert(m.to_string(), 0.8);
    }
    resumed.on_trial_end(&c0, &c0_report);

    let mut summary = SuiteSummary::new("suite".to_string(), 0);
    summary.trials = vec![s0_report, s1_report, p0_report, c0_report];
    resumed.on_suite_end(&summary);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "cmaes"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    assert_eq!(layout.titled("ea/fitness, trial 0").len(), 1, "{layout:#?}");
    assert!(
        layout.titled("ea/fitness, trial 1").is_empty(),
        "errored checkpointed trial must not fabricate an empty fan view"
    );
    assert_eq!(
        layout.titled("coea/fitness_a, trial 0").len(),
        1,
        "only coea_arena gets a coea/fitness_a fan view, never leaked to sphere or plain"
    );

    // `plain` had only `ea/best_fitness` (one tab -> unwrapped Grid named `plain`).
    let envs = env_containers(&layout);
    let plain = envs
        .iter()
        .find(|c| c.name.as_deref() == Some("plain"))
        .expect("plain container");
    assert_eq!(plain.kind, "Grid", "plain has no leaked Population tab");
    assert_eq!(plain.contents.len(), 1);
    assert_eq!(layout.view(&plain.contents[0]).title, "ea/best_fitness");
}

/// A trial whose `.rrd` fails to open in the current process is not mistaken
/// for a checkpointed earlier recording when building the blueprint.
#[test]
fn failed_open_trial_is_not_treated_as_checkpointed_recording() {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = dir.path().join(RUN_ID);
    std::fs::create_dir_all(run_dir.join("cmaes.0-blocked.0.rrd"))
        .expect("block trial 0 path with a directory");

    let mut s = sink(dir.path(), "cmaes");
    s.on_suite_start(&suite(RUN_ID, &["blocked", "ok_env"]));

    // Env 0 (`blocked`): `.rrd` path is a directory, so opening fails.
    let b0 = trial(0, 0, "blocked");
    s.on_trial_start(&b0);
    s.on_metrics(
        &b0,
        Boundary::Generation { generation: 1 },
        &[scalar("ea/best_fitness", 0.1)],
    );
    let mut b0_report = report(&b0);
    b0_report.scalars.insert("ea/best_fitness".to_string(), 0.1);
    s.on_trial_end(&b0, &b0_report);

    // Env 1 (`ok_env`): opens and records normally.
    let o0 = trial(1, 0, "ok_env");
    s.on_trial_start(&o0);
    s.on_metrics(
        &o0,
        Boundary::Generation { generation: 1 },
        &[scalar("ea/best_fitness", 0.5)],
    );
    let mut o0_report = report(&o0);
    o0_report.scalars.insert("ea/best_fitness".to_string(), 0.5);
    s.on_trial_end(&o0, &o0_report);

    let mut summary = SuiteSummary::new("suite".to_string(), 0);
    summary.trials = vec![b0_report, o0_report];
    s.on_suite_end(&summary);
    // Remove the blocking directory now that the sink has finished writing so
    // `assert_views_match_data` scans only the real `.rrd` files produced.
    std::fs::remove_dir(run_dir.join("cmaes.0-blocked.0.rrd")).expect("remove decoy dir");
    assert_eq!(s.files().len(), 1, "only ok_env opened a trial recording");

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "cmaes"));
    assert_views_match_data(&layout, &run_dir);
    // Only `ok_env` remains, so it becomes the sole single-env root container
    // and `blocked` has zero views in the blueprint.
    assert_eq!(layout.root().name.as_deref(), Some("ok_env"));
    assert!(
        !layout.views.iter().any(|v| v.origin.contains("blocked")),
        "failed-open env must have no blueprint views: {layout:#?}"
    );
}

/// Multiple drawn trials in one environment wrap into a `Grid` named `"Frames"`
/// on the left side of the `Horizontal` split (`col_shares = [0.4, 0.6]`).
#[test]
fn multiple_drawn_trials_wrap_into_frames_grid_on_left_of_horizontal_split() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = sink(dir.path(), "ppo");
    s.on_suite_start(&suite(RUN_ID, &["arena"]));

    let scene = rlevo_core::render::Scene::new()
        .with_points("agent", [rlevo_core::render::Point2::new(0.0, 0.0)]);
    let none = std::collections::BTreeMap::new();
    let mut reports = Vec::new();
    for trial_idx in 0..2 {
        let info = trial(0, trial_idx, "arena");
        s.on_trial_start(&info);
        s.on_frame(
            &info,
            &rlevo_harness::sink::Frame::new(Phase::Evaluation, 0, 0, 1, None, &none, Some(&scene)),
        );
        s.on_metrics(
            &info,
            Boundary::EvaluationEpisode { index: 0, step: 1 },
            &[scalar("rl/loss", 0.5)],
        );
        let tr = report(&info);
        s.on_trial_end(&info, &tr);
        reports.push(tr);
    }
    let mut summary = SuiteSummary::new("suite".to_string(), 0);
    summary.trials = reports;
    s.on_suite_end(&summary);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let root = layout.root();
    assert_eq!(root.kind, "Horizontal");
    assert_eq!(root.name.as_deref(), Some("arena"));
    assert_eq!(root.contents.len(), 2);
    let left = layout.container(&root.contents[0]);
    assert_eq!(left.kind, "Grid");
    assert_eq!(left.name.as_deref(), Some("Frames"));
    let left_titles: Vec<&str> = left
        .contents
        .iter()
        .map(|v| layout.view(v).title.as_str())
        .collect();
    assert_eq!(left_titles, ["arena, trial 0", "arena, trial 1"]);
}

/// A single-environment frames-only run with `Summary` places the `2D` frame
/// view on the left and the `Summary` `TextDocument` directly on the right of
/// a `Horizontal` split (`col_shares = [0.4, 0.6]`).
#[test]
fn single_env_frames_only_splits_frame_and_summary_horizontally() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = sink(dir.path(), "ppo");
    s.on_suite_start(&suite(RUN_ID, &["drawn"]));

    let info = trial(0, 0, "drawn");
    s.on_trial_start(&info);
    let scene = rlevo_core::render::Scene::new()
        .with_points("agent", [rlevo_core::render::Point2::new(1.0, 2.0)]);
    let none = std::collections::BTreeMap::new();
    s.on_frame(
        &info,
        &rlevo_harness::sink::Frame::new(Phase::Evaluation, 0, 0, 1, None, &none, Some(&scene)),
    );
    let tr = report(&info);
    s.on_trial_end(&info, &tr);
    let mut summary = SuiteSummary::new("suite".to_string(), 0);
    summary.trials = vec![tr];
    s.on_suite_end(&summary);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let root = layout.root();
    assert_eq!(root.kind, "Horizontal");
    assert_eq!(root.name.as_deref(), Some("drawn"));
    assert_eq!(root.contents.len(), 2);
    assert_eq!(layout.view(&root.contents[0]).class, "2D");
    assert_eq!(layout.view(&root.contents[1]).class, "TextDocument");
    assert_eq!(layout.view(&root.contents[1]).title, "Summary");
}

/// In a multi-environment suite (`Summary` is top-level), an environment that
/// has both frames and a single metric tab pairs the `2D` frame view on the
/// left with an unwrapped `Grid(tab.name)` on the right of its `Horizontal`
/// split.
#[test]
fn multi_env_frames_with_single_metric_tab_unwraps_right_pane_to_tab_grid() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = sink(dir.path(), "ppo");
    s.on_suite_start(&suite(RUN_ID, &["drawn_and_scored", "other"]));

    let scene = rlevo_core::render::Scene::new()
        .with_points("agent", [rlevo_core::render::Point2::new(0.0, 0.0)]);
    let none = std::collections::BTreeMap::new();

    let d0 = trial(0, 0, "drawn_and_scored");
    s.on_trial_start(&d0);
    s.on_frame(
        &d0,
        &rlevo_harness::sink::Frame::new(Phase::Evaluation, 0, 0, 1, None, &none, Some(&scene)),
    );
    s.on_metrics(
        &d0,
        Boundary::EvaluationEpisode { index: 0, step: 1 },
        &[scalar("rl/loss", 0.4)],
    );
    let d0_report = report(&d0);
    s.on_trial_end(&d0, &d0_report);

    let o0 = trial(1, 0, "other");
    s.on_trial_start(&o0);
    s.on_metrics(
        &o0,
        Boundary::EvaluationEpisode { index: 0, step: 1 },
        &[scalar("env/temp", 20.0)],
    );
    let o0_report = report(&o0);
    s.on_trial_end(&o0, &o0_report);

    let mut summary = SuiteSummary::new("suite".to_string(), 0);
    summary.trials = vec![d0_report, o0_report];
    s.on_suite_end(&summary);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let envs = env_containers(&layout);
    assert_eq!(envs[0].name.as_deref(), Some("drawn_and_scored"));
    assert_eq!(envs[0].kind, "Horizontal");
    assert_eq!(envs[0].contents.len(), 2);
    assert_eq!(layout.view(&envs[0].contents[0]).class, "2D");
    let right = layout.container(&envs[0].contents[1]);
    assert_eq!(right.kind, "Grid");
    assert_eq!(right.name.as_deref(), Some("Diagnostics"));
    assert_eq!(layout.view(&right.contents[0]).title, "rl/loss");
}
