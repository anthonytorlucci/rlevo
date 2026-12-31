//! Static Markdown run summary read back from `<label>.summary.rrd` and its
//! `Summary` `TextDocument` view in `<label>.rbl`.

mod common;

use std::path::{Path, PathBuf};

use rlevo_core::environment::EpisodeStatus;
use rlevo_harness::metrics::Metric;
use rlevo_harness::sink::{Boundary, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{EpisodeSummary, Phase, Provenance, SuiteSummary, TrialSummary};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{assert_views_match_data, blueprint_file, path, read, read_blueprint, trial_file};

const RUN_ID: &str = "00000000000000e1";

fn summary_file(dir: &Path, run_id: &str, safe_label: &str) -> PathBuf {
    dir.join(run_id).join(format!("{safe_label}.summary.rrd"))
}

fn read_markdown(rec: &common::Recorded, entity: &str) -> (String, String) {
    let target = path(entity);
    let text_comp = rerun::TextDocument::descriptor_text().component;
    let media_comp = rerun::TextDocument::descriptor_media_type().component;
    let mut text = None;
    let mut media = None;
    for chunk in rec.store.iter_physical_chunks() {
        if *chunk.entity_path() != target {
            continue;
        }
        assert!(chunk.is_static(), "summary document must be logged static");
        if let Some(t) = chunk.iter_slices::<String>(text_comp).flatten().next() {
            text = Some(t.to_string());
        }
        if let Some(m) = chunk.iter_slices::<String>(media_comp).flatten().next() {
            media = Some(m.to_string());
        }
    }
    (
        text.unwrap_or_else(|| panic!("no TextDocument text at {entity}")),
        media.unwrap_or_else(|| panic!("no TextDocument media_type at {entity}")),
    )
}

#[test]
fn episodic_summary_carries_metadata_provenance_stats_errors_and_is_excluded_from_files() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).unwrap();
    sink.on_suite_start(&SuiteInfo::new(
        "cartpole-suite".to_string(),
        vec!["cartpole".to_string(), "cartpole".to_string()],
        2,
        None,
        RUN_ID.to_string(),
    ));

    let mut suite_report = SuiteSummary::new("cartpole-suite".to_string(), 99);
    suite_report.provenance = Some(Provenance::this_build());

    // Env 0, trial 0: succeeded with evaluation episodes and task_hash.
    let t0_info = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        "cartpole".to_string(),
        1000,
    );
    sink.on_trial_start(&t0_info);
    let ep = EpisodeSummary::new(Phase::Evaluation, 0, 42.0, 21, EpisodeStatus::Terminated);
    sink.on_episode(&t0_info, &ep);
    sink.on_metrics(
        &t0_info,
        Boundary::EvaluationEpisode { index: 0, step: 21 },
        &[],
    );
    let mut t0_report = TrialSummary::new(t0_info.key, "cartpole".to_string(), 1000);
    t0_report.task_hash = Some("fnv1a64-canon-v1:env0".to_string());
    t0_report.episodes.push(ep);
    sink.on_trial_end(&t0_info, &t0_report);
    suite_report.trials.push(t0_report);

    // Env 1 (repeated ID -> `1-cartpole`), trial 0: errored with distinct task_hash.
    let t1_info = TrialInfo::new(
        TrialKey {
            env_idx: 1,
            trial_idx: 0,
        },
        "cartpole".to_string(),
        2000,
    );
    sink.on_trial_start(&t1_info);
    let ep1 = EpisodeSummary::new(Phase::Evaluation, 0, 1.0, 2, EpisodeStatus::Terminated);
    sink.on_episode(&t1_info, &ep1);
    sink.on_metrics(
        &t1_info,
        Boundary::EvaluationEpisode { index: 0, step: 2 },
        &[],
    );
    let mut t1_report = TrialSummary::new(t1_info.key, "cartpole".to_string(), 2000);
    t1_report.task_hash = Some("fnv1a64-canon-v1:env1".to_string());
    t1_report.errored = true;
    t1_report.error_message = Some("solver diverged".to_string());
    sink.on_trial_end(&t1_info, &t1_report);
    suite_report.trials.push(t1_report);

    sink.on_suite_end(&suite_report);

    let sum_path = summary_file(dir.path(), RUN_ID, "ppo");
    assert!(sum_path.exists(), "summary file written");
    assert!(
        !sink.files().contains(&sum_path),
        "RerunSink::files() lists trial files only"
    );

    let rec = read(&sum_path);
    let trial_rec = read(&trial_file(dir.path(), RUN_ID, "ppo", 0, "cartpole", 0));
    assert_eq!(rec.application_id, trial_rec.application_id);
    assert_eq!(rec.recording_id, RUN_ID);

    let (md, media) = read_markdown(&rec, "/summary/ppo");
    assert_eq!(media, "text/markdown");
    assert!(md.contains("cartpole-suite"), "{md}");
    assert!(md.contains(RUN_ID), "authoritative run_id used: {md}");
    assert!(md.contains("fnv1a64-canon-v1:env0"), "{md}");
    assert!(md.contains("fnv1a64-canon-v1:env1"), "{md}");
    assert!(md.contains("`0-cartpole`"), "repeated env 0 distinct: {md}");
    assert!(md.contains("`1-cartpole`"), "repeated env 1 distinct: {md}");
    assert!(md.contains("eval return 42.0000 ± 0.0000"), "{md}");
    assert!(md.contains("eval length 21.0000 ± 0.0000"), "{md}");
    assert!(md.contains("solver diverged"), "{md}");
    assert!(md.contains("## Provenance"), "{md}");
    assert!(md.contains("## Environments"), "{md}");
    assert!(md.contains("## Trial Errors"), "{md}");
    assert!(md.contains("rlevo version"), "{md}");
    assert!(md.contains("Rerun SDK"), "{md}");

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
    let summary_views: Vec<_> = layout
        .views
        .iter()
        .filter(|v| v.class == "TextDocument")
        .collect();
    assert_eq!(summary_views.len(), 1);
    assert_eq!(summary_views[0].title, "Summary");
    assert_eq!(summary_views[0].origin, "/summary/ppo");
}

#[test]
fn generation_summary_reports_ea_and_coea_headline_stats() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "cmaes")).unwrap();
    sink.on_suite_start(&SuiteInfo::new(
        "sphere-suite".to_string(),
        vec!["sphere".to_string()],
        2,
        None,
        RUN_ID.to_string(),
    ));
    let mut suite_report = SuiteSummary::new("sphere-suite".to_string(), 7);
    for (trial_idx, best) in [(0_usize, 1.0_f64), (1, 3.0)] {
        let info = TrialInfo::new(
            TrialKey {
                env_idx: 0,
                trial_idx,
            },
            "sphere".to_string(),
            10 + trial_idx as u64,
        );
        sink.on_trial_start(&info);
        sink.on_metrics(
            &info,
            Boundary::Generation { generation: 1 },
            &[Metric::Scalar {
                name: "ea/best_fitness_ever".to_string(),
                value: best,
            }],
        );
        let mut tr = TrialSummary::new(info.key, "sphere".to_string(), info.trial_seed);
        tr.scalars.insert("ea/best_fitness_ever".to_string(), best);
        sink.on_trial_end(&info, &tr);
        suite_report.trials.push(tr);
    }
    sink.on_suite_end(&suite_report);

    let rec = read(&summary_file(dir.path(), RUN_ID, "cmaes"));
    let (md, media) = read_markdown(&rec, "/summary/cmaes");
    assert_eq!(media, "text/markdown");
    assert!(md.contains("`generation`"), "{md}");
    assert!(
        md.contains("`ea/best_fitness_ever` 2.0000 ± 1.0000"),
        "{md}"
    );
    assert!(md.contains("No trial errors."), "{md}");
}

#[test]
fn free_text_and_empty_labels_escape_cleanly_in_summary_and_blueprint() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    // Free-text label with space and slash.
    {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "my run/a")).unwrap();
        sink.on_suite_start(&SuiteInfo::new(
            "suite".to_string(),
            vec!["env".to_string()],
            1,
            None,
            RUN_ID.to_string(),
        ));
        let info = TrialInfo::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "env".to_string(),
            1,
        );
        sink.on_trial_start(&info);
        sink.on_metrics(
            &info,
            Boundary::Generation { generation: 1 },
            &[Metric::Scalar {
                name: "ea/best_fitness".to_string(),
                value: 0.5,
            }],
        );
        sink.on_trial_end(&info, &TrialSummary::new(info.key, "env".to_string(), 1));
        sink.on_suite_end(&SuiteSummary::new("suite".to_string(), 0));

        let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "my_run_a"));
        assert_views_match_data(&layout, &dir.path().join(RUN_ID));
        let summary_view = layout
            .views
            .iter()
            .find(|v| v.class == "TextDocument")
            .expect("summary view");
        assert_eq!(summary_view.origin, "/summary/my\\ run\\/a");
    }

    // Empty label maps to `/summary/_` and round-trips losslessly.
    {
        let dir = tempfile::tempdir().unwrap();
        let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "")).unwrap();
        sink.on_suite_start(&SuiteInfo::new(
            "suite".to_string(),
            vec!["env".to_string()],
            1,
            None,
            RUN_ID.to_string(),
        ));
        let info = TrialInfo::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "env".to_string(),
            1,
        );
        sink.on_trial_start(&info);
        sink.on_metrics(
            &info,
            Boundary::Generation { generation: 1 },
            &[Metric::Scalar {
                name: "ea/best_fitness".to_string(),
                value: 0.5,
            }],
        );
        sink.on_trial_end(&info, &TrialSummary::new(info.key, "env".to_string(), 1));
        sink.on_suite_end(&SuiteSummary::new("suite".to_string(), 0));

        let sum_rec = read(&summary_file(dir.path(), RUN_ID, "_"));
        let (md, media) = read_markdown(&sum_rec, "/summary/_");
        assert_eq!(media, "text/markdown");
        assert!(md.contains("(empty)"), "{md}");

        let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "_"));
        let summary_view = layout
            .views
            .iter()
            .find(|v| v.class == "TextDocument")
            .expect("summary view");
        assert_eq!(summary_view.origin, "/summary/_");
    }
}

#[test]
fn resumed_run_that_writes_no_trial_preserves_earlier_summary() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).unwrap();
    sink.on_suite_start(&SuiteInfo::new(
        "suite".to_string(),
        vec!["cartpole".to_string()],
        1,
        None,
        RUN_ID.to_string(),
    ));
    let info = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        "cartpole".to_string(),
        1,
    );
    sink.on_trial_start(&info);
    sink.on_metrics(
        &info,
        Boundary::TrainingEpisode { index: 0, step: 5 },
        &[Metric::Scalar {
            name: "rl/loss".to_string(),
            value: 0.2,
        }],
    );
    sink.on_trial_end(
        &info,
        &TrialSummary::new(info.key, "cartpole".to_string(), 1),
    );
    sink.on_suite_end(&SuiteSummary::new("suite".to_string(), 0));

    let sum_path = summary_file(dir.path(), RUN_ID, "ppo");
    let before = std::fs::read(&sum_path).expect("initial summary");

    // Second run with the same run_id writes no completed trial.
    sink.on_suite_start(&SuiteInfo::new(
        "suite".to_string(),
        vec!["cartpole".to_string()],
        1,
        None,
        RUN_ID.to_string(),
    ));
    sink.on_suite_end(&SuiteSummary::new("suite".to_string(), 0));

    assert_eq!(std::fs::read(&sum_path).expect("preserved summary"), before);
}

#[test]
fn failed_summary_write_degrades_gracefully_without_summary_view() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let sum_path = summary_file(dir.path(), RUN_ID, "ppo");
    std::fs::create_dir_all(&sum_path).expect("block summary.rrd with a directory");

    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).unwrap();
    sink.on_suite_start(&SuiteInfo::new(
        "suite".to_string(),
        vec!["cartpole".to_string()],
        1,
        None,
        RUN_ID.to_string(),
    ));
    let info = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        "cartpole".to_string(),
        1,
    );
    sink.on_trial_start(&info);
    sink.on_metrics(
        &info,
        Boundary::TrainingEpisode { index: 0, step: 5 },
        &[Metric::Scalar {
            name: "rl/loss".to_string(),
            value: 0.2,
        }],
    );
    let tr = TrialSummary::new(info.key, "cartpole".to_string(), 1);
    sink.on_trial_end(&info, &tr);
    let mut suite = SuiteSummary::new("suite".to_string(), 0);
    suite.trials.push(tr);
    sink.on_suite_end(&suite);

    // Remove the blocking directory so `assert_views_match_data` inspects the
    // actual recordings written by the run.
    std::fs::remove_dir(&sum_path).expect("remove decoy summary dir");

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
    assert!(
        layout.views.iter().all(|v| v.class != "TextDocument"),
        "failed summary write must not emit a dangling Summary tab: {layout:#?}"
    );
    assert_eq!(layout.titled("rl/loss").len(), 1);
    // Single metric tab without inline Summary unwraps to a Grid named `cartpole`.
    assert_eq!(layout.root().kind, "Grid");
    assert_eq!(layout.root().name.as_deref(), Some("cartpole"));
}
