//! A fan, read back: five metrics named `<family>/{whisker_lo,q25,median,
//! q75,whisker_hi}` get one view per trial listing them, styled as one fan,
//! and no view or band of their own.

mod common;

use std::path::Path;

use burn::tensor::Device;
use rlevo_core::bounds::Bounds;
use rlevo_core::rate::NonNegativeRate;
use rlevo_environments::landscapes::sphere::Sphere;
use rlevo_evolution::algorithms::ga::{
    GaConfig, GaCrossover, GaReplacement, GaSelection, GeneticAlgorithm,
};
use rlevo_evolution::fitness::FromLandscape;
use rlevo_evolution::strategy::{EvolutionaryLoop, StrategyMetrics};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo_harness::metrics::Metric;
use rlevo_harness::report::{BenchmarkReport, TrialReport};
use rlevo_harness::reporter::{Boundary, Reporter};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{
    Layout, assert_views_match_data, blueprint_file, path, read, read_blueprint, trial_file,
};

const RUN_ID: &str = "00000000000000f1";
const MEMBERS: [&str; 5] = ["whisker_lo", "q25", "median", "q75", "whisker_hi"];

fn scalar(name: &str, value: f64) -> Metric {
    Metric::Scalar {
        name: name.to_string(),
        value,
    }
}

/// Runs `trials` trials of one environment through the sink, each logging
/// `names` at three boundaries, by generation or by training episode.
fn run(dir: &Path, env: &str, trials: usize, names: &[&str], generations: bool) -> Layout {
    let mut sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "fan".to_string(),
        vec![env.to_string()],
        trials,
        None,
        RUN_ID.to_string(),
    ));
    let mut report = BenchmarkReport::new("fan".to_string(), 0);
    for idx in 0..trials {
        let key = TrialKey {
            env_idx: 0,
            trial_idx: idx,
        };
        let info = TrialInfo::new(key, env.to_string(), idx as u64);
        sink.on_trial_start(&info);
        for (index, at) in [1_u32, 2, 3].into_iter().enumerate() {
            let boundary = if generations {
                Boundary::Generation {
                    generation: index + 1,
                }
            } else {
                Boundary::TrainingEpisode {
                    index,
                    step: u64::from(at) * 10,
                }
            };
            let metrics: Vec<Metric> = names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    scalar(
                        name,
                        f64::from(at) + f64::from(u32::try_from(i).expect("few")),
                    )
                })
                .collect();
            sink.on_metrics(&info, boundary, &metrics);
        }
        let trial = TrialReport::new(key, env.to_string(), idx as u64);
        sink.on_trial_end(&info, &trial);
        report.trials.push(trial);
    }
    sink.on_suite_end(&report);
    read_blueprint(&blueprint_file(dir, RUN_ID, "ppo"))
}

fn fan_names(family: &str) -> Vec<String> {
    MEMBERS.iter().map(|m| format!("{family}/{m}")).collect()
}

/// Three seeds of a generation run: a fan view per trial listing exactly
/// that trial's five members, no view titled after a member, and the
/// blueprint matching the data. Best fitness keeps its view and its band;
/// the members have no band.
#[test]
fn each_trial_gets_a_fan_and_a_member_no_view_or_band() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let mut names = fan_names("ea/fitness");
    names.push("ea/best_fitness".to_string());
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let layout = run(dir.path(), "sphere", 3, &refs, true);

    for idx in 0..3 {
        let views = layout.titled(&format!("ea/fitness, trial {idx}"));
        assert_eq!(views.len(), 1, "{layout:#?}");
        let expected: Vec<String> = MEMBERS
            .iter()
            .map(|m| format!("+ /metrics/ea/fitness/{m}/ppo/sphere/{idx}"))
            .collect();
        assert_eq!(views[0].contents, expected);
        assert_eq!(views[0].origin, "/metrics/ea/fitness");
    }
    for m in MEMBERS {
        assert!(
            layout.titled(&format!("ea/fitness/{m}")).is_empty(),
            "a member has no view of its own"
        );
    }
    assert_eq!(layout.titled("ea/best_fitness").len(), 1);
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));

    let band = read(&dir.path().join(RUN_ID).join("ppo.0-sphere.band.rrd"));
    let entities = band.entities();
    assert!(entities.contains("/metrics/ea/best_fitness/ppo/sphere/band/mean"));
    assert!(
        !entities
            .iter()
            .any(|e| e.starts_with("/metrics/ea/fitness/")),
        "{entities:?}"
    );
}

/// A family with three of the five members still draws, listing three.
#[test]
fn a_partial_family_lists_what_it_logged() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let layout = run(dir.path(), "env", 1, &["x/q25", "x/median", "x/q75"], true);
    let views = layout.titled("x, trial 0");
    assert_eq!(views.len(), 1, "{layout:#?}");
    assert_eq!(
        views[0].contents,
        [
            "+ /metrics/x/q25/ppo/env/0",
            "+ /metrics/x/median/ppo/env/0",
            "+ /metrics/x/q75/ppo/env/0",
        ]
    );
}

/// The rule is the names', not the kind's: an episodic trial's metrics
/// named so get a fan too.
#[test]
fn an_episodic_family_gets_a_fan() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let names = fan_names("rl/return");
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let layout = run(dir.path(), "env", 2, &refs, false);
    assert_eq!(layout.titled("rl/return, trial 1").len(), 1, "{layout:#?}");
    assert_views_match_data(&layout, &dir.path().join(RUN_ID));
}

/// Each member is drawn in its trial's colour, the median widest, and
/// named in the legend.
#[test]
fn a_fans_members_are_styled_as_one() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let names = fan_names("ea/fitness");
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    run(dir.path(), "env", 2, &refs, true);
    let rec = read(&trial_file(dir.path(), RUN_ID, "ppo", 0, "env", 1));
    let mut seen = Vec::new();
    for (m, legend, width) in [
        ("whisker_lo", "whisker", 1.0),
        ("q25", "q25", 1.5),
        ("median", "median", 2.5),
        ("q75", "q75", 1.5),
        ("whisker_hi", "whisker", 1.0),
    ] {
        let entity = path(&format!("/metrics/ea/fitness/{m}/ppo/env/1"));
        let names = common::frame_strings(
            &rec,
            &entity,
            rerun::SeriesLines::descriptor_names().component,
        );
        assert_eq!(names, [legend], "{m}");
        let widths = widths(&rec, &entity);
        assert_eq!(widths.len(), 1, "{m}");
        assert!((widths[0] - width).abs() < 1e-6, "{m}: {widths:?}");
        seen.extend(colours(&rec, &entity));
    }
    assert_eq!(seen.len(), 5);
    assert!(seen.iter().all(|c| *c == seen[0]), "one colour: {seen:?}");
    let other = read(&trial_file(dir.path(), RUN_ID, "ppo", 0, "env", 0));
    let first = colours(&other, &path("/metrics/ea/fitness/median/ppo/env/0"));
    assert_ne!(first, [seen[0]], "another trial, another colour");
}

/// Every width a series entity holds.
fn widths(rec: &common::Recorded, entity: &rerun::EntityPath) -> Vec<f32> {
    let component = rerun::SeriesLines::descriptor_widths().component;
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<f32>(component)
                .flat_map(<[_]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Every colour a series entity holds, as packed RGBA.
fn colours(rec: &common::Recorded, entity: &rerun::EntityPath) -> Vec<u32> {
    let component = rerun::SeriesLines::descriptor_colors().component;
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<u32>(component)
                .flat_map(<[_]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Through the harness: three seeds of a GA on `Sphere`. Each trial's fan
/// is drawn from the loop's own `ea/fitness/...` metrics, and every view
/// matches the data.
#[test]
fn a_real_generation_run_draws_its_fans() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("a directory");
    let sphere = || Sphere::new(4).expect("a positive dimension");
    let cfg = EvaluatorConfig {
        num_trials_per_env: 3,
        max_generations: 6,
        num_threads: Some(3),
        ..EvaluatorConfig::default()
    };
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ga")).expect("a sink");
    let report = Evaluator::new(cfg).run_trials(
        "fan",
        &["sphere".into()],
        |_key, seed, _agent| GenerationTrial {
            probe: EvolutionaryLoop::new(
                GeneticAlgorithm::new(),
                GaConfig {
                    pop_size: 16,
                    genome_dim: 4,
                    bounds: Bounds::new(-5.0, 5.0),
                    mutation_sigma: NonNegativeRate::new(0.3),
                    selection: GaSelection::Tournament { size: 2 },
                    crossover: GaCrossover::BlxAlpha {
                        alpha: NonNegativeRate::new(0.5),
                    },
                    replacement: GaReplacement::Elitist { elitism_k: 1 },
                },
                FromLandscape::new(sphere()),
                seed,
                Device::flex(),
                6,
            )
            .expect("valid parameters"),
        },
        &mut sink,
    );
    let run_id = report.run_id.as_deref().expect("a run ID");
    let layout = read_blueprint(&blueprint_file(dir.path(), run_id, "ga"));
    for idx in 0..3 {
        assert_eq!(
            layout.titled(&format!("ea/fitness, trial {idx}")).len(),
            1,
            "{layout:#?}"
        );
    }
    assert_views_match_data(&layout, &dir.path().join(run_id));
    // The fan ascends at every generation, and its median is the report's.
    let rec = read(&trial_file(dir.path(), run_id, "ga", 0, "sphere", 0));
    let series: Vec<Vec<(i64, f64)>> = MEMBERS
        .iter()
        .map(|m| {
            rec.series(
                &path(&format!("/metrics/ea/fitness/{m}/ga/sphere/0")),
                "generation",
            )
        })
        .collect();
    assert_eq!(series[2].len(), 6, "a median per generation");
    for g in 0..6 {
        let at: Vec<f64> = series.iter().map(|s| s[g].1).collect();
        assert!(
            at.windows(2).all(|w| w[0] <= w[1]),
            "generation {}: {at:?}",
            g + 1
        );
    }
    let trial = report
        .trials
        .iter()
        .find(|t| t.key.trial_idx == 0)
        .expect("trial 0");
    let reported = trial.scalars[StrategyMetrics::FITNESS_MEDIAN];
    assert!((series[2][5].1 - reported).abs() < 1e-9);
}
