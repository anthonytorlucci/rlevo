//! Frames, read back from the files: where a scene's parts go, how they are
//! drawn, what is logged once and what is cleared, the series a frame
//! carries, and the view the blueprint gives a trial's frames.
//!
//! Most tests drive the sink by hand with scenes built here, so each rule is
//! checked on a scene made to test it. One runs a real `Evaluator` on the
//! k-armed bandit, so the harness's sampling and the sink meet.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use rerun::external::re_log_types::{EntityPath, TimelineName};
use rlevo_core::agent::Agent;
use rlevo_core::render::{Image, Point2, Rect, Scene};
use rlevo_environments::classic::bandit::KArmedBanditObservation;
use rlevo_environments::classic::bandit::{KArmedBandit, KArmedBanditAction, KArmedBanditConfig};
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig};
use rlevo_harness::report::{BenchmarkReport, EpisodeSummary, Phase, TrialReport};
use rlevo_harness::reporter::{Boundary, Frame, Reporter};
use rlevo_harness::suite::{FrameSampling, Suite, SuiteInfo, TrialInfo, TrialKey};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{Recorded, blueprint_file, path, read, read_blueprint, trial_file};

const RUN_ID: &str = "00000000000000f5";

// ── Driving the sink by hand ────────────────────────────────────────────────

fn key() -> TrialKey {
    TrialKey {
        env_idx: 0,
        trial_idx: 0,
    }
}

fn trial() -> TrialInfo {
    TrialInfo::new(key(), "e".to_string(), 1)
}

/// One frame to hand the sink: its step, reward, components and scene.
struct Sent {
    step: u64,
    episode_step: usize,
    reward: Option<f64>,
    components: BTreeMap<&'static str, f32>,
    scene: Option<Scene>,
}

impl Sent {
    fn drawn(step: u64, scene: Scene) -> Self {
        Self {
            step,
            episode_step: usize::try_from(step).expect("small"),
            reward: (step > 0).then_some(1.0),
            components: BTreeMap::new(),
            scene: Some(scene),
        }
    }
}

/// Records one trial of frames, ends it and the suite, and reads its file.
fn record(dir: &Path, steps: &[Sent]) -> Recorded {
    let mut sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "suite".to_string(),
        vec!["e".to_string()],
        1,
        None,
        RUN_ID.to_string(),
    ));
    let trial = trial();
    sink.on_trial_start(&trial);
    assert!(sink.wants_frames(), "a sink recording a run wants frames");
    for s in steps {
        let frame = Frame::new(
            Phase::Evaluation,
            0,
            s.episode_step,
            s.step,
            s.reward,
            &s.components,
            s.scene.as_ref(),
        );
        sink.on_frame(&trial, &frame);
    }
    sink.on_trial_end(&trial, &TrialReport::new(key(), "e".to_string(), 1));
    sink.on_suite_end(&BenchmarkReport::new("suite".to_string(), 0));
    read(&trial_file(dir, RUN_ID, "ppo", 0, "e", 0))
}

// ── Reading rows back ───────────────────────────────────────────────────────

/// The times of an entity's rows on `timeline`, in order.
fn row_times(rec: &Recorded, entity: &EntityPath, timeline: &str) -> Vec<i64> {
    let timeline = TimelineName::try_new(timeline).expect("a timeline name");
    let mut times: Vec<i64> = rec
        .store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .filter_map(|chunk| {
            chunk
                .timelines()
                .get(&timeline)
                .map(|c| c.times_raw().to_vec())
        })
        .flatten()
        .collect();
    times.sort_unstable();
    times
}

/// An entity's 2-D positions per row, on `frame`.
fn positions(
    rec: &Recorded,
    entity: &EntityPath,
    component: rerun::ComponentIdentifier,
) -> Vec<(i64, Vec<[f32; 2]>)> {
    let frame = TimelineName::try_new("frame").expect("a timeline name");
    let mut rows = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity {
            continue;
        }
        let Some(column) = chunk.timelines().get(&frame) else {
            continue;
        };
        for (time, values) in column
            .times_raw()
            .iter()
            .zip(chunk.iter_slices::<[f32; 2]>(component))
        {
            rows.push((*time, values.to_vec()));
        }
    }
    rows.sort_by_key(|row| row.0);
    rows
}

/// The colours an entity's rows were logged in.
fn colours(rec: &Recorded, entity: &EntityPath, component: rerun::ComponentIdentifier) -> Vec<u32> {
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<u32>(component)
                .flat_map(<[u32]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Every string an entity holds under a component.
fn strings(
    rec: &Recorded,
    entity: &EntityPath,
    component: rerun::ComponentIdentifier,
) -> Vec<String> {
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<String>(component)
                .flatten()
                .map(|text| text.to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// An image entity's bytes per row, on `frame`.
fn image_rows(rec: &Recorded, entity: &EntityPath) -> Vec<(i64, Vec<u8>)> {
    let frame = TimelineName::try_new("frame").expect("a timeline name");
    let component = rerun::Image::descriptor_buffer().component;
    let mut rows = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity {
            continue;
        }
        let Some(column) = chunk.timelines().get(&frame) else {
            continue;
        };
        for (time, bytes) in column
            .times_raw()
            .iter()
            .zip(chunk.iter_slices::<&[u8]>(component))
        {
            rows.push((*time, bytes.iter().flat_map(|b| b.to_vec()).collect()));
        }
    }
    rows.sort_by_key(|row| row.0);
    rows
}

/// An entity's line strips per row, on `frame`.
fn strips(rec: &Recorded, entity: &EntityPath) -> Vec<(i64, Vec<Vec<[f32; 2]>>)> {
    let frame = TimelineName::try_new("frame").expect("a timeline name");
    let component = rerun::LineStrips2D::descriptor_strips().component;
    let mut rows = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity {
            continue;
        }
        let Some(column) = chunk.timelines().get(&frame) else {
            continue;
        };
        for (time, row) in column
            .times_raw()
            .iter()
            .zip(chunk.iter_slices::<&[[f32; 2]]>(component))
        {
            rows.push((*time, row.iter().map(|strip| strip.to_vec()).collect()));
        }
    }
    rows.sort_by_key(|row| row.0);
    rows
}

/// The `frame` times of an entity's clears.
fn clear_times(rec: &Recorded, entity: &EntityPath) -> Vec<i64> {
    let frame = TimelineName::try_new("frame").expect("a timeline name");
    let component = rerun::Clear::descriptor_is_recursive().component;
    let mut times = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity {
            continue;
        }
        let Some(column) = chunk.timelines().get(&frame) else {
            continue;
        };
        for (time, cleared) in column
            .times_raw()
            .iter()
            .zip(chunk.iter_slices::<bool>(component))
        {
            if !cleared.is_empty() {
                times.push(*time);
            }
        }
    }
    times.sort_unstable();
    times
}

fn frame_part(name: &str) -> EntityPath {
    path(&format!("/env/ppo/e/0/{name}"))
}

fn p(x: f32, y: f32) -> Point2 {
    Point2::new(x, y)
}

// ── The tests ───────────────────────────────────────────────────────────────

/// Parts go below `/env/<label>/<env>/<trial>`, `/` making levels, and
/// points, strips and boxes are drawn with `y` negated once: a pole that
/// stands above its hinge in the scene stands above it in the viewer.
#[test]
fn parts_go_below_the_trials_frame_root_with_y_flipped_once() {
    let dir = tempfile::tempdir().unwrap();
    let scene = Scene::new()
        .with_points("hinge", [p(0.5, 0.25)])
        .with_line_strips("pole", [[p(0.5, 0.25), p(0.5, 1.25)]])
        .with_boxes("tiles/wall", [Rect::new(p(0.0, 0.0), p(1.0, 2.0))]);
    let rec = record(dir.path(), &[Sent::drawn(0, scene)]);

    let hinge = positions(
        &rec,
        &frame_part("hinge"),
        rerun::Points2D::descriptor_positions().component,
    );
    assert_eq!(hinge, [(0, vec![[0.5, -0.25]])]);
    let pole = strips(&rec, &frame_part("pole"));
    assert_eq!(
        pole,
        [(0, vec![vec![[0.5, -0.25], [0.5, -1.25]]])],
        "the tip is above, at -1.25"
    );
    let wall = frame_part("tiles/wall");
    assert_eq!(
        positions(&rec, &wall, rerun::Boxes2D::descriptor_centers().component),
        [(0, vec![[0.5, -1.0]])]
    );
    assert_eq!(
        positions(
            &rec,
            &wall,
            rerun::Boxes2D::descriptor_half_sizes().component
        ),
        [(0, vec![[0.5, 1.0]])]
    );
    assert_eq!(
        rec.timelines(&wall),
        ["frame".to_string(), "step".to_string()].into()
    );
}

/// A part that holds still is logged once; a part the scene drops is
/// cleared at the frame it goes, so the viewer stops drawing it; one that
/// comes back is logged again.
#[test]
fn a_still_part_is_logged_once_and_a_dropped_part_is_cleared() {
    let dir = tempfile::tempdir().unwrap();
    let ground = || [[p(-2.0, 0.0), p(2.0, 0.0)]];
    let steps: Vec<Sent> = (0..6)
        .map(|step| {
            let door = if (2..4).contains(&step) {
                "door/open"
            } else {
                "door/locked"
            };
            let x = f32::from(u8::try_from(step).expect("small"));
            let scene = Scene::new()
                .with_line_strips("ground", ground())
                .with_points("agent", [p(x, 0.5)])
                .with_boxes(door, [Rect::new(p(3.0, 0.0), p(4.0, 1.0))]);
            Sent::drawn(step, scene)
        })
        .collect();
    let rec = record(dir.path(), &steps);

    assert_eq!(
        row_times(&rec, &frame_part("ground"), "frame"),
        [0],
        "logged once"
    );
    assert_eq!(
        row_times(&rec, &frame_part("agent"), "frame"),
        [0, 1, 2, 3, 4, 5],
        "moves every frame"
    );
    // Locked at frames 0 and 1, cleared at 2, locked again at 4.
    let locked = frame_part("door/locked");
    assert_eq!(row_times(&rec, &locked, "frame"), [0, 2, 4]);
    assert_eq!(
        positions(
            &rec,
            &locked,
            rerun::Boxes2D::descriptor_centers().component
        )
        .into_iter()
        .map(|(time, _)| time)
        .collect::<Vec<_>>(),
        [0, 4],
        "the row at 2 is a clear"
    );
    assert_eq!(
        clear_times(&rec, &locked),
        [2],
        "cleared when the door opened"
    );
    assert_eq!(
        clear_times(&rec, &frame_part("door/open")),
        [4],
        "and the open door when it shut"
    );
    assert_eq!(
        row_times(&rec, &frame_part("door/open"), "frame"),
        [2, 4],
        "open at 2, cleared at 4"
    );
}

/// Each part gets its own colour, in the order the trial first drew it,
/// and keeps it from frame to frame.
#[test]
fn parts_get_distinct_colours_they_keep() {
    let dir = tempfile::tempdir().unwrap();
    let steps: Vec<Sent> = (0..3)
        .map(|step| {
            let x = f32::from(u8::try_from(step).expect("small"));
            Sent::drawn(
                step,
                Scene::new()
                    .with_points("agent", [p(x, 0.0)])
                    .with_points("goal", [p(5.0, x)]),
            )
        })
        .collect();
    let rec = record(dir.path(), &steps);
    let component = rerun::Points2D::descriptor_colors().component;
    let agent = colours(&rec, &frame_part("agent"), component);
    let goal = colours(&rec, &frame_part("goal"), component);
    assert_eq!(agent.len(), 3);
    assert!(
        agent.iter().all(|c| *c == agent[0]),
        "the agent keeps its colour: {agent:?}"
    );
    assert!(goal.iter().all(|c| *c == goal[0]), "{goal:?}");
    assert_ne!(agent[0], goal[0], "two parts, two colours");
}

/// Labels go with their points and boxes.
#[test]
fn labels_go_with_their_items() {
    let dir = tempfile::tempdir().unwrap();
    let scene = Scene::new()
        .with_labeled_boxes(
            "arms",
            [
                (Rect::new(p(-0.4, 0.0), p(0.4, 1.0)), "arm 0"),
                (Rect::new(p(0.6, 0.0), p(1.4, -0.5)), "arm 1"),
            ],
        )
        .with_labeled_points("cards", [(p(0.0, 2.0), "A"), (p(1.0, 2.0), "7")]);
    let rec = record(dir.path(), &[Sent::drawn(0, scene)]);
    assert_eq!(
        strings(
            &rec,
            &frame_part("arms"),
            rerun::Boxes2D::descriptor_labels().component
        ),
        ["arm 0", "arm 1"]
    );
    assert_eq!(
        strings(
            &rec,
            &frame_part("cards"),
            rerun::Points2D::descriptor_labels().component
        ),
        ["A", "7"]
    );
}

/// An image is logged as it is, row 0 at the top, and each frame's bytes
/// are that frame's: a blank or a stale image fails.
#[test]
fn an_image_is_each_frames_own_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let frame_bytes = |step: u8| -> Vec<u8> {
        (0..96 * 96 * 3)
            .map(|i: usize| u8::try_from(i % 251).expect("below 251").wrapping_add(step))
            .collect()
    };
    let steps: Vec<Sent> = (0..4_u8)
        .map(|step| {
            let image = Image::rgb24(96, 96, frame_bytes(step)).expect("96 × 96 × 3");
            Sent::drawn(u64::from(step), Scene::new().with_image("frame", image))
        })
        .collect();
    let rec = record(dir.path(), &steps);
    let rows = image_rows(&rec, &frame_part("frame"));
    assert_eq!(rows.len(), 4, "a new frame each step");
    for (time, bytes) in rows {
        let step = u8::try_from(time).expect("small");
        assert!(
            bytes == frame_bytes(step),
            "frame {time} holds its own bytes"
        );
    }
}

/// A frame's reward and reward components are series on `step` and
/// `frame`; the frame after `reset` has no reward. An episode's last frame
/// and the next one's first share a `step`, and `frame` tells them apart.
#[test]
fn rewards_and_components_are_series_and_frames_have_their_own_timeline() {
    let dir = tempfile::tempdir().unwrap();
    let mut steps = Vec::new();
    // Two episodes of two steps: steps 0..=2, then 2..=4.
    for (episode_step, step) in [(0, 0), (1, 1), (2, 2), (0, 2), (1, 3), (2, 4)] {
        steps.push(Sent {
            step,
            episode_step,
            reward: (episode_step > 0).then_some(f64::from(u32::try_from(step).expect("small"))),
            components: if episode_step > 0 {
                BTreeMap::from([("shaping", -0.5)])
            } else {
                BTreeMap::new()
            },
            scene: Some(Scene::new().with_points(
                "agent",
                [p(f32::from(u8::try_from(step).expect("small")), 0.0)],
            )),
        });
    }
    let rec = record(dir.path(), &steps);
    let reward = path("/metrics/env/reward/ppo/e/0");
    assert_eq!(
        rec.series(&reward, "step"),
        [(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0)]
    );
    assert_eq!(
        rec.series(&reward, "frame"),
        [(1, 1.0), (2, 2.0), (4, 3.0), (5, 4.0)]
    );
    let shaping = path("/metrics/env/reward_component/shaping/ppo/e/0");
    assert_eq!(
        rec.series(&shaping, "frame"),
        [(1, -0.5), (2, -0.5), (4, -0.5), (5, -0.5)]
    );
    // The agent: the terminal frame at step 2 (frame 2) and the reset frame
    // at step 2 (frame 3) are both there on `frame`.
    let agent = positions(
        &rec,
        &frame_part("agent"),
        rerun::Points2D::descriptor_positions().component,
    );
    let xs: Vec<(i64, f32)> = agent.into_iter().map(|(t, v)| (t, v[0][0])).collect();
    assert_eq!(
        xs,
        [(0, 0.0), (1, 1.0), (2, 2.0), (4, 3.0), (5, 4.0)],
        "frame 3 is unchanged from 2"
    );
}

/// A scalar part is a series at `env/<name>`, one value per name, with its
/// names given once; a single value is a series with no names.
#[test]
fn a_scalar_part_is_a_named_series() {
    let dir = tempfile::tempdir().unwrap();
    let steps: Vec<Sent> = (0..3)
        .map(|step| {
            let s = f64::from(u32::try_from(step).expect("small"));
            Sent::drawn(
                step,
                Scene::new()
                    .with_scalars("arm_mean", [("arm 0", s), ("arm 1", -s)])
                    .with_scalar("x_position", 2.0 * s),
            )
        })
        .collect();
    let rec = record(dir.path(), &steps);
    let means = path("/metrics/env/arm_mean/ppo/e/0");
    assert_eq!(
        rec.series(&means, "frame"),
        [
            (0, 0.0),
            (0, -0.0),
            (1, 1.0),
            (1, -1.0),
            (2, 2.0),
            (2, -2.0)
        ]
    );
    assert_eq!(
        strings(
            &rec,
            &means,
            rerun::SeriesLines::descriptor_names().component
        ),
        ["arm 0", "arm 1"]
    );
    let x = path("/metrics/env/x_position/ppo/e/0");
    assert_eq!(rec.series(&x, "step"), [(0, 0.0), (1, 2.0), (2, 4.0)]);
}

/// Every series the sink writes, the episode metrics included, is drawn by
/// the least and greatest value under each pixel, given once, so a sparse
/// spike is not averaged away on a long run.
#[test]
fn every_series_is_drawn_min_max() {
    let dir = tempfile::tempdir().unwrap();
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).expect("a sink");
    sink.on_suite_start(&SuiteInfo::new(
        "suite".to_string(),
        vec!["e".to_string()],
        1,
        None,
        RUN_ID.to_string(),
    ));
    let trial = trial();
    sink.on_trial_start(&trial);
    for step in 0..3_u32 {
        let none = BTreeMap::new();
        let components = BTreeMap::from([("ctrl", 0.1)]);
        let scene = Scene::new().with_scalar("x_position", f64::from(step));
        sink.on_frame(
            &trial,
            &Frame::new(
                Phase::Evaluation,
                0,
                step as usize,
                u64::from(step),
                (step > 0).then_some(1.0),
                if step > 0 { &components } else { &none },
                Some(&scene),
            ),
        );
    }
    sink.on_episode(
        &trial,
        &EpisodeSummary::new(
            Phase::Evaluation,
            0,
            2.0,
            2,
            rlevo_core::environment::EpisodeStatus::Terminated,
        ),
    );
    sink.on_metrics(
        &trial,
        Boundary::EvaluationEpisode { index: 0, step: 2 },
        &[rlevo_harness::metrics::Metric::Scalar {
            name: "rl/loss".to_string(),
            value: 0.5,
        }],
    );
    sink.on_trial_end(&trial, &TrialReport::new(key(), "e".to_string(), 1));
    sink.on_suite_end(&BenchmarkReport::new("suite".to_string(), 0));

    let rec = read(&trial_file(dir.path(), RUN_ID, "ppo", 0, "e", 0));
    let policy = rerun::SeriesLines::descriptor_aggregation_policy().component;
    let series: Vec<EntityPath> = rec
        .store
        .all_entities_sorted()
        .into_iter()
        .filter(|entity| entity.to_string().starts_with("/metrics/"))
        .collect();
    let names: Vec<String> = series.iter().map(ToString::to_string).collect();
    for expected in [
        "/metrics/env/reward/ppo/e/0",
        "/metrics/env/reward_component/ctrl/ppo/e/0",
        "/metrics/env/x_position/ppo/e/0",
        "/metrics/episode_return/eval/ppo/e/0",
        "/metrics/episode_length/eval/ppo/e/0",
        "/metrics/rl/loss/ppo/e/0",
    ] {
        assert!(
            names.iter().any(|n| n == expected),
            "{expected} in {names:?}"
        );
    }
    let min_max = rerun::components::AggregationPolicy::MinMax as u8;
    for entity in &series {
        let policies: Vec<u8> = rec
            .store
            .iter_physical_chunks()
            .filter(|chunk| chunk.entity_path() == entity && chunk.is_static())
            .flat_map(|chunk| {
                chunk
                    .iter_slices::<u8>(policy)
                    .flat_map(<[u8]>::to_vec)
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(policies, [min_max], "{entity}: one style, min/max");
    }
}

/// A part's name with empty levels drops them, and an empty name is `_`.
#[test]
fn empty_name_levels_are_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let scene = Scene::new()
        .with_points("", [p(0.0, 0.0)])
        .with_points("/tiles//lava/", [p(1.0, 0.0)]);
    let rec = record(dir.path(), &[Sent::drawn(0, scene)]);
    let entities = rec.entities();
    assert!(entities.contains("/env/ppo/e/0/_"), "{entities:?}");
    assert!(entities.contains("/env/ppo/e/0/tiles/lava"), "{entities:?}");
}

/// The blueprint gives a trial that drew frames a 2-D view, first in its
/// environment's tab, rooted at its frame root, with the scene's bounds
/// flipped as its points are.
#[test]
fn the_blueprint_gives_a_drawn_trial_a_frame_view() {
    let dir = tempfile::tempdir().unwrap();
    let scene = Scene::new()
        .with_points("agent", [p(0.0, 0.5)])
        .with_bounds(Rect::new(p(-2.0, -0.5), p(2.0, 1.5)));
    let mut steps = vec![Sent::drawn(0, scene.clone())];
    steps.push(Sent::drawn(1, scene));
    record(dir.path(), &steps);

    let layout = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    let spatial: Vec<_> = layout.views.iter().filter(|v| v.class == "2D").collect();
    assert_eq!(spatial.len(), 1, "{layout:#?}");
    let view = spatial[0];
    assert_eq!(view.origin, "/env/ppo/e/0");
    assert_eq!(view.contents, ["$origin/**"]);
    assert_eq!(view.title, "e, trial 0");
    let root = layout.root();
    assert_eq!(
        root.contents.first(),
        Some(&view.entity),
        "the frame view comes first"
    );
    assert_eq!(view.visual_bounds, Some(([-2.0, 2.0], [-1.5, 0.5])));
    common::assert_views_match_data(&layout, &dir.path().join(RUN_ID));
}

// ── Through the harness ─────────────────────────────────────────────────────

struct PullFirst;

impl<const K: usize> Agent<KArmedBanditObservation, KArmedBanditAction<K>> for PullFirst {
    fn act(&mut self, _: &KArmedBanditObservation, _: &mut dyn rand::Rng) -> KArmedBanditAction<K> {
        KArmedBanditAction::new(0).expect("arm 0 exists")
    }
}

/// A suite with a scene, run through the `Evaluator`: the first trial of
/// each environment draws, the others do not, and the drawn trial's file
/// holds its bars, its arm means and its rewards.
#[test]
fn a_suite_with_a_scene_draws_its_first_trial() {
    let dir = tempfile::tempdir().unwrap();
    let suite = Suite::new("bandits")
        .with_env("bandit", |seed| {
            KArmedBandit::<3>::with_config(KArmedBanditConfig { max_steps: 5, seed })
                .expect("valid config")
        })
        .with_scene(rlevo_core::render::SceneSource::scene)
        .with_frames(FrameSampling::default().every(2));
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ppo")).expect("a sink");
    let cfg = EvaluatorConfig {
        num_episodes: 2,
        num_trials_per_env: 2,
        max_steps: 5,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let report = Evaluator::new(cfg).run_suite(&suite, |_| PullFirst, &mut sink);
    let run_dir = dir.path().join(report.run_id.as_deref().expect("a run ID"));

    let first = read(&run_dir.join("ppo.0-bandit.0.rrd"));
    let second = read(&run_dir.join("ppo.0-bandit.1.rrd"));
    assert!(
        first.entities().iter().any(|e| e.starts_with("/env/")),
        "{:?}",
        first.entities()
    );
    assert!(
        !second.entities().iter().any(|e| e.starts_with("/env/")),
        "{:?}",
        second.entities()
    );
    // The bars hold still (a stationary bandit): one row. The means are a
    // series: two episodes of six frames each, at stride 2 the scene on
    // steps 0, 2 and 4 of each.
    let arms = path("/env/ppo/bandit/0/arms");
    assert_eq!(first.chunks(&arms), 1);
    assert_eq!(row_times(&first, &arms, "frame").len(), 1);
    let means = path("/metrics/env/arm_mean/ppo/bandit/0");
    assert_eq!(
        first.series(&means, "frame").len(),
        3 * 6,
        "three arms, six drawn frames"
    );
    let reward = path("/metrics/env/reward/ppo/bandit/0");
    assert_eq!(
        first.series(&reward, "frame").len(),
        10,
        "every step's reward, stride or not"
    );

    let layout = read_blueprint(&blueprint_file(
        dir.path(),
        report.run_id.as_deref().unwrap(),
        "ppo",
    ));
    let spatial: Vec<_> = layout.views.iter().filter(|v| v.class == "2D").collect();
    assert_eq!(spatial.len(), 1, "trial 0 only");
    assert_eq!(spatial[0].origin, "/env/ppo/bandit/0");
    common::assert_views_match_data(&layout, &run_dir);
}
