//! Read-back and writer-mutant verification for generation 3-D spatial views:
//! 2-D heightfield landscapes (`Mesh3D` + `Points3D`), `D > 3` Gaussian genome
//! clouds (`Points3D`), Viridis/Plasma scalar colormapping, bitwise static
//! `Mesh3D` deduplication, non-deduplicated temporal `Points3D`, cross-primitive
//! clearing, and generation-only `VisibleTimeRanges` cursor-relative trails
//! (ADR 0125; `S111`, `S122`, `S124`, `S125`).

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use burn::tensor::Device;
use rerun::RecordingStreamBuilder;
use rerun::external::re_log_msg::{BlueprintActivationCommand, LogMsg};
use rerun::external::re_log_types::RecordingId;
use rerun::external::re_sdk_types::blueprint::archetypes::{
    ContainerBlueprint, LineGrid3D, PanelBlueprint, TimePanelBlueprint, ViewBlueprint,
    ViewContents, ViewportBlueprint, VisibleTimeRanges,
};
use rerun::external::re_sdk_types::blueprint::components::{
    ContainerKind, IncludedContent, PanelState, QueryExpression, RootContainer, TimelineName,
    ViewClass, VisibleTimeRange as VisibleTimeRangeComp,
};
use rerun::external::re_sdk_types::components::{Name, Plane3D, Visible};
use rerun::external::re_sdk_types::encodings::{Bool, Uuid};
use rerun::external::re_types_core::encodings::{
    TimeInt, TimeRange, TimeRangeBoundary, Utf8, VisibleTimeRange as VisibleTimeRangeData,
};

use rlevo_core::bounds::Bounds;
use rlevo_core::rate::NonNegativeRate;
use rlevo_core::render::{Point2, Point3, Pose3, Rect, Scene, Shape3D};
use rlevo_environments::landscapes::sphere::Sphere;
use rlevo_evolution::algorithms::ga::{
    GaConfig, GaCrossover, GaReplacement, GaSelection, GeneticAlgorithm,
};
use rlevo_evolution::fitness::FromLandscape;
use rlevo_evolution::scene::{GenomeCloudScene, LandscapeScene};
use rlevo_evolution::strategy::EvolutionaryLoop;
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo_harness::sink::{Boundary, Frame, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{
    Layout, Recorded, assert_views_match_data, blueprint_file, path, points3d_rows, read,
    read_blueprint, static_components, static_mesh3d, static_mesh3d_wire_rows, trial_file,
};

fn assert_generation_3d_blueprint(layout: &Layout, expected_origin: &str) {
    assert!(layout.make_default && !layout.make_active);
    assert_eq!(layout.timeline.as_deref(), Some("generation"));

    let view = layout
        .views
        .iter()
        .find(|v| v.class == "3D" && v.origin == expected_origin)
        .unwrap_or_else(|| panic!("missing 3D view at {expected_origin}: {layout:#?}"));
    assert_eq!(view.line_grid_visible, Some(true));
    assert_eq!(view.line_grid_plane, Some([0.0, 0.0, 1.0, 0.0]));
    assert_eq!(
        view.visible_time_ranges,
        vec![(
            "generation".to_string(),
            TimeRange {
                start: TimeRangeBoundary::CursorRelative(TimeInt(-10)),
                end: TimeRangeBoundary::CursorRelative(TimeInt(0)),
            }
        )],
        "generation 3-D view must carry -10..=0 VisibleTimeRanges on `generation`"
    );
}

fn assert_episodic_3d_has_no_visible_time_ranges(layout: &Layout, expected_origin: &str) {
    let view = layout
        .views
        .iter()
        .find(|v| v.class == "3D" && v.origin == expected_origin)
        .unwrap_or_else(|| panic!("missing episodic 3D view at {expected_origin}: {layout:#?}"));
    assert!(
        view.visible_time_ranges.is_empty(),
        "episodic 3-D views must not carry VisibleTimeRanges: {:?}",
        view.visible_time_ranges
    );
}

fn assert_single_static_mesh_and_colors(rrd_path: &Path, rec: &Recorded, mesh_entity: &str) {
    let entity = path(mesh_entity);
    let wire_rows = static_mesh3d_wire_rows(rrd_path, &entity);
    assert_eq!(
        wire_rows, 1,
        "static Mesh3D at {mesh_entity} must be written once on the wire (got {wire_rows} rows)"
    );
    let mesh = static_mesh3d(rec, &entity).expect("static Mesh3D present");
    assert_eq!(
        mesh.temporal_chunks, 0,
        "Mesh3D must have 0 temporal chunks"
    );
    assert_ne!(mesh.vertices.len(), 0, "mesh must carry vertices");
    assert_ne!(mesh.triangles.len(), 0, "mesh must carry triangles");
    assert_eq!(mesh.normals.len(), mesh.vertices.len());
    assert_eq!(
        mesh.colors.len(),
        mesh.vertices.len(),
        "valued Mesh3D must carry per-vertex Viridis colours"
    );
    assert!(
        mesh.colors.iter().any(|&c| c != mesh.colors[0]),
        "non-constant heightfield must span distinct Viridis colours"
    );
    assert!(
        mesh.normals.iter().all(|n| n[2] > 0.0),
        "CCW +z-up heightfield normals must point upward (+z)"
    );
}

fn assert_points_colormap_and_radii(rec: &Recorded, pts_entity: &str, expected_gens: &[i64]) {
    let rows = points3d_rows(rec, &path(pts_entity), "generation");
    let gens: Vec<i64> = rows.iter().map(|r| r.time).collect();
    assert_eq!(gens, expected_gens, "Points3D generation timeline mismatch");
    for row in &rows {
        assert_ne!(
            row.positions.len(),
            0,
            "points row at gen {} must not be empty",
            row.time
        );
        assert_eq!(
            row.colors.len(),
            row.positions.len(),
            "valued Points3D must carry per-point Plasma colours at gen {}",
            row.time
        );
        assert_eq!(
            row.radii,
            vec![rerun::components::Radius::new_ui_points(4.5)]
        );
    }
}

/// End-to-end 2-D `Sphere` `LandscapeScene` through `GenerationTrial::with_scene`
/// and `RerunSink`: verifies single wire-level static `Mesh3D`, Viridis vertex
/// colours, `+z` normals, temporal `Points3D` with Plasma colours on `"generation"`,
/// `ViewCoordinates::RIGHT_HAND_Z_UP`, and `.rbl` `Spatial3DView` + `VisibleTimeRanges`.
#[test]
fn landscape_2d_heightfield_and_population_round_trip() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let sphere = Sphere::new(2).expect("dim >= 1");
    let bounds = Bounds::new(-5.0, 5.0);
    let landscape_scene =
        Arc::new(LandscapeScene::with_resolution(&sphere, bounds, bounds, 8).expect("valid"));

    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "ga")).expect("sink");
    let cfg = EvaluatorConfig {
        num_trials_per_env: 2,
        max_generations: 6,
        base_seed: 2026,
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    };
    let summary = Evaluator::new(cfg).run_trials(
        "sphere-heightfield",
        &["sphere-d2".into()],
        |key, seed, _| {
            let evo_loop = EvolutionaryLoop::new(
                GeneticAlgorithm::new(),
                GaConfig {
                    pop_size: 8,
                    genome_dim: 2,
                    bounds,
                    mutation_sigma: NonNegativeRate::new(0.3),
                    selection: GaSelection::Tournament { size: 2 },
                    crossover: GaCrossover::BlxAlpha {
                        alpha: NonNegativeRate::new(0.5),
                    },
                    replacement: GaReplacement::Elitist { elitism_k: 1 },
                },
                FromLandscape::new(Sphere::new(2).expect("dim >= 1")),
                seed,
                Device::flex(),
                6,
            )
            .expect("valid GA params");
            let trial = GenerationTrial::new(evo_loop);
            if key.trial_idx == 0 {
                let scene = Arc::clone(&landscape_scene);
                trial.with_scene(move |l| scene.scene(l), 1)
            } else {
                trial
            }
        },
        &mut sink,
    );

    let run_id = summary.run_id.as_deref().expect("run_id");
    let rrd_path = trial_file(dir.path(), run_id, "ga", 0, "sphere-d2", 0);
    let rec = read(&rrd_path);

    let (coords, temporal_coords) = static_components::<rerun::components::ViewCoordinates>(
        &rec,
        &path("/env/sphere-d2/ga/0"),
        rerun::ViewCoordinates::descriptor_xyz().component,
    );
    assert_eq!(temporal_coords, 0);
    assert_eq!(coords, vec![vec![rerun::components::ViewCoordinates::RFU]]);

    assert_single_static_mesh_and_colors(&rrd_path, &rec, "/env/sphere-d2/ga/0/landscape");
    assert_points_colormap_and_radii(&rec, "/env/sphere-d2/ga/0/population", &[1, 2, 3, 4, 5, 6]);

    // Blueprint checks: Horizontal split, Spatial3DView, LineGrid3D, VisibleTimeRanges.
    let bp = read_blueprint(&blueprint_file(dir.path(), run_id, "ga"));
    assert_views_match_data(&bp, &dir.path().join(run_id));
    assert_generation_3d_blueprint(&bp, "/env/sphere-d2/ga/0");
    assert_eq!(bp.root().kind, "Horizontal");
}

/// End-to-end 10-D `GenomeCloudScene` with `stride = 2`: verifies `Points3D`-only
/// 3-D registration (`ViewCoordinates::RIGHT_HAND_Z_UP`), odd-generation sampling
/// (`1, 3, 5`), deterministic seeded projection across two runs, and `.rbl` trail.
#[test]
fn genome_cloud_10d_stride_and_deterministic_projection() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let run_once = |dir: &Path| {
        let cloud = Arc::new(GenomeCloudScene::new(10, 777).expect("valid"));
        let mut sink = RerunSink::new(RerunConfig::new(dir, "ga")).expect("sink");
        let cfg = EvaluatorConfig {
            num_trials_per_env: 1,
            max_generations: 6,
            base_seed: 99,
            num_threads: Some(1),
            ..EvaluatorConfig::default()
        };
        let summary = Evaluator::new(cfg).run_trials(
            "sphere-cloud",
            &["sphere-d10".into()],
            |_key, seed, _| {
                let evo_loop = EvolutionaryLoop::new(
                    GeneticAlgorithm::new(),
                    GaConfig::default_for(6, 10),
                    FromLandscape::new(Sphere::new(10).expect("dim >= 1")),
                    seed,
                    Device::flex(),
                    6,
                )
                .expect("valid GA params");
                let c = Arc::clone(&cloud);
                GenerationTrial::new(evo_loop).with_scene(move |l| c.scene(l), 2)
            },
            &mut sink,
        );
        let run_id = summary.run_id.expect("run_id");
        let rrd_path = trial_file(dir, &run_id, "ga", 0, "sphere-d10", 0);
        let rec = read(&rrd_path);
        let bp = read_blueprint(&blueprint_file(dir, &run_id, "ga"));
        (run_id, rec, bp)
    };

    let dir_a = tempfile::tempdir().expect("dir_a");
    let dir_b = tempfile::tempdir().expect("dir_b");
    let (run_a, rec_a, bp_a) = run_once(dir_a.path());
    let (_run_b, rec_b, _bp_b) = run_once(dir_b.path());

    // Points3D-only trial must still emit static ViewCoordinates::RIGHT_HAND_Z_UP.
    let (coords, _) = static_components::<rerun::components::ViewCoordinates>(
        &rec_a,
        &path("/env/sphere-d10/ga/0"),
        rerun::ViewCoordinates::descriptor_xyz().component,
    );
    assert_eq!(coords, vec![vec![rerun::components::ViewCoordinates::RFU]]);

    assert_points_colormap_and_radii(&rec_a, "/env/sphere-d10/ga/0/population", &[1, 3, 5]);
    assert_views_match_data(&bp_a, &dir_a.path().join(&run_a));
    assert_generation_3d_blueprint(&bp_a, "/env/sphere-d10/ga/0");

    let rows_a = points3d_rows(
        &rec_a,
        &path("/env/sphere-d10/ga/0/population"),
        "generation",
    );
    let rows_b = points3d_rows(
        &rec_b,
        &path("/env/sphere-d10/ga/0/population"),
        "generation",
    );
    assert_eq!(
        rows_a.iter().map(|r| &r.positions).collect::<Vec<_>>(),
        rows_b.iter().map(|r| &r.positions).collect::<Vec<_>>(),
        "fixed seeded Gaussian projection must repeat bit-identically"
    );
}

/// Stationary `Points3D` is never deduplicated across generations (keeping
/// cursor-relative `VisibleTimeRanges` populated), while a `NaN`-valued static
/// `Mesh3D` deduplicates cleanly to 1 wire-level static row via bitwise equality.
#[test]
fn stationary_points3d_logs_every_gen_and_nan_mesh_deduplicates_bitwise() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "const")).expect("sink");
    let suite = SuiteInfo::new(
        "dedup".to_string(),
        vec!["nan-surf".to_string()],
        1,
        None,
        "0000000000000aa1".to_string(),
    );
    let trial = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        "nan-surf".to_string(),
        0,
    );
    sink.on_suite_start(&suite);
    sink.on_trial_start(&trial);

    let mesh_verts = [
        (Point3::new(0.0, 0.0, 0.0), 0.0_f32),
        (Point3::new(1.0, 0.0, 0.0), f32::NAN),
        (Point3::new(0.0, 1.0, 0.0), 1.0_f32),
    ];
    let static_pts = [(Point3::new(0.25, 0.25, 0.1), 1.0_f32)];
    for generation in 1..=5 {
        let scene = Scene::new()
            .with_valued_mesh3d("landscape", mesh_verts, [[0, 1, 2]])
            .with_valued_points3d("population", static_pts);
        sink.on_scene(&trial, Boundary::Generation { generation }, &scene);
    }
    sink.on_trial_end(&trial, &TrialSummary::new(trial.key, "nan-surf".into(), 0));
    sink.on_suite_end(&SuiteSummary::new("dedup".into(), 0));

    let rrd_path = trial_file(dir.path(), "0000000000000aa1", "const", 0, "nan-surf", 0);
    let rec = read(&rrd_path);

    assert_eq!(
        static_mesh3d_wire_rows(&rrd_path, &path("/env/nan-surf/const/0/landscape")),
        1,
        "bitwise Static3D::Mesh equality must keep NaN-valued Mesh3D at exactly 1 static wire row"
    );
    let rows = points3d_rows(
        &rec,
        &path("/env/nan-surf/const/0/population"),
        "generation",
    );
    assert_eq!(
        rows.iter().map(|r| r.time).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5],
        "identical consecutive Points3D must still log every generation for VisibleTimeRanges"
    );
}

fn temporal_clear_steps<C: rerun::Component>(
    rec: &Recorded,
    entity: &rerun::EntityPath,
    comp: rerun::ComponentIdentifier,
) -> Vec<i64> {
    let tl = rerun::external::re_log_types::TimelineName::try_new("step").expect("timeline");
    let mut steps: Vec<i64> = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity || chunk.is_static() {
            continue;
        }
        for ((time, _), vals) in chunk
            .iter_component_indices(tl, comp)
            .zip(chunk.iter_component::<C>(comp))
        {
            if vals.is_empty() {
                steps.push(time.as_i64());
            }
        }
    }
    steps.sort_unstable();
    steps
}

fn assert_cross_primitive_clears(rec: &Recorded, entity: &rerun::EntityPath) {
    // Static Mesh3D, Ellipsoids3D, and Boxes3D must all end cleared (empty latest static batch).
    let (mesh_batches, _) = static_components::<rerun::components::Position3D>(
        rec,
        entity,
        rerun::Mesh3D::descriptor_vertex_positions().component,
    );
    assert!(
        mesh_batches.last().is_some_and(Vec::is_empty),
        "stale static Mesh3D must be cleared on overwrite: {mesh_batches:?}"
    );
    for comp in [
        rerun::Ellipsoids3D::descriptor_half_sizes().component,
        rerun::Boxes3D::descriptor_half_sizes().component,
    ] {
        let (batches, _) = static_components::<rerun::components::HalfSize3D>(rec, entity, comp);
        assert!(
            batches.last().is_some_and(Vec::is_empty),
            "stale static component {comp} must be cleared on overwrite: {batches:?}"
        );
    }

    // Temporal clears must fire at every cross-primitive transition:
    // - Points3D::clear_fields() at steps 1 (Points3D->TwoD), 5 (Points3D->Mesh3D), 8 (Points3D->TwoD)
    // - Points2D::clear_fields() at step 2 (TwoD->Body3D)
    // - Transform3D::clear_fields() at steps 3 (Body3D->Mesh3D) and 7 (Body3D->Points3D)
    assert_eq!(
        temporal_clear_steps::<rerun::components::Position3D>(
            rec,
            entity,
            rerun::Points3D::descriptor_positions().component,
        ),
        vec![1, 5, 8],
        "Points3D must emit temporal clears on overwrite"
    );
    assert_eq!(
        temporal_clear_steps::<rerun::components::Position2D>(
            rec,
            entity,
            rerun::Points2D::descriptor_positions().component,
        ),
        vec![2],
        "Points2D must emit temporal clear on overwrite by Body3D"
    );
    assert_eq!(
        temporal_clear_steps::<rerun::components::Translation3D>(
            rec,
            entity,
            rerun::Transform3D::descriptor_translation().component,
        ),
        vec![3, 7],
        "Transform3D must emit temporal clears on overwrite by Mesh3D and Points3D"
    );
}

/// Cross-primitive overwrites at a single path clear outgoing static and
/// temporal archetypes symmetrically across all 4 kinds (`Points3D`, `Mesh3D`,
/// `Body3D`, `TwoD`), and episodic 3-D views carry no `VisibleTimeRanges`.
#[test]
fn cross_primitive_overwrites_clear_cleanly_and_episodic_has_no_trails() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "mix")).expect("sink");
    let suite = SuiteInfo::new(
        "transitions".to_string(),
        vec!["morph".to_string()],
        1,
        None,
        "0000000000000aa2".to_string(),
    );
    let trial = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        "morph".to_string(),
        0,
    );
    sink.on_suite_start(&suite);
    sink.on_trial_start(&trial);

    let none = BTreeMap::new();
    let mesh = [
        (Point3::new(0.0, 0.0, 0.0), 0.0),
        (Point3::new(1.0, 0.0, 0.0), 0.5),
        (Point3::new(0.0, 1.0, 0.0), 1.0),
    ];
    let scenes = [
        // 0: Points3D -> 1: TwoD -> 2: Body3D -> 3: Mesh3D -> 4: Points3D -> 5: Mesh3D -> 6: Body3D -> 7: Points3D
        Scene::new().with_points3d("p", [Point3::new(0.0, 0.0, 0.0)]),
        Scene::new().with_points("p", [Point2::new(1.0, 1.0)]),
        Scene::new().with_body3d("p", Shape3D::sphere(0.2), Pose3::IDENTITY),
        Scene::new().with_valued_mesh3d("p", mesh, [[0, 1, 2]]),
        Scene::new().with_points3d("p", [Point3::new(1.0, 0.0, 0.0)]),
        Scene::new().with_valued_mesh3d("p", mesh, [[0, 1, 2]]),
        Scene::new().with_body3d("p", Shape3D::cuboid([0.1, 0.1, 0.1]), Pose3::IDENTITY),
        Scene::new().with_points3d("p", [Point3::new(2.0, 0.0, 0.0)]),
        Scene::new().with_boxes(
            "p",
            [Rect::new(Point2::new(0.0, 0.0), Point2::new(1.0, 1.0))],
        ),
    ];
    for (idx, scene) in scenes.iter().enumerate() {
        sink.on_frame(
            &trial,
            &Frame::new(
                Phase::Evaluation,
                0,
                idx,
                idx as u64,
                None,
                &none,
                Some(scene),
            ),
        );
    }
    let ep = EpisodeSummary::new(
        Phase::Evaluation,
        0,
        1.0,
        scenes.len(),
        rlevo_core::environment::EpisodeStatus::Terminated,
    );
    sink.on_episode(&trial, &ep);
    sink.on_trial_end(&trial, &TrialSummary::new(trial.key, "morph".into(), 0));
    sink.on_suite_end(&SuiteSummary::new("transitions".into(), 0));

    let rrd_path = trial_file(dir.path(), "0000000000000aa2", "mix", 0, "morph", 0);
    let rec = read(&rrd_path);
    let entity = path("/env/morph/mix/0/p");
    assert_cross_primitive_clears(&rec, &entity);

    // Episodic 3-D view must carry zero VisibleTimeRanges.
    let bp = read_blueprint(&blueprint_file(dir.path(), "0000000000000aa2", "mix"));
    assert_episodic_3d_has_no_visible_time_ranges(&bp, "/env/morph/mix/0");
}

// ── Writer mutants (S111): one failing mutant per rule ──────────────────────

/// Helper that writes a synthetic `.rbl` with a single `"3D"` view and custom
/// `VisibleTimeRanges` (or none), exercising the same blueprint reader/assertions.
fn write_mutant_blueprint(path: &Path, timeline: &str, origin: &str, vtr: Option<(&str, i64)>) {
    let (stream, messages) = RecordingStreamBuilder::new("rlevo-generation:mut")
        .enabled(true)
        .recording_id(RecordingId::random())
        .blueprint()
        .memory()
        .expect("memory blueprint");
    stream.set_time_sequence("blueprint", 0);

    let view_id = "00000000-0000-0000-0000-000000000001";
    let view_path = format!("view/{view_id}");
    stream
        .log(
            format!("{view_path}/ViewContents"),
            &ViewContents::new([QueryExpression("$origin/**".into())]),
        )
        .unwrap();
    stream
        .log(
            view_path.clone(),
            &ViewBlueprint::new(ViewClass("3D".into()))
                .with_display_name(Name("mut, trial 0".into()))
                .with_space_origin(origin),
        )
        .unwrap();
    stream
        .log(
            format!("{view_path}/LineGrid3D"),
            &LineGrid3D::new()
                .with_visible(Visible(Bool(true)))
                .with_plane(Plane3D::XY),
        )
        .unwrap();
    if let Some((tl, back)) = vtr {
        stream
            .log(
                format!("{view_path}/VisibleTimeRanges"),
                &VisibleTimeRanges::new([VisibleTimeRangeComp(VisibleTimeRangeData {
                    timeline: Utf8::from(tl),
                    range: TimeRange {
                        start: TimeRangeBoundary::CursorRelative(TimeInt(-back)),
                        end: TimeRangeBoundary::CursorRelative(TimeInt(0)),
                    },
                })]),
            )
            .unwrap();
    }

    let root_bytes = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
    let root_path = "container/00000000-0000-0000-0000-000000000002";
    stream
        .log(
            root_path,
            &ContainerBlueprint::new(ContainerKind::Grid)
                .with_display_name(Name("mut".into()))
                .with_contents([IncludedContent(format!("/{view_path}").into())]),
        )
        .unwrap();
    stream
        .log(
            "viewport",
            &ViewportBlueprint::new()
                .with_root_container(RootContainer(Uuid { bytes: root_bytes })),
        )
        .unwrap();
    stream
        .log(
            "blueprint_panel",
            &PanelBlueprint::new().with_state(PanelState::Expanded),
        )
        .unwrap();
    stream
        .log(
            "selection_panel",
            &PanelBlueprint::new().with_state(PanelState::Collapsed),
        )
        .unwrap();
    stream
        .log(
            "time_panel",
            &TimePanelBlueprint::new()
                .with_state(PanelState::Expanded)
                .with_timeline(TimelineName(timeline.into())),
        )
        .unwrap();

    let msgs = messages.take();
    let blueprint_id = msgs
        .iter()
        .find_map(|m| match m {
            LogMsg::SetStoreInfo(info) => Some(info.info.store_id.clone()),
            _ => None,
        })
        .expect("blueprint store info");
    let activation = BlueprintActivationCommand {
        blueprint_id,
        make_active: false,
        make_default: true,
    };

    let out = RecordingStreamBuilder::new("rlevo-generation:mut")
        .enabled(true)
        .save(path)
        .expect("save mutant rbl");
    out.send_blueprint(msgs, activation);
    out.flush_blocking().expect("flush mutant rbl");
}

/// Mutant 1: logging static `Mesh3D` twice (forgetting deduplication) fails the
/// wire-level `static_mesh3d_wire_rows == 1` check even though `ChunkStore`
/// would have silently overwritten the first chunk.
#[test]
#[should_panic(expected = "must be written once on the wire")]
fn mutant_duplicate_static_mesh3d_fails_wire_row_check() {
    let dir = tempfile::tempdir().expect("temp dir");
    let rrd = dir.path().join("dup_mesh.rrd");
    let stream = RecordingStreamBuilder::new("rlevo-generation:mut")
        .enabled(true)
        .recording_id("mut")
        .save(&rrd)
        .expect("save");
    let mesh = rerun::Mesh3D::new([[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        .with_triangle_indices([[0_u32, 1, 2]])
        .with_vertex_normals([[0.0_f32, 0.0, 1.0]; 3])
        .with_vertex_colors([
            rerun::Color::from_rgb(68, 1, 84),
            rerun::Color::from_rgb(33, 145, 140),
            rerun::Color::from_rgb(253, 231, 37),
        ]);
    // Write twice: ChunkBatcher merges into 1 chunk with 2 rows; wire row check catches it.
    stream.log_static("/env/mut/ga/0/landscape", &mesh).unwrap();
    stream.log_static("/env/mut/ga/0/landscape", &mesh).unwrap();
    stream.flush_blocking().unwrap();

    let rec = read(&rrd);
    assert_single_static_mesh_and_colors(&rrd, &rec, "/env/mut/ga/0/landscape");
}

/// Mutant 2: omitting `VisibleTimeRanges` on a generation 3-D view fails.
#[test]
#[should_panic(expected = "VisibleTimeRanges")]
fn mutant_missing_visible_time_ranges_fails() {
    let dir = tempfile::tempdir().expect("temp dir");
    let rbl = dir.path().join("no_vtr.rbl");
    write_mutant_blueprint(&rbl, "generation", "/env/mut/ga/0", None);
    let bp = read_blueprint(&rbl);
    assert_generation_3d_blueprint(&bp, "/env/mut/ga/0");
}

/// Mutant 3: wrong trail timeline (`"step"`) or wrong trail bound (`-5`) fails.
#[test]
#[should_panic(expected = "VisibleTimeRanges")]
fn mutant_wrong_trail_timeline_or_window_fails() {
    let dir = tempfile::tempdir().expect("temp dir");
    let rbl = dir.path().join("bad_vtr.rbl");
    write_mutant_blueprint(&rbl, "generation", "/env/mut/ga/0", Some(("generation", 5)));
    let bp = read_blueprint(&rbl);
    assert_generation_3d_blueprint(&bp, "/env/mut/ga/0");
}

/// Mutant 4: omitting scalar colormap colours on a valued `Mesh3D` fails.
#[test]
#[should_panic(expected = "per-vertex Viridis colours")]
fn mutant_missing_mesh_colormap_fails() {
    let dir = tempfile::tempdir().expect("temp dir");
    let rrd = dir.path().join("no_color.rrd");
    let stream = RecordingStreamBuilder::new("rlevo-generation:mut")
        .enabled(true)
        .recording_id("mut")
        .save(&rrd)
        .expect("save");
    let mesh = rerun::Mesh3D::new([[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        .with_triangle_indices([[0_u32, 1, 2]])
        .with_vertex_normals([[0.0_f32, 0.0, 1.0]; 3]);
    stream.log_static("/env/mut/ga/0/landscape", &mesh).unwrap();
    stream.flush_blocking().unwrap();

    let rec = read(&rrd);
    assert_single_static_mesh_and_colors(&rrd, &rec, "/env/mut/ga/0/landscape");
}

/// Mutant 5: leaking `VisibleTimeRanges` onto an episodic 3-D view fails.
#[test]
#[should_panic(expected = "must not carry VisibleTimeRanges")]
fn mutant_episodic_visible_time_ranges_leak_fails() {
    let dir = tempfile::tempdir().expect("temp dir");
    let rbl = dir.path().join("ep_vtr.rbl");
    write_mutant_blueprint(&rbl, "step", "/env/mut/ppo/0", Some(("generation", 10)));
    let bp = read_blueprint(&rbl);
    assert_episodic_3d_has_no_visible_time_ranges(&bp, "/env/mut/ppo/0");
}
