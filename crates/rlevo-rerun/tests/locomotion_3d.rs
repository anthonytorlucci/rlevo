//! End-to-end read-back tests for 3-D locomotion scenes, static-shape vs
//! temporal-`Transform3D` logging, quaternion `[w,x,y,z] -> [x,y,z,w]` wire
//! conversion, capsule centering/orientation, `FillMode::Solid`, `"3D"`
//! `Spatial3DView` blueprints (`LineGrid3D` + `EyeControls3D`), mixed 2-D/3-D
//! scenes, and cross-variant static shape clearing.

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use rlevo_core::environment::Environment;
use rlevo_core::render::{Point2, Point3, Pose3, Quaternion, Scene, SceneSource};
use rlevo_environments::locomotion::inverted_pendulum::{
    InvertedPendulum, InvertedPendulumAction, InvertedPendulumConfig,
};
use rlevo_environments::locomotion::reacher::{Reacher, ReacherAction};
use rlevo_environments::locomotion::swimmer::{Swimmer, SwimmerAction, SwimmerConfig};
use rlevo_harness::sink::{Frame, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{Phase, SuiteSummary, TrialSummary};
use rlevo_rerun::{RerunConfig, RerunSink};

use common::{
    Recorded, assert_views_match_data, blueprint_file, path, read, read_blueprint,
    static_components, transform_quaternions, transform_translation_batches,
    transform_translations, trial_file,
};

const RUN_ID: &str = "0000000000003d01";

fn record_scenes(dir: &Path, env_name: &str, scenes: &[Scene]) -> Recorded {
    let mut sink = RerunSink::new(RerunConfig::new(dir, "ppo")).expect("sink");
    sink.on_suite_start(&SuiteInfo::new(
        "loco-3d".to_string(),
        vec![env_name.to_string()],
        1,
        None,
        RUN_ID.to_string(),
    ));
    let key = TrialKey {
        env_idx: 0,
        trial_idx: 0,
    };
    let trial = TrialInfo::new(key, env_name.to_string(), 1);
    sink.on_trial_start(&trial);
    let none = BTreeMap::new();
    for (step, scene) in scenes.iter().enumerate() {
        let step_u64 = u64::try_from(step).expect("small");
        sink.on_frame(
            &trial,
            &Frame::new(
                Phase::Evaluation,
                0,
                step,
                step_u64,
                (step > 0).then_some(1.0),
                &none,
                Some(scene),
            ),
        );
    }
    sink.on_trial_end(&trial, &TrialSummary::new(key, env_name.to_string(), 1));
    sink.on_suite_end(&SuiteSummary::new("loco-3d".to_string(), 0));
    read(&trial_file(dir, RUN_ID, "ppo", 0, env_name, 0))
}

fn roll_out_env<E: Environment + SceneSource>(
    mut env: E,
    steps: usize,
    mut action: impl FnMut(usize) -> E::ActionType,
) -> Vec<Scene> {
    env.reset().expect("reset");
    let mut scenes = Vec::with_capacity(steps + 1);
    scenes.push(env.scene());
    for step in 0..steps {
        let _ = env.step(action(step)).expect("step");
        scenes.push(env.scene());
    }
    scenes
}

/// Real `InvertedPendulum` and `Swimmer` rollouts log static geometry once per
/// body (`is_static() == true`, zero temporal geometry chunks), static
/// `ViewCoordinates::RIGHT_HAND_Z_UP` at the frame root, and temporal
/// `Transform3D` poses on every step with non-zero root displacement.
#[test]
fn locomotion_shapes_are_static_view_coords_are_z_up_and_poses_advance_per_frame() {
    let dir = tempfile::tempdir().expect("tempdir");

    // InvertedPendulum: 5 actuated steps pushing the cart along +x.
    let ip_cfg = InvertedPendulumConfig::default();
    let ip_scenes = roll_out_env(
        InvertedPendulum::with_config(ip_cfg.clone()).expect("cfg"),
        5,
        |_| InvertedPendulumAction::new(1.0),
    );
    let ip_dir = dir.path().join("ip");
    let ip_rec = record_scenes(&ip_dir, "inverted_pendulum", &ip_scenes);
    let ip_bp = read_blueprint(&blueprint_file(&ip_dir, RUN_ID, "ppo"));
    assert_views_match_data(&ip_bp, &ip_dir.join(RUN_ID));

    // Static ViewCoordinates::RIGHT_HAND_Z_UP at frame root.
    let ip_root = path("/env/inverted_pendulum/ppo/0");
    let (coords, temporal_coords) = static_components::<rerun::components::ViewCoordinates>(
        &ip_rec,
        &ip_root,
        rerun::ViewCoordinates::descriptor_xyz().component,
    );
    assert_eq!(temporal_coords, 0, "ViewCoordinates must be static");
    assert_eq!(
        coords,
        vec![vec![rerun::components::ViewCoordinates::RIGHT_HAND_Z_UP]]
    );

    // Cart Boxes3D: 1 static row, FillMode::Solid, 0 temporal shape chunks.
    let cart = path("/env/inverted_pendulum/ppo/0/cart");
    let (cart_sizes, cart_temporal) = static_components::<rerun::components::HalfSize3D>(
        &ip_rec,
        &cart,
        rerun::Boxes3D::descriptor_half_sizes().component,
    );
    assert_eq!(cart_temporal, 0, "Boxes3D shape must be static");
    assert_eq!(
        cart_sizes.len(),
        1,
        "static shape logged once across 6 frames"
    );
    let (cart_fill, _) = static_components::<rerun::components::FillMode>(
        &ip_rec,
        &cart,
        rerun::Boxes3D::descriptor_fill_mode().component,
    );
    assert_eq!(cart_fill, vec![vec![rerun::FillMode::Solid]]);

    // Pole Capsules3D: 1 static row, FillMode::Solid, centered at [0, 0, -half_len] with identity quat.
    let pole = path("/env/inverted_pendulum/ppo/0/pole");
    let (pole_lens, pole_temporal) = static_components::<rerun::components::Length>(
        &ip_rec,
        &pole,
        rerun::Capsules3D::descriptor_lengths().component,
    );
    assert_eq!(pole_temporal, 0, "Capsules3D shape must be static");
    assert_eq!(
        pole_lens.len(),
        1,
        "static capsule logged once across 6 frames"
    );
    assert!((pole_lens[0][0].0.0 - ip_cfg.pole_length).abs() < 1e-5);
    let (pole_tx, _) = static_components::<rerun::components::Translation3D>(
        &ip_rec,
        &pole,
        rerun::Capsules3D::descriptor_translations().component,
    );
    assert!((pole_tx[0][0].z() + ip_cfg.pole_length * 0.5).abs() < 1e-5);
    let (pole_quat, _) = static_components::<rerun::components::RotationQuat>(
        &ip_rec,
        &pole,
        rerun::Capsules3D::descriptor_quaternions().component,
    );
    assert_eq!(pole_quat[0][0].0.xyzw(), [0.0, 0.0, 0.0, 1.0]);
    let (pole_fill, _) = static_components::<rerun::components::FillMode>(
        &ip_rec,
        &pole,
        rerun::Capsules3D::descriptor_fill_mode().component,
    );
    assert_eq!(pole_fill, vec![vec![rerun::FillMode::Solid]]);

    // Cart Transform3D: 6 temporal frames and root x translates away from frame 0.
    let cart_poses = transform_translations(&ip_rec, &cart);
    assert_eq!(
        cart_poses.len(),
        6,
        "one Transform3D per frame as cart moves"
    );
    let dx = (cart_poses.last().unwrap().1[0] - cart_poses[0].1[0]).abs();
    assert!(
        dx > 1e-4,
        "cart must translate in world coordinates, dx={dx}"
    );
}

/// `Swimmer` rollout logs X-aligned capsules rotated +90° about +Y with local
/// translation `[-half_l, 0, 0]` and per-frame world poses.
#[test]
fn swimmer_x_capsules_rotate_and_root_translates_per_frame() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Swimmer: X-aligned capsules rotated +90° about +Y with translation [-half_l, 0, 0].
    let sw_cfg = SwimmerConfig::default();
    let sw_scenes = roll_out_env(
        Swimmer::with_config(sw_cfg.clone()).expect("cfg"),
        5,
        |step| {
            let s = if step % 2 == 0 { 1.0 } else { -1.0 };
            SwimmerAction::new(s, -s)
        },
    );
    let sw_dir = dir.path().join("sw");
    let sw_rec = record_scenes(&sw_dir, "swimmer", &sw_scenes);
    let sw_bp = read_blueprint(&blueprint_file(&sw_dir, RUN_ID, "ppo"));
    assert_views_match_data(&sw_bp, &sw_dir.join(RUN_ID));

    let seg0 = path("/env/swimmer/ppo/0/segment0");
    let (seg0_tx, seg0_temporal) = static_components::<rerun::components::Translation3D>(
        &sw_rec,
        &seg0,
        rerun::Capsules3D::descriptor_translations().component,
    );
    assert_eq!(seg0_temporal, 0);
    assert!((seg0_tx[0][0].x() + sw_cfg.segment_length * 0.5).abs() < 1e-5);
    assert!(seg0_tx[0][0].y().abs() < 1e-5);
    assert!(seg0_tx[0][0].z().abs() < 1e-5);

    let (seg0_quat, _) = static_components::<rerun::components::RotationQuat>(
        &sw_rec,
        &seg0,
        rerun::Capsules3D::descriptor_quaternions().component,
    );
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    let [qx, qy, qz, qw] = seg0_quat[0][0].0.xyzw();
    assert!(
        qx.abs() < 1e-5
            && (qy - inv_sqrt2).abs() < 1e-5
            && qz.abs() < 1e-5
            && (qw - inv_sqrt2).abs() < 1e-5,
        "X-aligned capsule must rotate +Z -> +X (+90 deg about +Y), got [{qx}, {qy}, {qz}, {qw}]"
    );

    let seg0_poses = transform_translations(&sw_rec, &seg0);
    assert_eq!(
        seg0_poses.len(),
        6,
        "one Transform3D per frame for swimmer segment0"
    );
    let moved = (seg0_poses.last().unwrap().1[0] - seg0_poses[0].1[0])
        .hypot(seg0_poses.last().unwrap().1[1] - seg0_poses[0].1[1]);
    assert!(
        moved > 1e-5,
        "swimmer root must move in world coordinates: {moved}"
    );
}

/// Non-axis-aligned unit quaternion with four distinct components pins
/// scalar-first `(w, x, y, z)` -> Rerun scalar-last `[x, y, z, w]` wire order
/// (`S144`).
#[test]
fn non_axis_aligned_quaternion_converts_wxyz_to_xyzw_on_wire() {
    let dir = tempfile::tempdir().expect("tempdir");
    // Four distinct components (0.6^2 + 0.2^2 + (-0.4)^2 + 0.66332495^2 = 1.0).
    let qw = 0.6_f32;
    let qx = 0.2_f32;
    let qy = -0.4_f32;
    let qz = (1.0_f32 - (qw * qw + qx * qx + qy * qy)).sqrt();
    let quat = Quaternion::from_wxyz([qw, qx, qy, qz]);
    let scene = Scene::new().with_box3d(
        "body",
        [0.2, 0.3, 0.4],
        Pose3::new(Point3::new(1.5, -2.5, 3.25), quat),
    );
    let rec = record_scenes(dir.path(), "quat_env", &[scene]);
    let body = path("/env/quat_env/ppo/0/body");

    let translations = transform_translations(&rec, &body);
    assert_eq!(translations, vec![(0, [1.5, -2.5, 3.25])]);

    let quats = transform_quaternions(&rec, &body);
    assert_eq!(quats.len(), 1);
    let got = quats[0].1;
    let expected = [qx, qy, qz, qw];
    for i in 0..4 {
        assert!(
            (got[i] - expected[i]).abs() < 1e-6,
            "quaternion wire slot {i} expected {} got {} (full={got:?})",
            expected[i],
            got[i]
        );
    }
}

/// 3-D blueprint emits `ViewClass("3D")`, no `VisualBounds2D`, visible
/// `LineGrid3D` on `Plane3D::XY`, `EyeControls3D:tracking_entity` only when a
/// non-empty `camera_target` is set, and `Environment` tab root-position
/// scalars (`S123`). Also verifies `Reacher` `Ellipsoids3D` has
/// `FillMode::Solid` and no `tracking_entity`.
#[test]
fn spatial_3d_blueprint_sets_line_grid_xy_tracking_entity_and_env_scalars() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Swimmer: tracked on segment0 + x_position & y_position scalars.
    let sw_dir = dir.path().join("swimmer");
    let sw_scenes = roll_out_env(Swimmer::default(), 2, |_| SwimmerAction::new(0.5, -0.5));
    let _ = record_scenes(&sw_dir, "swimmer", &sw_scenes);
    let sw_bp = read_blueprint(&blueprint_file(&sw_dir, RUN_ID, "ppo"));
    assert_views_match_data(&sw_bp, &sw_dir.join(RUN_ID));
    let sw_view = sw_bp
        .views
        .iter()
        .find(|v| v.title == "swimmer, trial 0")
        .expect("swimmer 3-D view");
    assert_eq!(sw_view.class, "3D");
    assert_eq!(sw_view.visual_bounds, None);
    assert_eq!(sw_view.line_grid_visible, Some(true));
    assert_eq!(sw_view.line_grid_plane, Some([0.0, 0.0, 1.0, 0.0]));
    assert_eq!(
        sw_view.tracking_entity.as_deref(),
        Some("/env/swimmer/ppo/0/segment0")
    );
    let sw_env_titles: Vec<&str> = sw_bp.views.iter().map(|v| v.title.as_str()).collect();
    assert!(sw_env_titles.contains(&"env/x_position"));
    assert!(sw_env_titles.contains(&"env/y_position"));

    // Reacher: Ellipsoids3D solid fill + no camera tracking entity.
    let rc_dir = dir.path().join("reacher");
    let rc_scenes = roll_out_env(Reacher::default(), 2, |_| ReacherAction::new(0.2, -0.2));
    let rc_rec = record_scenes(&rc_dir, "reacher", &rc_scenes);
    let rc_bp = read_blueprint(&blueprint_file(&rc_dir, RUN_ID, "ppo"));
    assert_views_match_data(&rc_bp, &rc_dir.join(RUN_ID));
    let target = path("/env/reacher/ppo/0/target");
    let (target_fill, target_temporal) = static_components::<rerun::components::FillMode>(
        &rc_rec,
        &target,
        rerun::Ellipsoids3D::descriptor_fill_mode().component,
    );
    assert_eq!(target_temporal, 0);
    assert_eq!(target_fill, vec![vec![rerun::FillMode::Solid]]);
    let rc_view = rc_bp
        .views
        .iter()
        .find(|v| v.title == "reacher, trial 0")
        .expect("reacher 3-D view");
    assert_eq!(rc_view.class, "3D");
    assert_eq!(rc_view.line_grid_visible, Some(true));
    assert_eq!(rc_view.line_grid_plane, Some([0.0, 0.0, 1.0, 0.0]));
    assert_eq!(rc_view.tracking_entity, None);

    // Empty / slash-only camera_target must normalize to None (never `/_`).
    let empty_dir = dir.path().join("empty_target");
    let empty_scene = Scene::new()
        .with_sphere3d("ball", 0.1, Pose3::IDENTITY)
        .with_camera_target("///");
    let _ = record_scenes(&empty_dir, "empty_target", &[empty_scene]);
    let empty_bp = read_blueprint(&blueprint_file(&empty_dir, RUN_ID, "ppo"));
    let empty_view = empty_bp
        .views
        .iter()
        .find(|v| v.title == "empty_target, trial 0")
        .expect("3-D view");
    assert_eq!(empty_view.class, "3D");
    assert_eq!(
        empty_view.tracking_entity, None,
        "slash-only camera_target must not emit dangling /_ tracking entity"
    );
}

/// Mixing 2-D and 3-D geometry classifies the view as `"3D"`, and replacing a
/// static `Shape3D` variant (both directly `Box -> Sphere` and across an
/// omitted frame `Box -> omitted -> Sphere`) clears the prior static archetype
/// fields so stale components do not co-render.
#[test]
fn mixed_2d_3d_classifies_as_3d_and_cross_variant_replacement_clears_prior_static_shape() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Frame 0: 2-D marker + 3-D box ("direct" and "reappear").
    // Frame 1: "direct" replaced by Sphere immediately; "reappear" omitted (gone).
    // Frame 2: "reappear" returns as Sphere (must still clear prior static Boxes3D!).
    let scenes = [
        Scene::new()
            .with_points("marker", [Point2::new(0.0, 0.0)])
            .with_box3d("direct", [0.1, 0.1, 0.1], Pose3::IDENTITY)
            .with_box3d("reappear", [0.2, 0.2, 0.2], Pose3::IDENTITY),
        Scene::new()
            .with_points("marker", [Point2::new(0.0, 0.0)])
            .with_sphere3d("direct", 0.3, Pose3::IDENTITY),
        Scene::new()
            .with_points("marker", [Point2::new(0.0, 0.0)])
            .with_sphere3d("direct", 0.3, Pose3::IDENTITY)
            .with_sphere3d("reappear", 0.4, Pose3::IDENTITY),
    ];
    let rec = record_scenes(dir.path(), "mixed", &scenes);
    let bp = read_blueprint(&blueprint_file(dir.path(), RUN_ID, "ppo"));
    assert_views_match_data(&bp, &dir.path().join(RUN_ID));
    let view = bp
        .views
        .iter()
        .find(|v| v.title == "mixed, trial 0")
        .expect("mixed view");
    assert_eq!(
        view.class, "3D",
        "mixed 2-D + 3-D trial must classify as 3D"
    );

    // Both "direct" and "reappear" must have cleared static `Boxes3D:half_sizes`
    // (`clear_fields()` writes an empty static component batch) and now hold
    // static `Ellipsoids3D:half_sizes`.
    for part in ["direct", "reappear"] {
        let entity = path(&format!("/env/mixed/ppo/0/{part}"));
        let (box_batches, _) = static_components::<rerun::components::HalfSize3D>(
            &rec,
            &entity,
            rerun::Boxes3D::descriptor_half_sizes().component,
        );
        assert_eq!(
            box_batches.last().map(Vec::as_slice),
            Some(&[][..]),
            "{part}: latest static Boxes3D:half_sizes must be an empty cleared batch, got {box_batches:?}"
        );
        let (ellipsoid_batches, _) = static_components::<rerun::components::HalfSize3D>(
            &rec,
            &entity,
            rerun::Ellipsoids3D::descriptor_half_sizes().component,
        );
        assert_eq!(
            ellipsoid_batches.len(),
            1,
            "{part}: new static Ellipsoids3D must be logged once"
        );
    }
}

/// Covers three additional edge transitions:
/// 1. Overwriting a `Body3D` path with a 2-D primitive clears both its static
///    3-D geometry and its temporal `Transform3D`.
/// 2. A `Body3D` omitted for one frame (`Clear::flat()`) and reappearing with
///    the *same* shape and *same* pose re-logs `Transform3D` at frame 2
///    (verifying both `Clear::flat()` recovery and sparse-chunk timestamps).
/// 3. Diverged ADR 0106 `NaN` poses, `NaN` capsule endpoints, and `NaN`
///    scalars log through `RerunSink::on_frame` without panicking.
#[test]
fn body3d_overwrite_by_2d_reappear_same_pose_and_nan_divergence_behave_cleanly() {
    let dir = tempfile::tempdir().expect("tempdir");

    let pose = Pose3::from_position(Point3::new(1.0, 2.0, 3.0));
    let scenes = [
        // Frame 0: "to_2d" and "same_pose" both start as Body3D.
        Scene::new()
            .with_box3d("to_2d", [0.1, 0.2, 0.3], pose)
            .with_sphere3d("same_pose", 0.25, pose),
        // Frame 1: "to_2d" is overwritten by 2-D Points; "same_pose" is omitted (Clear::flat()).
        Scene::new().with_points("to_2d", [Point2::new(0.5, 0.5)]),
        // Frame 2: "same_pose" returns with the exact same shape & pose; add a diverged NaN body.
        Scene::new()
            .with_points("to_2d", [Point2::new(0.5, 0.5)])
            .with_sphere3d("same_pose", 0.25, pose)
            .with_capsule3d(
                "diverged",
                Point3::new(f32::NAN, 0.0, 0.0),
                Point3::new(0.0, f32::INFINITY, 0.0),
                0.05,
                Pose3::new(
                    Point3::new(f32::NAN, 0.0, 0.0),
                    Quaternion::from_wxyz([f32::NAN, 0.0, 0.0, 0.0]),
                ),
            )
            .with_scalar("x_position", f64::NAN),
    ];
    let rec = record_scenes(dir.path(), "edges", &scenes);

    // 1. "to_2d" cleared static Boxes3D AND logged empty Transform3D::clear_fields() at frame 1.
    let to_2d = path("/env/edges/ppo/0/to_2d");
    let (to_2d_boxes, _) = static_components::<rerun::components::HalfSize3D>(
        &rec,
        &to_2d,
        rerun::Boxes3D::descriptor_half_sizes().component,
    );
    assert_eq!(
        to_2d_boxes.last().map(Vec::as_slice),
        Some(&[][..]),
        "Body3D -> 2-D overwrite must clear static Boxes3D:half_sizes"
    );
    let to_2d_tx = transform_translation_batches(&rec, &to_2d);
    assert_eq!(
        to_2d_tx,
        vec![(0, vec![[1.0, 2.0, 3.0]]), (1, vec![])],
        "Body3D -> 2-D overwrite must clear temporal Transform3D at frame 1"
    );

    // 2. "same_pose" logged its static sphere once, and re-logged its identical pose at frame 2.
    let same_pose = path("/env/edges/ppo/0/same_pose");
    let (sphere_batches, sphere_temporal) = static_components::<rerun::components::HalfSize3D>(
        &rec,
        &same_pose,
        rerun::Ellipsoids3D::descriptor_half_sizes().component,
    );
    assert_eq!(sphere_temporal, 0);
    assert_eq!(
        sphere_batches.len(),
        1,
        "reappearing with identical Shape3D must not re-log static geometry"
    );
    let same_pose_tx = transform_translations(&rec, &same_pose);
    assert_eq!(
        same_pose_tx,
        vec![(0, [1.0, 2.0, 3.0]), (2, [1.0, 2.0, 3.0])],
        "reappearing after Clear::flat() must re-log Transform3D at exact frame 2"
    );

    // 3. "diverged" capsule clamped non-finite length to 0.0 and logged without panicking.
    let diverged = path("/env/edges/ppo/0/diverged");
    let (div_lens, _) = static_components::<rerun::components::Length>(
        &rec,
        &diverged,
        rerun::Capsules3D::descriptor_lengths().component,
    );
    assert_eq!(div_lens.len(), 1);
    assert!((div_lens[0][0].0.0 - 0.0).abs() < f32::EPSILON);
}
