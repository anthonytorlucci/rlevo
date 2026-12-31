---
project: rlevo
status: active
type: decision
date: 2026-12-31
tags: [adr, decision, architecture, locomotion, render, rlevo-core, rlevo-environments, rlevo-rerun, 3d]
---

# ADR 0124: 3-D Locomotion Scene Primitives, Shared Rapier3D Drawer, and Camera Tracking

## Status

**Accepted (2026-12-31).** Resolves issue #306.

Extends ADR [0103](0103-ascii-renderable-and-styled-text-render-are-removed.md)
(`Scene`/`SceneSource`), ADR [0105](0105-telemetry-sinks-are-adapter-crates.md)
(`rlevo-rerun`), and ADR [0123](0123-rerun-live-streaming-mode.md)
(`rlevo-rerun/live`) without modifying their accepted text. Inherits ADR
[0109](0109-a-missing-locomotion-handle-is-a-panic.md)'s handle-panic invariant.

## Context

`rlevo-core::render::Scene` (ADR 0103) originally carried only 2-D primitives (`Points`, `LineStrips`, `Boxes`, `Image`) and `Scalar` series. As a stopgap, `InvertedPendulum` implemented `SceneSource` as a hand-drawn 2-D stick figure while `InvertedDoublePendulum`, `Reacher`, and `Swimmer` had no `SceneSource` at all — even though all four locomotion environments simulate rigid bodies (`Cuboid`, `Capsule`, `Ball` colliders) in a shared right-handed `+z`-up `Rapier3DWorld`.

An earlier design note (`S106`) proposed a body-frame treadmill (subtracting root $x, y$ each frame to keep a translating swimmer near the origin) because `re_sdk::blueprint::Spatial3DView` lacked a Rust builder method for `EyeControls3D`'s `tracking_entity`. However, Rerun's blueprint store accepts `EyeControls3D` and `LineGrid3D` directly as view-property archetypes under `view/<uuid>/EyeControls3D` and `view/<uuid>/LineGrid3D`, and `rlevo-rerun`'s `blueprint.rs` already writes the blueprint store directly with deterministic FNV-1a IDs (ADR 0105 / PR 4.1).

---

## Decision

### 1. Additive 3-D Rigid-Body Primitives in `rlevo-core::render`

Extend `rlevo_core::render::scene` with Burn-free, Rerun-free, colour-free 3-D types under right-handed **`+z`-up** coordinates (`x` right, `y` forward, `z` up):

- Plain-data `Copy` value types:
  - `Point3 { pub x: f32, pub y: f32, pub z: f32 }`
  - `Quaternion { pub w: f32, pub x: f32, pub y: f32, pub z: f32 }` with `IDENTITY`, `new`, `from_wxyz`, `from_xyzw`, and a manual `impl Default` returning `Self::IDENTITY` (never all-zero)
  - `Pose3 { pub position: Point3, pub orientation: Quaternion }` with `IDENTITY`, `new`, `from_position`, and a manual `impl Default` returning `Self::IDENTITY`
- `#[non_exhaustive] pub enum Shape3D` (`Debug, Clone, PartialEq`; intentionally **not** `Copy` so future heap-backed shapes such as meshes or convex hulls remain semver-compatible) with `#[non_exhaustive]` variants and `pub const fn` constructors (`cuboid`, `capsule`, `sphere`) so external crates can construct `Shape3D` for `Scene::with_body3d`:
  - `Box { half_extents: [f32; 3] }` — centered at the body origin
  - `Capsule { a: Point3, b: Point3, radius: f32 }` — body-local segment endpoints `a..b` matching Rapier's `Capsule { segment, radius }` directly, handling Z-aligned pendulums, X-aligned Reacher/Swimmer links, and future tilted or offset limbs without an axis enum
  - `Sphere { radius: f32 }` — centered at the body origin
- `Primitive::Body3D { shape: Shape3D, pose: Pose3 }` (`#[non_exhaustive]`) and fluent builders `Scene::{with_body3d, with_box3d, with_capsule3d, with_sphere3d}`.
- Optional camera-follow hint `Scene::with_camera_target(part_name)` / `Scene::camera_target() -> Option<&str>`.

Generation-level 3-D primitives (`Points3D`, `Mesh3D`) remain out of scope here and land in PR 4.4.

### 2. One Shared `Rapier3DWorld::draw_bodies` Drawer Across All Four Locomotion Environments

Add a single crate-internal helper `Rapier3DWorld::draw_bodies(&self, bodies: &[(&str, RigidBodyHandle)]) -> Scene` in `rlevo-environments`:

- Walks each listed body's real colliders in caller order, mapping `Cuboid`, `Capsule`, and `Ball` to `Shape3D::{cuboid, capsule, sphere}` using each collider's world pose (`collider.translation()`, `collider.rotation()` as scalar-first `Quaternion`).
- Emits `name` when a body has one collider and `"{name}/{idx}"` when a body has multiple colliders.
- Panics on a missing body or collider handle (inheriting ADR 0109's invariant) or an unsupported `TypedShape`.
- Delete `InvertedPendulum`'s 2-D stick-figure `SceneSource` and delegate all four locomotion environments to `draw_bodies`:
  - `InvertedPendulum`: `cart`, `pole`, `x_position` scalar, `camera_target = "cart"`.
  - `InvertedDoublePendulum`: `cart`, `pole1`, `pole2`, `x_position` scalar, `camera_target = "cart"`.
  - `Reacher`: `link1`, `link2`, `target` (real colliders only; anchored at origin so no root position scalar and no `camera_target`).
  - `Swimmer`: `segment0`, `segment1`, `segment2`, `x_position` and `y_position` scalars, `camera_target = "segment0"`.

### 3. True World Poses, `+z`-Up Ground Grid, and `EyeControls3D` Tracking (Supersedes `S106`)

`rlevo-rerun` renders 3-D bodies in true world coordinates rather than a body-frame treadmill (`S106` is superseded by `S123`):

- **Coordinate system:** On the first drawn `Body3D` of a trial, log `rerun::ViewCoordinates::RIGHT_HAND_Z_UP()` statically at `/env/<env>/<label>/<trial>`.
- **Archetypes & orientation boundary:**
  - `Boxes3D::from_half_sizes`, `Capsules3D::from_lengths_and_radii`, and `Ellipsoids3D::from_radii` all explicitly set `rerun::FillMode::Solid` (Rerun's default is `TransparentFillMajorWireframe`), with semantic colour cues extended to include `"torso" | "segment0"` in the actor-blue group.
  - `Capsules3D` defines a cylinder from $(0, 0, 0)$ to $(0, 0, L)$ along $+Z$. `frame::draw_shape3d` translates local endpoint `a` and computes the $+Z \to \widehat{b - a}$ quaternion in pure `f32` (`rotation_from_plus_z`, clamping degenerate or non-finite lengths to `0.0` + `IDENTITY`), avoiding `rerun/glam` (`Capsules3D::from_endpoints_and_radii`) which would introduce a second `glam` minor (`0.33`) alongside `rapier3d`'s `0.30`.
  - Per-frame poses use `rerun::Transform3D::from_translation_rotation([p.x, p.y, p.z], rerun::Quaternion::from_wxyz([q.w, q.x, q.y, q.z]))`, pinned by a non-axis-aligned 4-distinct-component quaternion read-back test and writer mutant.
- **Static shapes vs. temporal poses:**
  - Log 3-D geometry via `stream.log_static` on first appearance or `Shape3D` change, tracked in a persistent `FrameState::static_shapes: HashMap<EntityPath, Shape3D>` map that survives temporal `gone` / `Clear::flat()`.
  - When a path changes `Shape3D` variant (even across an omitted frame) or is overwritten by a 2-D primitive, statically clear the prior archetype via `clear_fields()` before logging the replacement so stale static components never co-render.
  - Log `Transform3D` temporally on `step` and `frame` only when `Pose3` changes or the part reappears after being cleared.
  - *Trade-off:* Rerun's temporal `Clear::flat()` does not erase static chunks, so a 3-D body removed from a later frame clears its temporal `Transform3D` while its static shape remains in the static store. This matches fixed-topology rigid-body simulation and is documented on `Scene` and `rlevo-rerun`.
- **Blueprint (`Spatial3DView`):**
  - Any trial that draws at least one valid `Body3D` classifies its frame view as `ViewClass("3D")` (never `VisualBounds2D`), emits `LineGrid3D::new().with_visible(true).with_plane(Plane3D::XY)` at `<view>/LineGrid3D` so the ground grid sits explicitly on $z = 0$, and emits `EyeControls3D::new().with_tracking_entity(<full path>)` at `<view>/EyeControls3D` when `Scene::camera_target` normalizes to a non-empty part path (empty or slash-only targets normalize to `None`).
  - Trials that mix 2-D and 3-D geometry warn once and classify as `"3D"`.
  - Live Stage 2 blueprint refreshes snapshot the full view key `(drawn, has_3d, bounds, camera_target)` across `log_scene` and store `layout_dirty` once at exit (`Ordering::Release`).

---

## Consequences

- All four `Rapier3D` locomotion environments draw in Rerun with zero per-environment geometry duplication and compact per-frame recordings (static geometry logged once, only `Transform3D` and root scalars logged per step).
- `rlevo-core` stays Burn-free, Rerun-free, and colour-free; `rlevo-rerun` keeps zero Rerun types in its public API and zero duplicate `glam` dependencies.
- `InvertedPendulum::scene()` now emits 3-D `Body3D` parts (`cart`, `pole`) plus `x_position` instead of 2-D `LineStrips`/`Boxes`/`Points`.
- `EyeControls3D:tracking_entity` schema and wire output are pinned by `.rbl` read-back and writer-mutant tests; visual camera-follow aesthetics in `rerun-cli 0.47.0` remain an empirical viewer check.

---

## Alternatives considered

- **Body-frame treadmill (`S106`, subtracting root $x, y$ each frame):** Rejected in favour of `S123` true world poses + `LineGrid3D` (`Plane3D::XY`) + `EyeControls3D::with_tracking_entity`, because writing `<view>/EyeControls3D` directly in `blueprint.rs` preserves real world coordinates and velocity cues without mutating body poses.
- **Enabling `rerun/glam` for `Capsules3D::from_endpoints_and_radii`:** Rejected because `rerun/glam` pulls `glam 0.33` alongside `rapier3d`'s `glam 0.30` (a duplicate dependency minor); 20 lines of pure-`f32` `rotation_from_plus_z` avoid the extra dependency and guard zero/non-finite endpoints identically.
- **Deriving `Copy` on `Shape3D` or using an axis enum (`Axis3::{X, Y, Z}`) for `Capsule`:** Rejected because `Copy` would make future heap-backed shapes (`ConvexHull`, `Mesh`) semver-breaking on a `#[non_exhaustive]` enum, and an axis enum cannot represent offset or tilted limbs (e.g., `Ant` legs) whereas local endpoints `(a, b, radius)` match Rapier's `Capsule` directly.
- **Batched 3-D primitives (`Boxes3D`/`Capsules3D` vectors per part):** Rejected because Rerun's `Transform3D` and `EyeControls3D:tracking_entity` are per-entity; one `Body3D` per named collider maps 1:1 to a static shape entity with a per-frame `Transform3D` and a concrete tracking path.
- **Drawing a synthetic visual-only shoulder pivot sphere on `Reacher`:** Rejected so `Rapier3DWorld::draw_bodies` stays 100% faithful to real physics colliders with zero hand-drawn synthetic parts.

---

## References

- [ADR 0103: `AsciiRenderable` and styled text rendering are removed](0103-ascii-renderable-and-styled-text-render-are-removed.md)
- [ADR 0105: Telemetry sinks are out-of-band adapter crates](0105-telemetry-sinks-are-adapter-crates.md)
- [ADR 0109: A locomotion body handle that names nothing is a panic](0109-a-missing-locomotion-handle-is-a-panic.md)
- [ADR 0123: Opt-in loopback live streaming mode for `rlevo-rerun`](0123-rerun-live-streaming-mode.md)
