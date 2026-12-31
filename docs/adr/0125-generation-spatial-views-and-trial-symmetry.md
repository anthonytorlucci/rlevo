---
project: rlevo
status: active
type: decision
date: 2026-12-31
tags: [adr, decision, architecture, evolution, harness, render, rlevo-core, rlevo-evolution, rlevo-harness, rlevo-rerun, 3d]
---

# ADR 0125: Generation Spatial Views, `GenerationTrial` Symmetry, and Scalar Colormapping

## Status

**Accepted (2026-12-31).** Completes plan label **P105** (Phase 4 / Step 12b).

Extends ADR [0103](0103-ascii-renderable-and-styled-text-render-are-removed.md)
(`Scene`/`SceneSource`), ADR [0105](0105-telemetry-sinks-are-adapter-crates.md)
(`rlevo-rerun`), ADR [0123](0123-rerun-live-streaming-mode.md)
(`rlevo-rerun/live`), and ADR [0124](0124-locomotion-3d-scene-and-camera-tracking.md)
(3-D `+z`-up scenes) without modifying their accepted text. Preserves ADR
[0045](0045-landscape-bounds-is-a-search-box.md)
(bounds-free `Landscape`) and ADR [0102](0102-the-contract-crate-has-no-tensor-conversion.md)
(Burn-free `rlevo-core`).

## Context

After ADRs 0103, 0105, 0123, and 0124, episodic trials could draw both 2-D and
3-D environments into `RerunSink` via `EpisodicTrial::with_scene` and
`RunSink::on_frame`, while generation trials (`GenerationTrial<P>`) emitted
only scalar curves and five-member quantile fans (`ea/fitness/*`,
`coea/fitness_{a,b}/*`):

1. `GenerationTrial<P>` was an exhaustive struct with a single `pub probe: P`
   field, unlike `#[non_exhaustive]` `EpisodicTrial<E, A>`, leaving no
   non-breaking way to attach a scene closure or future trial options before
   `v0.7.0` freezes the harness surface.
2. `RunSink` had `on_frame` (carrying episode phase, episode index, step, and
   reward components) with no boundary-based scene callback for generation
   trials.
3. `EvolutionaryLoop::step()` moved `population` and `fitness_natural` into
   `Strategy::tell()` without retaining them, so no external scene closure
   could read the evaluated population or fitness vector without modifying
   `Strategy` or re-introducing a `PopulationObserver`.
4. `rlevo-core::render::Scene` carried 3-D rigid bodies (`Body3D`), not 3-D
   point clouds (`Points3D`) or triangle meshes (`Mesh3D`), and `rlevo-rerun`
   had no scalar colormapping or cursor-relative `VisibleTimeRanges` ghost
   trails for population trajectories.

---

## Decision

### 1. Pure-Data 3-D Point Clouds and Triangle Meshes in `rlevo-core::render`

Extend `#[non_exhaustive] Primitive` under right-handed **`+z` up** coordinates
(ADR 0124) with two colour-free, Burn-free variants:

- `Primitive::Points3D { positions: Vec<Point3>, values: Vec<f32> }`
- `Primitive::Mesh3D { vertices: Vec<Point3>, triangles: Vec<[u32; 3]>, values: Vec<f32> }`

Paired with infallible, by-construction length-enforcing fluent builders on
`Scene`: `with_points3d`, `with_valued_points3d` (`impl IntoIterator<Item = (Point3, f32)>`),
`with_mesh3d`, and `with_valued_mesh3d`. Unneeded fields (`labels` on
`Points3D`, explicit `value_range`) are omitted under ADR 0081 and remain
strictly additive on the `#[non_exhaustive]` variants if a consumer later
requires them.

### 2. `#[non_exhaustive]` `GenerationTrial<P>`, `.with_scene`, and `RunSink::on_scene`

Authorize `#[non_exhaustive]` on `GenerationTrial<P>` (under `docs/rules.md`
§2, matching `EpisodicTrial<E, A>`):

- Construction moves to `GenerationTrial::new(probe)` (breaking change for
  struct-literal callers before `v0.7.0`, migrated across all 24 in-repo Rust
  sites plus `docs/ask-tell-contract.md`, including
  `templates/rlevo-algo/strategy`, `byoe-2`, and `byoa-1b`).
- `GenerationTrial::with_scene(scene: impl FnMut(&P) -> Scene + Send + 'static, stride: usize)`
  matches `EpisodicTrial::with_scene(scene, sampling)` argument order, clamps
  `stride == 0` to `1`, and invokes `scene(&self.probe)` on generation 1 and
  every `stride`-th generation thereafter (`(generation - 1).is_multiple_of(stride)`),
  **only** when `RunSink::wants_frames()` is `true`. Unsampled trials and
  non-drawing sinks incur zero closure calls and zero device-to-host transfer,
  and drawing/sink time is subtracted from `WALL_CLOCK_SECONDS`.
- `RunSink` gains a defaulted method `on_scene(&mut self, trial: &TrialInfo, at: Boundary, scene: &Scene)`, gated by `wants_frames()` and forwarded by
  `MultiSink` strictly to sinks where `wants_frames() == true`.

### 3. `EvolutionaryLoop` Readout & Rerun-Free Scene Builders in `rlevo-evolution`

Keep `rlevo-rerun` free of any `rlevo-evolution` dependency (`S117`, `S125`) by
placing Burn-aware scene builders in `rlevo_evolution::scene`:

- **`EvolutionaryLoop<S, F>` accessors:** Retain `latest_population: Option<S::Genome>`
  and `latest_fitness: Option<Tensor<1>>` (natural-sense fitness matching
  `latest_metrics()`), cloned on-device before `Strategy::tell()` and cleared
  on `new()`, `with_initial_state()`, and `reset()`. Exposed as
  `latest_population(&self)` and `latest_fitness(&self)`.
  - *Trade-off:* For Burn `Tensor<2>` / `Tensor<1>` strategies, retaining the
    latest generation is an $O(1)$ reference-counted handle bump with zero
    device-to-host transfer until read. For graph-genome strategies
    (`NeatStrategy` `Vec<TopologyGenome>`, `ArchNasStrategy` `NasGenome`),
    retaining `latest_population` performs one host-side clone per generation
    (small host graphs, accepted to avoid conditional recording flags on
    `EvolutionaryLoop`).
- **`LandscapeScene` ($D = 2$):** `#[derive(Debug, Clone)]` builder with
  `DEFAULT_RESOLUTION = 48` and `MAX_RESOLUTION = 1024` (preventing `u32`
  triangle-index overflow). Takes explicit finite, non-degenerate `x_bounds`
  and `y_bounds` (`Bounds`, preserving ADR 0045's bounds-free `Landscape`),
  precomputes a CCW `+z`-up aspect-normalized heightfield `Mesh3D`
  (`"landscape"`) with `z_height` capped to `0.5 * f32::MAX` and overflow-safe
  half-scaled `f64` spans storing normalized $t \in [0, 1]$ (`f32`, or
  `f32::NAN` for non-finite cells) in `Mesh3D::values`, and overlays
  `"population"` (`Points3D`) lifted by `point_z_offset` (filtering non-finite
  `(x, y)`, placing non-finite `fitness[i]` at finite fallback height
  `point_z_offset` with scalar `f32::NAN`).
- **`GenomeCloudScene` ($D \ge 1$):** `#[derive(Debug, Clone)]` builder
  emitting `"population"` (`Points3D`): raw coordinates zero-padded to 3-D for
  $D \le 3$, or a fixed seeded Gaussian random projection
  ($P \in \mathbb{R}^{D \times 3}$, entries $\mathcal{N}(0, 1)/\sqrt{D}$,
  accumulated in `f64` with finiteness verified on the projected `f32`
  coordinates) for $D > 3$ so axes never move as the user scrubs generations.
- Both builders offer `.scene(&evo_loop)` (returning heightfield-only / empty
  `Scene` before the first generation) and `.scene_from_population(&pop, &fit)`,
  asserting tensor column/row shape agreement (registered in `docs/rules.md` §4).

### 4. `rlevo-rerun` Rendering, Colormaps, Deduplication, and `VisibleTimeRanges`

- **Colormapping (`frame.rs`):** Per-part overflow-safe `f64` min/max
  normalization through two built-in 16-stop perceptually uniform LUTs —
  **Viridis** for `Mesh3D` surfaces and **Plasma** for `Points3D` clouds — so
  converged populations remain visually distinct against dark Viridis valleys.
  Non-finite values map to neutral grey (`PALETTE[9]`).
- **`Mesh3D` rendering (`frame.rs`, `trial.rs`):** Unconditionally emits
  `.with_triangle_indices(valid_triangles)` (preventing Rerun from synthesizing
  unindexed triangle soup when empty or all-OOB), computes area-weighted vertex
  normals in `f64` with per-triangle finiteness guards, and logs statically
  once via `stream.log_static` using **bitwise (`f32::to_bits`) equality** on
  `Static3D` so static surfaces (including `NaN`-valued grids) write exactly
  one wire-level row across a run.
- **Temporal `Points3D` non-deduplication (`trial.rs`):** `Points3D` is tracked
  with a zero-allocation `LastPart::Points3D` marker and logged temporally on
  every sampled scene (never deduplicated). Because Rerun's cursor-relative
  `VisibleTimeRanges` (`[t - 10, t]`) does not fall back to `latest-at` rows
  older than `t - 10`, skipping unchanged rows would make a converged or
  stationary population vanish after 10 generations. Static `Mesh3D` stays
  visible in every range query by Rerun's static-store contract.
- **Symmetric 4-way clearing (`trial.rs`):** Overwriting a path across any pair
  of `Body3D`, `Mesh3D`, `Points3D`, and 2-D primitives clears outgoing static
  (`clear_static3d`) and temporal (`clear_last_part`) archetypes symmetrically.
- **Blueprint trails (`blueprint.rs`):** Generation `Spatial3DView`s (`"3D"`)
  retain `LineGrid3D` (`Plane3D::XY`, visible) and log `<view>/VisibleTimeRanges`
  with `CursorRelative(-10)..=CursorRelative(0)` on `"generation"`. Episodic
  3-D views omit `VisibleTimeRanges`.

---

## Consequences

- Researchers can inspect 2-D evolutionary landscapes (`LandscapeScene`) and
  high-dimensional tensor genome clouds (`GenomeCloudScene`) with 10-generation
  trails in Rerun without writing custom visualization code or adding
  `rlevo-evolution` to `rlevo-rerun`.
- `EpisodicTrial` and `GenerationTrial` share one symmetric `#[non_exhaustive]`
  + `::new(...)` + `.with_scene(...)` shape before `v0.7.0`.
- `byoe-2` completes step 8 (`landscape-scene`), removing the last
  unimplemented step note on the landscape walk.
- Wire-level static `Mesh3D` deduplication is verified via raw `Decoder` +
  `Chunk::from_arrow_msg` row counting (`static_mesh3d_wire_rows`), immune to
  both `ChunkBatcher` multi-row merging and `ChunkStore` static overwrites.

---

## Alternatives considered

- **2-D pixel-space `Image` heatmap for landscapes (`SV9`):** Rejected because
  Rerun's `Spatial2DView` places `Image` in pixel coordinates `[0..W, 0..H]`
  rather than world coordinates `[x_lo..x_hi, y_lo..y_hi]`, breaking hover
  coordinate readouts and alignment with population points.
- **Per-generation PCA for $D > 3$ genome clouds (`S125`):** Rejected because
  re-fitting principal axes each generation rotates and flips the coordinate
  frame as the timeline is scrubbed; a fixed seeded $1/\sqrt{D}$ Gaussian
  projection keeps axes stationary and preserves approximate pairwise
  distances.
- **Sharing one Viridis colormap + `value_range` between `Mesh3D` and
  `Points3D`:** Rejected because converged populations sitting in a landscape
  valley would take the exact same colour as the underlying mesh triangles,
  hiding the points, and `value_range` adds unnecessary `rlevo-core` surface
  (ADR 0081).
- **Retaining `PopulationObserver` in `rlevo-evolution`:** Rejected (`S125`) —
  routing generation spatial views through `Scene` + `RunSink::on_scene`
  reuses one rendering vocabulary across episodic and evolutionary runs and
  keeps `rlevo-rerun` independent of `rlevo-evolution`.

---

## References

- [ADR 0045: Landscape `bounds()` is a search box with two obligations, not a domain](0045-landscape-bounds-is-a-search-box.md)
- [ADR 0081: A public item needs an implementor and a consumer](0081-a-public-item-needs-an-implementor-and-a-consumer.md)
- [ADR 0102: The contract crate has no tensor conversion](0102-the-contract-crate-has-no-tensor-conversion.md)
- [ADR 0103: `AsciiRenderable` and styled text rendering are removed](0103-ascii-renderable-and-styled-text-render-are-removed.md)
- [ADR 0105: Telemetry sinks are out-of-band adapter crates](0105-telemetry-sinks-are-adapter-crates.md)
- [ADR 0123: Opt-in loopback live streaming mode for `rlevo-rerun`](0123-rerun-live-streaming-mode.md)
- [ADR 0124: 3-D locomotion scene primitives, shared `Rapier3D` drawer, and camera tracking](0124-locomotion-3d-scene-and-camera-tracking.md)
