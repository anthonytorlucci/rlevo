# rlevo-rerun

![Alt Text](https://raw.githubusercontent.com/anthonytorlucci/rlevo/main/rlevo-logo.png)

A [rerun](https://rerun.io) recording sink for the `rlevo` evaluation
harness.

## Status

**Unreleased.** `RerunSink` records a run's metrics: every episode's return
and length, every metric an agent or a generation loop reports, each trial's
identity and build, and an entry for a trial that errored. With `UpdateLayer`
installed it also records per-update statistics, such as PPO's losses. For a
suite that draws its environments (`Suite::with_scene`) or a generation trial
that emits a spatial snapshot (`GenerationTrial::new(probe).with_scene(..)`),
it records the sampled frames or generation scenes alongside the metrics and
writes a default layout: a view of each drawn trial's frames/scenes, and a
view per metric.

`rlevo-rerun` is the one crate in the workspace that depends on rerun. The
harness (`rlevo-harness`) reports a run through its `RunSink` trait and
knows nothing about rerun; this crate turns those events into `.rrd`
recordings that the rerun viewer opens. No rerun type appears in its API.

## Use

```sh
cargo add rlevo rlevo-rerun
```

```rust,ignore
use rlevo::core::render::SceneSource;
use rlevo::harness::suite::FrameSampling;
use rlevo_rerun::{RerunConfig, RerunSink, UpdateLayer};

// Optional, once per process: per-update statistics.
tracing_subscriber::registry().with(UpdateLayer::new()).init();

// Optional: draw the environment, here every 4th step of trial 0's
// evaluation episodes.
let suite = suite
    .with_scene(SceneSource::scene)
    .with_frames(FrameSampling::default().every(4));

let mut sink = RerunSink::new(RerunConfig::new("runs", "ppo"))?;
let report = evaluator.run_suite(&suite, make_agent, &mut sink);
if let Some(how) = sink.viewer_instructions() {
    println!("{how}");
}
```

A run writes one file per trial into `runs/<run ID>/`, all under one
recording ID, so the viewer shows them as one recording. The run ID is in the
harness's summary (`SuiteSummary::run_id`). Beside the trial files, at the
suite's end, it writes the static Markdown run summary
(`runs/<run ID>/ppo.summary.rrd`, logged at `/summary/ppo`) and the run's
blueprint (`runs/<run ID>/ppo.rbl`): a structured `Horizontal` + `Tabs`
layout with per-environment metric isolation (**Overview**, **Population**,
**Diagnostics**, **Environment**, and **Summary**), full-run time-series
framing, a pinned bottom-right legend, and the Selection Panel
collapsed by default. 2-D scene parts render in deterministic draw order
(`Image` < `Boxes2D` < `LineStrips2D` < `Points2D`) with UI-point radii, while
3-D rigid-body scenes (`+z` up, ADR 0124) log `ViewCoordinates::RIGHT_HAND_Z_UP`
and solid-fill `Boxes3D` / `Capsules3D` / `Ellipsoids3D` statically with
per-frame `Transform3D` poses inside a `3D` view carrying a `z = 0`
`LineGrid3D` and optional `EyeControls3D` camera tracking; both use semantic
part-name colours (falling back to non-colliding Tableau-10 hues). Generation trials that attach `GenerationTrial::with_scene` (building
`Mesh3D` heightfields and/or `Points3D` population clouds via
`rlevo_core::render::Scene` — see `rerun_sphere_landscape` and
`rerun_genome_cloud`, ADR 0125) log `Mesh3D` surfaces statically once in
Viridis and `Points3D` clouds temporally on `"generation"` in Plasma, with a
10-generation cursor-relative `VisibleTimeRanges` ghost trail (`-10..=0`)
scoped to generation `3D` views only.
One sink records run after run, each in its own directory.
`viewer_instructions` names the viewer version that wrote the files and the
command that opens them. With a blueprint, that command routes the files and
blueprint to the viewer's standard input via `rerun rrd route`, which makes
the layout apply every time while preserving the blueprint's default-not-active
activation command:

```text
rerun rrd route runs/<run ID>/*.rrd runs/<run ID>/ppo.rbl | rerun --bind 127.0.0.1 -
```

Each recording's application ID is scoped by trial kind and environment set
(e.g. `rlevo-episodic:cartpole`, `rlevo-generation:sphere`), so layout edits
persist per task and never bleed into other environments. If you switch to an
algorithm that logs different custom metrics, upgrade an environment from a
2-D to a 3-D scene, or attach a generation `3D` view to an existing
application ID, the viewer's cached user blueprint can retain the old view
class (for example showing a 2-D view with a pinhole warning over 3-D data) —
click **Reset to default blueprint** (`↺` in the Blueprint panel header) to
refresh the layout.

With two or more seeds of an environment, the run also gets that
environment's cross-seed band, `runs/<run ID>/ppo.<env index>-<env>.band.rrd`:
the seeds' mean (full opacity, width `2.5`) and one standard deviation either
side (alpha `110`, width `1.0`), drawn in a deterministic hue per run label
(`ppo mean (<n> seeds)`, `ppo − sd`, `ppo + sd`) over the seeds in each
metric's view. The open command's `*.rrd` takes it in.

### Comparing runs

Two runs on the same environment with distinct `run_label`s share the same
application ID and metric view origins (`/metrics/<metric>[/<phase>]/<env>`),
so they overlay automatically once routed into one recording ID:

```sh
rerun rrd route --recording-id compare runs/<run A>/*.rrd runs/<run B>/*.rrd -o compare.rrd
rerun rrd route compare.rrd runs/<run A>/ppo.rbl | rerun --bind 127.0.0.1 -
```

Append the `.rbl` in the second step: `rerun rrd route --recording-id` drops
blueprint activation commands when combining multiple inputs, whereas
`rerun rrd route` without `--recording-id` forwards them verbatim. Caveats:
(1) give the two runs distinct `run_label`s so their paths do not collide;
(2) metrics logged only by run B are not pre-placed in run A's blueprint (add
them in the viewer or attach run B's `.rbl`); (3) frame views, fan views,
and the Markdown summary (`/summary/<label>`) in run A's blueprint follow
run A's label (run B's frames, fans, and summary remain in the recording
under its label).

A generation run also gets a fan per trial: each generation's fitness as
its whiskers, quartiles and median, which `EvolutionaryLoop` reports as
`ea/fitness/...`. Any five metrics named `<family>/{whisker_lo, q25,
median, q75, whisker_hi}` are drawn so.

## Live mode (`live` feature)

By default `rlevo-rerun` writes only `.rrd` / `.rbl` files and does not build
`re_relay_server`. Enable the opt-in `live` feature to stream a running suite
into a local Rerun viewer over loopback gRPC (`127.0.0.1`) while still writing
the exact same on-disk recordings:

```sh
cargo add rlevo-rerun --features live
```

```rust,ignore
use rlevo_rerun::{LiveConfig, RerunConfig, RerunSink};

let config = RerunConfig::new("runs", "ppo").with_live(LiveConfig::default());
let mut sink = RerunSink::new(config)?;
// When `on_suite_start` runs, `sink.live_url()` returns
// `Some("rerun+http://127.0.0.1:9876/relay")` and logs `rerun <url>` via
// `tracing::info!`.
```

- **Loopback only:** always binds `127.0.0.1` (default port `9876`, or `0` for
  an ephemeral loopback port). If the port is occupied, the sink warns once
  and falls back cleanly to file-only mode.
- **Bounded memory:** `LiveConfig::default()` caps in-memory history for
  late-connecting viewers at `256 MiB` (evicting oldest temporal chunks FIFO
  while keeping static data, store metadata, and blueprints; set `0` for
  zero-history live tailing).
- **Live cadence & blueprints:** switches chunk batching from `10 s` to
  `200 ms` (still overridable via `RERUN_FLUSH_TICK_SECS`), pushes an
  immediate Stage 1 skeleton blueprint, debounced (`500 ms`) Stage 2 layout
  refreshes as new metrics/frames/fans appear, and the exact Stage 3 final
  blueprint (with the Markdown **Summary** tab) at `on_suite_end` — all with
  `make_default: true, make_active: false`.

## Versions

rerun guarantees that a recording opens only across adjacent minor
versions. So this crate has its own release line, separate from the other
`rlevo` crates: it releases when rerun moves a minor, and it pins rerun with
a caret inside one minor.

## License

MIT OR Apache-2.0
