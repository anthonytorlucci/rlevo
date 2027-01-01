//! A [rerun](https://rerun.io) recording sink for the `rlevo` evaluation
//! harness.
//!
//! This crate is the one place in the workspace that links rerun. The
//! harness ([`rlevo_harness`]) reports a run through its
//! [`RunSink`](rlevo_harness::sink::RunSink) trait and knows nothing
//! about rerun; [`RerunSink`] is a `RunSink` that turns those events into
//! `.rrd` recordings the rerun viewer opens. No rerun type appears in this
//! crate's API, so a rerun upgrade is not a breaking change of it.
//!
//! # What a run writes
//!
//! One file per trial, all under one recording ID (the run's, which the
//! harness draws and a resumed run keeps), so the viewer shows the files of a
//! run as one recording and overlays its seeds. A trial's file is
//!
//! ```text
//! <output dir>/<run ID>/<run label>.<environment index>-<environment>.<trial index>.rrd
//! ```
//!
//! with free text cleaned to letters, digits, `_` and `-`. The run ID is in
//! the harness's summary ([`SuiteSummary::run_id`](rlevo_harness::summary::SuiteSummary::run_id)), which is what joins a
//! summary's JSON to its recordings. Each file holds, for its trial:
//!
//! - every episode's return and length, training and evaluation apart;
//! - every metric the trial's agent or generation loop reported, at each
//!   point the harness read it;
//! - every update's statistics that a learner logs as a `tracing` event at
//!   [`UPDATE_TARGET`](rlevo_core::fitness::UPDATE_TARGET), when
//!   [`UpdateLayer`] is installed;
//! - the environment's frames, when the suite draws it (see
//!   [Frames](#frames));
//! - the trial's identity, task and build, as properties of the recording;
//! - a status entry, when the trial ended in an error.
//!
//! Beside them, at the suite's end, each environment's cross-seed band (see
//! [The cross-seed band](#the-cross-seed-band)), the static Markdown run
//! summary (`<run label>.summary.rrd`), and the run's blueprint (see
//! [The run's blueprint](#the-runs-blueprint)).
//!
//! Values sit at `/metrics/<metric>/<environment>/<run label>/<trial>`,
//! metric and environment first, so one view rooted at
//! `/metrics/<metric>/<environment>` overlays every trial—and, when two runs
//! with different labels are routed into one recording, overlays both runs
//! automatically. Episode return and length have their phase, `train` or
//! `eval`, after the metric. The environment is its ID; in a suite that has
//! one ID more than once, each of those is `<environment index>-<ID>`, so
//! the two do not share a path.
//!
//! Every series is drawn by the least and greatest value under each pixel,
//! not their mean, which is the viewer's default. Over a long run the mean
//! draws a sparse spike, such as a reward bonus or a loss that blows up, at
//! a fraction of its height.
//!
//! ## Frames
//!
//! A suite given a scene
//! ([`Suite::with_scene`](rlevo_harness::suite::Suite::with_scene), usually
//! an environment's
//! [`SceneSource::scene`](rlevo_core::render::SceneSource::scene)) hands
//! the sink a frame after the `reset` and after each step of the episodes
//! it samples. By default those are the evaluation episodes of each
//! environment's first trial
//! ([`FrameSampling`](rlevo_harness::suite::FrameSampling)). Every frame
//! carries the step's reward and reward components, and the frames at the
//! sampling's stride carry the drawn scene. The sink logs:
//!
//! - the scene's parts below `/env/<environment>/<run label>/<trial>/<part>`.
//!   A `/` in a part's name makes a level; empty levels are dropped, and a
//!   name with none is `_`. 2-D points, line strips and boxes are drawn with
//!   the scene's `+y` up turned to the viewer's `+y` down, and an image as
//!   it is, row 0 at the top. 2-D parts layer in deterministic draw order
//!   (`Image` < `Boxes2D` < `LineStrips2D` < `Points2D`) with explicit
//!   screen-space radii (`4.5` UI points for points, `1.5` UI points for
//!   line strips). 3-D rigid bodies ([`Primitive::Body3D`](rlevo_core::render::Primitive::Body3D),
//!   right-handed `+z` up; ADR 0124) log `ViewCoordinates::RIGHT_HAND_Z_UP`
//!   statically at `/env/<environment>/<run label>/<trial>`, solid-fill
//!   `Boxes3D`/`Capsules3D`/`Ellipsoids3D` geometry statically once per shape
//!   (clearing the prior static archetype on cross-variant replacement), and
//!   per-frame world poses temporally via `Transform3D`. 3-D triangle meshes
//!   ([`Primitive::Mesh3D`](rlevo_core::render::Primitive::Mesh3D), ADR 0125)
//!   log statically once when unchanged (bitwise equality) with area-weighted
//!   vertex normals and Viridis scalar vertex colormapping; 3-D point clouds
//!   ([`Primitive::Points3D`](rlevo_core::render::Primitive::Points3D),
//!   ADR 0125) log temporally on every sampled scene (with screen-space UI
//!   radii and Plasma scalar colormapping) so cursor-relative
//!   `VisibleTimeRanges` generation trails never vanish when a population
//!   converges. Semantic part names
//!   (matched on the final non-empty segment) get fixed cues — hazards red,
//!   goals green, floors/tracks/ice light grey, walls dark slate, actors
//!   (`agent`, `cart`, `torso`, `segment0`, ...) blue — and all other parts
//!   fall back to the remaining Tableau-10 hues first, so a scene names kinds
//!   as parts (`tiles/wall`, `tiles/lava`, `cart`, `pole`) and sets no colour;
//! - a 2-D part only when it differs from what was last logged at its path,
//!   a 3-D pose only when it changes, and a 3-D mesh only when it changes, so
//!   static layouts cost one row. A temporal part the last scene had and this
//!   one has not is cleared temporally via `Clear::flat()` at that frame (note
//!   that temporal clears do not remove static 3-D geometry chunks from the
//!   static store, so a `GenerationTrial::with_scene` `FnMut` closure targeting
//!   `RerunSink` may emit an unchanged `Mesh3D` only on generation 1 to avoid
//!   per-generation buffer copies — whereas a stateless snapshot sink expects
//!   every scene to be self-contained);
//! - for generation trials given a scene
//!   ([`GenerationTrial::with_scene`](rlevo_harness::evaluator::GenerationTrial::with_scene)),
//!   [`RunSink::on_scene`](rlevo_harness::sink::RunSink::on_scene) logs the
//!   scene below `/env/<environment>/<run label>/<trial>/<part>` on the
//!   `generation` timeline;
//! - the step's reward as the metric `env/reward`, each reward component as
//!   `env/reward_component/<key>`, and each of the scene's scalar parts as
//!   `env/<name>`, a series per named value. They are series like any other
//!   metric, with views of their own in the blueprint. A scalar part named
//!   `reward`, or starting with `reward_component/`, would share a path with
//!   these, so do not name one so.
//!
//! Every frame's rows are on `step` and on `frame`, the frame's index in its
//! trial. An episode's last frame and the next episode's first share a
//! `step`, since no step is taken between them, so on `step` the viewer
//! shows the second. On `frame` each has a place of its own.
//!
//! The frames are of the sampled episodes only: by default, one trial of
//! each environment. A drawn scene costs more than a number, and an image
//! more again, so set the sampling's stride for the environment.
//!
//! ## The run's blueprint
//!
//! At the suite's end the sink also writes the run's blueprint, the layout
//! the viewer opens the run's metrics in:
//!
//! ```text
//! <output dir>/<run ID>/<run label>.rbl
//! ```
//!
//! with the label cleaned as in the trial files' names. Metrics are tracked
//! per environment, so a multi-environment suite never emits an empty view
//! for another environment's metric. Each non-empty environment lays out its
//! views in a structured container:
//!
//! - When an environment drew frames or generation scenes, a `Horizontal`
//!   split (`40% / 60%`) places its spatial view(s) (`2D` with optional
//!   `VisualBounds2D`, or `3D` with a visible `z = 0` `LineGrid3D` on
//!   `Plane3D::XY`, optional `EyeControls3D::with_tracking_entity` when the
//!   scene names a `camera_target`, and—for generation runs—a 10-generation
//!   cursor-relative `VisibleTimeRanges` ghost trail on `generation`) on the
//!   left and its metrics on the right (or a `Grid` named for the environment
//!   if no metric or summary pane is present).
//! - Metrics are grouped into non-empty `Tabs` (unwrapped to a `Grid` when
//!   only one tab is non-empty): **Overview** (episode return and length for
//!   episodic runs; `ea/{best_fitness,best_fitness_ever,mean_fitness,worst_fitness}`
//!   and `coea/{binding_fitness,best_fitness_a,best_fitness_b,mean_fitness_a,mean_fitness_b}`
//!   for generation runs), **Population** (fan views; see [A fan](#a-fan)),
//!   **Diagnostics** (`rl/*`, non-headline `ea/*` and `coea/*`, and custom
//!   metrics), and **Environment** (`env/*`).
//! - A static Markdown **Summary** (`TextDocument` logged at
//!   `/summary/<run label>` in `<run label>.summary.rrd` with suite metadata,
//!   provenance, task hashes, seed counts, headline stats, and trial errors)
//!   appears as the trailing tab inside the metric `Tabs` for a
//!   single-environment suite, or as a top-level sibling tab beside the
//!   environment tabs for a multi-environment suite.
//!
//! A time-series view is rooted at `/metrics/<metric>[/<phase>]/<environment>`,
//! omitting the run label and trial index, so every trial—and every run label
//! combined into one recording—overlays in it. Every time-series view sets its
//! view range to the whole run (so runs longer than 2,000 steps do not open
//! clipped to 1,000 ticks either side of the cursor) and pins its legend to
//! the bottom-right corner. The viewer opens on the `step` timeline (or
//! `generation` for a generation run) with the Selection Panel collapsed and
//! the Blueprint and Time panels expanded.
//!
//! The command that [`RerunSink::viewer_instructions`] gives for opening
//! the run routes the trial files and the blueprint through `rerun rrd route`
//! into the viewer on its standard input, and that is the way to open them
//! together. Named as arguments, the files go through the viewer's local
//! catalog, where the layout applies only if the blueprint happens to be
//! registered before the first recording starts to stream.
//!
//! The blueprint is the application's default layout, and is not forced on
//! the viewer as the active one. The recording's application ID is scoped by
//! trial kind and the suite's environment set (for example,
//! `rlevo-episodic:cartpole` or `rlevo-generation:sphere`; multi-environment
//! suites join names, sorted, with `:` up to 64 bytes and fall back to a
//! count plus a short digest beyond that, so the order a suite lists its
//! environments in does not change the ID). Because of that scoping, layout edits made in
//! the viewer persist across runs on the same task—including cross-algorithm
//! comparisons—and never bleed into unrelated environments. When switching to
//! an algorithm that logs different custom metrics on the same environment,
//! use the viewer's "Reset to default blueprint" to refresh the cached layout
//! to the newly loaded run's default. The entry beside it, "Reset to
//! heuristic blueprint", gives the viewer's own layout instead.
//!
//! No blueprint (and no `.summary.rrd`) is written for a run in which no
//! trial reached an episode or a generation, since nothing then says which
//! application the run belongs to; for a run in which this process wrote no
//! trial, so a resumed run with nothing left to do keeps the earlier files;
//! or for a run whose environments have nothing to lay out. Without one, the
//! viewer lays the run out itself.
//!
//! One resume boundary to keep in mind:
//!
//! - When a multi-environment run resumes and an earlier environment ran no
//!   trials in the resumed process, the rewritten blueprint recovers that
//!   environment's evaluation episodes, fans, and final summary metrics from
//!   [`SuiteSummary`](rlevo_harness::summary::SuiteSummary), not
//!   training-only episodes, `UpdateLayer` losses, or frame views recorded
//!   only in the earlier process.
//!
//! ## Comparing runs
//!
//! Two runs recorded on the same environment set with distinct `run_label`s
//! share the same application ID, metric view origins, and deterministic grid
//! and metric-view IDs, so they overlay in the viewer with no manual
//! blueprint editing. Combine them into one recording ID with
//! `rerun rrd route`, then append one run's blueprint in a second pass:
//!
//! ```sh
//! rerun rrd route --recording-id compare runs/<run A>/*.rrd runs/<run B>/*.rrd -o compare.rrd
//! rerun rrd route compare.rrd runs/<run A>/<label A>.rbl | rerun --bind 127.0.0.1 -
//! ```
//!
//! The blueprint must be appended after `--recording-id`: when
//! `--recording-id` is set on multiple inputs, `rerun rrd route` drops
//! blueprint activation commands by design, whereas `rerun rrd route` with no
//! `--recording-id` forwards every message verbatim—including the blueprint's
//! `make_default: true, make_active: false` activation command—without
//! decoding payloads.
//!
//! Three caveats apply:
//!
//! - **Distinct `run_label`s are required.** Two runs with the same label
//!   share entity paths and collide in the combined recording.
//! - **Algorithm-specific extra metrics.** Only metrics present in the chosen
//!   `.rbl` (run A above) get pre-built views; extra metrics unique to run B
//!   still appear in the recording and can be added in the viewer, or you can
//!   attach run B's `.rbl` instead.
//! - **Run B's frames, fans, and summary.** Frame views
//!   (`/env/<env>/<label>/<trial>`), fan views, and the Markdown summary
//!   (`/summary/<label>`) are scoped to the label of the chosen `.rbl`; run
//!   B's frames, fans, and summary remain in the recording and can be added
//!   as views in the viewer when needed.
//!
//! ## The cross-seed band
//!
//! The viewer does no arithmetic across series, so at the suite's end the
//! sink computes, for each environment, the mean across its seeds of every
//! series they logged and their spread about it, and writes them to a file
//! of the environment's own:
//!
//! ```text
//! <output dir>/<run ID>/<run label>.<environment index>-<environment>.band.rrd
//! ```
//!
//! cleaned as a trial file's name is. It is under the run's recording ID,
//! so the viewer merges it into the run, and the open command's `*.rrd`
//! takes it in. Each series has three lines in a deterministic hue derived
//! from `<run label>`: full-opacity `mean` (width `2.5`) and reduced-alpha
//! `lo`/`hi` spread bounds (alpha `110`, width `1.0`), named `<run label>
//! mean (<n> seeds)`, `<run label> − sd` and `<run label> + sd` in the
//! legend:
//!
//! ```text
//! /metrics/<metric>[/<phase>]/<environment>/<run label>/band/mean
//! /metrics/<metric>[/<phase>]/<environment>/<run label>/band/lo
//! /metrics/<metric>[/<phase>]/<environment>/<run label>/band/hi
//! ```
//!
//! below the metric's view origin and grouped under the run label beside its
//! trials, which are numbered, so each overlaid run keeps a band of its own.
//! The colour is one of ten, so two labels can share one; the legend names
//! each line by its label. `lo` and `hi` are the mean less and plus one standard
//! deviation, the population one (divided by the number of seeds).
//!
//! - **An episodic trial's series** are on `step`, and seeds end their
//!   episodes at different steps, so each seed is read at a grid of up to
//!   200 evenly spaced steps by linear interpolation between its rows on
//!   either side: the line the viewer draws between them. The grid runs
//!   from the latest of the seeds' first steps to the earliest of their
//!   last, so every point has every seed of the series. Training and
//!   evaluation are series of their own, each with its grid. The band is on
//!   `step` alone.
//!
//!   A trial keeps at most 65,536 values of a series for this. Past that it
//!   keeps every second, then every fourth, and so on, evenly, and always
//!   its last, so a run's memory stays bounded; the band of so long a
//!   series follows the thinned line, as close to the drawn one as the
//!   kept values are spaced.
//! - **A generation trial's series** are on `generation`, which means the
//!   same point in every seed's run, so they are averaged as they stand, at
//!   the generations every seed has. A generation trial's values on another
//!   timeline, such as a learner's updates on `step`, have no band.
//! - A series has a band when two or more trials logged a finite value of
//!   it, and averages those trials: a trial that never logged the series,
//!   or logged only non-finite values of it, is not one of its seeds, and
//!   the legend's count says so. Non-finite values are dropped, and of
//!   several values at one time the last logged counts.
//! - **Left out:** trials that errored, which would cut every span short,
//!   the `env/` series of frames, which are a sample, by default of one
//!   trial, and a fan's members (see [A fan](#a-fan)). The file's properties, under `/__properties/band/<environment>/<run
//!   label>`, count both kinds of trial: `band_left_out` the
//!   errored ones, and `band_seeds` the rest, the most any series averages.
//! - **The band needs every trial's values.** An environment that has a
//!   trial this process has no values of, one an earlier process ran before
//!   a resume or one whose file could not be opened, gets no band, with a
//!   warning, unless that trial errored and would be left out anyway.
//! - **A band file that no longer matches is removed.** When this process
//!   ran any trial of an environment, a band an earlier process wrote for
//!   it averaged trials that have since changed: it is replaced by the new
//!   band, or removed when there is none. An environment this process ran
//!   nothing of keeps its band.
//!
//! ### Other statistics
//!
//! The band is the one statistic the sink computes. The files are ordinary
//! rerun recordings, so any tool that reads them can compute others, such
//! as an interquartile mean or a bootstrap interval: each seed's values are
//! below `/metrics/<metric>[/<phase>]/<environment>/<run label>/<trial
//! index>`, and the band's below `.../band/`, so a reader tells them apart
//! by the numbered part.
//!
//! ## A fan
//!
//! Five metrics a producer names
//!
//! ```text
//! <family>/whisker_lo  <family>/q25  <family>/median  <family>/q75  <family>/whisker_hi
//! ```
//!
//! with no phase are a fan: a distribution's five numbers at each point in
//! time. The blueprint gives each trial's fan one time-series view, titled
//! `<family>, trial <n>`, listing the members it logged; each is drawn in
//! the trial's palette colour, the whiskers thinnest and the median widest,
//! named `whisker`, `q25`, `median`, `q75` and `whisker` in the legend. A
//! member has no view of its own and no cross-seed band: a fan is one
//! trial's distribution, and seeds compare on their other series.
//!
//! `EvolutionaryLoop` reports each generation's fitness so, as
//! `ea/fitness/...` beside `ea/best_fitness` and `ea/worst_fitness`, so a
//! generation run gets a fan per trial. Any producer that names five
//! metrics so gets one too, an agent's return quantiles say, with no change
//! here.
//!
//! A family under `env/` is never a fan: that is the sink's own namespace
//! for a frame's series, so a scene's scalar part called `median` keeps its
//! own view. A fan view names its members in rerun's query language, where
//! `$origin` stands for the view's origin; a run label, environment or
//! family containing that text gives an empty fan view, and the sink warns
//! when it writes one. A run resumed after some of its trials gives each of
//! the earlier trials the fans its other trials logged.
//!
//! # What it touches
//!
//! By default the sink writes files, and only in the output directory it was
//! given: the trial files, the bands, the run summary, and the blueprint. It
//! reads an environment only through the scene the harness hands it, drawn
//! through `&E`. In the default build it opens no network connection and
//! starts no server and no viewer. [`RerunSink::viewer_instructions`]
//! returns the command that opens a run as text; running it is the
//! researcher's act, and the command tells the viewer to listen on this
//! machine alone.
//!
//! ## Live streaming (`live` feature)
//!
//! Enabling the off-by-default `live` cargo feature adds `rerun/server` and
#![cfg_attr(
    feature = "live",
    doc = " exposes [`LiveConfig`], [`RerunConfig::with_live`], and [`RerunSink::live_url`]."
)]
#![cfg_attr(
    not(feature = "live"),
    doc = " exposes `LiveConfig`, `RerunConfig::with_live`, and `RerunSink::live_url`."
)]
//! When configured, [`RerunSink`] hosts one loopback-only (`127.0.0.1`) Rerun
//! gRPC server per suite while still writing every `.rrd` and `.rbl` file to
//! disk. All trials, cross-seed bands, the Markdown run summary, and
//! progressive blueprints (`make_default: true, make_active: false`) fan into
//! the same server with a `200 ms` live flush cadence (overridable via
//! `RERUN_FLUSH_TICK_SECS`) and a bounded in-memory history (`256 MiB` by
//! default; oldest temporal chunks evict FIFO while static data and blueprints
//! stay retained). If the configured port is already occupied, the sink warns
//! once and falls back cleanly to file-only recording.
//!
//! Two things to know all the same:
//!
//! - A recording holds what the harness reported of the run: its metrics,
//!   each trial's seed, and the build's version, platform and git commit.
//!   Whoever can read the directory, or is sent a file, can read those.
//! - The rerun SDK this crate links contains rerun's network client and its
//!   analytics crate. The sink calls neither. The viewer is a separate
//!   program with settings of its own, usage analytics among them
//!   (`rerun analytics`).
//!
//! # Examples
//!
//! ```no_run
//! use rlevo_rerun::{RerunConfig, RerunSink};
//!
//! let mut sink = RerunSink::new(RerunConfig::new("runs", "ppo"))?;
//! // Hand `&mut sink` to `Evaluator::run_suite` or `run_trials`, then:
//! if let Some(how) = sink.viewer_instructions() {
//!     println!("{how}");
//! }
//! # Ok::<(), rlevo_rerun::RerunError>(())
//! ```

mod band;
mod blueprint;
mod fan;
mod frame;
mod layer;
#[cfg(feature = "live")]
mod live;
mod registry;
mod sink;
mod summary;
mod trial;

pub use layer::UpdateLayer;
#[cfg(feature = "live")]
pub use live::LiveConfig;
pub use sink::{RerunConfig, RerunError, RerunSink};
