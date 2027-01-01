//! One trial's recording: its file, its stream, and where its values go.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::OnceLock;
#[cfg(feature = "live")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::Mutex;
use rerun::log::ChunkBatcherConfig;
use rerun::{AsComponents, EntityPath, EntityPathPart, RecordingStream, RecordingStreamBuilder};
use rlevo_core::render::{Point3, Pose3, Primitive, Rect, Scene, Shape3D};
use rlevo_harness::sink::Frame;
use rlevo_harness::summary::{EpisodeSummary, Phase};

use crate::band::Thinned;
use crate::fan;
use crate::frame::{self, Drawn, Drawn3D};

/// The metric a frame's reward is logged as.
pub(crate) const STEP_REWARD: &str = "env/reward";

/// The metric a frame's reward component `<key>` is logged as, less `/<key>`.
pub(crate) const REWARD_COMPONENT: &str = "env/reward_component";

/// The metric a scene's scalar part `<name>` is logged as, less `/<name>`.
pub(crate) const SCENE_SCALAR: &str = "env";

/// The timelines a band is read on: `step` for an episodic trial,
/// `generation` for a generation trial. A trial logs on one or the other.
const BAND_TIMELINES: [&str; 2] = ["step", "generation"];

/// One series' rows on a band timeline, as `(time, value)`, in the order
/// logged.
pub(crate) type Rows = Vec<(i64, f64)>;

/// A kept series: its metric, its phase, and the band timeline its rows
/// are on.
pub(crate) type SeriesKey = (String, Option<&'static str>, &'static str);

/// A trial's series kept for the band, each with its rows.
pub(crate) type Kept = BTreeMap<SeriesKey, Rows>;

/// [`Kept`] as a trial holds it: by name, then phase and timeline, so a
/// name already seen is found by `&str`.
type KeptByName = BTreeMap<String, BTreeMap<(Option<&'static str>, &'static str), Thinned>>;

/// Which loop a trial drives. The application ID follows it, because the
/// viewer keeps a layout per application ID and the two kinds want different
/// ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrialKind {
    /// An agent playing episodes.
    Episodic,
    /// A generation loop.
    Generation,
}

impl TrialKind {
    // No dots: rerun turns them into hyphens.
    pub(crate) fn prefix(self) -> &'static str {
        match self {
            Self::Episodic => "rlevo-episodic",
            Self::Generation => "rlevo-generation",
        }
    }

    /// The timeline a band of this kind's series is on: `step` for an
    /// episodic trial, `generation` for a generation trial.
    pub(crate) fn band_timeline(self) -> &'static str {
        match self {
            Self::Episodic => "step",
            Self::Generation => "generation",
        }
    }
}

/// FNV-1a 64-bit hash over `parts`, separated by `0xff` so two splittings of
/// the same bytes do not collide.
pub(crate) fn fnv1a_64(mut state: u64, parts: &[&str]) -> u64 {
    for part in parts {
        for byte in part.bytes().chain([0xff]) {
            state = (state ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    state
}

/// FNV-1a 64-bit offset basis.
pub(crate) const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// Maximum length of a generated application ID. Well below rerun's own
/// 180-byte `EntryName` limit so the viewer never truncates or migrates it.
const MAX_APP_ID_BYTES: usize = 64;

/// Resolved environment names for a suite's `env_ids`, in suite order.
pub(crate) fn env_names(env_ids: &[String]) -> Vec<String> {
    (0..env_ids.len())
        .filter_map(|index| env_name(env_ids, index))
        .collect()
}

/// The application ID for a run of `kind` over `env_names`: scoped by trial
/// kind and environment set so viewer layout edits persist across runs on
/// the same task (including cross-algorithm comparisons) and never bleed
/// across different environments.
///
/// The names are sorted first, so the ID is of the set and not of the order
/// a suite lists it in: two suites over the same environments share one ID
/// whichever comes first in each.
///
/// Uses `:` as separator and [`file_safe`] segments (ASCII alphanumeric,
/// `_`, `-`), which rerun accepts verbatim with no migration or warning.
/// Long names fall back to a bounded prefix or count with an 8-hex FNV-1a
/// digest of the full, sorted environment list.
pub(crate) fn application_id(kind: TrialKind, env_names: &[String]) -> String {
    let prefix = kind.prefix();
    if env_names.is_empty() {
        return prefix.to_string();
    }
    let mut refs: Vec<&str> = env_names.iter().map(String::as_str).collect();
    refs.sort_unstable();
    let safe: Vec<String> = refs.iter().map(|name| file_safe(name)).collect();
    let candidate = format!("{prefix}:{}", safe.join(":"));
    if candidate.len() <= MAX_APP_ID_BYTES {
        return candidate;
    }
    let digest = (fnv1a_64(FNV1A_OFFSET, &refs) & 0xffff_ffff) as u32;
    if safe.len() == 1 {
        // Reserve `:{trunc}-{8hex}` within `MAX_APP_ID_BYTES`.
        let budget = MAX_APP_ID_BYTES.saturating_sub(prefix.len() + 1 + 9);
        let trunc = &safe[0][..safe[0].len().min(budget)];
        format!("{prefix}:{trunc}-{digest:08x}")
    } else {
        format!("{prefix}:{}-envs-{digest:08x}", safe.len())
    }
}

/// Converts a formatted application ID into rerun's [`rerun::ApplicationId`].
pub(crate) fn rerun_app_id(app_id: &str) -> rerun::ApplicationId {
    rerun::ApplicationId::new_or_unknown(app_id)
}

/// What names a trial inside a run, and the run it belongs to.
#[derive(Debug, Clone)]
pub(crate) struct TrialIdentity {
    pub(crate) run_id: String,
    pub(crate) suite: String,
    pub(crate) label: String,
    pub(crate) env_id: String,
    /// The environment's name in entity paths: its ID, or, when the suite
    /// has that ID more than once, `<environment index>-<ID>`, so two
    /// environments under one ID do not log to one path.
    pub(crate) env_name: String,
    /// The suite's resolved environment names, in order: scopes the run's
    /// application ID.
    pub(crate) suite_envs: Vec<String>,
    pub(crate) env_idx: usize,
    pub(crate) trial_idx: usize,
    pub(crate) seed: u64,
    pub(crate) sdk_version: String,
}

/// A trial's file and the stream that writes it.
///
/// The stream opens on first use, since the application ID depends on the
/// trial's kind and nothing says which it is before its first episode or
/// generation. Every method takes `&self`: the handle is shared between the
/// sink and its tracing layer.
#[derive(Debug)]
pub(crate) struct TrialStream {
    identity: TrialIdentity,
    path: PathBuf,
    /// `Some(None)` once opening has failed: it is not tried again.
    stream: OnceLock<Option<RecordingStream>>,
    /// The episode `on_episode` delivered, held until the metrics read that
    /// follows it says how many steps the trial has taken.
    pending: Mutex<Option<EpisodeSummary>>,
    /// Updates logged before the stream was open, in order: each its index,
    /// its step and its statistics. The layer cannot open the stream, since
    /// it does not know the trial's kind, so they wait for the sink to.
    early_updates: Mutex<Vec<EarlyUpdate>>,
    /// The trial's step count at its last episode boundary.
    last_step: AtomicU64,
    /// Update events logged so far: the next one's index.
    updates: AtomicU64,
    /// Log calls rerun refused.
    failures: AtomicU64,
    /// The metrics logged so far: each name, with the phases it was logged
    /// under (`None` for a metric with no phase). Keyed by name so a name
    /// already seen is found by `&str`, with nothing allocated.
    logged: Mutex<BTreeMap<String, BTreeSet<Option<&'static str>>>>,
    /// The series given their drawing style, once each.
    styled: Mutex<HashSet<EntityPath>>,
    /// The rows the band is computed from.
    kept: Mutex<KeptByName>,
    /// What the trial's frames have drawn.
    frames: Mutex<FrameState>,
    /// Optional suite-scoped live server sink.
    #[cfg(feature = "live")]
    live: Option<crate::live::SharedLiveSink>,
    /// Set with `Release` after inserting a brand-new `(metric, phase)` or
    /// drawing the first frame; cleared with `AcqRel` before snapshotting
    /// for live Stage 2 blueprint refreshes.
    #[cfg(feature = "live")]
    layout_dirty: AtomicBool,
}

/// Spatial dimensionality of the parts drawn in a trial so far.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum DrawnDim {
    #[default]
    None,
    TwoD,
    ThreeD,
    Mixed,
}

impl DrawnDim {
    fn is_drawn(self) -> bool {
        self != Self::None
    }

    fn is_3d(self) -> bool {
        matches!(self, Self::ThreeD | Self::Mixed)
    }

    /// Records a 2-D part and returns whether the trial now mixes 2-D and 3-D.
    fn record_2d(&mut self) -> bool {
        *self = match *self {
            Self::None | Self::TwoD => Self::TwoD,
            Self::ThreeD | Self::Mixed => Self::Mixed,
        };
        *self == Self::Mixed
    }

    /// Records a 3-D part and returns `(first_3d, is_mixed)`.
    fn record_3d(&mut self) -> (bool, bool) {
        let first_3d = !self.is_3d();
        *self = match *self {
            Self::None | Self::ThreeD => Self::ThreeD,
            Self::TwoD | Self::Mixed => Self::Mixed,
        };
        (first_3d, *self == Self::Mixed)
    }
}

/// Persistent static 3-D geometry stored at an entity path.
///
/// Compared with bitwise `f32::to_bits` equality so `NaN` values or vertices
/// still deduplicate cleanly instead of re-logging every generation.
#[derive(Debug, Clone)]
enum Static3D {
    Body(Shape3D),
    Mesh {
        vertices: Vec<Point3>,
        triangles: Vec<[u32; 3]>,
        values: Vec<f32>,
    },
}

fn point3_bits_eq(a: Point3, b: Point3) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
}

fn shape3d_bits_eq(a: &Shape3D, b: &Shape3D) -> bool {
    match (a, b) {
        (
            Shape3D::Box {
                half_extents: ha, ..
            },
            Shape3D::Box {
                half_extents: hb, ..
            },
        ) => {
            ha[0].to_bits() == hb[0].to_bits()
                && ha[1].to_bits() == hb[1].to_bits()
                && ha[2].to_bits() == hb[2].to_bits()
        }
        (
            Shape3D::Capsule {
                a: a0,
                b: b0,
                radius: r0,
                ..
            },
            Shape3D::Capsule {
                a: a1,
                b: b1,
                radius: r1,
                ..
            },
        ) => point3_bits_eq(*a0, *a1) && point3_bits_eq(*b0, *b1) && r0.to_bits() == r1.to_bits(),
        (Shape3D::Sphere { radius: r0, .. }, Shape3D::Sphere { radius: r1, .. }) => {
            r0.to_bits() == r1.to_bits()
        }
        _ => a == b,
    }
}

impl Static3D {
    fn matches_body(&self, shape: &Shape3D) -> bool {
        matches!(self, Self::Body(prev) if shape3d_bits_eq(prev, shape))
    }

    fn matches_mesh(&self, vertices: &[Point3], triangles: &[[u32; 3]], values: &[f32]) -> bool {
        let Self::Mesh {
            vertices: prev_v,
            triangles: prev_t,
            values: prev_val,
        } = self
        else {
            return false;
        };
        prev_v.len() == vertices.len()
            && prev_t == triangles
            && prev_val.len() == values.len()
            && prev_v
                .iter()
                .zip(vertices)
                .all(|(&a, &b)| point3_bits_eq(a, b))
            && prev_val
                .iter()
                .zip(values)
                .all(|(&a, &b)| a.to_bits() == b.to_bits())
    }
}

/// What was last logged temporally at an entity path, keeping `Points3D`
/// zero-allocation because `Points3D` is never deduplicated across frames.
#[derive(Debug)]
enum LastPart {
    TwoD(Primitive),
    Body3D(Pose3),
    Points3D,
}

/// What a trial's frames have drawn so far.
#[derive(Debug, Default)]
struct FrameState {
    /// The frames logged: the next one's index on the `frame` timeline.
    count: u64,
    /// Each temporal part's path and last logged marker, for the parts the
    /// last drawn frame had. Static-only `Mesh3D` lives in `static_3d` alone.
    last: HashMap<EntityPath, LastPart>,
    /// Persistent record of the static 3-D geometry (`Body3D` shape or `Mesh3D`)
    /// currently stored at each entity path. Never cleared on temporal `gone` /
    /// `Clear::flat()`, so reappearance or cross-variant replacement always
    /// knows whether a prior static archetype needs `clear_fields()`.
    static_3d: HashMap<EntityPath, Static3D>,
    /// Part names in the order the trial first drew them: a part's place is
    /// its colour.
    order: Vec<String>,
    /// The first bounds a scene gave.
    bounds: Option<Rect>,
    /// The first non-empty camera target part path a scene gave.
    camera_target: Option<EntityPath>,
    /// Dimensionality of parts drawn so far.
    dim: DrawnDim,
    /// Whether a primitive or 3-D shape this crate does not draw was met, and
    /// warned of.
    warned: bool,
    /// Whether a trial mixing 2-D and 3-D geometry was already warned of.
    warned_mixed: bool,
}

impl FrameState {
    fn colour(&mut self, name: &str) -> rerun::Color {
        if let Some(colour) = frame::semantic_colour(name) {
            return colour;
        }
        let index = self
            .order
            .iter()
            .position(|seen| seen == name)
            .unwrap_or_else(|| {
                self.order.push(name.to_string());
                self.order.len() - 1
            });
        frame::fallback_colour(index)
    }
}

/// Spatial dimensionality and view configuration for a trial's frame view.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FrameSpace {
    /// 2-D spatial view with optional scene bounds.
    TwoD { bounds: Option<Rect> },
    /// 3-D spatial view (`+z` up) with optional relative camera-target part path.
    ThreeD { camera_target: Option<EntityPath> },
}

/// A trial's frames, for its view in the run's blueprint: the trial's
/// environment name, its index, and its 2-D/3-D spatial view configuration.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FrameView {
    pub(crate) env_name: String,
    pub(crate) trial_idx: usize,
    pub(crate) space: FrameSpace,
}

/// How rows are gathered into chunks before they are written in offline mode.
///
/// rerun's default writes what it has every 200 ms, which suits a live
/// viewer. Here a trial logs a row or two per entity in that time, so nearly
/// every row became a chunk of its own, and a chunk's framing is several
/// times a scalar's size: a 20-second PPO trial wrote 1.2 MB that rerun's own
/// `rrd optimize` packs into 79 KB. Ten seconds between writes gathers the
/// rows an entity logs meanwhile into one chunk.
///
/// The cost is what a killed run loses: the rows of its last ten seconds,
/// where it was the last fifth of a second. A trial that ends is flushed
/// whole. rerun's `RERUN_FLUSH_TICK_SECS` overrides the interval, and its
/// other batching variables their own settings.
const OFFLINE_BATCHING: ChunkBatcherConfig = ChunkBatcherConfig {
    flush_tick: Duration::from_secs(10),
    ..ChunkBatcherConfig::DEFAULT
};

/// Live-mode chunk batching: 200 ms cadence so curves and frames arrive
/// smoothly in a connected viewer while `RERUN_FLUSH_TICK_SECS` still
/// overrides it via [`ChunkBatcherConfig::apply_env`].
#[cfg(feature = "live")]
const LIVE_BATCHING: ChunkBatcherConfig = ChunkBatcherConfig {
    flush_tick: Duration::from_millis(200),
    ..ChunkBatcherConfig::DEFAULT
};

/// [`OFFLINE_BATCHING`] (or [`LIVE_BATCHING`] when `live` is true), with
/// rerun's environment variables applied over it.
///
/// rerun reads them itself only for a stream given no configuration, so a
/// stream given this one must apply them.
pub(crate) fn batching(live: bool) -> ChunkBatcherConfig {
    #[cfg(feature = "live")]
    let base = if live {
        LIVE_BATCHING
    } else {
        OFFLINE_BATCHING
    };
    #[cfg(not(feature = "live"))]
    let base = {
        let _ = live;
        OFFLINE_BATCHING
    };
    base.apply_env().unwrap_or_else(|error| {
        tracing::warn!(
            target: "rlevo_rerun",
            %error,
            "a rerun batching variable could not be read; it is ignored"
        );
        base
    })
}

/// Opens a recording stream that writes to `path`, and when `live` is `Some`,
/// simultaneously tees every chunk to the suite's live gRPC server.
pub(crate) fn open_recording_stream(
    app_id: &str,
    run_id: &str,
    path: &std::path::Path,
    #[cfg(feature = "live")] live: Option<&crate::live::SharedLiveSink>,
) -> Result<RecordingStream, rerun::RecordingStreamError> {
    open_recording_stream_inner(
        app_id,
        run_id,
        path,
        #[cfg(feature = "live")]
        live,
        rerun::decide_logging_enabled(true),
    )
}

fn open_recording_stream_inner(
    app_id: &str,
    run_id: &str,
    path: &std::path::Path,
    #[cfg(feature = "live")] live: Option<&crate::live::SharedLiveSink>,
    enabled: bool,
) -> Result<RecordingStream, rerun::RecordingStreamError> {
    if !enabled {
        return Ok(RecordingStream::disabled());
    }
    #[cfg(feature = "live")]
    if let Some(shared) = live {
        let file_sink = rerun::sink::FileSink::new(path)?;
        let sinks: Vec<Box<dyn rerun::sink::LogSink>> =
            vec![Box::new(file_sink), Box::new(shared.clone())];
        return RecordingStreamBuilder::new(rerun_app_id(app_id))
            .recording_id(run_id)
            .batcher_config(batching(true))
            .set_sinks(sinks);
    }
    RecordingStreamBuilder::new(rerun_app_id(app_id))
        .recording_id(run_id)
        .batcher_config(batching(false))
        .save(path)
}

/// An update logged before its trial's stream was open.
#[derive(Debug)]
struct EarlyUpdate {
    update: u64,
    step: u64,
    metrics: Vec<(&'static str, f64)>,
}

/// A step or index as rerun's sequence type.
pub(crate) fn sequence(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

/// The environment at `index` of a suite's `env_ids`, as its name in entity
/// paths: its ID, or, when the suite has that ID more than once,
/// `<index>-<ID>`, so two environments under one ID do not log to one path.
///
/// `None` when `index` is out of range: a suite whose list does not cover
/// the index names no environment there. The sink then falls back to the
/// trial's own environment ID, unchanged.
pub(crate) fn env_name(env_ids: &[String], index: usize) -> Option<String> {
    let id = env_ids.get(index)?;
    let repeated = env_ids.iter().filter(|other| *other == id).count() > 1;
    Some(if repeated {
        format!("{index}-{id}")
    } else {
        id.clone()
    })
}

/// `/metrics/<metric>[/<phase>]/<env name>`: where a time-series view for
/// one environment's metric is rooted, so every run label and trial of that
/// environment overlays in the same chart.
///
/// A `/` in the metric name stays hierarchy, so `rl/` and `ea/` metrics
/// group as subtrees; empty parts are dropped, and a name with no parts is
/// `unnamed`. The environment's name (see [`env_name`]) and the phase are
/// free text, one part each, which rerun escapes.
pub(crate) fn metric_origin(env_name: &str, metric: &str, phase: Option<&str>) -> EntityPath {
    let mut parts = vec![EntityPathPart::new("metrics")];
    let named = parts.len();
    parts.extend(
        metric
            .split('/')
            .filter(|part| !part.is_empty())
            .map(EntityPathPart::new),
    );
    if parts.len() == named {
        parts.push(EntityPathPart::new("unnamed"));
    }
    parts.extend(phase.map(EntityPathPart::new));
    parts.push(EntityPathPart::new(env_name));
    EntityPath::new(parts)
}

/// `/metrics/<metric>[/<phase>]/<env name>/<label>`: where one run label's
/// trials and cross-seed band for `metric` live below [`metric_origin`].
pub(crate) fn metric_label_root(
    env_name: &str,
    label: &str,
    metric: &str,
    phase: Option<&str>,
) -> EntityPath {
    metric_origin(env_name, metric, phase).join(&EntityPath::new(vec![EntityPathPart::new(label)]))
}

/// `/env/<env name>/<label>/<trial idx>`: where one trial's frames are
/// drawn, each part below it. The environment's name and the label are free
/// text, one part each, which rerun escapes.
pub(crate) fn frame_origin(env_name: &str, label: &str, trial_idx: usize) -> EntityPath {
    EntityPath::new(vec![
        EntityPathPart::new("env"),
        EntityPathPart::new(env_name),
        EntityPathPart::new(label),
        EntityPathPart::new(trial_idx.to_string()),
    ])
}

/// `/summary/<label>`: where the run's static Markdown summary document is
/// logged. An empty label maps to `_` (matching [`file_safe`] and
/// [`frame::part_path`]) so `.rrd` decoding via `EntityPath::parse_forgiving`
/// and `.rbl` view origins round-trip losslessly without collapsing to
/// `/summary`.
pub(crate) fn summary_origin(label: &str) -> EntityPath {
    let segment = if label.is_empty() { "_" } else { label };
    EntityPath::new(vec![
        EntityPathPart::new("summary"),
        EntityPathPart::new(segment),
    ])
}

/// `name` with every character a file name cannot safely hold replaced. An
/// empty name becomes `_`: a file named from it would begin with a dot, and
/// a shell's `*.rrd` passes over such a file.
pub(crate) fn file_safe(name: &str) -> String {
    if name.is_empty() {
        return "_".to_string();
    }
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// On-disk file name for one trial recording: `<label>.<env_idx>-<env_id>.<trial_idx>.rrd`,
/// with label and environment ID cleaned by [`file_safe`].
pub(crate) fn trial_file_name(
    label: &str,
    env_idx: usize,
    env_id: &str,
    trial_idx: usize,
) -> String {
    // The indices keep two environments whose names clean to the same text in
    // two files.
    format!(
        "{}.{env_idx}-{}.{trial_idx}.rrd",
        file_safe(label),
        file_safe(env_id),
    )
}

impl TrialStream {
    pub(crate) fn new(
        identity: TrialIdentity,
        output_dir: &std::path::Path,
        #[cfg(feature = "live")] live: Option<crate::live::SharedLiveSink>,
    ) -> Self {
        let file = trial_file_name(
            &identity.label,
            identity.env_idx,
            &identity.env_id,
            identity.trial_idx,
        );
        Self {
            path: output_dir.join(file),
            identity,
            stream: OnceLock::new(),
            pending: Mutex::new(None),
            early_updates: Mutex::new(Vec::new()),
            last_step: AtomicU64::new(0),
            updates: AtomicU64::new(0),
            failures: AtomicU64::new(0),
            logged: Mutex::new(BTreeMap::new()),
            styled: Mutex::new(HashSet::new()),
            kept: Mutex::new(BTreeMap::new()),
            frames: Mutex::new(FrameState::default()),
            #[cfg(feature = "live")]
            live,
            #[cfg(feature = "live")]
            layout_dirty: AtomicBool::new(false),
        }
    }

    pub(crate) fn path(&self) -> &std::path::Path {
        &self.path
    }

    pub(crate) fn identity(&self) -> &TrialIdentity {
        &self.identity
    }

    /// Records the trial's step count at an episode boundary.
    pub(crate) fn note_step(&self, step: u64) {
        self.last_step.store(step, Ordering::Relaxed);
    }

    /// Logs one update's statistics, each on `update` (the update's index in
    /// this trial) and on `step`: the step the event named, or, for an event
    /// that named none, the trial's step count at its last episode boundary,
    /// so the values still draw on the timeline everything else is on.
    ///
    /// The caller is the tracing layer, which does not know the trial's
    /// kind and so never opens the stream. An update that comes before the
    /// sink has opened it (a learner may update before its first episode
    /// ends) is kept, and written when the stream opens.
    pub(crate) fn log_update(&self, step: Option<u64>, metrics: Vec<(&'static str, f64)>) {
        let update = EarlyUpdate {
            update: self.updates.fetch_add(1, Ordering::Relaxed),
            step: step.unwrap_or_else(|| self.last_step.load(Ordering::Relaxed)),
            metrics,
        };
        match self.stream.get() {
            Some(Some(stream)) => self.write_update(stream, &update),
            // Opening failed: the trial is not recorded.
            Some(None) => {}
            None => self.early_updates.lock().push(update),
        }
    }

    fn write_update(&self, stream: &RecordingStream, update: &EarlyUpdate) {
        let times = [
            ("update", sequence(update.update)),
            ("step", sequence(update.step)),
        ];
        for &(name, value) in &update.metrics {
            self.log_metric(stream, name, None, &times, value);
        }
    }

    /// Whether the stream has been opened, or opening it has failed: `None`
    /// while no one has tried.
    pub(crate) fn opened(&self) -> Option<bool> {
        self.stream.get().map(Option::is_some)
    }

    pub(crate) fn failures(&self) -> u64 {
        self.failures.load(Ordering::Relaxed)
    }

    /// Holds `episode` until its step count is known, and returns the one
    /// held before it, if that was never logged.
    pub(crate) fn hold(&self, episode: EpisodeSummary) -> Option<EpisodeSummary> {
        self.pending.lock().replace(episode)
    }

    /// The episode being held, if any.
    pub(crate) fn take_held(&self) -> Option<EpisodeSummary> {
        self.pending.lock().take()
    }

    /// Logs an episode's return and length on its episode timeline, and on
    /// `step` when the trial's step count at its end is known.
    pub(crate) fn log_episode(
        &self,
        stream: &RecordingStream,
        episode: &EpisodeSummary,
        step: Option<u64>,
    ) {
        let (phase, timeline) = match episode.phase {
            Phase::Training => ("train", "episode"),
            Phase::Evaluation => ("eval", "eval_episode"),
        };
        let mut times = vec![(timeline, sequence(episode.episode_idx as u64))];
        times.extend(step.map(|step| ("step", sequence(step))));
        self.log_metric(
            stream,
            "episode_return",
            Some(phase),
            &times,
            episode.return_value,
        );
        // An episode's length is far below 2^53, so the cast is exact.
        #[allow(clippy::cast_precision_loss)]
        let length = episode.length as f64;
        self.log_metric(stream, "episode_length", Some(phase), &times, length);
    }

    /// The trial's stream, opened as `kind` if this is its first use. `None`
    /// if the file could not be opened, which is logged once.
    pub(crate) fn stream(&self, kind: TrialKind) -> Option<&RecordingStream> {
        let stream = self.stream.get_or_init(|| self.open(kind)).as_ref()?;
        // The trial's own thread logs its updates and makes this call, so
        // none can slip in between the open and this.
        let early = std::mem::take(&mut *self.early_updates.lock());
        for update in &early {
            self.write_update(stream, update);
        }
        Some(stream)
    }

    fn open(&self, kind: TrialKind) -> Option<RecordingStream> {
        let app_id = application_id(kind, &self.identity.suite_envs);
        // `save` / `FileSink::new` replaces a file already there, which is what
        // a resumed run's pending trial wants.
        let stream = open_recording_stream(
            &app_id,
            self.identity.run_id.as_str(),
            &self.path,
            #[cfg(feature = "live")]
            self.live.as_ref(),
        );
        let stream = match stream {
            Ok(stream) => stream,
            Err(error) => {
                tracing::warn!(
                    target: "rlevo_rerun",
                    path = %self.path.display(),
                    %error,
                    "could not open the trial's recording; the trial is not recorded"
                );
                return None;
            }
        };
        // The wall clock would make two runs of one seed differ.
        stream.set_log_time_enabled(false);
        self.check(stream.send_recording_name(self.identity.suite.as_str()));
        let id = &self.identity;
        self.send_properties(
            &stream,
            &[
                ("env_id", id.env_id.clone()),
                ("env_idx", id.env_idx.to_string()),
                ("trial_idx", id.trial_idx.to_string()),
                ("seed", id.seed.to_string()),
                ("run_label", id.label.clone()),
                ("run_id", id.run_id.clone()),
                ("rerun_version", id.sdk_version.clone()),
            ],
        );
        Some(stream)
    }

    fn check<E: std::fmt::Display>(&self, result: Result<(), E>) {
        if let Err(error) = result {
            // Once per trial: a stream that fails tends to fail every call.
            if self.failures.fetch_add(1, Ordering::Relaxed) == 0 {
                tracing::warn!(
                    target: "rlevo_rerun",
                    path = %self.path.display(),
                    %error,
                    "a value could not be logged to the trial's recording"
                );
            }
        }
    }

    /// The trial's own tail of a path: environment, run label, trial index.
    /// Free text is one part each, which rerun escapes; the index, not the
    /// seed, names the trial. The environment is its name in paths
    /// ([`TrialIdentity::env_name`]).
    fn tail(&self) -> [EntityPathPart; 3] {
        [
            EntityPathPart::new(self.identity.env_name.as_str()),
            EntityPathPart::new(self.identity.label.as_str()),
            EntityPathPart::new(self.identity.trial_idx.to_string()),
        ]
    }

    /// `/metrics/<metric>[/<phase>]/<env>/<label>/<idx>`: the label's root
    /// ([`metric_label_root`]) joined with the trial index, so the path and
    /// the view's origin ([`metric_origin`]) cannot disagree.
    fn metric_path(&self, metric: &str, phase: Option<&str>) -> EntityPath {
        let id = &self.identity;
        metric_label_root(&id.env_name, &id.label, metric, phase).join(&EntityPath::new(vec![
            EntityPathPart::new(id.trial_idx.to_string()),
        ]))
    }

    /// Logs `value` as `metric` under `phase`, at exactly the given points in
    /// time, and notes the pair among the metrics this trial logged. A value
    /// on `step` or `generation` is also kept for the band.
    pub(crate) fn log_metric(
        &self,
        stream: &RecordingStream,
        metric: &str,
        phase: Option<&'static str>,
        times: &[(&'static str, i64)],
        value: f64,
    ) {
        self.keep(metric, phase, times, value);
        self.log_series(stream, metric, phase, times, &[value], &[]);
    }

    /// Keeps `value` for the band when `times` holds a band timeline and the
    /// metric is not a fan's member ([`fan`]), with
    /// the timeline: an update in a generation trial is on `step`, which is
    /// not that trial's band timeline.
    fn keep(
        &self,
        metric: &str,
        phase: Option<&'static str>,
        times: &[(&'static str, i64)],
        value: f64,
    ) {
        if fan::member(metric, phase).is_some() {
            return;
        }
        let Some(&(timeline, at)) = times
            .iter()
            .find(|(timeline, _)| BAND_TIMELINES.contains(timeline))
        else {
            return;
        };
        let mut kept = self.kept.lock();
        // A name already seen is found by `&str`, with nothing allocated.
        let phases = if let Some(phases) = kept.get_mut(metric) {
            phases
        } else {
            kept.entry(metric.to_string()).or_default()
        };
        phases
            .entry((phase, timeline))
            .or_insert_with(Thinned::new)
            .push((at, value));
    }

    /// [`log_metric`](Self::log_metric) for a frame's rows, which are not
    /// kept for the band: they are a sample, by default of one trial.
    fn log_frame_metric(
        &self,
        stream: &RecordingStream,
        metric: &str,
        times: &[(&'static str, i64)],
        value: f64,
    ) {
        self.log_series(stream, metric, None, times, &[value], &[]);
    }

    /// The series kept for the band, taken: a later call returns only what
    /// was kept after this one. The sink asks once, when the trial is done.
    pub(crate) fn take_kept(&self) -> Kept {
        std::mem::take(&mut *self.kept.lock())
            .into_iter()
            .flat_map(|(name, phases)| {
                phases.into_iter().map(move |((phase, timeline), rows)| {
                    ((name.clone(), phase, timeline), rows.into_rows())
                })
            })
            .collect()
    }

    /// Logs `values` as `metric` under `phase`, one series each, named by
    /// `names` when there are names, at exactly the given points in time.
    ///
    /// The first time a series is logged it is given its style: drawn by the
    /// least and greatest value under each pixel. rerun's default averages
    /// them, which over a long run draws a sparse spike (a reward bonus, a
    /// loss blowing up) at a fraction of its height.
    fn log_series(
        &self,
        stream: &RecordingStream,
        metric: &str,
        phase: Option<&'static str>,
        times: &[(&'static str, i64)],
        values: &[f64],
        names: &[String],
    ) {
        let inserted = {
            let mut logged = self.logged.lock();
            // A name already seen is found by `&str`, and a phase already
            // seen is not inserted again: neither allocates.
            if let Some(phases) = logged.get_mut(metric) {
                phases.insert(phase)
            } else {
                logged.insert(metric.to_string(), BTreeSet::from([phase]));
                true
            }
        };
        #[cfg(feature = "live")]
        if inserted {
            self.layout_dirty.store(true, Ordering::Release);
        }
        #[cfg(not(feature = "live"))]
        let _ = inserted;
        let path = self.metric_path(metric, phase);
        if self.styled.lock().insert(path.clone()) {
            let lines = if let Some((_, place)) = fan::member(metric, phase) {
                fan::style(place, self.identity.trial_idx)
            } else {
                let lines = rerun::SeriesLines::new()
                    .with_aggregation_policy(rerun::components::AggregationPolicy::MinMax);
                if names.is_empty() {
                    lines
                } else {
                    lines.with_names(names.iter().cloned())
                }
            };
            self.check(stream.log_static(path.clone(), &lines));
        }
        self.log_at(
            stream,
            path,
            times,
            &rerun::Scalars::new(values.iter().copied()),
        );
    }

    /// Logs one frame: its reward and reward components as series, and its
    /// scene, when it has one, below the trial's frame root. Every row is on
    /// `step` and on `frame`, the frame's index in the trial. An episode's
    /// last frame and the next one's first share a `step`, since no step is
    /// taken between them; on `frame` each has a place of its own.
    pub(crate) fn log_frame(&self, stream: &RecordingStream, frame: &Frame<'_>) {
        let mut state = self.frames.lock();
        let index = state.count;
        state.count += 1;
        let times = [("step", sequence(frame.step)), ("frame", sequence(index))];
        if let Some(reward) = frame.reward {
            self.log_frame_metric(stream, STEP_REWARD, &times, reward);
        }
        for (key, value) in frame.components {
            let metric = format!("{REWARD_COMPONENT}/{key}");
            self.log_frame_metric(stream, &metric, &times, f64::from(*value));
        }
        if let Some(scene) = frame.scene {
            self.log_scene(stream, &mut state, scene, &times);
        }
    }

    /// Logs a boundary [`Scene`] (e.g. from a `GenerationTrial` at
    /// `Boundary::Generation`) on `times` below the trial's frame root.
    pub(crate) fn log_boundary_scene(
        &self,
        stream: &RecordingStream,
        times: &[(&'static str, i64)],
        scene: &Scene,
    ) {
        let mut state = self.frames.lock();
        self.log_scene(stream, &mut state, scene, times);
    }

    /// Records that a 3-D primitive was drawn, emitting static
    /// `ViewCoordinates::RIGHT_HAND_Z_UP()` once and warning once on mixed 2-D/3-D.
    fn record_3d_dim(&self, stream: &RecordingStream, state: &mut FrameState, name: &str) {
        let (first_3d, is_mixed) = state.dim.record_3d();
        if first_3d {
            self.check(stream.log_static(
                self.frame_root(),
                &rerun::ViewCoordinates::RIGHT_HAND_Z_UP(),
            ));
        }
        if is_mixed && !state.warned_mixed {
            state.warned_mixed = true;
            tracing::warn!(
                target: "rlevo_rerun",
                part = name,
                "trial mixes 2-D and 3-D scene parts; classifying spatial view as 3-D"
            );
        }
    }

    /// Statically clears a replaced [`Static3D`] archetype at `path`.
    fn clear_static3d(&self, stream: &RecordingStream, path: EntityPath, prev: &Static3D) {
        match prev {
            Static3D::Body(shape) => self.check(frame::clear_shape3d(stream, path, shape)),
            Static3D::Mesh { .. } => {
                self.check(stream.log_static(path, &rerun::Mesh3D::clear_fields()));
            }
        }
    }

    /// Temporally clears the outgoing archetype fields of a replaced [`LastPart`]
    /// at `path` so disjoint Rerun components never co-render across kind changes.
    fn clear_last_part(
        &self,
        stream: &RecordingStream,
        path: EntityPath,
        prev: &LastPart,
        times: &[(&'static str, i64)],
    ) {
        match prev {
            LastPart::TwoD(Primitive::Points { .. }) => {
                self.log_at(stream, path, times, &rerun::Points2D::clear_fields());
            }
            LastPart::TwoD(Primitive::LineStrips { .. }) => {
                self.log_at(stream, path, times, &rerun::LineStrips2D::clear_fields());
            }
            LastPart::TwoD(Primitive::Boxes { .. }) => {
                self.log_at(stream, path, times, &rerun::Boxes2D::clear_fields());
            }
            LastPart::TwoD(Primitive::Image { .. }) => {
                self.log_at(stream, path, times, &rerun::Image::clear_fields());
            }
            LastPart::TwoD(_) => {}
            LastPart::Body3D(_) => {
                self.log_at(stream, path, times, &rerun::Transform3D::clear_fields());
            }
            LastPart::Points3D => {
                self.log_at(stream, path, times, &rerun::Points3D::clear_fields());
            }
        }
    }

    /// Logs a single [`Primitive::Body3D`] part: static geometry on first sight
    /// or shape change (clearing any prior static `Mesh3D` or differing
    /// `Shape3D` variant, plus any prior non-`Body3D` temporal archetype) and
    /// temporal `Transform3D` whenever the pose changes or the part reappears.
    /// Returns `true` if drawn and `present` should keep `path`.
    fn log_body3d_part(
        &self,
        stream: &RecordingStream,
        state: &mut FrameState,
        name: &str,
        path: &EntityPath,
        part: &Primitive,
        times: &[(&'static str, i64)],
    ) -> bool {
        let Primitive::Body3D { shape, pose, .. } = part else {
            return false;
        };
        let shape_unchanged = state
            .static_3d
            .get(path)
            .is_some_and(|prev| prev.matches_body(shape));
        let drawn_3d = if shape_unchanged {
            None
        } else {
            let colour = state.colour(name);
            let Some(drawn) = frame::draw_shape3d(shape, colour) else {
                if !state.warned {
                    state.warned = true;
                    tracing::warn!(
                        target: "rlevo_rerun",
                        part = name,
                        "a 3-D scene shape of a kind this version does not draw is skipped"
                    );
                }
                return false;
            };
            Some(drawn)
        };
        self.record_3d_dim(stream, state, name);
        if let Some(prev_last) = state.last.get(path)
            && !matches!(prev_last, LastPart::Body3D(_))
        {
            self.clear_last_part(stream, path.clone(), prev_last, times);
        }
        if let Some(drawn) = drawn_3d {
            if let Some(prev_static) = state.static_3d.get(path) {
                let needs_clear = match prev_static {
                    Static3D::Mesh { .. } => true,
                    Static3D::Body(prev_shape) => {
                        std::mem::discriminant(prev_shape) != std::mem::discriminant(shape)
                    }
                };
                if needs_clear {
                    self.clear_static3d(stream, path.clone(), prev_static);
                }
            }
            let res = match &drawn {
                Drawn3D::Boxes(boxes) => stream.log_static(path.clone(), boxes),
                Drawn3D::Capsules(capsules) => stream.log_static(path.clone(), capsules),
                Drawn3D::Ellipsoids(ellipsoids) => stream.log_static(path.clone(), ellipsoids),
            };
            self.check(res);
            state
                .static_3d
                .insert(path.clone(), Static3D::Body(shape.clone()));
        }
        let pose_unchanged = matches!(
            state.last.get(path),
            Some(LastPart::Body3D(prev_pose)) if prev_pose == pose
        );
        if !pose_unchanged {
            self.log_at(stream, path.clone(), times, &frame::draw_pose3(*pose));
        }
        state.last.insert(path.clone(), LastPart::Body3D(*pose));
        true
    }

    /// Logs a static [`Primitive::Mesh3D`] part once when unchanged (bitwise
    /// equality so `NaN` values deduplicate cleanly), clearing any prior
    /// temporal [`LastPart`] or differing [`Static3D::Body`] at `path`. Leaves
    /// `path` out of `present` because `Mesh3D` has no temporal rows.
    fn log_mesh3d_part(
        &self,
        stream: &RecordingStream,
        state: &mut FrameState,
        name: &str,
        path: &EntityPath,
        part: &Primitive,
        times: &[(&'static str, i64)],
    ) {
        let Primitive::Mesh3D {
            vertices,
            triangles,
            values,
            ..
        } = part
        else {
            return;
        };
        self.record_3d_dim(stream, state, name);
        if let Some(prev_last) = state.last.remove(path) {
            self.clear_last_part(stream, path.clone(), &prev_last, times);
        }
        let unchanged = state
            .static_3d
            .get(path)
            .is_some_and(|prev| prev.matches_mesh(vertices, triangles, values));
        if unchanged {
            return;
        }
        if let Some(prev_static) = state.static_3d.get(path)
            && matches!(prev_static, Static3D::Body(_))
        {
            self.clear_static3d(stream, path.clone(), prev_static);
        }
        let fallback = state.colour(name);
        let mesh = frame::draw_mesh3d(vertices, triangles, values, fallback);
        self.check(stream.log_static(path.clone(), &mesh));
        state.static_3d.insert(
            path.clone(),
            Static3D::Mesh {
                vertices: vertices.clone(),
                triangles: triangles.clone(),
                values: values.clone(),
            },
        );
    }

    /// Logs a temporal [`Primitive::Points3D`] part on every sampled scene
    /// (never deduplicated so cursor-relative `VisibleTimeRanges` windows never
    /// blank converged/stationary populations), clearing any prior `Static3D`
    /// or non-`Points3D` `LastPart` at `path`.
    fn log_points3d_part(
        &self,
        stream: &RecordingStream,
        state: &mut FrameState,
        name: &str,
        path: &EntityPath,
        part: &Primitive,
        times: &[(&'static str, i64)],
    ) {
        let Primitive::Points3D {
            positions, values, ..
        } = part
        else {
            return;
        };
        self.record_3d_dim(stream, state, name);
        if let Some(prev_static) = state.static_3d.remove(path) {
            self.clear_static3d(stream, path.clone(), &prev_static);
        }
        if let Some(prev_last) = state.last.get(path)
            && !matches!(prev_last, LastPart::Points3D)
        {
            self.clear_last_part(stream, path.clone(), prev_last, times);
        }
        let fallback = state.colour(name);
        let points = frame::draw_points3d(positions, values, fallback);
        self.log_at(stream, path.clone(), times, &points);
        state.last.insert(path.clone(), LastPart::Points3D);
    }

    /// Logs a scene's parts.
    ///
    /// A 2-D part is logged temporally only when it differs from what was last
    /// logged at its path; a 3-D body logs its [`Shape3D`] statically on first
    /// appearance or shape change and its [`Pose3`] temporally via
    /// `Transform3D` when the pose changes; a 3-D mesh logs statically once
    /// when unchanged (bitwise equality); a 3-D point cloud logs temporally on
    /// every sampled scene so cursor-relative `VisibleTimeRanges` trails never
    /// vanish when stationary. Cross-primitive overwrites clear outgoing static
    /// and temporal archetypes symmetrically. A temporal part absent from this
    /// frame is cleared via `Clear::flat()`. A scalar part is logged as a time
    /// series every frame.
    fn log_scene(
        &self,
        stream: &RecordingStream,
        state: &mut FrameState,
        scene: &Scene,
        times: &[(&'static str, i64)],
    ) {
        #[cfg(feature = "live")]
        let before_key = (
            state.dim.is_drawn(),
            state.dim.is_3d(),
            state.bounds.is_some(),
            state.camera_target.is_some(),
        );
        if state.bounds.is_none() {
            state.bounds = scene.bounds();
        }
        if state.camera_target.is_none() {
            state.camera_target = scene.camera_target().and_then(frame::optional_part_path);
        }
        let root = self.frame_root();
        let mut present = HashSet::new();
        for (name, part) in scene.parts() {
            if let Primitive::Scalar { values, names, .. } = part {
                let metric = format!("{SCENE_SCALAR}/{name}");
                self.log_series(stream, &metric, None, times, values, names);
                continue;
            }
            let path = root.join(&frame::part_path(name));
            if matches!(part, Primitive::Body3D { .. }) {
                if self.log_body3d_part(stream, state, name, &path, part, times) {
                    present.insert(path);
                }
                continue;
            }
            if matches!(part, Primitive::Mesh3D { .. }) {
                self.log_mesh3d_part(stream, state, name, &path, part, times);
                continue;
            }
            if matches!(part, Primitive::Points3D { .. }) {
                self.log_points3d_part(stream, state, name, &path, part, times);
                present.insert(path);
                continue;
            }
            if self.log_twod_part(stream, state, name, &path, part, times) {
                present.insert(path);
            }
        }
        let gone: Vec<EntityPath> = state
            .last
            .keys()
            .filter(|path| !present.contains(*path))
            .cloned()
            .collect();
        for path in gone {
            state.last.remove(&path);
            self.log_at(stream, path, times, &rerun::Clear::flat());
        }
        #[cfg(feature = "live")]
        {
            let after_key = (
                state.dim.is_drawn(),
                state.dim.is_3d(),
                state.bounds.is_some(),
                state.camera_target.is_some(),
            );
            if after_key != before_key {
                self.layout_dirty.store(true, Ordering::Release);
            }
        }
    }

    /// Logs a 2-D `Scene` part, returning `true` if the path stays live in
    /// `state.last`.
    fn log_twod_part(
        &self,
        stream: &RecordingStream,
        state: &mut FrameState,
        name: &str,
        path: &EntityPath,
        part: &Primitive,
        times: &[(&'static str, i64)],
    ) -> bool {
        if matches!(state.last.get(path), Some(LastPart::TwoD(prev)) if prev == part) {
            return true;
        }
        let Some(drawn) = frame::draw(part, state.colour(name)) else {
            if !state.warned {
                state.warned = true;
                tracing::warn!(
                    target: "rlevo_rerun",
                    part = name,
                    "a scene part of a kind this version does not draw is skipped"
                );
            }
            return false;
        };
        if let Some(prev_static) = state.static_3d.remove(path) {
            self.clear_static3d(stream, path.clone(), &prev_static);
        }
        if let Some(prev_last) = state.last.get(path) {
            let same_2d_kind = matches!(
                prev_last,
                LastPart::TwoD(prev)
                    if std::mem::discriminant(prev) == std::mem::discriminant(part)
            );
            if !same_2d_kind {
                self.clear_last_part(stream, path.clone(), prev_last, times);
            }
        }
        if state.dim.record_2d() && !state.warned_mixed {
            state.warned_mixed = true;
            tracing::warn!(
                target: "rlevo_rerun",
                part = name,
                "trial mixes 2-D and 3-D scene parts; classifying spatial view as 3-D"
            );
        }
        match &drawn {
            Drawn::Points(points) => self.log_at(stream, path.clone(), times, points),
            Drawn::LineStrips(strips) => self.log_at(stream, path.clone(), times, strips),
            Drawn::Boxes(boxes) => self.log_at(stream, path.clone(), times, boxes),
            Drawn::Image(image) => self.log_at(stream, path.clone(), times, image),
        }
        state
            .last
            .insert(path.clone(), LastPart::TwoD(part.clone()));
        true
    }

    /// The trial's frame root, `/env/<env name>/<label>/<trial idx>`.
    fn frame_root(&self) -> EntityPath {
        let id = &self.identity;
        frame_origin(&id.env_name, &id.label, id.trial_idx)
    }

    /// The view the trial's frames want in the blueprint, when it drew any.
    pub(crate) fn frame_view(&self) -> Option<FrameView> {
        let state = self.frames.lock();
        state.dim.is_drawn().then(|| FrameView {
            env_name: self.identity.env_name.clone(),
            trial_idx: self.identity.trial_idx,
            space: if state.dim.is_3d() {
                FrameSpace::ThreeD {
                    camera_target: state.camera_target.clone(),
                }
            } else {
                FrameSpace::TwoD {
                    bounds: state.bounds,
                }
            },
        })
    }

    /// The metrics this trial logged, each a name and its phase, taken: a
    /// later call returns only what was logged after this one. The sink
    /// asks once, when the trial is done.
    pub(crate) fn take_logged(&self) -> BTreeSet<(String, Option<&'static str>)> {
        std::mem::take(&mut *self.logged.lock())
            .into_iter()
            .flat_map(|(name, phases)| phases.into_iter().map(move |phase| (name.clone(), phase)))
            .collect()
    }

    /// Returns whether a new metric/phase or first drawn frame was logged
    /// since the last check, clearing the flag with `AcqRel` before callers
    /// snapshot `self.logged` / `self.frames`.
    #[cfg(feature = "live")]
    pub(crate) fn take_layout_dirty(&self) -> bool {
        self.layout_dirty.swap(false, Ordering::AcqRel)
    }

    /// Non-destructive snapshot of the `(metric, phase)` pairs logged so far,
    /// used to build live blueprint refreshes while the trial is still running.
    #[cfg(feature = "live")]
    pub(crate) fn snapshot_logged(&self) -> BTreeSet<(String, Option<&'static str>)> {
        self.logged
            .lock()
            .iter()
            .flat_map(|(name, phases)| phases.iter().map(move |&phase| (name.clone(), phase)))
            .collect()
    }

    fn rooted(&self, root: &[&str]) -> EntityPath {
        let mut parts: Vec<EntityPathPart> =
            root.iter().copied().map(EntityPathPart::new).collect();
        parts.extend(self.tail());
        EntityPath::new(parts)
    }

    /// Logs `what` at `path`, at exactly the given points in time.
    ///
    /// rerun keeps the current time per thread and per recording ID, and
    /// every trial of a run shares one ID, so the time is cleared and set
    /// here, immediately before the call that reads it, with nothing between
    /// that could let another trial's work run on this thread.
    fn log_at(
        &self,
        stream: &RecordingStream,
        path: EntityPath,
        times: &[(&'static str, i64)],
        what: &impl AsComponents,
    ) {
        stream.reset_time();
        for &(timeline, at) in times {
            stream.set_time_sequence(timeline, at);
        }
        self.check(stream.log(path, what));
    }

    /// Logs a timeless text entry at `/status/<env>/<label>/<idx>`.
    pub(crate) fn log_status(&self, stream: &RecordingStream, text: &str) {
        self.check(stream.log_static(self.rooted(&["status"]), &rerun::TextDocument::new(text)));
    }

    /// Sends facts about the trial as properties of the recording, under a
    /// name of the trial's own: the files of a run merge into one recording,
    /// and a recording-level property would keep one trial's value.
    pub(crate) fn send_properties(
        &self,
        stream: &RecordingStream,
        facts: &[(&'static str, String)],
    ) {
        let mut values = rerun::AnyValues::default();
        for (name, value) in facts {
            values = values.with_component::<rerun::components::Text>(*name, [value.clone()]);
        }
        let path = EntityPath::properties().join(&self.rooted(&["trial"]));
        self.check(stream.log_static(path, &values));
    }

    /// Writes everything buffered to the file.
    pub(crate) fn flush(&self, stream: &RecordingStream) {
        self.check(stream.flush_blocking());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlevo_core::environment::EpisodeStatus;

    fn path(parts: &[&str]) -> EntityPath {
        EntityPath::new(parts.iter().copied().map(EntityPathPart::new).collect())
    }

    fn identity(label: &str, env_name: &str, trial_idx: usize) -> TrialIdentity {
        TrialIdentity {
            run_id: "00000000000000d1".to_string(),
            suite: "suite".to_string(),
            label: label.to_string(),
            env_id: env_name.to_string(),
            env_name: env_name.to_string(),
            suite_envs: vec![env_name.to_string()],
            env_idx: 0,
            trial_idx,
            seed: 7,
            sdk_version: "test".to_string(),
        }
    }

    #[test]
    fn a_nested_metric_is_one_part_per_segment() {
        assert_eq!(
            metric_origin("cartpole", "rl/policy_loss", None),
            path(&["metrics", "rl", "policy_loss", "cartpole"])
        );
    }

    #[test]
    fn a_phase_sits_between_the_metric_and_the_environment() {
        assert_eq!(
            metric_origin("cartpole", "episode_return", Some("eval")),
            path(&["metrics", "episode_return", "eval", "cartpole"])
        );
    }

    #[test]
    fn free_text_is_one_part_each() {
        let origin = metric_origin("env 1/b", "loss", Some("train"));
        assert_eq!(origin, path(&["metrics", "loss", "train", "env 1/b"]));
        assert_eq!(origin.len(), 4);

        let labeled = metric_label_root("env 1/b", "my run/a", "loss", Some("train"));
        assert_eq!(
            labeled,
            path(&["metrics", "loss", "train", "env 1/b", "my run/a"])
        );
        assert_eq!(labeled.len(), 5);

        let summary = summary_origin("my run/a");
        assert_eq!(summary, path(&["summary", "my run/a"]));
        assert_eq!(summary.len(), 2);
        assert_eq!(summary_origin(""), path(&["summary", "_"]));
    }

    #[test]
    fn a_name_with_no_parts_is_unnamed() {
        let unnamed = path(&["metrics", "unnamed", "cartpole"]);
        assert_eq!(metric_origin("cartpole", "", None), unnamed);
        assert_eq!(metric_origin("cartpole", "//", None), unnamed);
    }

    fn make_trial(identity: TrialIdentity, dir: &std::path::Path) -> TrialStream {
        TrialStream::new(
            identity,
            dir,
            #[cfg(feature = "live")]
            None,
        )
    }

    #[test]
    fn batching_uses_ten_seconds_offline_and_200ms_live() {
        if std::env::var_os("RERUN_FLUSH_TICK_SECS").is_some() {
            return;
        }
        assert_eq!(batching(false).flush_tick, Duration::from_secs(10));
        #[cfg(feature = "live")]
        assert_eq!(batching(true).flush_tick, Duration::from_millis(200));
    }

    #[test]
    fn disabled_open_recording_stream_creates_no_file() {
        let dir = tempfile::tempdir().expect("temp dir");
        let offline_path = dir.path().join("offline.rrd");
        let stream = open_recording_stream_inner(
            "rlevo-episodic:cartpole",
            "00000000000000d2",
            &offline_path,
            #[cfg(feature = "live")]
            None,
            false,
        )
        .expect("disabled offline stream");
        assert!(!stream.is_enabled());
        assert!(!offline_path.exists());

        #[cfg(feature = "live")]
        {
            use rerun::sink::{LogSink, SinkFlushError};
            use std::sync::Arc;

            struct NoopSink;
            impl LogSink for NoopSink {
                fn send(&self, _msg: rerun::log::LogMsg) {}
                fn flush_blocking(&self, _timeout: Duration) -> Result<(), SinkFlushError> {
                    Ok(())
                }
            }

            let live_path = dir.path().join("live.rrd");
            let server = Arc::new(crate::live::LiveServer::from_test_sink(
                9876,
                Box::new(NoopSink),
            ));
            let shared = server.shared_sink();
            let stream = open_recording_stream_inner(
                "rlevo-episodic:cartpole",
                "00000000000000d2",
                &live_path,
                Some(&shared),
                false,
            )
            .expect("disabled live stream");
            assert!(!stream.is_enabled());
            assert!(!live_path.exists());
        }
    }

    #[test]
    fn a_trial_path_is_its_origin_its_label_and_its_index() {
        let stream = make_trial(identity("my run", "env/1", 3), std::path::Path::new("."));
        for (metric, phase) in [
            ("rl/policy_loss", None),
            ("episode_length", Some("train")),
            ("", None),
        ] {
            let mut expected: Vec<EntityPathPart> = metric_origin("env/1", metric, phase)
                .iter()
                .cloned()
                .collect();
            expected.push(EntityPathPart::new("my run"));
            expected.push(EntityPathPart::new("3"));
            assert_eq!(stream.metric_path(metric, phase), EntityPath::new(expected));
        }
        assert_eq!(
            stream.metric_path("rl/policy_loss", None),
            path(&["metrics", "rl", "policy_loss", "env/1", "my run", "3"])
        );
    }

    #[test]
    fn application_id_is_scoped_by_kind_and_envs_and_accepted_verbatim() {
        let s = |v: &[&str]| v.iter().map(ToString::to_string).collect::<Vec<_>>();

        let empty = application_id(TrialKind::Episodic, &[]);
        assert_eq!(empty, "rlevo-episodic");

        let single = application_id(TrialKind::Episodic, &s(&["cartpole"]));
        assert_eq!(single, "rlevo-episodic:cartpole");

        let generation = application_id(TrialKind::Generation, &s(&["sphere"]));
        assert_eq!(generation, "rlevo-generation:sphere");

        let multi = application_id(TrialKind::Episodic, &s(&["cartpole", "pendulum"]));
        assert_eq!(multi, "rlevo-episodic:cartpole:pendulum");

        let free_text = application_id(TrialKind::Episodic, &s(&["Cart Pole/v1.0"]));
        assert_eq!(free_text, "rlevo-episodic:Cart_Pole_v1_0");

        let long_single = application_id(TrialKind::Episodic, &[String::from("a").repeat(80)]);
        assert!(long_single.len() <= MAX_APP_ID_BYTES, "{long_single}");
        assert!(
            long_single.starts_with("rlevo-episodic:aaa"),
            "{long_single}"
        );

        let long_multi = application_id(
            TrialKind::Episodic,
            &s(&[
                "lunar_lander_continuous",
                "bipedal_walker_hardcore",
                "mountain_car_continuous",
            ]),
        );
        assert!(long_multi.len() <= MAX_APP_ID_BYTES, "{long_multi}");
        assert!(
            long_multi.starts_with("rlevo-episodic:3-envs-"),
            "{long_multi}"
        );

        let long_multi_reordered = application_id(
            TrialKind::Episodic,
            &s(&[
                "bipedal_walker_hardcore",
                "lunar_lander_continuous",
                "mountain_car_continuous",
            ]),
        );
        assert_eq!(
            long_multi, long_multi_reordered,
            "the ID is of the environment set, not its order"
        );
        assert_eq!(
            application_id(TrialKind::Episodic, &s(&["pendulum", "cartpole"])),
            multi,
            "the ID is of the environment set, not its order"
        );

        // Every produced ID is accepted by rerun with zero migration.
        for id in [
            empty,
            single,
            generation,
            multi,
            free_text,
            long_single,
            long_multi,
            long_multi_reordered,
        ] {
            let parsed = rerun::ApplicationId::try_new(id.as_str()).expect("valid app id");
            assert_eq!(parsed.as_str(), id, "rerun migrated {id:?}");
        }
    }

    #[test]
    fn an_environment_is_named_by_its_id_unless_the_suite_repeats_it() {
        let ids = ["a".to_string(), "b".to_string(), "a".to_string()];
        assert_eq!(env_name(&ids, 1).as_deref(), Some("b"));
        assert_eq!(env_name(&ids, 0).as_deref(), Some("0-a"));
        assert_eq!(env_name(&ids, 2).as_deref(), Some("2-a"));
        assert_eq!(env_name(&ids, 3), None);
        assert_eq!(env_name(&[], 0), None);
    }

    /// The set holds every name and phase the stream logged, updates
    /// written when the stream opened among them, and only those.
    #[test]
    fn a_stream_keeps_what_it_logged() {
        if !rerun::decide_logging_enabled(true) {
            return;
        }
        let dir = tempfile::tempdir().expect("a temporary directory");
        let trial = make_trial(identity("ppo", "cartpole", 0), dir.path());
        // Held until the stream opens.
        trial.log_update(Some(4), vec![("rl/policy_loss", 0.5), ("rl/entropy", 1.0)]);
        let stream = trial.stream(TrialKind::Episodic).expect("an open stream");
        let train = EpisodeSummary::new(Phase::Training, 0, 1.0, 4, EpisodeStatus::Terminated);
        let eval = EpisodeSummary::new(Phase::Evaluation, 0, 2.0, 5, EpisodeStatus::Truncated);
        trial.log_episode(stream, &train, Some(4));
        trial.log_episode(stream, &train, Some(8));
        trial.log_episode(stream, &eval, None);
        trial.log_metric(stream, "loss", None, &[("step", 8)], 0.25);
        trial.flush(stream);

        let expected: BTreeSet<(String, Option<&'static str>)> = [
            ("rl/policy_loss", None),
            ("rl/entropy", None),
            ("episode_return", Some("train")),
            ("episode_length", Some("train")),
            ("episode_return", Some("eval")),
            ("episode_length", Some("eval")),
            ("loss", None),
        ]
        .into_iter()
        .map(|(name, phase)| (name.to_string(), phase))
        .collect();
        assert_eq!(trial.take_logged(), expected);
        assert!(trial.take_logged().is_empty(), "taken, not copied");
    }

    /// The band reads each single value on `step`, under its name and
    /// phase, in the order logged: not an episode logged with no step, not
    /// a value on no band timeline, and not a frame's rows.
    #[test]
    fn a_stream_keeps_the_rows_a_band_reads() {
        if !rerun::decide_logging_enabled(true) {
            return;
        }
        let dir = tempfile::tempdir().expect("a temporary directory");
        let trial = make_trial(identity("ppo", "cartpole", 0), dir.path());
        // Held until the stream opens, and kept when it is written.
        trial.log_update(Some(4), vec![("rl/loss", 0.5)]);
        let stream = trial.stream(TrialKind::Episodic).expect("an open stream");
        let train = EpisodeSummary::new(Phase::Training, 0, 1.0, 4, EpisodeStatus::Terminated);
        trial.log_episode(stream, &train, Some(4));
        trial.log_episode(stream, &train, None);
        trial.log_metric(stream, "loss", None, &[("episode", 1), ("step", 9)], 0.25);
        trial.log_metric(stream, "loss", None, &[("step", 12)], 0.5);
        trial.log_metric(stream, "loss", None, &[("episode", 2)], 0.75);
        let components = BTreeMap::from([("shaping", 1.5_f32)]);
        let scene = Scene::new().with_scalar("hand", 3.0);
        let frame = Frame::new(
            Phase::Evaluation,
            0,
            1,
            13,
            Some(1.0),
            &components,
            Some(&scene),
        );
        trial.log_frame(stream, &frame);
        trial.flush(stream);

        let expected: Kept = [
            (("rl/loss", None), vec![(4, 0.5)]),
            (("episode_return", Some("train")), vec![(4, 1.0)]),
            (("episode_length", Some("train")), vec![(4, 4.0)]),
            (("loss", None), vec![(9, 0.25), (12, 0.5)]),
        ]
        .into_iter()
        .map(|((name, phase), rows)| ((name.to_string(), phase, "step"), rows))
        .collect();
        assert_eq!(trial.take_kept(), expected);
        assert_eq!(trial.take_kept(), Kept::new(), "taken, not copied");
    }

    /// A generation trial's values are kept on `generation`, and an update
    /// it logs is kept on `step`, the timeline it was logged on, so the band
    /// does not read its steps as generations.
    #[test]
    fn a_generation_trial_keeps_its_generations() {
        if !rerun::decide_logging_enabled(true) {
            return;
        }
        let dir = tempfile::tempdir().expect("a temporary directory");
        let trial = make_trial(identity("cmaes", "sphere", 1), dir.path());
        let stream = trial.stream(TrialKind::Generation).expect("an open stream");
        trial.log_metric(stream, "ea/best_fitness", None, &[("generation", 1)], 3.0);
        trial.log_metric(stream, "ea/best_fitness", None, &[("generation", 2)], 2.0);
        trial.log_update(Some(2048), vec![("rl/loss", 0.5)]);
        trial.flush(stream);
        let kept = trial.take_kept();
        assert_eq!(
            kept.get(&("ea/best_fitness".to_string(), None, "generation")),
            Some(&vec![(1, 3.0), (2, 2.0)])
        );
        assert_eq!(
            kept.get(&("rl/loss".to_string(), None, "step")),
            Some(&vec![(2048, 0.5)])
        );
    }
}
