//! The run's blueprint: the layout the viewer opens a run's metrics,
//! frames, fans, and run summary in.
//!
//! What is laid out ([`layout`]) is kept apart from building and writing it
//! ([`build`], [`write_built`]), so layout grouping and container rules are
//! tested without disk I/O.
//!
//! # Layout structure
//!
//! - Every non-empty environment's outermost node is a `Container` carrying
//!   `display_name = env_name`, so `ViewportBlueprint::with_root_container`
//!   always points at a `/container/<uuid>` and multi-environment tab bars
//!   always display environment names.
//! - Metrics are grouped per environment into non-empty `Tabs` (unwrapped to
//!   a single `Grid` when only one tab is non-empty):
//!   - **Overview:** `episode_return` and `episode_length` (`train`, `eval`)
//!     for episodic runs; `ea/{best_fitness,best_fitness_ever,mean_fitness,worst_fitness}`
//!     and `coea/{binding_fitness,best_fitness_a,best_fitness_b,mean_fitness_a,mean_fitness_b}`
//!     for generation runs.
//!   - **Population:** per-trial fan views (`<family>, trial <n>`).
//!   - **Diagnostics:** `rl/*`, non-headline `ea/*` and `coea/*`, and custom
//!     metrics.
//!   - **Environment:** `env/*` frame rewards, reward components, and scene
//!     scalars.
//!   - **Summary:** static Markdown `TextDocument` view at `/summary/<label>`,
//!     placed as the trailing tab inside metric `Tabs` for a single-environment
//!     run and as a top-level sibling tab beside the environments for a
//!     multi-environment run.
//! - When an environment drew frames, its spatial view (or `Grid` of spatial
//!   views if multiple trials drew) sits on the left of a `Horizontal` split
//!   (`col_shares = [0.4, 0.6]`) paired with its metric/summary pane on the
//!   right (or wrapped in a `Grid` named for the environment when no right
//!   pane exists).
//! - Every `TimeSeries` view sets its time-axis range to `TimeRange::EVERYTHING`
//!   (keeping independent axes because Rerun 0.43.2's `LinkAxis::LinkToGlobal`
//!   overrides per-view `view_range` and clips runs longer than 2,000 ticks to
//!   cursor ±1,000, leaving training curves blank; tracked in #1228) and pins
//!   its `PlotLegend` to `Corner2D::RightBottom`.
//! - The Selection Panel starts collapsed (`PanelState::Collapsed`); the
//!   Blueprint and Time panels start expanded (`PanelState::Expanded`).
//!
//! # Why the store is written by hand
//!
//! rerun's builders draw random UUIDs for views and containers and omit
//! `TimeAxis` range/link setters at 0.43. Writing the blueprint store
//! directly with deterministic FNV-1a IDs lets multi-algorithm comparisons
//! share container and metric-view IDs while configuring `TimeAxis`,
//! `PlotLegend`, `VisualBounds2D`, and panel states cleanly.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use rerun::external::re_log_msg::{BlueprintActivationCommand, LogMsg};
use rerun::external::re_log_types::RecordingId;
use rerun::external::re_sdk_types::blueprint::archetypes::{
    ContainerBlueprint, EyeControls3D, LineGrid3D, PanelBlueprint, PlotLegend, TimeAxis,
    TimePanelBlueprint, ViewBlueprint, ViewContents, ViewportBlueprint, VisibleTimeRanges,
    VisualBounds2D,
};
use rerun::external::re_sdk_types::blueprint::components::{
    ColumnShare, ContainerKind, Corner2D, IncludedContent, PanelState, QueryExpression,
    RootContainer, TimeRange, TimelineName, ViewClass, VisibleTimeRange as VisibleTimeRangeComp,
    VisualBounds2D as Bounds,
};
use rerun::external::re_sdk_types::components::{Name, Plane3D, Visible};
use rerun::external::re_sdk_types::encodings::{Bool, Float32, Range1D, Range2D, Uuid};
use rerun::external::re_types_core::encodings::{
    TimeInt, TimeRange as Range, TimeRangeBoundary, Utf8, VisibleTimeRange as VisibleTimeRangeData,
};
use rerun::{EntityPath, EntityPathPart, RecordingStreamBuilder};
use rlevo_core::render::Rect;

use crate::fan::{self, FanView};
use crate::frame::view_ranges;
use crate::trial::{
    FNV1A_OFFSET, FrameSpace, FrameView, TrialKind, fnv1a_64, frame_origin, metric_label_root,
    metric_origin, rerun_app_id, summary_origin,
};

/// Column shares for an environment's `Horizontal` split (spatial left,
/// metrics right).
pub(crate) const SPATIAL_SPLIT_SHARES: [f32; 2] = [0.4, 0.6];

/// Trailing generation window for cursor-relative `VisibleTimeRanges` ghost
/// trails on generation `Spatial3DView`s (`-10..=0` on `"generation"`).
pub(crate) const GENERATION_TRAIL_LEN: i64 = 10;

/// Headline episodic metrics placed in the **Overview** tab, in order.
const OVERVIEW_EPISODIC: [(&str, Option<&str>); 4] = [
    ("episode_return", Some("train")),
    ("episode_return", Some("eval")),
    ("episode_length", Some("train")),
    ("episode_length", Some("eval")),
];

/// Headline generation metrics placed in the **Overview** tab, in order.
const OVERVIEW_GENERATION: [&str; 9] = [
    "ea/best_fitness",
    "ea/best_fitness_ever",
    "ea/mean_fitness",
    "ea/worst_fitness",
    "coea/binding_fitness",
    "coea/best_fitness_a",
    "coea/best_fitness_b",
    "coea/mean_fitness_a",
    "coea/mean_fitness_b",
];

/// Headline EA generation metrics pre-populated in Stage 1 live skeletons.
#[cfg(feature = "live")]
const SKELETON_EA: [&str; 4] = [
    "ea/best_fitness",
    "ea/best_fitness_ever",
    "ea/mean_fitness",
    "ea/worst_fitness",
];

/// Headline `CoEA` generation metrics pre-populated in Stage 1 live skeletons
/// when any `coea/*` metric has been observed.
#[cfg(feature = "live")]
const SKELETON_COEA: [&str; 5] = [
    "coea/binding_fitness",
    "coea/best_fitness_a",
    "coea/best_fitness_b",
    "coea/mean_fitness_a",
    "coea/mean_fitness_b",
];

/// Speculative headline metrics for Stage 1 / Stage 2 live blueprints so a
/// viewer connecting at the start of a run immediately gets an Overview tab.
#[cfg(feature = "live")]
pub(crate) fn skeleton_metrics(
    kind: TrialKind,
    env_names: &[String],
    prefer_coea: bool,
) -> BTreeMap<String, BTreeSet<(String, Option<&'static str>)>> {
    let mut out = BTreeMap::new();
    for env in env_names {
        let entry = out.entry(env.clone()).or_insert_with(BTreeSet::new);
        match kind {
            TrialKind::Episodic => {
                for &(metric, phase) in &OVERVIEW_EPISODIC {
                    entry.insert((metric.to_string(), phase));
                }
            }
            TrialKind::Generation => {
                let metrics: &[&str] = if prefer_coea {
                    &SKELETON_COEA
                } else {
                    &SKELETON_EA
                };
                for &metric in metrics {
                    entry.insert((metric.to_string(), None));
                }
            }
        }
    }
    out
}

/// One view: its title, origin, and kind.
#[derive(Debug, PartialEq)]
struct ViewSpec {
    title: String,
    origin: EntityPath,
    kind: ViewKind,
}

/// What a view shows.
#[derive(Debug, PartialEq)]
enum ViewKind {
    /// A metric's series, the run's trials of one environment overlaid.
    Series,
    /// A trial's 2-D frames, in the region its scene's bounds ask for, if any.
    Frames2D(Option<Rect>),
    /// A trial's 3-D frames (`+z` up), with an optional full entity path to
    /// track and an optional `(timeline, trailing_ticks)` ghost-trail window
    /// (populated for generation 3-D views only).
    Frames3D {
        tracking_entity: Option<EntityPath>,
        trail_timeline: Option<(&'static str, i64)>,
    },
    /// A trial's fan: the members' entities, listed, since the trial index
    /// ends each path and a query takes only a trailing `/**`.
    Fan(Vec<EntityPath>),
    /// The run's static Markdown summary document.
    Summary,
}

/// One non-empty metric tab inside an environment's layout.
#[derive(Debug, PartialEq)]
struct TabSpec {
    name: &'static str,
    views: Vec<ViewSpec>,
}

/// One non-empty environment's spatial views and grouped metric tabs.
#[derive(Debug, PartialEq)]
pub(crate) struct EnvLayout {
    pub(crate) name: String,
    frames: Vec<ViewSpec>,
    tabs: Vec<TabSpec>,
}

/// Why a blueprint could not be written.
#[derive(Debug)]
pub(crate) enum BlueprintError {
    /// The file could not be opened, or the blueprint could not be sent.
    Stream(rerun::RecordingStreamError),
    /// What was sent could not be written to the file.
    Flush(rerun::sink::SinkFlushError),
    /// rerun recorded nothing of the blueprint, as when it is switched off.
    Nothing,
}

impl std::fmt::Display for BlueprintError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stream(error) => error.fmt(f),
            Self::Flush(error) => error.fmt(f),
            Self::Nothing => f.write_str("rerun recorded nothing of the blueprint"),
        }
    }
}

/// A view's title: the metric's name, and its phase when it has one.
fn title(metric: &str, phase: Option<&str>) -> String {
    match phase {
        Some(phase) => format!("{metric} ({phase})"),
        None => metric.to_string(),
    }
}

/// Whether `(metric, phase)` belongs to the **Overview** tab for `kind`.
fn is_overview(kind: TrialKind, metric: &str, phase: Option<&str>) -> bool {
    match kind {
        TrialKind::Episodic => OVERVIEW_EPISODIC.contains(&(metric, phase)),
        TrialKind::Generation => phase.is_none() && OVERVIEW_GENERATION.contains(&metric),
    }
}

/// Builds a `ViewSpec` for a single series metric in `env`.
fn series_view(env: &str, metric: &str, phase: Option<&str>) -> ViewSpec {
    ViewSpec {
        title: title(metric, phase),
        // From the one function the trials' paths come from, so free text is
        // escaped as it is there, and omitting `label` lets routed
        // multi-label runs overlay in the same view.
        origin: metric_origin(env, metric, phase),
        kind: ViewKind::Series,
    }
}

/// Builds a `ViewSpec` for a single trial's 2-D or 3-D frame view in `env`.
fn frame_view_spec(kind: TrialKind, env: &str, label: &str, view: &FrameView) -> ViewSpec {
    let origin = frame_origin(env, label, view.trial_idx);
    let view_kind = match &view.space {
        FrameSpace::TwoD { bounds } => ViewKind::Frames2D(*bounds),
        FrameSpace::ThreeD { camera_target } => ViewKind::Frames3D {
            tracking_entity: camera_target.as_ref().map(|rel| origin.join(rel)),
            trail_timeline: (kind == TrialKind::Generation)
                .then_some(("generation", GENERATION_TRAIL_LEN)),
        },
    };
    ViewSpec {
        title: format!("{env}, trial {}", view.trial_idx),
        origin,
        kind: view_kind,
    }
}

/// Builds the per-environment layouts for every environment in `env_names`
/// that has at least one frame view, fan view, or metric view. Environments
/// with nothing to show are omitted so no empty container is ever emitted.
pub(crate) fn layout(
    kind: TrialKind,
    label: &str,
    env_names: &[String],
    metrics_by_env: &BTreeMap<String, BTreeSet<(String, Option<&'static str>)>>,
    frames: &[FrameView],
    fans: &[FanView],
) -> Vec<EnvLayout> {
    env_names
        .iter()
        .filter_map(|env| {
            let mut drawn: Vec<&FrameView> =
                frames.iter().filter(|view| view.env_name == *env).collect();
            drawn.sort_by_key(|view| view.trial_idx);
            let frame_views: Vec<ViewSpec> = drawn
                .into_iter()
                .map(|view| frame_view_spec(kind, env, label, view))
                .collect();

            let mut own_fans: Vec<&FanView> =
                fans.iter().filter(|fan| fan.env_name == *env).collect();
            own_fans.sort_by(|a, b| (&a.family, a.trial_idx).cmp(&(&b.family, b.trial_idx)));
            let fan_views: Vec<ViewSpec> = own_fans
                .into_iter()
                .map(|fan| ViewSpec {
                    title: format!("{}, trial {}", fan.family, fan.trial_idx),
                    origin: fan::origin(&fan.family),
                    kind: ViewKind::Fan(
                        fan.members
                            .iter()
                            .map(|&place| {
                                let metric = format!("{}/{}", fan.family, fan::MEMBERS[place]);
                                metric_label_root(env, label, &metric, None).join(&EntityPath::new(
                                    vec![EntityPathPart::new(fan.trial_idx.to_string())],
                                ))
                            })
                            .collect(),
                    ),
                })
                .collect();

            let mut overview = Vec::new();
            let mut diagnostics = Vec::new();
            let mut environment = Vec::new();

            if let Some(names) = metrics_by_env.get(env) {
                let has = |metric: &str, phase: Option<&str>| {
                    names
                        .iter()
                        .any(|(name, logged)| name == metric && *logged == phase)
                };
                match kind {
                    TrialKind::Episodic => {
                        for &(metric, phase) in &OVERVIEW_EPISODIC {
                            if has(metric, phase) {
                                overview.push(series_view(env, metric, phase));
                            }
                        }
                    }
                    TrialKind::Generation => {
                        for &metric in &OVERVIEW_GENERATION {
                            if has(metric, None) {
                                overview.push(series_view(env, metric, None));
                            }
                        }
                    }
                }
                for (metric, phase) in names {
                    if fan::member(metric, *phase).is_some() || is_overview(kind, metric, *phase) {
                        continue;
                    }
                    let view = series_view(env, metric, *phase);
                    if metric.starts_with("env/") {
                        environment.push(view);
                    } else {
                        diagnostics.push(view);
                    }
                }
            }

            let mut tabs = Vec::new();
            for (name, views) in [
                ("Overview", overview),
                ("Population", fan_views),
                ("Diagnostics", diagnostics),
                ("Environment", environment),
            ] {
                if !views.is_empty() {
                    tabs.push(TabSpec { name, views });
                }
            }

            if frame_views.is_empty() && tabs.is_empty() {
                return None;
            }
            Some(EnvLayout {
                name: env.clone(),
                frames: frame_views,
                tabs,
            })
        })
        .collect()
}

/// The timeline the viewer opens a run of `kind` on.
fn timeline(kind: TrialKind) -> &'static str {
    match kind {
        TrialKind::Episodic => "step",
        TrialKind::Generation => "generation",
    }
}

/// An ID for a view or a container, from what it is: the same layout has
/// the same IDs in every file, and two views that differ in anything have
/// different ones. rerun's builders draw theirs at random; nothing reads
/// an ID but the store that holds it.
fn id(parts: &[&str]) -> [u8; 16] {
    // FNV-1a, twice, from two starting values: 128 bits with no dependency.
    let mut bytes = [0; 16];
    bytes[..8].copy_from_slice(&fnv1a_64(FNV1A_OFFSET, parts).to_be_bytes());
    bytes[8..].copy_from_slice(&fnv1a_64(0x6c62_272e_07bb_0142, parts).to_be_bytes());
    bytes
}

/// `id` as rerun writes one in an entity path: hyphenated lowercase hex.
fn hyphenated(id: [u8; 16]) -> String {
    let hex = format!("{:032x}", u128::from_be_bytes(id));
    format!(
        "{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}

fn container_ref(container_id: [u8; 16]) -> IncludedContent {
    IncludedContent(format!("/container/{}", hyphenated(container_id)).into())
}

/// Logs one view entity and its properties into `blueprint`, returning its
/// `/view/<uuid>` reference for inclusion in a parent container.
fn log_view(
    blueprint: &rerun::RecordingStream,
    application: &str,
    label: &str,
    env_name: Option<&str>,
    view: &ViewSpec,
) -> Result<IncludedContent, rerun::RecordingStreamError> {
    let env = env_name.unwrap_or("");
    // Metric views omit `label` so two algorithms on the same task share
    // view IDs and overlay cleanly; per-trial frame, fan, and summary views
    // keep `label` and their own kind tag so titles never collide.
    let view_id = match view.kind {
        ViewKind::Series => id(&["view", application, env, &view.title]),
        ViewKind::Frames2D(_) | ViewKind::Frames3D { .. } => {
            id(&["frame-view", application, label, env, &view.title])
        }
        ViewKind::Fan(_) => id(&["fan-view", application, label, env, &view.title]),
        ViewKind::Summary => id(&["summary-view", application, label]),
    };
    let path = format!("view/{}", hyphenated(view_id));
    let contents: Vec<QueryExpression> = match &view.kind {
        ViewKind::Fan(entities) => entities
            .iter()
            .map(|entity| QueryExpression(format!("+ {entity}").into()))
            .collect(),
        ViewKind::Series
        | ViewKind::Frames2D(_)
        | ViewKind::Frames3D { .. }
        | ViewKind::Summary => {
            vec![QueryExpression("$origin/**".into())]
        }
    };
    blueprint.log(format!("{path}/ViewContents"), &ViewContents::new(contents))?;
    let class = match view.kind {
        ViewKind::Series | ViewKind::Fan(_) => "TimeSeries",
        ViewKind::Frames2D(_) => "2D",
        ViewKind::Frames3D { .. } => "3D",
        ViewKind::Summary => "TextDocument",
    };
    blueprint.log(
        path.clone(),
        &ViewBlueprint::new(ViewClass(class.into()))
            .with_display_name(Name(view.title.clone().into()))
            .with_space_origin(view.origin.to_string()),
    )?;
    match &view.kind {
        // The whole run, not the viewer's ±1,000-tick window around the
        // cursor, with a consistently pinned legend. `LinkAxis::LinkToGlobal`
        // is intentionally omitted at rerun 0.43.2 (tracked in #1228): linking
        // to global ignores per-view `view_range` and has no global view-range
        // blueprint archetype, which clips >2,000-step runs and leaves
        // training curves blank on open.
        ViewKind::Series | ViewKind::Fan(_) => {
            blueprint.log(
                format!("{path}/TimeAxis"),
                &TimeAxis::new().with_view_range(TimeRange(Range::EVERYTHING)),
            )?;
            blueprint.log(
                format!("{path}/PlotLegend"),
                &PlotLegend::new()
                    .with_corner(Corner2D::RightBottom)
                    .with_visible(Visible(Bool(true))),
            )?;
        }
        // A 2-D frame view shows the latest frame at the cursor, so it needs no
        // range; its bounds are the scene's own.
        ViewKind::Frames2D(Some(bounds)) => {
            let (x_range, y_range) = view_ranges(bounds);
            blueprint.log(
                format!("{path}/VisualBounds2D"),
                &VisualBounds2D::new(Bounds(Range2D {
                    x_range: Range1D(x_range),
                    y_range: Range1D(y_range),
                })),
            )?;
        }
        // A 3-D frame view renders the z = 0 ground grid explicitly on the XY
        // plane, optionally follows a moving root entity, and—for generation
        // runs only—sets a cursor-relative trailing window on `"generation"`.
        ViewKind::Frames3D {
            tracking_entity,
            trail_timeline,
        } => {
            blueprint.log(
                format!("{path}/LineGrid3D"),
                &LineGrid3D::new()
                    .with_visible(Visible(Bool(true)))
                    .with_plane(Plane3D::XY),
            )?;
            if let Some(target) = tracking_entity {
                blueprint.log(
                    format!("{path}/EyeControls3D"),
                    &EyeControls3D::new().with_tracking_entity(target.to_string()),
                )?;
            }
            if let Some((trail_tl, back)) = trail_timeline {
                blueprint.log(
                    format!("{path}/VisibleTimeRanges"),
                    &VisibleTimeRanges::new([VisibleTimeRangeComp(VisibleTimeRangeData {
                        timeline: Utf8::from(*trail_tl),
                        range: Range {
                            start: TimeRangeBoundary::CursorRelative(TimeInt(-*back)),
                            end: TimeRangeBoundary::CursorRelative(TimeInt(0)),
                        },
                    })]),
                )?;
            }
        }
        ViewKind::Frames2D(None) | ViewKind::Summary => {}
    }
    Ok(IncludedContent(format!("/{path}").into()))
}

fn summary_view_spec(label: &str) -> ViewSpec {
    ViewSpec {
        title: "Summary".to_string(),
        origin: summary_origin(label),
        kind: ViewKind::Summary,
    }
}

/// Logs the metric pane (single unwrapped `Grid` or `Tabs`) for one
/// environment, returning its container UUID and reference when non-empty.
fn log_metric_pane(
    blueprint: &rerun::RecordingStream,
    application: &str,
    label: &str,
    env: &EnvLayout,
    has_frames: bool,
    summary_inline: bool,
) -> Result<Option<([u8; 16], IncludedContent)>, rerun::RecordingStreamError> {
    if env.tabs.is_empty() {
        return Ok(None);
    }
    if env.tabs.len() == 1 && !summary_inline {
        let tab = &env.tabs[0];
        let mut views = Vec::with_capacity(tab.views.len());
        for view in &tab.views {
            views.push(log_view(
                blueprint,
                application,
                label,
                Some(&env.name),
                view,
            )?);
        }
        let (grid_id, display_name) = if has_frames {
            (
                id(&["tab-grid", application, &env.name, tab.name]),
                tab.name,
            )
        } else {
            (id(&["env-grid", application, &env.name]), env.name.as_str())
        };
        blueprint.log(
            format!("container/{}", hyphenated(grid_id)),
            &ContainerBlueprint::new(ContainerKind::Grid)
                .with_display_name(Name(display_name.into()))
                .with_contents(views),
        )?;
        return Ok(Some((grid_id, container_ref(grid_id))));
    }

    let mut tab_contents = Vec::with_capacity(env.tabs.len() + usize::from(summary_inline));
    for tab in &env.tabs {
        let mut views = Vec::with_capacity(tab.views.len());
        for view in &tab.views {
            views.push(log_view(
                blueprint,
                application,
                label,
                Some(&env.name),
                view,
            )?);
        }
        let grid_id = id(&["tab-grid", application, &env.name, tab.name]);
        blueprint.log(
            format!("container/{}", hyphenated(grid_id)),
            &ContainerBlueprint::new(ContainerKind::Grid)
                .with_display_name(Name(tab.name.into()))
                .with_contents(views),
        )?;
        tab_contents.push(container_ref(grid_id));
    }
    if summary_inline {
        let summary_view = summary_view_spec(label);
        tab_contents.push(log_view(
            blueprint,
            application,
            label,
            None,
            &summary_view,
        )?);
    }
    let (tabs_id, display_name) = if has_frames {
        (id(&["metric-tabs", application, &env.name]), "Metrics")
    } else {
        (id(&["env-tabs", application, &env.name]), env.name.as_str())
    };
    blueprint.log(
        format!("container/{}", hyphenated(tabs_id)),
        &ContainerBlueprint::new(ContainerKind::Tabs)
            .with_display_name(Name(display_name.into()))
            .with_contents(tab_contents),
    )?;
    Ok(Some((tabs_id, container_ref(tabs_id))))
}

/// Logs one environment's container subtree and returns its outermost
/// container UUID (guaranteed to be a `Container`, carrying
/// `display_name = env.name`).
fn log_env_container(
    blueprint: &rerun::RecordingStream,
    application: &str,
    label: &str,
    env: &EnvLayout,
    summary_inline: bool,
) -> Result<[u8; 16], rerun::RecordingStreamError> {
    let has_frames = !env.frames.is_empty();
    let metric_pane = log_metric_pane(
        blueprint,
        application,
        label,
        env,
        has_frames,
        summary_inline,
    )?;

    if !has_frames {
        // Guaranteed `Some` because `layout` omits environments with neither
        // frames nor metric tabs.
        let (outer_id, _) = metric_pane.expect("non-empty environment without frames has metrics");
        return Ok(outer_id);
    }

    // Build spatial views for this environment.
    let mut frame_refs = Vec::with_capacity(env.frames.len());
    for view in &env.frames {
        frame_refs.push(log_view(
            blueprint,
            application,
            label,
            Some(&env.name),
            view,
        )?);
    }

    let right_content: Option<IncludedContent> = if let Some((_, content)) = metric_pane {
        Some(content)
    } else if summary_inline {
        let summary_view = summary_view_spec(label);
        Some(log_view(
            blueprint,
            application,
            label,
            None,
            &summary_view,
        )?)
    } else {
        None
    };

    if let Some(right) = right_content {
        let left = if frame_refs.len() == 1 {
            frame_refs.remove(0)
        } else {
            let frames_grid = id(&["frames-grid", application, &env.name]);
            blueprint.log(
                format!("container/{}", hyphenated(frames_grid)),
                &ContainerBlueprint::new(ContainerKind::Grid)
                    .with_display_name(Name("Frames".into()))
                    .with_contents(frame_refs),
            )?;
            container_ref(frames_grid)
        };
        let split_id = id(&["env-split", application, &env.name]);
        blueprint.log(
            format!("container/{}", hyphenated(split_id)),
            &ContainerBlueprint::new(ContainerKind::Horizontal)
                .with_display_name(Name(env.name.clone().into()))
                .with_contents([left, right])
                .with_col_shares(
                    SPATIAL_SPLIT_SHARES
                        .into_iter()
                        .map(|s| ColumnShare(Float32(s))),
                ),
        )?;
        Ok(split_id)
    } else {
        // Frames-only environment with no right pane: always wrap in a Grid
        // carrying `display_name = env.name` so the outermost node is
        // unconditionally a Container (valid `RootContainer` and tab title).
        let grid_id = id(&["env-frames", application, &env.name]);
        blueprint.log(
            format!("container/{}", hyphenated(grid_id)),
            &ContainerBlueprint::new(ContainerKind::Grid)
                .with_display_name(Name(env.name.clone().into()))
                .with_contents(frame_refs),
        )?;
        Ok(grid_id)
    }
}

/// The blueprint store of `env_layouts`, as the messages that make it up.
fn store(
    kind: TrialKind,
    application: &str,
    label: &str,
    env_layouts: &[EnvLayout],
    has_summary: bool,
) -> Result<Vec<LogMsg>, rerun::RecordingStreamError> {
    let (blueprint, messages) = RecordingStreamBuilder::new(rerun_app_id(application))
        .recording_id(RecordingId::random())
        .blueprint()
        .memory()?;
    // The viewer reads a blueprint's rows on this timeline.
    blueprint.set_time_sequence("blueprint", 0);

    let summary_inline = has_summary && env_layouts.len() == 1;
    let summary_top_level = has_summary && env_layouts.len() > 1;

    let mut env_containers = Vec::with_capacity(env_layouts.len());
    for env in env_layouts {
        env_containers.push(log_env_container(
            &blueprint,
            application,
            label,
            env,
            summary_inline,
        )?);
    }

    let root = if let [only] = env_containers[..] {
        only
    } else {
        let tabs = id(&["tabs", application]);
        let mut contents: Vec<IncludedContent> =
            env_containers.into_iter().map(container_ref).collect();
        if summary_top_level {
            let summary_view = summary_view_spec(label);
            contents.push(log_view(
                &blueprint,
                application,
                label,
                None,
                &summary_view,
            )?);
        }
        blueprint.log(
            format!("container/{}", hyphenated(tabs)),
            &ContainerBlueprint::new(ContainerKind::Tabs).with_contents(contents),
        )?;
        tabs
    };

    blueprint.log(
        "viewport",
        &ViewportBlueprint::new().with_root_container(RootContainer(Uuid { bytes: root })),
    )?;
    blueprint.log(
        "blueprint_panel",
        &PanelBlueprint::new().with_state(PanelState::Expanded),
    )?;
    blueprint.log(
        "selection_panel",
        &PanelBlueprint::new().with_state(PanelState::Collapsed),
    )?;
    blueprint.log(
        "time_panel",
        &TimePanelBlueprint::new()
            .with_state(PanelState::Expanded)
            .with_timeline(TimelineName(timeline(kind).into())),
    )?;
    Ok(messages.take())
}

/// Builds the blueprint store messages and default-not-active activation
/// command for pre-computed non-empty `env_layouts`.
pub(crate) fn build(
    kind: TrialKind,
    application: &str,
    label: &str,
    env_layouts: &[EnvLayout],
    has_summary: bool,
) -> Result<(Vec<LogMsg>, BlueprintActivationCommand), BlueprintError> {
    if env_layouts.is_empty() {
        return Err(BlueprintError::Nothing);
    }
    let messages = store(kind, application, label, env_layouts, has_summary)
        .map_err(BlueprintError::Stream)?;
    // Before the file is opened: with rerun switched off there is no store,
    // and no file is left behind for it.
    let blueprint_id = messages
        .iter()
        .find_map(|message| match message {
            LogMsg::SetStoreInfo(info) => Some(info.info.store_id.clone()),
            _ => None,
        })
        .ok_or(BlueprintError::Nothing)?;
    Ok((
        messages,
        BlueprintActivationCommand {
            blueprint_id,
            make_active: false,
            make_default: true,
        },
    ))
}

/// Writes a pre-built blueprint store and activation command to `path`.
pub(crate) fn write_built(
    path: &Path,
    application: &str,
    messages: Vec<LogMsg>,
    activation: BlueprintActivationCommand,
) -> Result<(), BlueprintError> {
    let stream = RecordingStreamBuilder::new(rerun_app_id(application))
        .blueprint()
        .save(path)
        .map_err(BlueprintError::Stream)?;
    stream.send_blueprint(messages, activation);
    stream.flush_blocking().map_err(BlueprintError::Flush)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(pairs: &[(&str, Option<&'static str>)]) -> BTreeSet<(String, Option<&'static str>)> {
        pairs
            .iter()
            .map(|&(name, phase)| (name.to_string(), phase))
            .collect()
    }

    type MetricEntry<'a> = (&'a str, Option<&'static str>);

    fn by_env(
        entries: &[(&str, &[MetricEntry<'_>])],
    ) -> BTreeMap<String, BTreeSet<(String, Option<&'static str>)>> {
        entries
            .iter()
            .map(|(env, pairs)| ((*env).to_string(), names(pairs)))
            .collect()
    }

    /// An ID is its parts and nothing else: the same again for the same
    /// parts, another for any other, and not the same for two splittings of
    /// one text.
    #[test]
    fn an_id_is_fixed_by_its_parts() {
        let view = id(&["view", "rlevo-episodic", "ppo", "cartpole", "rl/loss"]);
        assert_eq!(
            view,
            id(&["view", "rlevo-episodic", "ppo", "cartpole", "rl/loss"])
        );
        for other in [
            id(&["view", "rlevo-episodic", "ppo", "cartpole", "rl/entropy"]),
            id(&["view", "rlevo-episodic", "ppo", "pendulum", "rl/loss"]),
            id(&["view", "rlevo-generation", "ppo", "cartpole", "rl/loss"]),
            id(&["grid", "rlevo-episodic", "ppo", "cartpole", "rl/loss"]),
            id(&["view", "rlevo-episodic", "ppoc", "artpole", "rl/loss"]),
        ] {
            assert_ne!(view, other);
        }
        assert_ne!(view[..8], view[8..], "the two halves are two hashes");
    }

    #[test]
    fn an_id_is_written_as_hyphenated_lowercase_hex() {
        let mut bytes = [0; 16];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = 0xa0 + u8::try_from(index).expect("below 16");
        }
        assert_eq!(hyphenated(bytes), "a0a1a2a3-a4a5-a6a7-a8a9-aaabacadaeaf");
    }

    #[test]
    fn episodic_metrics_group_into_overview_diagnostics_and_environment() {
        let metrics = by_env(&[(
            "cartpole",
            &[
                ("rl/policy_loss", None),
                ("episode_length", Some("eval")),
                ("episode_return", Some("eval")),
                ("episode_length", Some("train")),
                ("episode_return", Some("train")),
                ("rl/entropy", None),
                ("env/reward", None),
                ("agent.qlearn_updates", None),
            ],
        )]);
        let envs = ["cartpole".to_string()];
        let layouts = layout(TrialKind::Episodic, "ppo", &envs, &metrics, &[], &[]);
        assert_eq!(layouts.len(), 1);
        let tabs = &layouts[0].tabs;
        let tab_names: Vec<&str> = tabs.iter().map(|t| t.name).collect();
        assert_eq!(tab_names, ["Overview", "Diagnostics", "Environment"]);

        let overview_titles: Vec<&str> = tabs[0].views.iter().map(|v| v.title.as_str()).collect();
        assert_eq!(
            overview_titles,
            [
                "episode_return (train)",
                "episode_return (eval)",
                "episode_length (train)",
                "episode_length (eval)",
            ]
        );
        let diag_titles: Vec<&str> = tabs[1].views.iter().map(|v| v.title.as_str()).collect();
        assert_eq!(
            diag_titles,
            ["agent.qlearn_updates", "rl/entropy", "rl/policy_loss"]
        );
        let env_titles: Vec<&str> = tabs[2].views.iter().map(|v| v.title.as_str()).collect();
        assert_eq!(env_titles, ["env/reward"]);
    }

    #[test]
    fn generation_and_coea_metrics_group_headlines_fans_and_diagnostics() {
        let metrics = by_env(&[(
            "sphere",
            &[
                ("ea/best_fitness", None),
                ("ea/best_fitness_ever", None),
                ("ea/mean_fitness", None),
                ("ea/worst_fitness", None),
                ("ea/sigma", None),
                ("coea/binding_fitness", None),
                ("coea/best_fitness_a", None),
                ("coea/best_fitness_b", None),
                ("coea/mean_fitness_a", None),
                ("coea/mean_fitness_b", None),
                ("coea/hof_size_a", None),
                ("ea/fitness/median", None),
                ("custom/score", None),
            ],
        )]);
        let fans = vec![FanView {
            env_name: "sphere".to_string(),
            family: "ea/fitness".to_string(),
            trial_idx: 0,
            members: BTreeSet::from([2]),
        }];
        let envs = ["sphere".to_string()];
        let layouts = layout(TrialKind::Generation, "cmaes", &envs, &metrics, &[], &fans);
        assert_eq!(layouts.len(), 1);
        let tabs = &layouts[0].tabs;
        let tab_names: Vec<&str> = tabs.iter().map(|t| t.name).collect();
        assert_eq!(tab_names, ["Overview", "Population", "Diagnostics"]);
        let overview: Vec<&str> = tabs[0].views.iter().map(|v| v.title.as_str()).collect();
        assert_eq!(overview, OVERVIEW_GENERATION);
        assert_eq!(tabs[1].views[0].title, "ea/fitness, trial 0");
        let diag: Vec<&str> = tabs[2].views.iter().map(|v| v.title.as_str()).collect();
        assert_eq!(diag, ["coea/hof_size_a", "custom/score", "ea/sigma"]);
    }

    #[test]
    fn multi_env_metrics_stay_isolated_and_empty_envs_are_omitted() {
        let metrics = by_env(&[("a", &[("rl/alpha", None)]), ("c", &[("env/temp", None)])]);
        let envs = ["a".to_string(), "b".to_string(), "c".to_string()];
        let layouts = layout(TrialKind::Episodic, "ppo", &envs, &metrics, &[], &[]);
        let names: Vec<&str> = layouts.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["a", "c"], "empty env `b` is skipped");
        assert_eq!(layouts[0].tabs.len(), 1);
        assert_eq!(layouts[0].tabs[0].name, "Diagnostics");
        assert_eq!(layouts[0].tabs[0].views[0].title, "rl/alpha");
        assert_eq!(layouts[1].tabs.len(), 1);
        assert_eq!(layouts[1].tabs[0].name, "Environment");
        assert_eq!(layouts[1].tabs[0].views[0].title, "env/temp");
    }

    #[test]
    fn frames_only_without_summary_wraps_in_container_and_single_tab_unwraps() {
        let frames = vec![FrameView {
            env_name: "grid".to_string(),
            trial_idx: 0,
            space: FrameSpace::TwoD { bounds: None },
        }];
        let envs = ["grid".to_string()];
        let layouts = layout(
            TrialKind::Episodic,
            "ppo",
            &envs,
            &BTreeMap::new(),
            &frames,
            &[],
        );
        assert_eq!(layouts.len(), 1);
        assert_eq!(layouts[0].tabs.len(), 0);
        assert_eq!(layouts[0].frames.len(), 1);

        // `store` must succeed with `has_summary = false` and emit a valid
        // `/container/` root (never a bare `/view/`).
        let messages = store(
            TrialKind::Episodic,
            "rlevo-episodic:grid",
            "ppo",
            &layouts,
            false,
        )
        .expect("blueprint store builds");
        assert_ne!(messages.len(), 0);
    }

    #[test]
    fn frames_3d_layout_resolves_tracking_entity_and_builds_blueprint() {
        let frames = vec![
            FrameView {
                env_name: "swimmer".to_string(),
                trial_idx: 0,
                space: FrameSpace::ThreeD {
                    camera_target: Some(EntityPath::from("segment0")),
                },
            },
            FrameView {
                env_name: "reacher".to_string(),
                trial_idx: 0,
                space: FrameSpace::ThreeD {
                    camera_target: None,
                },
            },
        ];
        let envs = ["swimmer".to_string(), "reacher".to_string()];
        let layouts = layout(
            TrialKind::Episodic,
            "ppo",
            &envs,
            &BTreeMap::new(),
            &frames,
            &[],
        );
        assert_eq!(layouts.len(), 2);
        assert_eq!(
            layouts[0].frames[0].kind,
            ViewKind::Frames3D {
                tracking_entity: Some(EntityPath::from("/env/swimmer/ppo/0/segment0")),
                trail_timeline: None,
            }
        );
        assert_eq!(
            layouts[1].frames[0].kind,
            ViewKind::Frames3D {
                tracking_entity: None,
                trail_timeline: None,
            }
        );
        let (messages, activation) = build(
            TrialKind::Episodic,
            "rlevo-episodic:reacher:swimmer",
            "ppo",
            &layouts,
            false,
        )
        .expect("3-D blueprint builds");
        assert_ne!(messages, [] as [LogMsg; 0]);
        assert!(activation.make_default && !activation.make_active);

        // Generation 3-D views receive the cursor-relative `"generation"` trail,
        // while episodic 3-D views stay `trail_timeline: None`.
        let gen_frames = vec![FrameView {
            env_name: "sphere".to_string(),
            trial_idx: 0,
            space: FrameSpace::ThreeD {
                camera_target: None,
            },
        }];
        let gen_layouts = layout(
            TrialKind::Generation,
            "ga",
            &["sphere".to_string()],
            &BTreeMap::new(),
            &gen_frames,
            &[],
        );
        assert_eq!(
            gen_layouts[0].frames[0].kind,
            ViewKind::Frames3D {
                tracking_entity: None,
                trail_timeline: Some(("generation", GENERATION_TRAIL_LEN)),
            }
        );
        let (gen_messages, gen_activation) = build(
            TrialKind::Generation,
            "rlevo-generation:sphere",
            "ga",
            &gen_layouts,
            false,
        )
        .expect("generation 3-D blueprint builds");
        assert_ne!(gen_messages, [] as [LogMsg; 0]);
        assert!(gen_activation.make_default && !gen_activation.make_active);
    }

    #[test]
    fn the_timeline_follows_the_kind() {
        assert_eq!(timeline(TrialKind::Episodic), "step");
        assert_eq!(timeline(TrialKind::Generation), "generation");
    }

    #[test]
    fn build_returns_default_not_active_activation_and_rejects_empty() {
        assert!(matches!(
            build(
                TrialKind::Episodic,
                "rlevo-episodic:cartpole",
                "ppo",
                &[],
                false
            ),
            Err(BlueprintError::Nothing)
        ));

        let metrics = by_env(&[("cartpole", &[("episode_return", Some("eval"))])]);
        let envs = ["cartpole".to_string()];
        let layouts = layout(TrialKind::Episodic, "ppo", &envs, &metrics, &[], &[]);
        let (messages, activation) = build(
            TrialKind::Episodic,
            "rlevo-episodic:cartpole",
            "ppo",
            &layouts,
            false,
        )
        .expect("blueprint builds");
        assert_ne!(messages.len(), 0, "blueprint must emit store messages");
        assert!(activation.make_default);
        assert!(!activation.make_active);
    }

    #[cfg(feature = "live")]
    #[test]
    fn skeleton_metrics_cover_episodic_ea_and_coea() {
        let envs = ["cartpole".to_string(), "pendulum".to_string()];
        let ep = skeleton_metrics(TrialKind::Episodic, &envs, false);
        assert_eq!(ep.len(), 2);
        for env in &envs {
            assert_eq!(ep[env].len(), OVERVIEW_EPISODIC.len());
            assert!(ep[env].contains(&("episode_return".to_string(), Some("train"))));
            assert!(ep[env].contains(&("episode_return".to_string(), Some("eval"))));
            assert!(ep[env].contains(&("episode_length".to_string(), Some("train"))));
            assert!(ep[env].contains(&("episode_length".to_string(), Some("eval"))));
        }

        let ea = skeleton_metrics(TrialKind::Generation, &["sphere".to_string()], false);
        assert_eq!(ea["sphere"].len(), SKELETON_EA.len());
        assert!(ea["sphere"].contains(&("ea/best_fitness".to_string(), None)));
        assert!(!ea["sphere"].contains(&("coea/binding_fitness".to_string(), None)));

        let coea = skeleton_metrics(TrialKind::Generation, &["arena".to_string()], true);
        assert_eq!(coea["arena"].len(), SKELETON_COEA.len());
        assert!(coea["arena"].contains(&("coea/binding_fitness".to_string(), None)));
        assert!(!coea["arena"].contains(&("ea/best_fitness".to_string(), None)));
    }
}
