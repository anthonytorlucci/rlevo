//! The reader the tests share: a `.rrd` file opened with rerun's own reader.

// Each test binary uses part of this.
#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs::File;
use std::path::{Path, PathBuf};

use rerun::external::re_log_types::{EntityPath, TimelineName};
use rerun::{ChunkStore, ChunkStoreConfig, StoreKind};

/// Where the sink writes a trial's file, by the rule the crate documents:
/// `<output dir>/<run ID>/<label>.<env index>-<env>.<trial index>.rrd`, with
/// `label` and `env` already cleaned. Nothing hands a test the path, so each
/// test that opens a file also holds the sink to the rule.
pub fn trial_file(
    output_dir: &Path,
    run_id: &str,
    label: &str,
    env_idx: usize,
    env: &str,
    trial_idx: usize,
) -> PathBuf {
    output_dir
        .join(run_id)
        .join(format!("{label}.{env_idx}-{env}.{trial_idx}.rrd"))
}

/// One `.rrd` file's recording, as rerun reads it.
pub struct Recorded {
    pub application_id: String,
    pub recording_id: String,
    pub store: ChunkStore,
}

pub fn read(path: &Path) -> Recorded {
    read_with(path, &ChunkStoreConfig::DEFAULT)
}

/// Reads the file's chunks as they were written. [`read`] lets the store
/// merge small chunks as it loads them, which hides how many the file holds.
pub fn read_as_written(path: &Path) -> Recorded {
    read_with(path, &ChunkStoreConfig::COMPACTION_DISABLED)
}

fn read_with(path: &Path, config: &ChunkStoreConfig) -> Recorded {
    let mut file = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let stores =
        ChunkStore::from_rrd_reader(config, &mut file).expect("the file is a readable recording");
    let (id, store) = stores
        .into_iter()
        .find(|(id, _)| id.kind() == StoreKind::Recording)
        .expect("the file holds a recording store");
    Recorded {
        application_id: id.application_id().to_string(),
        recording_id: id.recording_id().to_string(),
        store,
    }
}

impl Recorded {
    /// Every entity path in the file, as text.
    pub fn entities(&self) -> BTreeSet<String> {
        self.store
            .all_entities_sorted()
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    /// How many chunks an entity's rows on a timeline were written in. A
    /// static row (a series' style, logged once) is not on a timeline and
    /// is not counted.
    pub fn chunks(&self, entity: &EntityPath) -> usize {
        self.store
            .iter_physical_chunks()
            .filter(|chunk| chunk.entity_path() == entity && !chunk.is_static())
            .count()
    }

    /// The timelines an entity's rows are on.
    pub fn timelines(&self, entity: &EntityPath) -> BTreeSet<String> {
        self.store
            .iter_physical_chunks()
            .filter(|chunk| chunk.entity_path() == entity)
            .flat_map(|chunk| {
                chunk
                    .timelines()
                    .keys()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// An entity's scalars on one timeline, as `(time, value)` in time order.
    pub fn series(&self, entity: &EntityPath, timeline: &str) -> Vec<(i64, f64)> {
        let timeline = TimelineName::try_new(timeline).expect("a timeline name");
        let component = rerun::Scalars::descriptor_scalars().component;
        let mut rows = Vec::new();
        for chunk in self.store.iter_physical_chunks() {
            if chunk.entity_path() != entity {
                continue;
            }
            let Some(column) = chunk.timelines().get(&timeline) else {
                continue;
            };
            for (time, values) in column
                .times_raw()
                .iter()
                .zip(chunk.iter_slices::<f64>(component))
            {
                rows.extend(values.iter().map(|value| (*time, *value)));
            }
        }
        rows.sort_by_key(|row| row.0);
        rows
    }

    /// The first string an entity holds under a component name.
    pub fn text(&self, entity: &EntityPath, component: &'static str) -> Option<String> {
        self.store
            .iter_physical_chunks()
            .filter(|chunk| chunk.entity_path() == entity)
            .flat_map(|chunk| {
                chunk
                    .iter_slices::<String>(component.into())
                    .flatten()
                    .map(|text| text.to_string())
                    .collect::<Vec<_>>()
            })
            .next()
    }
}

pub fn path(text: &str) -> EntityPath {
    EntityPath::from(text)
}

// ── Blueprints ──────────────────────────────────────────────────────────────

/// Where the sink writes a run's blueprint, by the rule the crate documents:
/// `<output dir>/<run ID>/<label>.rbl`, with `label` already cleaned.
pub fn blueprint_file(output_dir: &Path, run_id: &str, label: &str) -> PathBuf {
    output_dir.join(run_id).join(format!("{label}.rbl"))
}

/// A view of a blueprint: its entity (`/view/<id>`), title, origin and class.
#[derive(Debug, Clone)]
pub struct View {
    pub entity: String,
    pub title: String,
    /// The origin as the blueprint holds it: an entity path's text.
    pub origin: String,
    pub class: String,
    /// What the view shows, as its query expressions
    /// (`/view/<id>/ViewContents`).
    pub contents: Vec<String>,
    /// The view ranges the blueprint gives the view's time axis
    /// (`/view/<id>/TimeAxis`): none when it leaves the range to the
    /// viewer, which then shows a window around the time cursor.
    pub time_ranges: Vec<rerun::external::re_types_core::encodings::TimeRange>,
    /// The horizontal time-axis link mode (`/view/<id>/TimeAxis:link`), if
    /// explicitly logged.
    pub time_axis_link: Option<rerun::blueprint::components::LinkAxis>,
    /// The plot legend configuration (`/view/<id>/PlotLegend`): `(corner, visible)`.
    pub plot_legend: Option<(Option<rerun::blueprint::components::Corner2D>, Option<bool>)>,
    /// The x and y ranges a 2-D view is given (`/view/<id>/VisualBounds2D`),
    /// if any.
    pub visual_bounds: Option<([f64; 2], [f64; 2])>,
    /// Whether `<view>/LineGrid3D` is explicitly visible (`LineGrid3D:visible`).
    pub line_grid_visible: Option<bool>,
    /// The plane on `<view>/LineGrid3D` (`LineGrid3D:plane`), as `[nx, ny, nz, d]`.
    pub line_grid_plane: Option<[f32; 4]>,
    /// The tracked entity path on `<view>/EyeControls3D`
    /// (`EyeControls3D:tracking_entity`), if set.
    pub tracking_entity: Option<String>,
    /// The cursor-relative or absolute visible time ranges on
    /// `<view>/VisibleTimeRanges` (`VisibleTimeRanges:ranges`), as
    /// `(timeline_name, range)`.
    pub visible_time_ranges: Vec<(String, rerun::external::re_types_core::encodings::TimeRange)>,
}

/// A container of a blueprint: its entity (`/container/<id>`), kind
/// (`Tabs`, `Grid`, `Horizontal`, ...), name, column shares, and the
/// entities of its children in order.
#[derive(Debug, Clone)]
pub struct Container {
    pub entity: String,
    pub kind: String,
    pub name: Option<String>,
    pub contents: Vec<String>,
    pub col_shares: Vec<f32>,
}

/// A `.rbl` file's blueprint, as rerun reads it: the store the file's
/// activation command names, and the command's flags.
#[derive(Debug)]
pub struct Layout {
    pub application_id: String,
    pub make_active: bool,
    pub make_default: bool,
    pub views: Vec<View>,
    pub containers: Vec<Container>,
    /// The root container's entity.
    pub root: String,
    pub timeline: Option<String>,
    pub blueprint_panel: Option<rerun::blueprint::components::PanelState>,
    pub selection_panel: Option<rerun::blueprint::components::PanelState>,
    pub time_panel_state: Option<rerun::blueprint::components::PanelState>,
}

/// Every string an entity holds under a component.
fn strings(store: &ChunkStore, entity: &EntityPath, component: &'static str) -> Vec<String> {
    store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<String>(component.into())
                .flatten()
                .map(|text| text.to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The one string an entity holds under a component.
fn one_string(store: &ChunkStore, entity: &EntityPath, component: &'static str) -> String {
    let mut all = strings(store, entity, component);
    assert_eq!(all.len(), 1, "{entity} {component}: {all:?}");
    all.remove(0)
}

/// The view ranges a view's time axis (`<view>/TimeAxis`) is given.
fn time_ranges(
    store: &ChunkStore,
    view: &EntityPath,
) -> Vec<rerun::external::re_types_core::encodings::TimeRange> {
    let axis = view.join(&EntityPath::from("TimeAxis"));
    store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == axis)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::blueprint::components::TimeRange>(
                    "TimeAxis:view_range".into(),
                )
                .flat_map(|ranges| ranges.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|range| range.0)
        .collect()
}

/// The link mode on a view's time axis (`<view>/TimeAxis`), if set.
fn time_axis_link(
    store: &ChunkStore,
    view: &EntityPath,
) -> Option<rerun::blueprint::components::LinkAxis> {
    let axis = view.join(&EntityPath::from("TimeAxis"));
    store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == axis)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::blueprint::components::LinkAxis>("TimeAxis:link".into())
                .flat_map(|links| links.to_vec())
                .collect::<Vec<_>>()
        })
        .next()
}

/// The plot legend settings on `<view>/PlotLegend`, if logged.
fn plot_legend(
    store: &ChunkStore,
    view: &EntityPath,
) -> Option<(Option<rerun::blueprint::components::Corner2D>, Option<bool>)> {
    let entity = view.join(&EntityPath::from("PlotLegend"));
    let corner = store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::blueprint::components::Corner2D>(
                    "PlotLegend:corner".into(),
                )
                .flat_map(|c| c.to_vec())
                .collect::<Vec<_>>()
        })
        .next();
    let visible = store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::components::Visible>("PlotLegend:visible".into())
                .flat_map(|v| v.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|v| v.0.0)
        .next();
    if corner.is_none() && visible.is_none() {
        None
    } else {
        Some((corner, visible))
    }
}

/// Reads `<view>/LineGrid3D` visibility and plane, if logged.
fn line_grid_3d(store: &ChunkStore, view: &EntityPath) -> (Option<bool>, Option<[f32; 4]>) {
    let entity = view.join(&EntityPath::from("LineGrid3D"));
    let visible = store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::components::Visible>("LineGrid3D:visible".into())
                .flat_map(|v| v.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|v| v.0.0)
        .next();
    let plane = store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::components::Plane3D>("LineGrid3D:plane".into())
                .flat_map(|p| p.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|p| p.0.0)
        .next();
    (visible, plane)
}

/// Reads `<view>/EyeControls3D:tracking_entity`, if logged.
fn tracking_entity(store: &ChunkStore, view: &EntityPath) -> Option<String> {
    let entity = view.join(&EntityPath::from("EyeControls3D"));
    strings(store, &entity, "EyeControls3D:tracking_entity")
        .into_iter()
        .next()
}

/// Reads `<view>/VisibleTimeRanges:ranges`, if logged.
fn visible_time_ranges(
    store: &ChunkStore,
    view: &EntityPath,
) -> Vec<(String, rerun::external::re_types_core::encodings::TimeRange)> {
    let entity = view.join(&EntityPath::from("VisibleTimeRanges"));
    store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::blueprint::components::VisibleTimeRange>(
                    "VisibleTimeRanges:ranges".into(),
                )
                .flat_map(|ranges| ranges.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|range| (range.0.timeline.to_string(), range.0.range))
        .collect()
}

/// Reads a single `PanelState` component on a panel entity.
fn panel_state(
    store: &ChunkStore,
    entity: &str,
    component: &'static str,
) -> Option<rerun::blueprint::components::PanelState> {
    let entity = EntityPath::from(entity);
    store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::blueprint::components::PanelState>(component.into())
                .flat_map(|s| s.to_vec())
                .collect::<Vec<_>>()
        })
        .next()
}

/// A UUID's bytes as rerun writes the UUID in an entity path.
fn uuid_text(bytes: [u8; 16]) -> String {
    use std::fmt::Write as _;
    let hex = bytes.iter().fold(String::new(), |mut hex, b| {
        write!(hex, "{b:02x}").expect("writing to a string cannot fail");
        hex
    });
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

fn read_container(store: &ChunkStore, e: &EntityPath) -> Container {
    use rerun::blueprint::components::{ColumnShare, ContainerKind};

    let kinds: Vec<ContainerKind> = store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == e)
        .flat_map(|chunk| {
            chunk
                .iter_component::<ContainerKind>("ContainerBlueprint:container_kind".into())
                .flat_map(|kinds| kinds.to_vec())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(kinds.len(), 1, "{e}: {kinds:?}");
    let mut names = strings(store, e, "ContainerBlueprint:display_name");
    assert!(names.len() <= 1, "{e}: {names:?}");
    let col_shares: Vec<f32> = store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == e)
        .flat_map(|chunk| {
            chunk
                .iter_component::<ColumnShare>("ContainerBlueprint:col_shares".into())
                .flat_map(|shares| shares.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|share| share.0.0)
        .collect();
    Container {
        entity: e.to_string(),
        kind: format!("{:?}", kinds[0]),
        name: names.pop(),
        contents: strings(store, e, "ContainerBlueprint:contents"),
        col_shares,
    }
}

pub fn read_blueprint(path: &Path) -> Layout {
    use rerun::blueprint::components::RootContainer;
    use rerun::external::re_log_encoding::Decoder;
    use rerun::external::re_log_msg::LogMsg;

    let open = || File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let commands: Vec<_> = Decoder::decode_eager(std::io::BufReader::new(open()))
        .expect("the file is a readable recording")
        .filter_map(|msg| match msg.expect("a readable message") {
            LogMsg::BlueprintActivationCommand(command) => Some(command),
            _ => None,
        })
        .collect();
    assert_eq!(commands.len(), 1, "one activation command: {commands:?}");
    let command = &commands[0];

    let stores = ChunkStore::from_rrd_reader(&ChunkStoreConfig::DEFAULT, &mut open())
        .expect("the file is a readable recording");
    let (id, store) = stores
        .into_iter()
        .find(|(id, _)| *id == command.blueprint_id)
        .expect("the file holds the store its command names");
    assert_eq!(id.kind(), StoreKind::Blueprint);

    let entities: Vec<EntityPath> = store.all_entities_sorted().into_iter().collect();
    let under = |root: &'static str| {
        entities
            .iter()
            .filter(move |e| e.len() == 2 && e.to_string().starts_with(&format!("/{root}/")))
    };
    let views = under("view")
        .map(|e| {
            let (line_grid_visible, line_grid_plane) = line_grid_3d(&store, e);
            View {
                entity: e.to_string(),
                title: one_string(&store, e, "ViewBlueprint:display_name"),
                origin: one_string(&store, e, "ViewBlueprint:space_origin"),
                class: one_string(&store, e, "ViewBlueprint:class_identifier"),
                contents: strings(
                    &store,
                    &e.join(&EntityPath::from("ViewContents")),
                    "ViewContents:query",
                ),
                time_ranges: time_ranges(&store, e),
                time_axis_link: time_axis_link(&store, e),
                plot_legend: plot_legend(&store, e),
                visual_bounds: visual_bounds(&store, e),
                line_grid_visible,
                line_grid_plane,
                tracking_entity: tracking_entity(&store, e),
                visible_time_ranges: visible_time_ranges(&store, e),
            }
        })
        .collect();
    let containers = under("container")
        .map(|e| read_container(&store, e))
        .collect();
    let viewport = EntityPath::from("/viewport");
    let roots: Vec<String> = store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == viewport)
        .flat_map(|chunk| {
            chunk
                .iter_component::<RootContainer>("ViewportBlueprint:root_container".into())
                .flat_map(|roots| roots.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|root| format!("/container/{}", uuid_text(root.0.bytes)))
        .collect();
    assert_eq!(roots.len(), 1, "one root container: {roots:?}");
    let mut timelines = strings(
        &store,
        &EntityPath::from("/time_panel"),
        "TimePanelBlueprint:timeline",
    );
    assert!(timelines.len() <= 1, "{timelines:?}");

    let blueprint_panel = panel_state(&store, "/blueprint_panel", "PanelBlueprint:state");
    let selection_panel = panel_state(&store, "/selection_panel", "PanelBlueprint:state");
    let time_panel_state = panel_state(&store, "/time_panel", "TimePanelBlueprint:state");

    Layout {
        application_id: id.application_id().to_string(),
        make_active: command.make_active,
        make_default: command.make_default,
        views,
        containers,
        root: roots[0].clone(),
        timeline: timelines.pop(),
        blueprint_panel,
        selection_panel,
        time_panel_state,
    }
}

impl Layout {
    pub fn container(&self, entity: &str) -> &Container {
        self.containers
            .iter()
            .find(|c| c.entity == entity)
            .unwrap_or_else(|| panic!("no container {entity}: {self:#?}"))
    }

    pub fn root(&self) -> &Container {
        self.container(&self.root)
    }

    pub fn view(&self, entity: &str) -> &View {
        self.views
            .iter()
            .find(|v| v.entity == entity)
            .unwrap_or_else(|| panic!("no view {entity}: {self:#?}"))
    }

    pub fn titled(&self, title: &str) -> Vec<&View> {
        self.views.iter().filter(|v| v.title == title).collect()
    }
}

/// The `.rrd` files in a run's directory.
pub fn trial_files(run_dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(run_dir)
        .unwrap_or_else(|e| panic!("{}: {e}", run_dir.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rrd"))
        .collect();
    files.sort();
    files
}

/// The view origin of every entity under `/metrics/` in the run's files, as
/// text: where a time-series view must be rooted to show it. A trial logs at
/// `<origin>/<label>/<trial>`, so its origin is its grandparent; a band logs
/// at `<origin>/<label>/band/<line>`, so its origin is one level further up.
pub fn metric_parents(run_dir: &Path) -> Vec<(EntityPath, String)> {
    let files = trial_files(run_dir);
    assert!(
        !files.is_empty(),
        "{} holds no trial file",
        run_dir.display()
    );
    files
        .iter()
        .flat_map(|file| {
            read(file)
                .store
                .all_entities_sorted()
                .into_iter()
                .filter(|e| e.to_string().starts_with("/metrics/"))
                .map(|e| {
                    let mut parent = e.parent().expect("a metric has a parent");
                    if parent
                        .last()
                        .is_some_and(|part| part.unescaped_str() == "band")
                    {
                        parent = parent.parent().expect("a band has a label parent");
                    }
                    // Strip `<label>` to reach `/metrics/<metric>[/<phase>]/<env>`.
                    let origin = parent
                        .parent()
                        .expect("a metric label sits below its environment origin");
                    (e, origin.to_string())
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Rules 1 and 2, the blueprint held to the data: every metric entity of
/// the run's files is under exactly one view, a metric view rooted at its
/// origin or a fan view that lists it, and every view (time-series, 2-D
/// frames, or Markdown summary) shows something logged in `run_dir`.
pub fn assert_views_match_data(layout: &Layout, run_dir: &Path) {
    assert_views_match_data_inner(layout, run_dir, true);
}

/// Cross-label variant of [`assert_views_match_data`]: verifies every metric
/// entity in `run_dir` sits under exactly one `TimeSeries` view of `layout`
/// and every `TimeSeries` view matches data in `run_dir`, skipping
/// label-scoped `2D` frame and `TextDocument` summary views.
pub fn assert_metric_views_match_data(layout: &Layout, run_dir: &Path) {
    assert_views_match_data_inner(layout, run_dir, false);
}

fn assert_views_match_data_inner(layout: &Layout, run_dir: &Path, check_label_scoped: bool) {
    let parents = metric_parents(run_dir);
    let has_series_views = layout.views.iter().any(|v| v.class == "TimeSeries");
    if has_series_views {
        assert!(!parents.is_empty(), "the run recorded no metric");
    }
    let whole = |view: &View| view.contents == ["$origin/**"];
    for (entity, parent) in &parents {
        let rooted = layout
            .views
            .iter()
            .filter(|v| v.class == "TimeSeries" && whole(v) && v.origin == *parent)
            .count();
        let listed = layout
            .views
            .iter()
            .filter(|v| v.class == "TimeSeries" && v.contents.contains(&format!("+ {entity}")))
            .count();
        assert_eq!(
            rooted + listed,
            1,
            "{entity} has {rooted} metric views and {listed} fan views: {layout:#?}"
        );
    }
    for view in &layout.views {
        if view.class == "2D" {
            if check_label_scoped {
                assert_frame_view(view, run_dir);
            }
            continue;
        }
        if view.class == "3D" {
            assert_eq!(
                view.visual_bounds, None,
                "3-D view must not carry VisualBounds2D: {view:?}"
            );
            if check_label_scoped {
                assert_frame_view(view, run_dir);
            }
            continue;
        }
        if view.class == "TextDocument" {
            if check_label_scoped {
                assert_summary_view(view, run_dir);
            }
            continue;
        }
        assert_eq!(view.class, "TimeSeries", "{view:?}");
        // The whole run, with independent axes (`LinkToGlobal` is omitted at
        // rerun 0.43.2 because it overrides per-view `view_range` and clips
        // >2,000-step runs), and a consistently pinned bottom-right legend.
        assert_eq!(
            view.time_ranges,
            [rerun::external::re_types_core::encodings::TimeRange::EVERYTHING],
            "{view:?}"
        );
        assert_ne!(
            view.time_axis_link,
            Some(rerun::blueprint::components::LinkAxis::LinkToGlobal),
            "LinkToGlobal overrides view_range at rerun 0.43.2: {view:?}"
        );
        assert_eq!(
            view.plot_legend,
            Some((
                Some(rerun::blueprint::components::Corner2D::RightBottom),
                Some(true),
            )),
            "TimeSeries view must pin PlotLegend to RightBottom: {view:?}"
        );
        if whole(view) {
            // Everything below the origin: the trials are its children, so
            // the origin alone would show nothing.
            assert!(
                parents.iter().any(|(_, parent)| *parent == view.origin),
                "the view {:?} at {} shows nothing",
                view.title,
                view.origin
            );
        } else {
            // A fan view lists its members; each is logged.
            assert!(!view.contents.is_empty(), "{view:?}");
            for listed in &view.contents {
                let entity = listed.strip_prefix("+ ").expect("an included entity");
                assert!(
                    parents.iter().any(|(e, _)| e.to_string() == entity),
                    "the fan view {:?} lists {entity}, which no file holds",
                    view.title
                );
            }
        }
    }
}

/// A run's summary view held to the data: rooted at `/summary/<label>` with
/// `$origin/**`, no time range, and backed by a static Markdown
/// `TextDocument` in `run_dir`.
fn assert_summary_view(view: &View, run_dir: &Path) {
    assert!(view.origin.starts_with("/summary/"), "{view:?}");
    assert_eq!(view.contents, ["$origin/**"], "{view:?}");
    assert!(
        view.time_ranges.is_empty(),
        "a summary view carries no time range: {view:?}"
    );
    let expected_entity = path(&view.origin);
    let text_comp = rerun::TextDocument::descriptor_text().component;
    let media_comp = rerun::TextDocument::descriptor_media_type().component;
    let found = trial_files(run_dir).iter().any(|file| {
        let rec = read(file);
        rec.store.iter_physical_chunks().any(|chunk| {
            chunk.is_static()
                && *chunk.entity_path() == expected_entity
                && chunk
                    .iter_slices::<String>(text_comp)
                    .flatten()
                    .next()
                    .is_some()
                && chunk
                    .iter_slices::<String>(media_comp)
                    .flatten()
                    .any(|m| m.as_str() == "text/markdown")
        })
    });
    assert!(
        found,
        "the summary view {:?} at {} has no static Markdown TextDocument in {}",
        view.title,
        view.origin,
        run_dir.display()
    );
}

/// A trial's frame view held to the data: rooted at a frame root
/// (`/env/<env>/<label>/<trial>`) that some trial file draws below, showing
/// all of it.
fn assert_frame_view(view: &View, run_dir: &Path) {
    assert!(view.origin.starts_with("/env/"), "{view:?}");
    assert_eq!(view.contents, ["$origin/**"], "{view:?}");
    let below = format!("{}/", view.origin);
    let drawn = trial_files(run_dir)
        .iter()
        .any(|file| read(file).entities().iter().any(|e| e.starts_with(&below)));
    assert!(
        drawn,
        "the frame view {:?} at {} shows nothing",
        view.title, view.origin
    );
    assert!(
        view.time_ranges.is_empty(),
        "a frame view shows the cursor's frame: {view:?}"
    );
}

/// The x and y ranges a 2-D view is given (`<view>/VisualBounds2D`), if
/// any.
fn visual_bounds(store: &ChunkStore, view: &EntityPath) -> Option<([f64; 2], [f64; 2])> {
    let entity = view.join(&EntityPath::from("VisualBounds2D"));
    store
        .iter_physical_chunks()
        .filter(|chunk| *chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::blueprint::components::VisualBounds2D>(
                    "VisualBounds2D:range".into(),
                )
                .flat_map(|ranges| ranges.to_vec())
                .collect::<Vec<_>>()
        })
        .map(|bounds| (bounds.0.x_range.0, bounds.0.y_range.0))
        .next()
}

// ── Frame rows, read back ────────────────────────────────────────────────────

/// The times of an entity's rows on `timeline`, in order.
pub fn row_times(rec: &Recorded, entity: &EntityPath, timeline: &str) -> Vec<i64> {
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
pub fn positions(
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

/// Every string an entity holds under a component.
pub fn frame_strings(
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

/// An entity's line strips per row, on `frame`.
pub fn strips(rec: &Recorded, entity: &EntityPath) -> Vec<(i64, Vec<Vec<[f32; 2]>>)> {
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

/// Every `f32` value an entity holds under a component (e.g. `DrawOrder`,
/// `SeriesLines:widths`).
pub fn f32_values(
    rec: &Recorded,
    entity: &EntityPath,
    component: rerun::ComponentIdentifier,
) -> Vec<f32> {
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<f32>(component)
                .flat_map(<[f32]>::to_vec)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Every `Radius` component an entity holds (distinguishing UI points vs
/// scene units via `Radius::ui_points`).
pub fn radii(
    rec: &Recorded,
    entity: &EntityPath,
    component: rerun::ComponentIdentifier,
) -> Vec<rerun::components::Radius> {
    rec.store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_component::<rerun::components::Radius>(component)
                .flat_map(|r| r.to_vec())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// All static batches an entity holds for a typed Rerun component (ordered by
/// monotonic `RowId` so `.last()` is deterministically the active static
/// value), paired with how many non-static (temporal) chunks exist for it.
pub fn static_components<C: rerun::Component>(
    rec: &Recorded,
    entity: &EntityPath,
    component: rerun::ComponentIdentifier,
) -> (Vec<Vec<C>>, usize) {
    let mut static_chunks = Vec::new();
    let mut temporal_chunks = 0;
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity {
            continue;
        }
        let rows: Vec<Vec<C>> = chunk
            .iter_component::<C>(component)
            .map(|vals| vals.to_vec())
            .collect();
        if rows.is_empty() {
            continue;
        }
        if chunk.is_static() {
            static_chunks.push((chunk.row_id_range(), rows));
        } else {
            temporal_chunks += 1;
        }
    }
    static_chunks.sort_by_key(|(range, _)| *range);
    let static_batches = static_chunks
        .into_iter()
        .flat_map(|(_, rows)| rows)
        .collect();
    (static_batches, temporal_chunks)
}

/// An entity's temporal `Transform3D` translations on `frame`, sorted by time.
///
/// Uses `Chunk::iter_component_indices` so sparse chunks containing interleaved
/// `Clear::flat()` or other archetypes keep exact frame timestamps.
pub fn transform_translations(rec: &Recorded, entity: &EntityPath) -> Vec<(i64, [f32; 3])> {
    let frame = TimelineName::try_new("frame").expect("a timeline name");
    let component = rerun::Transform3D::descriptor_translation().component;
    let mut rows = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity || chunk.is_static() {
            continue;
        }
        for ((time, _row_id), vals) in chunk
            .iter_component_indices(frame, component)
            .zip(chunk.iter_component::<rerun::components::Translation3D>(component))
        {
            for t in vals.iter() {
                rows.push((time.as_i64(), [t.x(), t.y(), t.z()]));
            }
        }
    }
    rows.sort_by_key(|row| row.0);
    rows
}

/// An entity's temporal `Transform3D` translation batches (including empty
/// `Transform3D::clear_fields()` batches) on `frame`, sorted by time.
pub fn transform_translation_batches(
    rec: &Recorded,
    entity: &EntityPath,
) -> Vec<(i64, Vec<[f32; 3]>)> {
    let frame = TimelineName::try_new("frame").expect("a timeline name");
    let component = rerun::Transform3D::descriptor_translation().component;
    let mut rows = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity || chunk.is_static() {
            continue;
        }
        for ((time, _row_id), vals) in chunk
            .iter_component_indices(frame, component)
            .zip(chunk.iter_component::<rerun::components::Translation3D>(component))
        {
            rows.push((
                time.as_i64(),
                vals.iter().map(|t| [t.x(), t.y(), t.z()]).collect(),
            ));
        }
    }
    rows.sort_by_key(|row| row.0);
    rows
}

/// An entity's temporal `Transform3D` quaternions on `frame`, in Rerun's
/// scalar-last `[x, y, z, w]` wire order, sorted by time.
///
/// Uses `Chunk::iter_component_indices` so sparse chunks containing interleaved
/// `Clear::flat()` or other archetypes keep exact frame timestamps.
pub fn transform_quaternions(rec: &Recorded, entity: &EntityPath) -> Vec<(i64, [f32; 4])> {
    let frame = TimelineName::try_new("frame").expect("a timeline name");
    let component = rerun::Transform3D::descriptor_quaternion().component;
    let mut rows = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity || chunk.is_static() {
            continue;
        }
        for ((time, _row_id), vals) in chunk
            .iter_component_indices(frame, component)
            .zip(chunk.iter_component::<rerun::components::RotationQuat>(component))
        {
            for q in vals.iter() {
                rows.push((time.as_i64(), q.0.xyzw()));
            }
        }
    }
    rows.sort_by_key(|row| row.0);
    rows
}

/// One temporal `Points3D` row read back from `timeline`.
#[derive(Debug, Clone)]
pub struct Points3DRow {
    pub time: i64,
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 4]>,
    pub radii: Vec<rerun::components::Radius>,
}

/// Reads all temporal `Points3D` rows for `entity` on `timeline`, sorted by time.
pub fn points3d_rows(rec: &Recorded, entity: &EntityPath, timeline: &str) -> Vec<Points3DRow> {
    let tl = TimelineName::try_new(timeline).expect("a timeline name");
    let pos_comp = rerun::Points3D::descriptor_positions().component;
    let col_comp = rerun::Points3D::descriptor_colors().component;
    let rad_comp = rerun::Points3D::descriptor_radii().component;

    let mut by_time: std::collections::BTreeMap<i64, Points3DRow> =
        std::collections::BTreeMap::new();
    for chunk in rec.store.iter_physical_chunks() {
        if chunk.entity_path() != entity || chunk.is_static() {
            continue;
        }
        for ((time, _), vals) in chunk
            .iter_component_indices(tl, pos_comp)
            .zip(chunk.iter_component::<rerun::components::Position3D>(pos_comp))
        {
            let entry = by_time.entry(time.as_i64()).or_insert_with(|| Points3DRow {
                time: time.as_i64(),
                positions: Vec::new(),
                colors: Vec::new(),
                radii: Vec::new(),
            });
            entry.positions = vals.iter().map(|p| [p.x(), p.y(), p.z()]).collect();
        }
        for ((time, _), vals) in chunk
            .iter_component_indices(tl, col_comp)
            .zip(chunk.iter_component::<rerun::components::Color>(col_comp))
        {
            let entry = by_time.entry(time.as_i64()).or_insert_with(|| Points3DRow {
                time: time.as_i64(),
                positions: Vec::new(),
                colors: Vec::new(),
                radii: Vec::new(),
            });
            entry.colors = vals.iter().map(|c| c.to_array()).collect();
        }
        for ((time, _), vals) in chunk
            .iter_component_indices(tl, rad_comp)
            .zip(chunk.iter_component::<rerun::components::Radius>(rad_comp))
        {
            let entry = by_time.entry(time.as_i64()).or_insert_with(|| Points3DRow {
                time: time.as_i64(),
                positions: Vec::new(),
                colors: Vec::new(),
                radii: Vec::new(),
            });
            entry.radii = vals.to_vec();
        }
    }
    by_time.into_values().collect()
}

/// Decoded static `Mesh3D` components at an entity (latest static row in `ChunkStore`).
#[derive(Debug, Clone)]
pub struct StaticMesh3DData {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 4]>,
    pub temporal_chunks: usize,
}

/// Reads the static `Mesh3D` components for `entity` from `ChunkStore`.
pub fn static_mesh3d(rec: &Recorded, entity: &EntityPath) -> Option<StaticMesh3DData> {
    let (verts, temporal_chunks) = static_components::<rerun::components::Position3D>(
        rec,
        entity,
        rerun::Mesh3D::descriptor_vertex_positions().component,
    );
    let last_verts = verts.last()?;
    let (tris, _) = static_components::<rerun::components::TriangleIndices>(
        rec,
        entity,
        rerun::Mesh3D::descriptor_triangle_indices().component,
    );
    let (norms, _) = static_components::<rerun::components::Vector3D>(
        rec,
        entity,
        rerun::Mesh3D::descriptor_vertex_normals().component,
    );
    let (cols, _) = static_components::<rerun::components::Color>(
        rec,
        entity,
        rerun::Mesh3D::descriptor_vertex_colors().component,
    );
    Some(StaticMesh3DData {
        vertices: last_verts.iter().map(|v| [v.x(), v.y(), v.z()]).collect(),
        triangles: tris
            .last()
            .map(|t| t.iter().map(|idx| idx.0.0).collect())
            .unwrap_or_default(),
        normals: norms
            .last()
            .map(|ns| ns.iter().map(|n| [n.x(), n.y(), n.z()]).collect())
            .unwrap_or_default(),
        colors: cols
            .last()
            .map(|cs| cs.iter().map(|c| c.to_array()).collect())
            .unwrap_or_default(),
        temporal_chunks,
    })
}

/// Counts raw static `Mesh3D:vertex_positions` **rows** written on the `.rrd`
/// wire stream for `entity`, bypassing both `ChunkStore::insert_chunk`'s
/// static-chunk overwrite and `ChunkBatcher`'s multi-row static batching.
pub fn static_mesh3d_wire_rows(path: &Path, entity: &EntityPath) -> usize {
    use rerun::external::re_log_encoding::Decoder;
    use rerun::external::re_log_msg::LogMsg;

    let file = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let comp = rerun::Mesh3D::descriptor_vertex_positions().component;
    let mut rows = 0usize;
    for msg in Decoder::decode_eager(std::io::BufReader::new(file)).expect("readable .rrd stream") {
        if let LogMsg::ArrowMsg(_, arrow_msg) = msg.expect("readable log msg") {
            let chunk = rerun::log::Chunk::from_arrow_msg(&arrow_msg).expect("valid chunk");
            if chunk.is_static() && chunk.entity_path() == entity {
                rows += chunk
                    .iter_component::<rerun::components::Position3D>(comp)
                    .count();
            }
        }
    }
    rows
}
