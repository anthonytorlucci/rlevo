//! The run's blueprint: the layout the viewer opens a run's metrics in.
//!
//! A tab per environment, and in it a grid of one time-series view per
//! metric, each rooted where every trial of that environment logs the
//! metric, so the trials' seeds overlay. What is laid out ([`layout`]) is
//! kept apart from writing it ([`write()`]), so it is tested without a file.
//!
//! # Why the store is written by hand
//!
//! rerun has builders for a blueprint (`rerun::blueprint::Blueprint` and
//! its views and containers), and this module does not use them, because
//! of one setting they cannot make. A time-series view that names no range
//! for its time axis shows, once its data spans more than 2,000 ticks of a
//! sequence timeline, only the 1,000 ticks either side of the time cursor:
//! a run of 8,000 training steps opens on its last thousand, with every
//! training curve empty. The range is a property of the view, logged
//! beside it in the blueprint store, and at rerun 0.43 the builders have no
//! setter for it and no way to add to the store they write.
//!
//! So [`store`] logs the store's entities itself, as the builders do
//! inside: each view, its contents and its time axis, each container, the
//! viewport's root and the time panel. The archetypes are rerun's own
//! (`rerun::external::re_sdk_types`), so a name rerun changes is a compile
//! error here. rerun marks them unstable; they are the one part of this
//! crate that follows rerun's blueprint data model, not its builders.

use std::collections::BTreeSet;
use std::path::Path;

use rerun::external::re_log_msg::{BlueprintActivationCommand, LogMsg};
use rerun::external::re_log_types::RecordingId;
use rerun::external::re_sdk_types::blueprint::archetypes::{
    ContainerBlueprint, TimeAxis, TimePanelBlueprint, ViewBlueprint, ViewContents,
    ViewportBlueprint, VisualBounds2D,
};
use rerun::external::re_sdk_types::blueprint::components::{
    ContainerKind, IncludedContent, QueryExpression, RootContainer, TimeRange, TimelineName,
    ViewClass, VisualBounds2D as Bounds,
};
use rerun::external::re_sdk_types::components::Name;
use rerun::external::re_sdk_types::encodings::{Range1D, Range2D, Uuid};
use rerun::external::re_types_core::encodings::TimeRange as Range;
use rerun::{EntityPath, EntityPathPart, RecordingStreamBuilder};
use rlevo_core::render::Rect;

use crate::fan::{self, FanView};
use crate::frame::view_ranges;
use crate::trial::{
    FNV1A_OFFSET, FrameView, TrialKind, fnv1a_64, frame_origin, metric_label_root, metric_origin,
    rerun_app_id,
};

/// The metrics whose views come first in every environment, in order. The
/// rest follow in the set's order, which keeps `rl/` and `ea/` names
/// together.
const EPISODES: [(&str, Option<&str>); 4] = [
    ("episode_return", Some("train")),
    ("episode_return", Some("eval")),
    ("episode_length", Some("train")),
    ("episode_length", Some("eval")),
];

/// One view: its title, and the entity it is rooted at.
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
    /// A trial's frames, in the region its scene's bounds ask for, if any.
    Frames(Option<Rect>),
    /// A trial's fan: the members' entities, listed, since the trial index
    /// ends each path and a query takes only a trailing `/**`.
    Fan(Vec<EntityPath>),
}

/// One environment's grid: its name and its views, in order.
#[derive(Debug, PartialEq)]
struct EnvLayout {
    name: String,
    views: Vec<ViewSpec>,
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

/// The pairs of `names`, in the order an environment's views show them:
/// episode return then length, each training before evaluation, then the
/// rest in the set's order.
fn ordered<'a>(
    names: &'a BTreeSet<(String, Option<&'static str>)>,
) -> Vec<(&'a str, Option<&'static str>)> {
    let logged = |metric: &str, phase: Option<&str>| {
        names
            .iter()
            .any(|(name, logged)| name == metric && *logged == phase)
    };
    let mut pairs: Vec<(&str, Option<&'static str>)> = EPISODES
        .into_iter()
        .filter(|&(metric, phase)| logged(metric, phase))
        .collect();
    pairs.extend(
        names
            .iter()
            .map(|(name, phase)| (name.as_str(), *phase))
            .filter(|pair| !EPISODES.contains(pair)),
    );
    pairs
}

/// A view's title: the metric's name, and its phase when it has one.
fn title(metric: &str, phase: Option<&str>) -> String {
    match phase {
        Some(phase) => format!("{metric} ({phase})"),
        None => metric.to_string(),
    }
}

/// Every environment's grid: its trials' frame views, then its trials'
/// fans, then a view for every pair of `names` that is not a fan's member,
/// rooted at the pair's origin in that environment.
fn layout(
    label: &str,
    env_names: &[String],
    names: &BTreeSet<(String, Option<&'static str>)>,
    frames: &[FrameView],
    fans: &[FanView],
) -> Vec<EnvLayout> {
    let pairs: Vec<(&str, Option<&'static str>)> = ordered(names)
        .into_iter()
        .filter(|&(metric, phase)| fan::member(metric, phase).is_none())
        .collect();
    env_names
        .iter()
        .map(|env| {
            // A trial's frames first, in trial order, then the metrics.
            let mut drawn: Vec<&FrameView> =
                frames.iter().filter(|view| view.env_name == *env).collect();
            drawn.sort_by_key(|view| view.trial_idx);
            let frame_views = drawn.into_iter().map(|view| ViewSpec {
                title: format!("{env}, trial {}", view.trial_idx),
                origin: frame_origin(env, label, view.trial_idx),
                kind: ViewKind::Frames(view.bounds),
            });
            // A fan per family, each trial's in trial order, whatever order
            // the trials ended in.
            let mut own: Vec<&FanView> = fans.iter().filter(|fan| fan.env_name == *env).collect();
            own.sort_by(|a, b| (&a.family, a.trial_idx).cmp(&(&b.family, b.trial_idx)));
            let fan_views = own.into_iter().map(|fan| ViewSpec {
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
            });
            let series = pairs.iter().map(|&(metric, phase)| ViewSpec {
                title: title(metric, phase),
                // From the one function the trials' paths come from, so
                // free text is escaped as it is there, and omitting `label`
                // lets routed multi-label runs overlay in the same view.
                origin: metric_origin(env, metric, phase),
                kind: ViewKind::Series,
            });
            EnvLayout {
                name: env.clone(),
                views: frame_views.chain(fan_views).chain(series).collect(),
            }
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

/// The blueprint store of `layout`, as the messages that make it up: a tab
/// per environment, or, with one environment, its grid alone. See the
/// [module docs](self) for why it is written entity by entity.
fn store(
    kind: TrialKind,
    application: &str,
    label: &str,
    layout: &[EnvLayout],
) -> Result<Vec<LogMsg>, rerun::RecordingStreamError> {
    let (blueprint, messages) = RecordingStreamBuilder::new(rerun_app_id(application))
        .recording_id(RecordingId::random())
        .blueprint()
        .memory()?;
    // The viewer reads a blueprint's rows on this timeline.
    blueprint.set_time_sequence("blueprint", 0);

    let mut grids = Vec::new();
    for env in layout {
        let mut views = Vec::new();
        for view in &env.views {
            // Metric views omit `label` so two algorithms on the same task
            // share view IDs and overlay cleanly; per-trial frame and fan
            // views keep `label` and their own kind tag so titles never
            // collide.
            let view_id = match view.kind {
                ViewKind::Series => id(&["view", application, &env.name, &view.title]),
                ViewKind::Frames(_) => {
                    id(&["frame-view", application, label, &env.name, &view.title])
                }
                ViewKind::Fan(_) => id(&["fan-view", application, label, &env.name, &view.title]),
            };
            let path = format!("view/{}", hyphenated(view_id));
            let contents: Vec<QueryExpression> = match &view.kind {
                ViewKind::Fan(entities) => entities
                    .iter()
                    .map(|entity| QueryExpression(format!("+ {entity}").into()))
                    .collect(),
                _ => vec![QueryExpression("$origin/**".into())],
            };
            blueprint.log(format!("{path}/ViewContents"), &ViewContents::new(contents))?;
            let class = match view.kind {
                ViewKind::Series | ViewKind::Fan(_) => "TimeSeries",
                ViewKind::Frames(_) => "2D",
            };
            blueprint.log(
                path.clone(),
                &ViewBlueprint::new(ViewClass(class.into()))
                    .with_display_name(Name(view.title.clone().into()))
                    .with_space_origin(view.origin.to_string()),
            )?;
            match &view.kind {
                // The whole run, not the viewer's window around the cursor.
                ViewKind::Series | ViewKind::Fan(_) => blueprint.log(
                    format!("{path}/TimeAxis"),
                    &TimeAxis::new().with_view_range(TimeRange(Range::EVERYTHING)),
                )?,
                // A frame view shows the latest frame at the cursor, so it
                // needs no range; its bounds are the scene's own.
                ViewKind::Frames(Some(bounds)) => {
                    let (x_range, y_range) = view_ranges(bounds);
                    blueprint.log(
                        format!("{path}/VisualBounds2D"),
                        &VisualBounds2D::new(Bounds(Range2D {
                            x_range: Range1D(x_range),
                            y_range: Range1D(y_range),
                        })),
                    )?;
                }
                ViewKind::Frames(None) => {}
            }
            views.push(IncludedContent(format!("/{path}").into()));
        }
        let grid = id(&["grid", application, &env.name]);
        blueprint.log(
            format!("container/{}", hyphenated(grid)),
            &ContainerBlueprint::new(ContainerKind::Grid)
                .with_display_name(Name(env.name.clone().into()))
                .with_contents(views),
        )?;
        grids.push(grid);
    }

    let root = if let [only] = grids[..] {
        only
    } else {
        let tabs = id(&["tabs", application]);
        let contents = grids
            .iter()
            .map(|grid| IncludedContent(format!("/container/{}", hyphenated(*grid)).into()));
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
        "time_panel",
        &TimePanelBlueprint::new().with_timeline(TimelineName(timeline(kind).into())),
    )?;
    Ok(messages.take())
}

/// Writes the blueprint of a run of `kind` to `path`: for each of
/// `env_names`, a view of every metric in `names`. It is sent as the
/// application's default, not as the active blueprint, so a layout the
/// viewer has kept for the application stands.
#[expect(clippy::too_many_arguments, reason = "internal blueprint writer")]
pub(crate) fn write(
    path: &Path,
    kind: TrialKind,
    application: &str,
    label: &str,
    env_names: &[String],
    names: &BTreeSet<(String, Option<&'static str>)>,
    frames: &[FrameView],
    fans: &[FanView],
) -> Result<(), BlueprintError> {
    let messages = store(
        kind,
        application,
        label,
        &layout(label, env_names, names, frames, fans),
    )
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
    let stream = RecordingStreamBuilder::new(rerun_app_id(application))
        .blueprint()
        .save(path)
        .map_err(BlueprintError::Stream)?;
    stream.send_blueprint(
        messages,
        BlueprintActivationCommand {
            blueprint_id,
            make_active: false,
            make_default: true,
        },
    );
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
    fn episodes_come_first_training_before_evaluation_then_the_rest_in_set_order() {
        let set = names(&[
            ("rl/policy_loss", None),
            ("episode_length", Some("eval")),
            ("ea/best_fitness", None),
            ("episode_return", Some("eval")),
            ("episode_length", Some("train")),
            ("episode_return", Some("train")),
            ("rl/entropy", None),
        ]);
        assert_eq!(
            ordered(&set),
            [
                ("episode_return", Some("train")),
                ("episode_return", Some("eval")),
                ("episode_length", Some("train")),
                ("episode_length", Some("eval")),
                ("ea/best_fitness", None),
                ("rl/entropy", None),
                ("rl/policy_loss", None),
            ]
        );
    }

    #[test]
    fn an_episode_metric_not_logged_has_no_view() {
        let set = names(&[("episode_return", Some("eval")), ("loss", None)]);
        assert_eq!(
            ordered(&set),
            [("episode_return", Some("eval")), ("loss", None)]
        );
    }

    #[test]
    fn a_title_is_the_name_and_its_phase() {
        let set = names(&[
            ("episode_return", Some("train")),
            ("episode_return", Some("eval")),
            ("rl/policy_loss", None),
        ]);
        let envs = ["cartpole".to_string(), "env 1/b".to_string()];
        let grids = layout("my run", &envs, &set, &[], &[]);
        assert_eq!(grids.len(), 2);
        for (grid, env) in grids.iter().zip(&envs) {
            assert_eq!(&grid.name, env);
            let expected: Vec<ViewSpec> = [
                ("episode_return (train)", "episode_return", Some("train")),
                ("episode_return (eval)", "episode_return", Some("eval")),
                ("rl/policy_loss", "rl/policy_loss", None),
            ]
            .into_iter()
            .map(|(title, metric, phase)| ViewSpec {
                title: title.to_string(),
                origin: metric_origin(env, metric, phase),
                kind: ViewKind::Series,
            })
            .collect();
            assert_eq!(grid.views, expected);
        }
    }

    #[test]
    fn the_timeline_follows_the_kind() {
        assert_eq!(timeline(TrialKind::Episodic), "step");
        assert_eq!(timeline(TrialKind::Generation), "generation");
    }
}
