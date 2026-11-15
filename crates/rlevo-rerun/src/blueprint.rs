//! The run's blueprint: the layout the viewer opens a run's metrics in.
//!
//! A tab per environment, and in it a grid of one time-series view per
//! metric, each rooted where every trial of that environment logs the
//! metric, so the trials' seeds overlay. What is laid out ([`layout`]) is
//! kept apart from writing it ([`write`]), so it is tested without a file.

use std::collections::BTreeSet;
use std::path::Path;

use rerun::blueprint::{
    Blueprint, BlueprintActivation, ContainerLike, Grid, Tabs, TimePanel, TimeSeriesView,
};
use rerun::{EntityPath, RecordingStreamBuilder};

use crate::trial::{TrialKind, metric_origin};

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
}

/// One environment's grid: its name and its views, in order.
#[derive(Debug, PartialEq)]
struct EnvLayout {
    name: String,
    views: Vec<ViewSpec>,
}

/// Why a blueprint could not be written.
#[derive(Debug)]
pub(crate) enum Error {
    /// The file could not be opened, or the blueprint could not be sent.
    Stream(rerun::RecordingStreamError),
    /// What was sent could not be written to the file.
    Flush(rerun::sink::SinkFlushError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stream(error) => error.fmt(f),
            Self::Flush(error) => error.fmt(f),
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

/// Every environment's grid: a view for every pair of `names`, rooted at
/// the pair's origin in that environment.
fn layout(
    label: &str,
    env_names: &[String],
    names: &BTreeSet<(String, Option<&'static str>)>,
) -> Vec<EnvLayout> {
    let pairs = ordered(names);
    env_names
        .iter()
        .map(|env| EnvLayout {
            name: env.clone(),
            views: pairs
                .iter()
                .map(|&(metric, phase)| ViewSpec {
                    title: title(metric, phase),
                    // From the one function the trials' paths come from, so
                    // free text is escaped as it is there.
                    origin: metric_origin(label, env, metric, phase),
                })
                .collect(),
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

/// `layout` as rerun's blueprint: a tab per environment, or, with one
/// environment, its grid alone.
fn blueprint(kind: TrialKind, layout: Vec<EnvLayout>) -> Blueprint {
    let mut grids: Vec<Grid> = layout
        .into_iter()
        .map(|env| {
            let views = env.views.into_iter().map(|view| {
                TimeSeriesView::new(view.title)
                    .with_origin(view.origin)
                    .into()
            });
            Grid::new(views).with_name(env.name)
        })
        .collect();
    let root: ContainerLike = match grids.pop() {
        Some(only) if grids.is_empty() => only.into(),
        last => Tabs::new(grids.into_iter().chain(last).map(Into::into)).into(),
    };
    Blueprint::new(root).with_time_panel(TimePanel::new().with_timeline(timeline(kind)))
}

/// Writes the blueprint of a run of `kind` to `path`: for each of
/// `env_names`, a view of every metric in `names`. It is sent as the
/// application's default, not as the active blueprint, so a layout the
/// viewer has kept for the application stands.
pub(crate) fn write(
    path: &Path,
    kind: TrialKind,
    label: &str,
    env_names: &[String],
    names: &BTreeSet<(String, Option<&'static str>)>,
) -> Result<(), Error> {
    let blueprint = blueprint(kind, layout(label, env_names, names));
    let stream = RecordingStreamBuilder::new(kind.application_id())
        .blueprint()
        .save(path)
        .map_err(Error::Stream)?;
    blueprint
        .send(
            &stream,
            BlueprintActivation {
                make_active: false,
                make_default: true,
            },
        )
        .map_err(Error::Stream)?;
    stream.flush_blocking().map_err(Error::Flush)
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
        let grids = layout("my run", &envs, &set);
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
                origin: metric_origin("my run", env, metric, phase),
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
