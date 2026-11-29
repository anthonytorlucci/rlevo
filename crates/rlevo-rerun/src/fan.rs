//! A fan: five metrics that summarise a distribution at each point in time,
//! drawn together.
//!
//! A producer that names five metrics `<family>/whisker_lo`, `<family>/q25`,
//! `<family>/median`, `<family>/q75` and `<family>/whisker_hi` (with no
//! phase) gets one time-series view per trial with the five as one fan, in
//! one colour, the median widest. A family under `env/`, the sink's own
//! namespace for a frame's series, is never a fan. A member gets no view of its own and no
//! cross-seed band: a fan is one trial's distribution, and seeds compare on
//! their other series. `EvolutionaryLoop` reports a generation's fitness so,
//! as `ea/fitness/...`; any other producer may too.

use std::collections::BTreeSet;

use rerun::{EntityPath, EntityPathPart};

use crate::frame;

/// A fan's members, the last part of each name, in ascending order.
pub(crate) const MEMBERS: [&str; 5] = ["whisker_lo", "q25", "median", "q75", "whisker_hi"];

/// Each member's name in the legend.
const LEGEND: [&str; 5] = ["whisker", "q25", "median", "q75", "whisker"];

/// Each member's line width: whiskers thin, quartiles wider, the median the
/// widest.
const WIDTHS: [f32; 5] = [1.0, 1.5, 2.5, 1.5, 1.0];

/// The family `metric` is a member of and its place among the members, if
/// it is one: `ea/fitness/q25` is the second member of `ea/fitness`. A
/// metric with a phase is never a member.
pub(crate) fn member<'a>(metric: &'a str, phase: Option<&str>) -> Option<(&'a str, usize)> {
    if phase.is_some() {
        return None;
    }
    let (family, last) = metric.rsplit_once('/')?;
    if family.split('/').all(str::is_empty) {
        return None;
    }
    // `env/` is the sink's own namespace for a frame's series: a scene's
    // scalar part or a reward component that happens to be called `median`
    // is not a fan's member.
    if family == crate::trial::SCENE_SCALAR || family.starts_with("env/") {
        return None;
    }
    MEMBERS
        .iter()
        .position(|m| *m == last)
        .map(|place| (family, place))
}

/// How a member of trial `trial_idx`'s fan is drawn: the trial's palette
/// colour, the member's width and legend name, and the least and greatest
/// value under each pixel, as every series is.
pub(crate) fn style(place: usize, trial_idx: usize) -> rerun::SeriesLines {
    rerun::SeriesLines::new()
        .with_colors([frame::colour(trial_idx)])
        .with_widths([WIDTHS[place]])
        .with_names([LEGEND[place]])
        .with_aggregation_policy(rerun::components::AggregationPolicy::MinMax)
}

/// `/metrics/<family>`: a fan view's origin, the family's parts one level
/// each, as a metric's are.
pub(crate) fn origin(family: &str) -> EntityPath {
    let mut parts = vec![EntityPathPart::new("metrics")];
    parts.extend(
        family
            .split('/')
            .filter(|part| !part.is_empty())
            .map(EntityPathPart::new),
    );
    EntityPath::new(parts)
}

/// A trial's fan, for its view in the run's blueprint: the trial's
/// environment name and index, the family, and the members it logged, by
/// place.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct FanView {
    pub(crate) env_name: String,
    pub(crate) family: String,
    pub(crate) trial_idx: usize,
    pub(crate) members: BTreeSet<usize>,
}

/// The fans among a trial's logged metrics: one per family with at least
/// one member.
pub(crate) fn views(
    env_name: &str,
    trial_idx: usize,
    logged: &BTreeSet<(String, Option<&'static str>)>,
) -> Vec<FanView> {
    let mut fans: Vec<FanView> = Vec::new();
    for (metric, phase) in logged {
        let Some((family, place)) = member(metric, *phase) else {
            continue;
        };
        match fans.iter_mut().find(|fan| fan.family == family) {
            Some(fan) => {
                fan.members.insert(place);
            }
            None => fans.push(FanView {
                env_name: env_name.to_string(),
                family: family.to_string(),
                trial_idx,
                members: BTreeSet::from([place]),
            }),
        }
    }
    fans.sort();
    fans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_is_a_family_and_one_of_five_names() {
        assert_eq!(member("ea/fitness/q25", None), Some(("ea/fitness", 1)));
        assert_eq!(member("x/whisker_hi", None), Some(("x", 4)));
        assert_eq!(member("ea/fitness/q25", Some("train")), None, "no phase");
        assert_eq!(member("q25", None), None, "no family");
        assert_eq!(member("/q25", None), None, "an empty family");
        assert_eq!(member("ea/fitness/q90", None), None);
        assert_eq!(member("ea/best_fitness", None), None);
        assert_eq!(member("env/median", None), None, "a scene's scalar part");
        assert_eq!(
            member("env/reward_component/q25", None),
            None,
            "a reward component"
        );
    }

    #[test]
    fn a_trials_fans_are_its_families() {
        let logged: BTreeSet<(String, Option<&'static str>)> = [
            ("ea/fitness/q25", None),
            ("ea/fitness/median", None),
            ("ea/best_fitness", None),
            ("rl/return/whisker_hi", None),
            ("episode_return", Some("train")),
        ]
        .into_iter()
        .map(|(n, p)| (n.to_string(), p))
        .collect();
        let fans = views("env", 2, &logged);
        assert_eq!(
            fans.iter()
                .map(|f| (
                    f.family.as_str(),
                    f.members.iter().copied().collect::<Vec<_>>()
                ))
                .collect::<Vec<_>>(),
            [("ea/fitness", vec![1, 2]), ("rl/return", vec![4])]
        );
        assert!(fans.iter().all(|f| f.trial_idx == 2 && f.env_name == "env"));
    }

    #[test]
    fn an_origin_is_the_familys_parts() {
        assert_eq!(origin("ea/fitness").to_string(), "/metrics/ea/fitness");
    }
}
