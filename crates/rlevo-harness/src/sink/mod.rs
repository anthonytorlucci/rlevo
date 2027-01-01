//! Streaming event sinks for suite runs.
//!
//! The central abstraction is the [`RunSink`] trait. Implementations receive
//! lifecycle callbacks as a suite progresses and are free to emit, display, or
//! buffer events however they choose. Metric *computation* is not their
//! responsibility — that belongs to `metrics`.
//!
//! Built-in implementations live in the sub-modules:
//!
//! - `logging` — a simple tracing-backed sink (always available)
//! - `json` — serialises summaries to JSON files (requires the `json` feature)
//!
//! When a run must drive several sinks simultaneously, wrap them in a
//! [`MultiSink`].

pub mod logging;

#[cfg(feature = "json")]
pub mod json;

use std::collections::BTreeMap;

use rlevo_core::render::Scene;

use crate::metrics::Metric;
use crate::suite::{SuiteInfo, TrialInfo};
use crate::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};

/// Where in a trial a set of metrics was read.
///
/// The harness reads the agent's or probe's `emit_metrics` at each of these
/// and hands the values to [`RunSink::on_metrics`]. A read describes the
/// trial so far and changes nothing (ADR 0097), so a sink may keep every read
/// as a time series or only the latest.
///
/// `#[non_exhaustive]`: a later kind of boundary is not a breaking change, so
/// a `match` needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Boundary {
    /// A training episode of an episodic trial ended.
    TrainingEpisode {
        /// Zero-based index of the episode among the trial's training
        /// episodes.
        index: usize,
        /// Environment steps the trial has taken so far, training and
        /// evaluation together, this episode's included.
        step: u64,
    },
    /// An evaluation episode of an episodic trial ended.
    EvaluationEpisode {
        /// Zero-based index of the episode among the trial's evaluation
        /// episodes.
        index: usize,
        /// Environment steps the trial has taken so far, training and
        /// evaluation together, this episode's included.
        step: u64,
    },
    /// A generation of a generation trial ended.
    Generation {
        /// Generations run so far, this one included: 1 after the first. The
        /// same count as the report's `generations` scalar and an
        /// `EvolutionaryLoop`'s `ea/generation`.
        generation: usize,
    },
}

/// One step of a sampled episode, as [`RunSink::on_frame`] receives it.
///
/// An episodic trial whose suite asks for frames
/// ([`Suite::with_scene`](crate::suite::Suite::with_scene)) delivers one
/// `Frame` after the `reset` of each sampled episode and one after each of
/// its steps. Every frame carries the step's reward and reward components;
/// the [`scene`](Self::scene) is drawn only on the frame after `reset` and
/// on every `stride`-th step after it
/// ([`FrameSampling`](crate::suite::FrameSampling)), since drawing costs
/// more than a number.
///
/// The frame after an episode's last step and the frame after the next
/// episode's `reset` have the same [`step`](Self::step): no step is taken
/// between them.
///
/// `#[non_exhaustive]`: built by the harness, or by [`Frame::new`] in a
/// sink's own tests, so a later field is not a breaking change.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Frame<'a> {
    /// The phase the episode belongs to.
    pub phase: Phase,
    /// Zero-based index of the episode among the trial's episodes of this
    /// phase, as [`EpisodeSummary::episode_idx`] counts them.
    pub episode: usize,
    /// Steps taken in this episode: 0 for the frame after `reset`.
    pub episode_step: usize,
    /// Environment steps the trial has taken so far, training and evaluation
    /// together, this one included: the `step` of [`Boundary`]'s episodes.
    pub step: u64,
    /// The step's reward, or `None` for the frame after `reset`.
    pub reward: Option<f64>,
    /// The step's named reward components, from its snapshot's
    /// [`SnapshotMetadata`](rlevo_core::environment::SnapshotMetadata);
    /// empty after `reset` and when the environment names none.
    pub components: &'a BTreeMap<&'static str, f32>,
    /// The environment drawn as it is after this step, on the frames the
    /// stride selects; `None` on the others.
    pub scene: Option<&'a Scene>,
}

impl<'a> Frame<'a> {
    /// A frame as the harness builds it; public so a sink's own tests can
    /// build one.
    #[must_use]
    pub const fn new(
        phase: Phase,
        episode: usize,
        episode_step: usize,
        step: u64,
        reward: Option<f64>,
        components: &'a BTreeMap<&'static str, f32>,
        scene: Option<&'a Scene>,
    ) -> Self {
        Self {
            phase,
            episode,
            episode_step,
            step,
            reward,
            components,
            scene,
        }
    }
}

/// Event sink called by the `Evaluator` throughout a suite run.
///
/// Implementors are notified at each lifecycle boundary — suite start/end,
/// trial start/end, each episode, and each point where the trial's metrics
/// are read — and may emit, log, or buffer the data however they need.
/// Implementors must be [`Send`] so they can be driven from the evaluator's
/// execution context.
///
/// For running multiple sinks in parallel, see [`MultiSink`].
pub trait RunSink: Send {
    /// Called once before any trials begin, with metadata about the suite.
    fn on_suite_start(&mut self, suite: &SuiteInfo);

    /// Called at the start of each (env, seed) trial.
    fn on_trial_start(&mut self, trial: &TrialInfo);

    /// Called after each episode of an episodic trial, training and
    /// evaluation alike; [`EpisodeSummary::phase`] says which. A generation
    /// trial plays no episodes and never calls it.
    ///
    /// Named `on_episode_end` before 0.7.0, when it saw evaluation episodes
    /// only. A sink that wants the old behaviour returns early unless the
    /// phase is [`Phase::Evaluation`].
    fn on_episode(&mut self, trial: &TrialInfo, ep: &EpisodeSummary);

    /// Called with the trial's metrics each time the harness reads them: after
    /// every episode of an episodic trial (the agent's
    /// [`emit_metrics`](rlevo_core::agent::Agent::emit_metrics)), and after
    /// every generation of a generation trial (the probe's). `at` says which
    /// boundary, and carries the index and, for episodes, the step count a
    /// time series is plotted against.
    ///
    /// For an episode, it follows that episode's
    /// [`on_episode`](Self::on_episode). It is called even when `metrics` is
    /// empty, and never when [`wants_metrics`](Self::wants_metrics) is
    /// `false`. The default does nothing.
    fn on_metrics(&mut self, trial: &TrialInfo, at: Boundary, metrics: &[Metric]) {
        let _ = (trial, at, metrics);
    }

    /// Whether this sink uses [`on_metrics`](Self::on_metrics). The harness
    /// asks once as each trial starts; when it is `false`, the trial neither
    /// reads its agent's or probe's metrics at each boundary nor calls
    /// `on_metrics`, which saves a read and a lock per episode. Defaults to
    /// `true`; a sink that leaves `on_metrics` at its default returns `false`.
    fn wants_metrics(&self) -> bool {
        true
    }

    /// Called with each [`Frame`] of a sampled episode: after its `reset`
    /// and after each of its steps, in order. Only an episodic trial whose
    /// suite asks for frames
    /// ([`Suite::with_scene`](crate::suite::Suite::with_scene)) has any,
    /// and it is never called when [`wants_frames`](Self::wants_frames) is
    /// `false`. The default does nothing.
    fn on_frame(&mut self, trial: &TrialInfo, frame: &Frame<'_>) {
        let _ = (trial, frame);
    }

    /// Whether this sink uses [`on_frame`](Self::on_frame) or
    /// [`on_scene`](Self::on_scene). The harness asks once as each trial
    /// starts; when it is `false`, episodic trials draw no scene and call no
    /// `on_frame`, and generation trials draw no scene and call no `on_scene`
    /// (incurring zero device-to-host transfer). Defaults to `false`, since
    /// drawing a scene costs more than reading a scalar metric, so a sink
    /// that wants spatial frames or scenes says so.
    fn wants_frames(&self) -> bool {
        false
    }

    /// Called with a trial's drawn [`Scene`] at a lifecycle boundary `at`
    /// (for example [`Boundary::Generation`] in a
    /// [`GenerationTrial`](crate::evaluator::GenerationTrial) given a
    /// scene via
    /// [`GenerationTrial::with_scene`](crate::evaluator::GenerationTrial::with_scene)).
    ///
    /// Never called when [`wants_frames`](Self::wants_frames) is `false`.
    /// Episodic trials deliver per-step frames through
    /// [`on_frame`](Self::on_frame) instead. The default does nothing.
    fn on_scene(&mut self, trial: &TrialInfo, at: Boundary, scene: &Scene) {
        let _ = (trial, at, scene);
    }

    /// Called when a trial finishes, with its full accumulated summary.
    fn on_trial_end(&mut self, trial: &TrialInfo, summary: &TrialSummary);

    /// Called once after all trials complete, with the aggregate suite summary.
    fn on_suite_end(&mut self, summary: &SuiteSummary);
}

/// Fans a single stream of sink events out to multiple sinks in
/// insertion order. Used when an execution must drive both a progress
/// sink (e.g. `LoggingSink`) and an external sink (e.g. `RerunSink`)
/// from the same suite run.
pub struct MultiSink {
    sinks: Vec<Box<dyn RunSink>>,
}

impl std::fmt::Debug for MultiSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiSink")
            .field("len", &self.sinks.len())
            .finish()
    }
}

impl MultiSink {
    /// Creates a `MultiSink` that forwards events to `sinks` in order.
    #[must_use]
    pub fn new(sinks: Vec<Box<dyn RunSink>>) -> Self {
        Self { sinks }
    }
}

impl RunSink for MultiSink {
    fn on_suite_start(&mut self, suite: &SuiteInfo) {
        for r in &mut self.sinks {
            r.on_suite_start(suite);
        }
    }
    fn on_trial_start(&mut self, trial: &TrialInfo) {
        for r in &mut self.sinks {
            r.on_trial_start(trial);
        }
    }
    fn on_episode(&mut self, trial: &TrialInfo, ep: &EpisodeSummary) {
        for r in &mut self.sinks {
            r.on_episode(trial, ep);
        }
    }
    /// Forwards to the sinks that [want metrics](RunSink::wants_metrics).
    fn on_metrics(&mut self, trial: &TrialInfo, at: Boundary, metrics: &[Metric]) {
        for r in &mut self.sinks {
            if r.wants_metrics() {
                r.on_metrics(trial, at, metrics);
            }
        }
    }
    /// `true` when any sink wants them.
    fn wants_metrics(&self) -> bool {
        self.sinks.iter().any(|r| r.wants_metrics())
    }
    /// Forwards to the sinks that [want frames](RunSink::wants_frames).
    fn on_frame(&mut self, trial: &TrialInfo, frame: &Frame<'_>) {
        for r in &mut self.sinks {
            if r.wants_frames() {
                r.on_frame(trial, frame);
            }
        }
    }
    /// `true` when any sink wants them.
    fn wants_frames(&self) -> bool {
        self.sinks.iter().any(|r| r.wants_frames())
    }
    /// Forwards to the sinks that [want frames](RunSink::wants_frames).
    fn on_scene(&mut self, trial: &TrialInfo, at: Boundary, scene: &Scene) {
        for r in &mut self.sinks {
            if r.wants_frames() {
                r.on_scene(trial, at, scene);
            }
        }
    }
    fn on_trial_end(&mut self, trial: &TrialInfo, summary: &TrialSummary) {
        for r in &mut self.sinks {
            r.on_trial_end(trial, summary);
        }
    }
    fn on_suite_end(&mut self, summary: &SuiteSummary) {
        for r in &mut self.sinks {
            r.on_suite_end(summary);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::{MultiSink, RunSink};
    use crate::suite::{SuiteInfo, TrialInfo, TrialKey};
    use crate::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};
    use rlevo_core::environment::EpisodeStatus;

    #[derive(Debug, Clone)]
    enum Tag {
        SuiteStart(String),
        TrialStart(String),
        EpisodeEnd(String),
        TrialEnd(String),
        SuiteEnd(String),
    }

    struct TaggingSink {
        name: String,
        log: Arc<Mutex<Vec<Tag>>>,
    }

    impl RunSink for TaggingSink {
        fn on_suite_start(&mut self, suite: &SuiteInfo) {
            self.log
                .lock()
                .unwrap()
                .push(Tag::SuiteStart(format!("{}:{}", self.name, suite.name)));
        }
        fn on_trial_start(&mut self, trial: &TrialInfo) {
            self.log
                .lock()
                .unwrap()
                .push(Tag::TrialStart(format!("{}:{}", self.name, trial.env_id)));
        }
        fn on_episode(&mut self, _trial: &TrialInfo, _ep: &EpisodeSummary) {
            self.log
                .lock()
                .unwrap()
                .push(Tag::EpisodeEnd(self.name.clone()));
        }
        fn on_trial_end(&mut self, trial: &TrialInfo, _summary: &TrialSummary) {
            self.log
                .lock()
                .unwrap()
                .push(Tag::TrialEnd(format!("{}:{}", self.name, trial.env_id)));
        }
        fn on_suite_end(&mut self, summary: &SuiteSummary) {
            self.log.lock().unwrap().push(Tag::SuiteEnd(format!(
                "{}:{}",
                self.name, summary.suite_name
            )));
        }
    }

    /// `MultiSink` wants metrics when any sink does, and hands them only to
    /// the sinks that want them.
    #[test]
    fn multi_sink_forwards_metrics_to_the_sinks_that_want_them() {
        use super::Boundary;
        use crate::metrics::Metric;

        struct Counts {
            wants: bool,
            calls: Arc<Mutex<usize>>,
        }
        impl RunSink for Counts {
            fn on_suite_start(&mut self, _: &SuiteInfo) {}
            fn on_trial_start(&mut self, _: &TrialInfo) {}
            fn on_episode(&mut self, _: &TrialInfo, _: &EpisodeSummary) {}
            fn on_metrics(&mut self, _: &TrialInfo, _: Boundary, _: &[Metric]) {
                *self.calls.lock().unwrap() += 1;
            }
            fn wants_metrics(&self) -> bool {
                self.wants
            }
            fn on_trial_end(&mut self, _: &TrialInfo, _: &TrialSummary) {}
            fn on_suite_end(&mut self, _: &SuiteSummary) {}
        }

        let calls = |wants| {
            let n = Arc::new(Mutex::new(0));
            (
                Box::new(Counts {
                    wants,
                    calls: Arc::clone(&n),
                }) as Box<dyn RunSink>,
                n,
            )
        };
        let trial = TrialInfo::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "E".into(),
            0,
        );

        let (no, no_calls) = calls(false);
        let mut quiet = MultiSink::new(vec![no]);
        assert!(!quiet.wants_metrics());

        let (yes, yes_calls) = calls(true);
        let (no, no_calls_2) = calls(false);
        let mut mixed = MultiSink::new(vec![yes, no]);
        assert!(mixed.wants_metrics());
        mixed.on_metrics(&trial, Boundary::Generation { generation: 1 }, &[]);
        quiet.on_metrics(&trial, Boundary::Generation { generation: 1 }, &[]);

        assert_eq!(*yes_calls.lock().unwrap(), 1);
        assert_eq!(*no_calls.lock().unwrap(), 0);
        assert_eq!(*no_calls_2.lock().unwrap(), 0);
    }

    /// `MultiSink::on_scene` forwards strictly to sinks where `wants_frames()` is `true`.
    #[test]
    fn multi_sink_forwards_scenes_only_to_sinks_that_want_frames() {
        use super::Boundary;
        use rlevo_core::render::Scene;

        struct SceneCounter {
            wants: bool,
            calls: Arc<Mutex<usize>>,
        }
        impl RunSink for SceneCounter {
            fn on_suite_start(&mut self, _: &SuiteInfo) {}
            fn on_trial_start(&mut self, _: &TrialInfo) {}
            fn on_episode(&mut self, _: &TrialInfo, _: &EpisodeSummary) {}
            fn wants_frames(&self) -> bool {
                self.wants
            }
            fn on_scene(&mut self, _: &TrialInfo, _: Boundary, _: &Scene) {
                *self.calls.lock().unwrap() += 1;
            }
            fn on_trial_end(&mut self, _: &TrialInfo, _: &TrialSummary) {}
            fn on_suite_end(&mut self, _: &SuiteSummary) {}
        }

        let make = |wants| {
            let n = Arc::new(Mutex::new(0));
            (
                Box::new(SceneCounter {
                    wants,
                    calls: Arc::clone(&n),
                }) as Box<dyn RunSink>,
                n,
            )
        };
        let trial = TrialInfo::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "E".into(),
            0,
        );
        let scene = Scene::new();

        let (yes, yes_calls) = make(true);
        let (no, no_calls) = make(false);
        let mut mixed = MultiSink::new(vec![yes, no]);
        assert!(mixed.wants_frames());
        mixed.on_scene(&trial, Boundary::Generation { generation: 1 }, &scene);

        assert_eq!(*yes_calls.lock().unwrap(), 1);
        assert_eq!(*no_calls.lock().unwrap(), 0);
    }

    #[test]
    fn multi_sink_fans_out_in_insertion_order() {
        let log: Arc<Mutex<Vec<Tag>>> = Arc::new(Mutex::new(Vec::new()));
        let r1 = Box::new(TaggingSink {
            name: "a".into(),
            log: Arc::clone(&log),
        });
        let r2 = Box::new(TaggingSink {
            name: "b".into(),
            log: Arc::clone(&log),
        });
        let mut multi = MultiSink::new(vec![r1, r2]);

        let suite = SuiteInfo {
            name: "S".into(),
            env_ids: vec!["E".into()],
            num_trials_per_env: 1,
            success_threshold: None,
            run_id: "run".into(),
        };
        let trial = TrialInfo {
            key: TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            env_id: "E".into(),
            trial_seed: 0,
        };
        let ep = EpisodeSummary::new(Phase::Evaluation, 7, 1.0, 2, EpisodeStatus::Terminated);
        let summary = SuiteSummary::new("S".into(), 0);
        let tsum = TrialSummary::new(trial.key, "E".into(), 0);

        multi.on_suite_start(&suite);
        multi.on_trial_start(&trial);
        multi.on_episode(&trial, &ep);
        multi.on_trial_end(&trial, &tsum);
        multi.on_suite_end(&summary);

        let entries = log.lock().unwrap().clone();
        let names: Vec<String> = entries
            .iter()
            .map(|t| match t {
                Tag::SuiteStart(s)
                | Tag::TrialStart(s)
                | Tag::TrialEnd(s)
                | Tag::SuiteEnd(s)
                | Tag::EpisodeEnd(s) => s.clone(),
            })
            .collect();
        // Each event fans out in [a, b] order before the next event fires.
        assert_eq!(
            names,
            vec![
                "a:S", "b:S", "a:E", "b:E", "a", "b", "a:E", "b:E", "a:S", "b:S",
            ]
        );
    }
}
