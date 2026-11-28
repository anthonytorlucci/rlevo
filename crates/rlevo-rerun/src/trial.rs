//! One trial's recording: its file, its stream, and where its values go.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::Mutex;
use rerun::log::ChunkBatcherConfig;
use rerun::{EntityPath, EntityPathPart, RecordingStream, RecordingStreamBuilder};
use rlevo_harness::report::{EpisodeSummary, Phase};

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
    pub(crate) fn application_id(self) -> &'static str {
        match self {
            Self::Episodic => "rlevo-episodic",
            Self::Generation => "rlevo-generation",
        }
    }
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
}

/// How rows are gathered into chunks before they are written.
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
const BATCHING: ChunkBatcherConfig = ChunkBatcherConfig {
    flush_tick: Duration::from_secs(10),
    ..ChunkBatcherConfig::DEFAULT
};

/// [`BATCHING`], with rerun's environment variables applied over it.
///
/// rerun reads them itself only for a stream given no configuration, so a
/// stream given this one must apply them.
fn batching() -> ChunkBatcherConfig {
    BATCHING.apply_env().unwrap_or_else(|error| {
        tracing::warn!(
            target: "rlevo_rerun",
            %error,
            "a rerun batching variable could not be read; it is ignored"
        );
        BATCHING
    })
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

/// `/metrics/<metric>[/<phase>]/<label>/<env name>`: where every trial of
/// one environment logs `metric`, less the trial index that ends each
/// trial's own path ([`TrialStream::metric_path`]).
///
/// A `/` in the metric name stays hierarchy, so `rl/` and `ea/` metrics
/// group as subtrees; empty parts are dropped, and a name with no parts is
/// `unnamed`. The label, the environment's name (see [`env_name`]) and the
/// phase are free text, one part each, which rerun escapes.
pub(crate) fn metric_origin(
    label: &str,
    env_name: &str,
    metric: &str,
    phase: Option<&str>,
) -> EntityPath {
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
    parts.push(EntityPathPart::new(label));
    parts.push(EntityPathPart::new(env_name));
    EntityPath::new(parts)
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

impl TrialStream {
    pub(crate) fn new(identity: TrialIdentity, output_dir: &std::path::Path) -> Self {
        // The indices keep two environments whose names clean to the same
        // text in two files.
        let file = format!(
            "{}.{}-{}.{}.rrd",
            file_safe(&identity.label),
            identity.env_idx,
            file_safe(&identity.env_id),
            identity.trial_idx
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
        }
    }

    pub(crate) fn path(&self) -> &std::path::Path {
        &self.path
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
        // `save` replaces a file already there, which is what a resumed run's
        // pending trial wants.
        let stream = RecordingStreamBuilder::new(kind.application_id())
            .recording_id(self.identity.run_id.as_str())
            .batcher_config(batching())
            .save(&self.path);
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

    /// The trial's own tail of a path: run label, environment, trial index.
    /// Free text is one part each, which rerun escapes; the index, not the
    /// seed, names the trial. The environment is its name in paths
    /// ([`TrialIdentity::env_name`]).
    fn tail(&self) -> [EntityPathPart; 3] {
        [
            EntityPathPart::new(self.identity.label.as_str()),
            EntityPathPart::new(self.identity.env_name.as_str()),
            EntityPathPart::new(self.identity.trial_idx.to_string()),
        ]
    }

    /// `/metrics/<metric>[/<phase>]/<label>/<env>/<idx>`: the metric's
    /// origin ([`metric_origin`]) joined with the trial index, so the two
    /// cannot disagree.
    fn metric_path(&self, metric: &str, phase: Option<&str>) -> EntityPath {
        let id = &self.identity;
        metric_origin(&id.label, &id.env_name, metric, phase).join(&EntityPath::new(vec![
            EntityPathPart::new(id.trial_idx.to_string()),
        ]))
    }

    /// Logs `value` as `metric` under `phase`, at exactly the given points in
    /// time, and notes the pair among the metrics this trial logged.
    pub(crate) fn log_metric(
        &self,
        stream: &RecordingStream,
        metric: &str,
        phase: Option<&'static str>,
        times: &[(&'static str, i64)],
        value: f64,
    ) {
        {
            let mut logged = self.logged.lock();
            // A name already seen is found by `&str`, and a phase already
            // seen is not inserted again: neither allocates.
            if let Some(phases) = logged.get_mut(metric) {
                phases.insert(phase);
            } else {
                logged.insert(metric.to_string(), BTreeSet::from([phase]));
            }
        }
        self.log_scalar(stream, self.metric_path(metric, phase), times, value);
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

    fn rooted(&self, root: &[&str]) -> EntityPath {
        let mut parts: Vec<EntityPathPart> =
            root.iter().copied().map(EntityPathPart::new).collect();
        parts.extend(self.tail());
        EntityPath::new(parts)
    }

    /// Logs `value` at `path`, at exactly the given points in time.
    ///
    /// rerun keeps the current time per thread and per recording ID, and
    /// every trial of a run shares one ID, so the time is cleared and set
    /// here, immediately before the call that reads it, with nothing between
    /// that could let another trial's work run on this thread.
    fn log_scalar(
        &self,
        stream: &RecordingStream,
        path: EntityPath,
        times: &[(&'static str, i64)],
        value: f64,
    ) {
        stream.reset_time();
        for &(timeline, at) in times {
            stream.set_time_sequence(timeline, at);
        }
        self.check(stream.log(path, &rerun::Scalars::single(value)));
    }

    /// Logs a timeless text entry at `/status/<label>/<env>/<idx>`.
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
            env_idx: 0,
            trial_idx,
            seed: 7,
            sdk_version: "test".to_string(),
        }
    }

    #[test]
    fn a_nested_metric_is_one_part_per_segment() {
        assert_eq!(
            metric_origin("ppo", "cartpole", "rl/policy_loss", None),
            path(&["metrics", "rl", "policy_loss", "ppo", "cartpole"])
        );
    }

    #[test]
    fn a_phase_sits_between_the_metric_and_the_label() {
        assert_eq!(
            metric_origin("ppo", "cartpole", "episode_return", Some("eval")),
            path(&["metrics", "episode_return", "eval", "ppo", "cartpole"])
        );
    }

    #[test]
    fn free_text_is_one_part_each() {
        let origin = metric_origin("my run/a", "env 1/b", "loss", Some("train"));
        assert_eq!(
            origin,
            path(&["metrics", "loss", "train", "my run/a", "env 1/b"])
        );
        assert_eq!(origin.len(), 5);
    }

    #[test]
    fn a_name_with_no_parts_is_unnamed() {
        let unnamed = path(&["metrics", "unnamed", "ppo", "cartpole"]);
        assert_eq!(metric_origin("ppo", "cartpole", "", None), unnamed);
        assert_eq!(metric_origin("ppo", "cartpole", "//", None), unnamed);
    }

    #[test]
    fn a_trial_path_is_its_origin_and_its_index() {
        let stream = TrialStream::new(identity("my run", "env/1", 3), std::path::Path::new("."));
        for (metric, phase) in [
            ("rl/policy_loss", None),
            ("episode_length", Some("train")),
            ("", None),
        ] {
            let mut expected: Vec<EntityPathPart> = metric_origin("my run", "env/1", metric, phase)
                .iter()
                .cloned()
                .collect();
            expected.push(EntityPathPart::new("3"));
            assert_eq!(stream.metric_path(metric, phase), EntityPath::new(expected));
        }
        // And the path is the one a trial has always logged to.
        assert_eq!(
            stream.metric_path("rl/policy_loss", None),
            path(&["metrics", "rl", "policy_loss", "my run", "env/1", "3"])
        );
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
        let trial = TrialStream::new(identity("ppo", "cartpole", 0), dir.path());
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
}
