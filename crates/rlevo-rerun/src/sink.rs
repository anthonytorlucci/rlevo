//! [`RerunSink`], its configuration and its error.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
#[cfg(feature = "live")]
use std::time::{Duration, Instant};

use rlevo_harness::metrics::{Metric, is_harness_reserved};
use rlevo_harness::sink::{Boundary, Frame, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};

use crate::band::{self, BandFile, EnvSeries};
use crate::blueprint;
use crate::fan::{self, FanView};
#[cfg(feature = "live")]
use crate::live::{LiveConfig, LiveServer};
use crate::registry::{self, RunState};
use crate::summary::{self, SummaryInput};
use crate::trial::{
    FrameView, TrialIdentity, TrialKind, TrialStream, application_id, env_name, env_names,
    file_safe, sequence, trial_file_name,
};

/// Maps a harness [`Boundary`] to its [`TrialKind`] and Rerun timeline points,
/// returning `None` for boundary variants newer than this crate.
fn boundary_kind_and_times(at: Boundary) -> Option<(TrialKind, Vec<(&'static str, i64)>)> {
    match at {
        Boundary::TrainingEpisode { index, step } => Some((
            TrialKind::Episodic,
            vec![
                ("episode", sequence(index as u64)),
                ("step", sequence(step)),
            ],
        )),
        Boundary::EvaluationEpisode { index, step } => Some((
            TrialKind::Episodic,
            vec![
                ("eval_episode", sequence(index as u64)),
                ("step", sequence(step)),
            ],
        )),
        Boundary::Generation { generation } => Some((
            TrialKind::Generation,
            vec![("generation", sequence(generation as u64))],
        )),
        // A boundary this version does not know has no timeline to log on.
        _ => None,
    }
}

/// Minimum interval between Stage 2 debounced live blueprint refreshes.
#[cfg(feature = "live")]
const LIVE_BLUEPRINT_DEBOUNCE: Duration = Duration::from_millis(500);

/// Per-environment set of `(metric, phase)` pairs logged by a run.
type MetricsByEnv = BTreeMap<String, BTreeSet<(String, Option<&'static str>)>>;

/// Where a [`RerunSink`] writes and what it calls the run.
///
/// `#[non_exhaustive]`: build one with [`RerunConfig::new`], so a later
/// option is not a breaking change.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RerunConfig {
    /// The directory recordings are written under, created if absent. Each
    /// run gets a directory of its own inside it, named for the run's ID
    /// ([`SuiteSummary::run_id`]), so one sink may record run after run,
    /// and a run resumed from a checkpoint finds the files it began.
    pub output_dir: PathBuf,
    /// A short name for what is being run, usually the algorithm (`"ppo"`).
    /// It is part of every path in the recording, so the files of two runs
    /// opened together sit side by side instead of on top of one another.
    pub run_label: String,
    /// Optional loopback-only live gRPC server configuration (`live` feature).
    ///
    /// When `Some`, [`RerunSink`] hosts a suite-scoped Rerun gRPC server on
    /// `127.0.0.1` alongside the on-disk `.rrd` and `.rbl` files.
    #[cfg(feature = "live")]
    pub live: Option<LiveConfig>,
}

impl RerunConfig {
    /// A configuration that writes to `output_dir` under `run_label`.
    #[must_use]
    pub fn new(output_dir: impl Into<PathBuf>, run_label: impl Into<String>) -> Self {
        Self {
            output_dir: output_dir.into(),
            run_label: run_label.into(),
            #[cfg(feature = "live")]
            live: None,
        }
    }

    /// Enables live loopback gRPC streaming alongside on-disk `.rrd` / `.rbl`
    /// recordings.
    #[cfg(feature = "live")]
    #[must_use]
    pub fn with_live(mut self, live: LiveConfig) -> Self {
        self.live = Some(live);
        self
    }
}

/// Why a [`RerunSink`] could not be built.
///
/// A failure after that, while a run is under way, does not stop the run: it
/// is logged through `tracing`, and the trial it struck has no file in
/// [`RerunSink::files`].
#[derive(Debug)]
#[non_exhaustive]
pub enum RerunError {
    /// The output directory does not exist and could not be created.
    OutputDir {
        /// The directory asked for.
        path: PathBuf,
        /// What the operating system said.
        source: std::io::Error,
    },
}

impl std::fmt::Display for RerunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutputDir { path, source } => write!(
                f,
                "could not create the output directory {}: {source}",
                path.display()
            ),
        }
    }
}

impl std::error::Error for RerunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::OutputDir { source, .. } => Some(source),
        }
    }
}

/// Removes a band file that no longer matches its environment's trials, if
/// there is one, and says whether it did. A failure is warned of.
fn remove_stale(path: &std::path::Path) -> bool {
    match std::fs::remove_file(path) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            tracing::warn!(
                target: "rlevo_rerun",
                path = %path.display(),
                %error,
                "could not remove a band file that no longer matches its trials"
            );
            false
        }
    }
}

/// `path` as one word of a POSIX shell command: as it is when every
/// character is safe unquoted, and in single quotes otherwise, so a
/// directory with a space in its name is still one argument.
fn shell_quoted(path: &str) -> String {
    let plain = |c: char| c.is_ascii_alphanumeric() || "/._-+:@%,=".contains(c);
    if !path.is_empty() && path.chars().all(plain) {
        path.to_string()
    } else {
        format!("'{}'", path.replace('\'', "'\\''"))
    }
}

/// Per-run live blueprint delivery state.
#[cfg(feature = "live")]
#[derive(Debug)]
struct LiveBlueprintState {
    sent_skeleton: bool,
    last_sent: Option<Instant>,
    last_layouts: Vec<blueprint::EnvLayout>,
    finished_dirty: bool,
    debounce: Duration,
}

#[cfg(feature = "live")]
impl Default for LiveBlueprintState {
    fn default() -> Self {
        Self {
            sent_skeleton: false,
            last_sent: None,
            last_layouts: Vec::new(),
            finished_dirty: false,
            debounce: LIVE_BLUEPRINT_DEBOUNCE,
        }
    }
}

/// The run a sink is recording.
#[derive(Debug)]
struct Run {
    id: String,
    dir: PathBuf,
    state: Arc<RunState>,
    /// The process's count of stray update events when the run began.
    strays_before: u64,
    /// Suite-scoped live gRPC server when `live` mode is active and bound.
    #[cfg(feature = "live")]
    live: Option<Arc<LiveServer>>,
    /// Per-run live blueprint refresh state.
    #[cfg(feature = "live")]
    live_bp: LiveBlueprintState,
}

/// A trial that has ended: what `on_trial_end` writes last.
#[derive(Debug)]
struct Ended {
    stream: Arc<TrialStream>,
    /// The status entry of a trial that errored.
    status: Option<String>,
    /// Whether the trial errored, which leaves it out of the band.
    errored: bool,
    /// Facts about the trial known only at its end.
    facts: Vec<(&'static str, String)>,
}

/// A [`RunSink`] that records a run as rerun `.rrd` files, one per trial.
///
/// See the [crate docs](crate) for what a run writes. Build one, hand it to
/// `Evaluator::run_suite` or `run_trials` (alone, or in a
/// [`MultiSink`](rlevo_harness::sink::MultiSink) beside a
/// `JsonSink`), and read [`viewer_instructions`](Self::viewer_instructions)
/// afterwards.
///
/// A run's files are in `<output_dir>/<run ID>/`, and the run ID is in the
/// harness's summary ([`SuiteSummary::run_id`]): that is what joins a
/// summary's JSON to its recordings. At the suite's end the sink writes the
/// run's blueprint beside them, `<run label>.rbl`, the layout the viewer
/// opens the run's metrics in, when there is something to lay out. One sink
/// may record run after run. A run is no longer being recorded when the next
/// begins or the sink is dropped.
#[derive(Debug)]
pub struct RerunSink {
    config: RerunConfig,
    sdk_version: String,
    suite: String,
    /// The run being recorded: its ID, its directory, and its state in the
    /// process's registry, where the tracing layer finds its trials. `None`
    /// before the first run, and for a run whose directory could not be made.
    run: Option<Run>,
    /// `false` when rerun is switched off (`RERUN=off`): nothing is recorded.
    enabled: bool,
    /// The kind of this run's trials, once one has reached an episode or a
    /// generation.
    seen_kind: Option<TrialKind>,
    /// Trials that ended before their first episode or generation, while no
    /// trial of the run had reached one. Nothing said what kind they were,
    /// so their files wait for the end of the suite, when the run's other
    /// trials have said.
    kindless: Vec<Ended>,
    written: Vec<PathBuf>,
    /// The environment IDs of this run's suite, in its order.
    env_ids: Vec<String>,
    /// The metrics each environment's recorded trials logged, keyed by
    /// `env_name`, gathered as each trial is written.
    metric_names: MetricsByEnv,
    /// The trials of the run that drew frames, gathered as each is written.
    frame_views: Vec<FrameView>,
    /// The fans the run's trials logged, gathered as each is written.
    fan_views: Vec<FanView>,
    /// The trials this process wrote, as `(environment index, trial index)`.
    recorded: BTreeSet<(usize, usize)>,
    /// Trials attempted in this process whose `.rrd` file could not be opened,
    /// kept apart from earlier checkpointed recordings during resume recovery.
    failed_open: BTreeSet<(usize, usize)>,
    /// What each environment's trials kept for its band, by environment
    /// index, gathered as each trial is written.
    series: BTreeMap<usize, EnvSeries>,
    /// The run's blueprint, once it is written at the suite's end.
    blueprint: Option<PathBuf>,
    histograms_skipped: BTreeSet<String>,
    failures: u64,
}

impl RerunSink {
    /// A sink that writes where `config` says.
    ///
    /// # Errors
    ///
    /// Returns [`RerunError::OutputDir`] if the output directory does not
    /// exist and cannot be created.
    pub fn new(config: RerunConfig) -> Result<Self, RerunError> {
        std::fs::create_dir_all(&config.output_dir).map_err(|source| RerunError::OutputDir {
            path: config.output_dir.clone(),
            source,
        })?;
        Ok(Self {
            config,
            sdk_version: rerun::external::re_build_info::CrateVersion::LOCAL.to_string(),
            suite: String::new(),
            run: None,
            // rerun's own reading of the `RERUN` environment variable. With
            // it off, a stream opens without error and writes nothing, so
            // the sink must not report a file for it.
            enabled: rerun::decide_logging_enabled(true),
            seen_kind: None,
            kindless: Vec::new(),
            written: Vec::new(),
            env_ids: Vec::new(),
            metric_names: BTreeMap::new(),
            frame_views: Vec::new(),
            fan_views: Vec::new(),
            recorded: BTreeSet::new(),
            failed_open: BTreeSet::new(),
            series: BTreeMap::new(),
            blueprint: None,
            histograms_skipped: BTreeSet::new(),
            failures: 0,
        })
    }

    /// The files of the current run written so far, in the order their
    /// trials ended. A trial that ended before any trial of the run had
    /// reached an episode or a generation is written when the suite ends,
    /// and listed then.
    ///
    /// Trial files only: the run's bands, summary, and blueprint are not
    /// among them. A band is `<run directory>/<run label>.<environment
    /// index>-<environment>.band.rrd`, the run summary `<run directory>/<run
    /// label>.summary.rrd`, and the blueprint `<run directory>/<run
    /// label>.rbl`, with free text cleaned as in a trial file's name.
    /// [`viewer_instructions`](Self::viewer_instructions) names the
    /// blueprint when it was written.
    #[must_use]
    pub fn files(&self) -> &[PathBuf] {
        &self.written
    }

    /// How to open what was written: the command that installs the rerun
    /// viewer at the version that wrote the files, and the command that opens
    /// the run's directory, which for a resumed run holds the files of the
    /// earlier run too. `None` before any trial has ended.
    ///
    /// When this run's blueprint was written, the open command routes the
    /// trial files and the blueprint through `rerun rrd route` into the viewer
    /// on standard input:
    ///
    /// ```text
    /// rerun rrd route <run directory>/*.rrd <run directory>/<run label>.rbl | rerun --bind 127.0.0.1 -
    /// ```
    ///
    /// The pipe is what makes the layout apply. Given the same files as
    /// arguments, the viewer loads each through its local catalog, and the
    /// blueprint takes effect only if the catalog has registered it before
    /// the first recording starts to stream, which is a matter of timing.
    /// One stream on standard input has no such order to lose. Without
    /// `--recording-id`, `rerun rrd route` forwards every message without
    /// decoding payloads and preserves the blueprint's default-not-active
    /// activation command.
    ///
    /// When no blueprint was written (see the [crate docs](crate) for
    /// when), the command names the trial files as arguments and the viewer
    /// lays the run out itself. The blueprint is written at the suite's
    /// end, so instructions read before then do not name it. Each path is
    /// quoted for a POSIX shell when it needs to be; the `*.rrd` stays
    /// outside the quotes, so the shell still expands it. On Windows
    /// PowerShell, replace `<dir>/*.rrd` with `(Get-Item <dir>\*.rrd)` or
    /// explicit file paths.
    ///
    /// A viewer is only sure to open recordings of versions next to its own,
    /// so the install commands name the version exactly. The viewer is told
    /// to listen on this machine alone.
    #[must_use]
    pub fn viewer_instructions(&self) -> Option<String> {
        if self.written.is_empty() {
            return None;
        }
        let version = &self.sdk_version;
        let dir = self.run.as_ref()?.dir.display().to_string();
        let files = format!("{}/*.rrd", shell_quoted(&dir));
        let open = match &self.blueprint {
            // One stream on standard input via `rerun rrd route`: as arguments,
            // the viewer's catalog may register the blueprint after the first
            // recording has started to stream, and then it applies no layout.
            // Without `--recording-id`, `route` preserves the blueprint's
            // `make_default: true, make_active: false` activation command.
            Some(blueprint) => format!(
                "rerun rrd route {files} {} | rerun --bind 127.0.0.1 -",
                shell_quoted(&blueprint.display().to_string())
            ),
            None => format!("rerun --bind 127.0.0.1 {files}"),
        };
        Some(format!(
            "wrote {} recordings to {dir} with rerun {version}\n\
             install the viewer:  cargo binstall rerun-cli@{version}\n\
             or build it:         cargo install rerun-cli --version ={version} --locked\n\
             open the run:        {open}",
            self.written.len()
        ))
    }

    /// The live Rerun Relay URI (`rerun+http://127.0.0.1:<port>/relay`) for
    /// the active run when live streaming is enabled and the server bound
    /// successfully.
    ///
    /// Returns `None` before the first suite starts, when `live` was not
    /// configured, when `RERUN=off` disabled recording, or when binding the
    /// configured port failed and the sink fell back to file-only mode.
    #[cfg(feature = "live")]
    #[must_use]
    pub fn live_url(&self) -> Option<String> {
        self.run
            .as_ref()?
            .live
            .as_ref()
            .map(|server| server.url().to_string())
    }

    /// Update-rate events the [`UpdateLayer`](crate::UpdateLayer) saw during
    /// this run and could not record: events of this run whose trial was not
    /// open (it had ended), and events emitted outside any trial (by work a
    /// trial handed to another thread, say). The second kind names no run,
    /// so with several runs at once each sink counts them all. `0` in a run
    /// whose every event was recorded.
    #[must_use]
    pub fn unattributed_updates(&self) -> u64 {
        self.run.as_ref().map_or(0, |run| {
            run.state.late.load(Ordering::Relaxed) + (registry::strays() - run.strays_before)
        })
    }

    fn open_trial(&self, key: TrialKey) -> Option<Arc<TrialStream>> {
        self.run.as_ref()?.state.trials.lock().get(&key).cloned()
    }

    /// Stops recording the current run, if there is one.
    fn leave_run(&mut self) {
        // Drop any pending kindless trials first so none can keep a
        // `SharedLiveSink(Arc<LiveServer>)` alive past `leave_run()`.
        self.kindless.clear();
        if let Some(run) = self.run.take() {
            registry::unregister(&run.id, &run.state);
            // Also clear the open-trial map before dropping `run` so a
            // concurrent `UpdateLayer` clone of `Arc<RunState>` cannot pin
            // `TrialStream -> SharedLiveSink` and delay fixed-port release.
            run.state.trials.lock().clear();
        }
    }

    /// Snapshots finished and currently open trials' metrics, frames, and fans
    /// for Stage 1 / Stage 2 live blueprint construction.
    #[cfg(feature = "live")]
    fn snapshot_live_inputs(&self) -> (MetricsByEnv, Vec<FrameView>, Vec<FanView>) {
        let mut metrics = self.metric_names.clone();
        let mut frames = self.frame_views.clone();
        let mut fans = self.fan_views.clone();
        if let Some(run) = &self.run {
            let trials = run.state.trials.lock();
            for entry in trials.values() {
                let id = entry.identity();
                let logged = entry.snapshot_logged();
                if !logged.is_empty() {
                    fans.extend(fan::views(&id.env_name, id.trial_idx, &logged));
                    metrics
                        .entry(id.env_name.clone())
                        .or_default()
                        .extend(logged);
                }
                if let Some(view) = entry.frame_view() {
                    frames.push(view);
                }
            }
        }
        (metrics, frames, fans)
    }

    /// Pushes Stage 1 (immediate skeleton) or Stage 2 (debounced structural
    /// refresh) live blueprints to the active `LiveServer`.
    #[cfg(feature = "live")]
    fn maybe_push_live_blueprint(&mut self) {
        let Some(kind) = self.seen_kind else {
            return;
        };
        if self.env_ids.is_empty() {
            return;
        }
        let (server, is_stage_1) = {
            let Some(run) = &mut self.run else {
                return;
            };
            let Some(server) = run.live.as_ref().map(Arc::clone) else {
                return;
            };
            if run.live_bp.sent_skeleton {
                // Check debounce BEFORE draining dirty flags so discoveries
                // inside the 500 ms window are preserved for the next refresh.
                if run
                    .live_bp
                    .last_sent
                    .is_some_and(|last| last.elapsed() < run.live_bp.debounce)
                {
                    return;
                }
                let mut dirty = std::mem::replace(&mut run.live_bp.finished_dirty, false);
                for entry in run.state.trials.lock().values() {
                    // Drain every open trial (no short-circuit) before
                    // snapshotting so Release-after-write pairs with
                    // AcqRel-before-read across all trials.
                    if entry.take_layout_dirty() {
                        dirty = true;
                    }
                }
                if !dirty {
                    return;
                }
                (server, false)
            } else {
                // Clear dirty flags BEFORE snapshotting so concurrent
                // `UpdateLayer` inserts after the clear still trigger Stage 2.
                run.live_bp.finished_dirty = false;
                for entry in run.state.trials.lock().values() {
                    let _ = entry.take_layout_dirty();
                }
                (server, true)
            }
        };

        let (mut metrics, frames, fans) = self.snapshot_live_inputs();
        let prefer_coea = metrics
            .values()
            .flatten()
            .any(|(name, _)| name.starts_with("coea/"));
        let env_names = env_names(&self.env_ids);
        for (env, pairs) in blueprint::skeleton_metrics(kind, &env_names, prefer_coea) {
            metrics.entry(env).or_default().extend(pairs);
        }

        let app_id = application_id(kind, &env_names);
        let label = &self.config.run_label;
        let env_layouts = blueprint::layout(kind, label, &env_names, &metrics, &frames, &fans);
        if env_layouts.is_empty() {
            return;
        }
        if !is_stage_1
            && self
                .run
                .as_ref()
                .is_some_and(|run| run.live_bp.last_layouts == env_layouts)
        {
            // Layout unchanged: skip send and do not bump `last_sent`.
            return;
        }

        match blueprint::build(kind, &app_id, label, &env_layouts, false) {
            Ok((messages, activation)) => {
                server.send_blueprint(messages, activation);
                if let Some(run) = &mut self.run {
                    run.live_bp.sent_skeleton = true;
                    run.live_bp.last_sent = Some(Instant::now());
                    run.live_bp.last_layouts = env_layouts;
                }
            }
            Err(error) => {
                tracing::warn!(
                    target: "rlevo_rerun",
                    %error,
                    "could not build live blueprint"
                );
            }
        }
    }

    /// Writes the end of a trial whose stream is open, and closes it.
    fn finish(&mut self, ended: &Ended, stream_kind: TrialKind) {
        let entry = &ended.stream;
        let id = entry.identity();
        let Some(stream) = entry.stream(stream_kind) else {
            self.failed_open.insert((id.env_idx, id.trial_idx));
            return;
        };
        if let Some(unread) = entry.take_held() {
            entry.log_episode(stream, &unread, None);
        }
        if let Some(status) = &ended.status {
            entry.log_status(stream, status);
        }
        entry.send_properties(stream, &ended.facts);
        entry.flush(stream);
        self.recorded.insert((id.env_idx, id.trial_idx));
        let mut logged = entry.take_logged();
        self.fan_views
            .extend(fan::views(&id.env_name, id.trial_idx, &logged));
        self.metric_names
            .entry(id.env_name.clone())
            .or_default()
            .append(&mut logged);
        self.frame_views.extend(entry.frame_view());
        self.series.entry(id.env_idx).or_default().add(
            id.trial_idx,
            ended.errored,
            entry.take_kept(),
        );
        self.failures += entry.failures();
        self.written.push(entry.path().to_path_buf());
        #[cfg(feature = "live")]
        if let Some(run) = &mut self.run {
            run.live_bp.finished_dirty = true;
        }
    }

    /// Writes each environment's band, `<run directory>/<label>.<env
    /// index>-<env ID>.band.rrd`, with the label and ID cleaned as in a trial
    /// file's name.
    ///
    /// The band averages the trials of the environment that did not error.
    /// A series has a band when two or more of them logged it
    /// ([`band::env_bands`]), and the file is not written when no series
    /// has one. It is not written either, with a warning, when the report
    /// holds a trial of the environment that did not error and whose values
    /// this process does not have: a resumed run's checkpointed trial, or a
    /// trial whose file could not be opened.
    ///
    /// Only environments this process ran a trial of are here, so a band
    /// file of one from an earlier process averaged trials that have since
    /// changed: it is replaced, or removed when no band is written.
    fn write_bands(&mut self, report: &SuiteSummary) {
        let series = std::mem::take(&mut self.series);
        let (Some(run), Some(kind)) = (&self.run, self.seen_kind) else {
            return;
        };
        let label = &self.config.run_label;
        let app_id = application_id(kind, &env_names(&self.env_ids));
        #[cfg(feature = "live")]
        let live_sink = run.live.as_ref().map(LiveServer::shared_sink);
        for (env_idx, env) in &series {
            let env_name = env_name(&self.env_ids, *env_idx).unwrap_or_else(|| {
                report
                    .trials
                    .iter()
                    .find(|t| t.key.env_idx == *env_idx)
                    .map_or_else(String::new, |t| t.env_id.clone())
            });
            let env_id = self
                .env_ids
                .get(*env_idx)
                .cloned()
                .unwrap_or_else(|| env_name.clone());
            let path = run.dir.join(format!(
                "{}.{env_idx}-{}.band.rrd",
                file_safe(label),
                file_safe(&env_id)
            ));
            // The environment's trials in the report: an errored one is left
            // out whether or not this process ran it.
            let trials = report.trials.iter().filter(|t| t.key.env_idx == *env_idx);
            let mut left_out = env.errored.clone();
            left_out.extend(
                trials
                    .clone()
                    .filter(|t| t.errored)
                    .map(|t| t.key.trial_idx),
            );
            let missing = trials
                .filter(|t| !env.recorded.contains(&t.key.trial_idx) && !t.errored)
                .count();
            // This process ran a trial of the environment, so a band file
            // already there is of trials that have since changed.
            if missing > 0 {
                let removed = remove_stale(&path);
                tracing::warn!(
                    target: "rlevo_rerun",
                    env = %env_name,
                    missing,
                    removed,
                    "the band needs every trial's values, and this process does not have some \
                     of this environment's; its band is not written"
                );
                continue;
            }
            let included: Vec<usize> = env.recorded.difference(&left_out).copied().collect();
            let bands = band::env_bands(env, &included, kind);
            if bands.is_empty() {
                remove_stale(&path);
                continue;
            }
            let file = BandFile {
                kind,
                app_id: &app_id,
                run_id: &run.id,
                label,
                env_name: &env_name,
                env_id: &env_id,
                seeds: included.len(),
                left_out: left_out.len(),
            };
            match band::write(
                &path,
                &file,
                &bands,
                #[cfg(feature = "live")]
                live_sink.as_ref(),
            ) {
                Ok(0) => {}
                Ok(refused) => {
                    self.failures += refused;
                    tracing::warn!(
                        target: "rlevo_rerun",
                        path = %path.display(),
                        refused,
                        "some of the band's values could not be logged"
                    );
                }
                Err(error) => tracing::warn!(
                    target: "rlevo_rerun",
                    path = %path.display(),
                    %error,
                    "could not open the band's file; the band is not written"
                ),
            }
        }
    }

    /// Whether `trial` belongs to an earlier process before a resume and has
    /// an on-disk `.rrd` recording in the current run directory.
    ///
    /// Trials written by this process are already in `self.recorded`; trials
    /// whose `.rrd` failed to open in this process are tracked in
    /// `self.failed_open` (and have no file on disk), so neither is treated
    /// as a checkpointed earlier recording.
    fn has_checkpointed_recording(&self, trial: &TrialSummary) -> bool {
        let key = (trial.key.env_idx, trial.key.trial_idx);
        if self.recorded.contains(&key) || self.failed_open.contains(&key) {
            return false;
        }
        let Some(run) = &self.run else {
            return false;
        };
        let file = trial_file_name(
            &self.config.run_label,
            trial.key.env_idx,
            &trial.env_id,
            trial.key.trial_idx,
        );
        run.dir.join(file).is_file()
    }

    /// The fans of this process's trials, plus any fan views for checkpointed
    /// earlier trials whose `.rrd` files exist in the run directory.
    ///
    /// Fans are recovered first from each checkpointed trial's non-reserved
    /// `scalars`/`counters` via [`fan::views`]. Only when that yields none and
    /// the trial did not error (synthetic summaries with empty scalar maps)
    /// does it fall back strictly to same-environment families logged by this
    /// process — never across environments.
    fn with_earlier_fans(&self, report: &SuiteSummary) -> Vec<FanView> {
        let mut fans = self.fan_views.clone();
        for trial in &report.trials {
            if !self.has_checkpointed_recording(trial) {
                continue;
            }
            let key = (trial.key.env_idx, trial.key.trial_idx);
            let env = env_name(&self.env_ids, key.0).unwrap_or_else(|| trial.env_id.clone());
            let logged: BTreeSet<(String, Option<&'static str>)> = trial
                .scalars
                .keys()
                .chain(trial.counters.keys())
                .filter(|name| !is_harness_reserved(name))
                .map(|name| (name.clone(), None))
                .collect();
            let recovered = fan::views(&env, key.1, &logged);
            if !recovered.is_empty() {
                fans.extend(recovered);
                continue;
            }
            if trial.errored {
                continue;
            }
            let mut families: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
            for fan in self.fan_views.iter().filter(|f| f.env_name == env) {
                families
                    .entry(fan.family.as_str())
                    .or_default()
                    .extend(fan.members.iter().copied());
            }
            fans.extend(families.into_iter().map(|(family, members)| FanView {
                env_name: env.clone(),
                family: family.to_string(),
                trial_idx: key.1,
                members,
            }));
        }
        fans
    }

    /// Per-environment metrics of this process's recorded trials, augmented
    /// with metrics recovered from `report.trials` for any checkpointed trial
    /// with an on-disk `.rrd` recording (matching [`Self::with_earlier_fans`]).
    ///
    /// A `TrialSummary` carries evaluation episodes and final non-harness
    /// scalar/counter metrics, not training-only episodes, `UpdateLayer`
    /// losses, or frames; those exist only for environments run in this
    /// process.
    fn with_earlier_metrics(&self, report: &SuiteSummary) -> MetricsByEnv {
        let mut metrics = self.metric_names.clone();
        for trial in &report.trials {
            if !self.has_checkpointed_recording(trial) {
                continue;
            }
            let env =
                env_name(&self.env_ids, trial.key.env_idx).unwrap_or_else(|| trial.env_id.clone());
            let entry = metrics.entry(env).or_default();
            for name in trial.scalars.keys().chain(trial.counters.keys()) {
                if !is_harness_reserved(name) {
                    entry.insert((name.clone(), None));
                }
            }
            if trial
                .episodes
                .iter()
                .any(|ep| ep.phase == Phase::Evaluation)
            {
                entry.insert(("episode_return".to_string(), Some("eval")));
                entry.insert(("episode_length".to_string(), Some("eval")));
            }
        }
        metrics
    }

    /// Writes the run's static Markdown summary (`<run directory>/<label>.summary.rrd`)
    /// and blueprint (`<run directory>/<label>.rbl`) under one shared gate so
    /// the Summary tab and `.summary.rrd` stay 1-to-1 in sync.
    ///
    /// Skipped when nothing says the run's kind, when this process recorded no
    /// trial of the run (preserving earlier files on a no-op resume), when
    /// `env_ids` is empty, or when every environment has nothing to lay out.
    fn write_summary_and_blueprint(&mut self, report: &SuiteSummary) {
        let (Some(run), Some(kind)) = (&self.run, self.seen_kind) else {
            return;
        };
        if self.written.is_empty() || self.env_ids.is_empty() {
            return;
        }
        let env_names = env_names(&self.env_ids);
        let app_id = application_id(kind, &env_names);
        let label = &self.config.run_label;
        let metrics = self.with_earlier_metrics(report);
        let fans = self.with_earlier_fans(report);
        let env_layouts =
            blueprint::layout(kind, label, &env_names, &metrics, &self.frame_views, &fans);
        if env_layouts.is_empty() {
            return;
        }

        #[cfg(feature = "live")]
        let live_sink = run.live.as_ref().map(LiveServer::shared_sink);
        #[cfg(feature = "live")]
        let live_server = run.live.clone();

        let summary_path = run.dir.join(format!("{}.summary.rrd", file_safe(label)));
        let summary_input = SummaryInput {
            kind,
            app_id: &app_id,
            run_id: &run.id,
            label,
            sdk_version: &self.sdk_version,
            env_ids: &self.env_ids,
            report,
        };
        let has_summary = match summary::write(
            &summary_path,
            &summary_input,
            #[cfg(feature = "live")]
            live_sink.as_ref(),
        ) {
            Ok(0) => true,
            Ok(refused) => {
                self.failures += refused;
                tracing::warn!(
                    target: "rlevo_rerun",
                    path = %summary_path.display(),
                    refused,
                    "the run's summary could not be logged cleanly; omitting the Summary tab"
                );
                false
            }
            Err(error) => {
                tracing::warn!(
                    target: "rlevo_rerun",
                    path = %summary_path.display(),
                    %error,
                    "could not open the run's summary file; omitting the Summary tab"
                );
                false
            }
        };

        let path = run.dir.join(format!("{}.rbl", file_safe(label)));
        if !fans.is_empty()
            && (label.contains("$origin")
                || fans
                    .iter()
                    .any(|f| f.family.contains("$origin") || f.env_name.contains("$origin")))
        {
            tracing::warn!(
                target: "rlevo_rerun",
                "a run label, environment or fan family contains `$origin`, which a view's \
                 query reads as its origin; those fan views show nothing"
            );
        }
        match blueprint::build(kind, &app_id, label, &env_layouts, has_summary) {
            Ok((messages, activation)) => {
                #[cfg(feature = "live")]
                let live_payload = live_server
                    .as_ref()
                    .map(|_| (messages.clone(), activation.clone()));
                match blueprint::write_built(&path, &app_id, messages, activation) {
                    Ok(()) => self.blueprint = Some(path),
                    Err(error) => tracing::warn!(
                        target: "rlevo_rerun",
                        path = %path.display(),
                        %error,
                        "could not write the run's blueprint; the viewer lays the run out itself"
                    ),
                }
                // Stage 3: always push the exact final blueprint (with Summary
                // tab when written) to the live server, even if writing `.rbl`
                // to disk failed.
                #[cfg(feature = "live")]
                if let (Some(server), Some((live_messages, live_activation))) =
                    (live_server, live_payload)
                {
                    server.send_blueprint(live_messages, live_activation);
                }
            }
            Err(error) => tracing::warn!(
                target: "rlevo_rerun",
                path = %path.display(),
                %error,
                "could not write the run's blueprint; the viewer lays the run out itself"
            ),
        }
    }
}

impl RunSink for RerunSink {
    fn on_suite_start(&mut self, suite: &SuiteInfo) {
        self.suite.clone_from(&suite.name);
        // A sink may be handed to one run after another; what it knows of a
        // run is that run's.
        self.leave_run();
        self.seen_kind = None;
        self.kindless.clear();
        self.written.clear();
        self.metric_names.clear();
        self.frame_views.clear();
        self.fan_views.clear();
        self.recorded.clear();
        self.failed_open.clear();
        self.series.clear();
        self.blueprint = None;
        self.histograms_skipped.clear();
        self.failures = 0;
        self.env_ids.clone_from(&suite.env_ids);
        if !self.enabled {
            tracing::warn!(
                target: "rlevo_rerun",
                "rerun is switched off (the RERUN environment variable); nothing is recorded"
            );
            return;
        }
        let dir = self.config.output_dir.join(&suite.run_id);
        if let Err(error) = std::fs::create_dir_all(&dir) {
            tracing::warn!(
                target: "rlevo_rerun",
                path = %dir.display(),
                %error,
                "could not create the run's directory; the run is not recorded"
            );
            return;
        }
        #[cfg(feature = "live")]
        let live = self
            .config
            .live
            .and_then(|live_cfg| match LiveServer::start(live_cfg) {
                Ok(server) => {
                    tracing::info!(
                        target: "rlevo_rerun",
                        url = %server.url(),
                        connect = %server.connect_command(),
                        "live rerun server listening; open with `{}`",
                        server.connect_command()
                    );
                    Some(Arc::new(server))
                }
                Err(error) => {
                    tracing::warn!(
                        target: "rlevo_rerun",
                        port = live_cfg.port,
                        %error,
                        "could not start live rerun server; falling back to file-only recording"
                    );
                    None
                }
            });
        self.run = Some(Run {
            id: suite.run_id.clone(),
            dir,
            state: registry::register(&suite.run_id),
            strays_before: registry::strays(),
            #[cfg(feature = "live")]
            live,
            #[cfg(feature = "live")]
            live_bp: LiveBlueprintState::default(),
        });
    }

    fn on_trial_start(&mut self, trial: &TrialInfo) {
        let Some(run) = &self.run else {
            return;
        };
        let suite_envs = env_names(&self.env_ids);
        let identity = TrialIdentity {
            run_id: run.id.clone(),
            suite: self.suite.clone(),
            label: self.config.run_label.clone(),
            // A suite whose list does not cover the trial's index names no
            // environment there: the trial's own ID stands, unchanged.
            env_name: env_name(&self.env_ids, trial.key.env_idx)
                .unwrap_or_else(|| trial.env_id.clone()),
            suite_envs,
            env_id: trial.env_id.clone(),
            env_idx: trial.key.env_idx,
            trial_idx: trial.key.trial_idx,
            seed: trial.trial_seed,
            sdk_version: self.sdk_version.clone(),
        };
        #[cfg(feature = "live")]
        let live_sink = run.live.as_ref().map(LiveServer::shared_sink);
        let stream = Arc::new(TrialStream::new(
            identity,
            &run.dir,
            #[cfg(feature = "live")]
            live_sink,
        ));
        run.state.trials.lock().insert(trial.key, stream);
    }

    fn on_episode(&mut self, trial: &TrialInfo, ep: &EpisodeSummary) {
        self.seen_kind = Some(TrialKind::Episodic);
        let Some(entry) = self.open_trial(trial.key) else {
            return;
        };
        let Some(stream) = entry.stream(TrialKind::Episodic) else {
            return;
        };
        // The trial's step count at this episode's end comes with the
        // metrics read that follows it, and only the harness knows it: a
        // training episode the budget cut short adds steps and is never
        // delivered here. So the episode waits for that read. One still
        // waiting was followed by no read, and is logged without a step.
        if let Some(unread) = entry.hold(ep.clone()) {
            entry.log_episode(stream, &unread, None);
        }
        #[cfg(feature = "live")]
        self.maybe_push_live_blueprint();
    }

    fn on_metrics(&mut self, trial: &TrialInfo, at: Boundary, metrics: &[Metric]) {
        let Some((kind, times)) = boundary_kind_and_times(at) else {
            return;
        };
        self.seen_kind = Some(kind);
        let Some(entry) = self.open_trial(trial.key) else {
            return;
        };
        let Some(stream) = entry.stream(kind) else {
            return;
        };
        if let Boundary::TrainingEpisode { step, .. } | Boundary::EvaluationEpisode { step, .. } =
            at
        {
            entry.note_step(step);
            if let Some(episode) = entry.take_held() {
                entry.log_episode(stream, &episode, Some(step));
            }
        }
        for metric in metrics {
            let (name, value) = match metric {
                Metric::Scalar { name, value } => (name, *value),
                // Exact below 2^53.
                #[allow(clippy::cast_precision_loss)]
                Metric::Counter { name, count } => (name, *count as f64),
                // Every sample since the trial began, at every read: logging
                // it as it is would grow with the square of the run.
                Metric::Histogram { name, .. } => {
                    if self.histograms_skipped.insert(name.clone()) {
                        tracing::warn!(
                            target: "rlevo_rerun",
                            metric = %name,
                            "histogram metrics are not recorded"
                        );
                    }
                    continue;
                }
            };
            entry.log_metric(stream, name, None, &times, value);
        }
        #[cfg(feature = "live")]
        self.maybe_push_live_blueprint();
    }

    /// Logs the frame below the trial's frame root, `/env/<env>/<label>/<trial
    /// index>`, and its reward, reward components and scalar parts as series
    /// under `/metrics/env/`. Frames come only from episodic trials.
    fn on_frame(&mut self, trial: &TrialInfo, frame: &Frame<'_>) {
        self.seen_kind = Some(TrialKind::Episodic);
        let Some(entry) = self.open_trial(trial.key) else {
            return;
        };
        let Some(stream) = entry.stream(TrialKind::Episodic) else {
            return;
        };
        entry.log_frame(stream, frame);
        #[cfg(feature = "live")]
        self.maybe_push_live_blueprint();
    }

    /// `true` while a run is being recorded.
    fn wants_frames(&self) -> bool {
        self.run.is_some()
    }

    /// Logs a boundary [`rlevo_core::render::Scene`] (e.g. a generation trial's 2-D heightfield or
    /// 3-D genome cloud) below `/env/<env>/<label>/<trial index>` on the
    /// boundary's timeline (`generation` for [`Boundary::Generation`]).
    fn on_scene(&mut self, trial: &TrialInfo, at: Boundary, scene: &rlevo_core::render::Scene) {
        let Some((kind, times)) = boundary_kind_and_times(at) else {
            return;
        };
        self.seen_kind = Some(kind);
        let Some(entry) = self.open_trial(trial.key) else {
            return;
        };
        let Some(stream) = entry.stream(kind) else {
            return;
        };
        entry.log_boundary_scene(stream, &times, scene);
        #[cfg(feature = "live")]
        self.maybe_push_live_blueprint();
    }

    fn on_trial_end(&mut self, trial: &TrialInfo, report: &TrialSummary) {
        let Some(run) = &self.run else {
            return;
        };
        let Some(entry) = run.state.trials.lock().remove(&trial.key) else {
            return;
        };
        let status = report.errored.then(|| {
            let message = report.error_message.as_deref().unwrap_or("unknown error");
            format!("errored: {message}")
        });
        let eval_episodes = report
            .episodes
            .iter()
            .filter(|ep| ep.phase == rlevo_harness::summary::Phase::Evaluation)
            .count();
        let mut facts = vec![
            ("errored", report.errored.to_string()),
            // The report keeps evaluation episodes; training ones reach sinks
            // through `on_episode` alone.
            ("eval_episodes", eval_episodes.to_string()),
        ];
        if let Some(hash) = &report.task_hash {
            facts.push(("task_hash", hash.clone()));
        }
        if let Some(build) = &report.provenance {
            facts.push(("rlevo_version", build.rlevo_version.clone()));
            facts.push(("platform", build.platform.clone()));
            if let Some(commit) = &build.git_commit {
                facts.push(("git_commit", commit.clone()));
            }
            if let Some(dirty) = build.git_dirty {
                facts.push(("git_dirty", dirty.to_string()));
            }
            if let Some(rustc) = &build.rustc_version {
                facts.push(("rustc_version", rustc.clone()));
            }
        }
        let ended = Ended {
            stream: entry,
            status,
            errored: report.errored,
            facts,
        };
        match (ended.stream.opened(), self.seen_kind) {
            // Opening failed during logging: record the key so
            // `has_checkpointed_recording` never mistakes a pre-existing
            // regular file at this path for an earlier checkpoint.
            (Some(false), _) => {
                self.failed_open
                    .insert((trial.key.env_idx, trial.key.trial_idx));
            }
            // Every trial of a run is of one kind, so a kind any of them
            // has shown is this one's too, whether or not it got as far as
            // an episode or a generation itself.
            (_, Some(kind)) => {
                self.finish(&ended, kind);
                #[cfg(feature = "live")]
                self.maybe_push_live_blueprint();
            }
            // No trial has yet: nothing says what kind this one was. The
            // application ID follows the kind, and a file under the wrong
            // one is outside the run's recording, so it waits for the
            // suite's end, when a sibling will have said.
            (_, None) => self.kindless.push(ended),
        }
    }

    fn on_suite_end(&mut self, report: &SuiteSummary) {
        // Every trial of a run is of one kind. If none reached an episode or
        // a generation, the run says nothing either, and its files are filed
        // as episodic: arbitrary, but together.
        let kind = self.seen_kind.unwrap_or(TrialKind::Episodic);
        for ended in std::mem::take(&mut self.kindless) {
            self.finish(&ended, kind);
        }
        self.write_bands(report);
        self.write_summary_and_blueprint(report);
        #[cfg(feature = "live")]
        if let Some(server) = self.run.as_ref().and_then(|run| run.live.as_ref()) {
            server.flush();
        }
        // A view rooted at a metric shows everything below it, so within an
        // environment a metric whose name is another's prefix would draw the
        // other's trials too. Names alone: one name under two phases is not
        // its own prefix.
        for (env, pairs) in &self.metric_names {
            let names: BTreeSet<&str> = pairs.iter().map(|(name, _)| name.as_str()).collect();
            for name in &names {
                let below = format!("{name}/");
                if let Some(longer) = names.iter().find(|n| n.starts_with(&below)) {
                    tracing::warn!(
                        target: "rlevo_rerun",
                        env = %env,
                        metric = %name,
                        also = %longer,
                        "one metric's name is a prefix of another's; a view of the first shows both"
                    );
                }
            }
        }
        let unattributed = self.unattributed_updates();
        if unattributed > 0 && self.enabled {
            tracing::warn!(
                target: "rlevo_rerun",
                unattributed,
                "update events were emitted outside any trial of this run and are not recorded"
            );
        }
        if self.failures > 0 {
            tracing::warn!(
                target: "rlevo_rerun",
                failures = self.failures,
                "some values could not be logged; see the earlier warnings"
            );
        }
        if let Some(how) = self.viewer_instructions() {
            tracing::info!(target: "rlevo_rerun", "{how}");
        }
    }
}

impl Drop for RerunSink {
    fn drop(&mut self) {
        self.leave_run();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn suite(run_id: &str) -> SuiteInfo {
        SuiteInfo::new(
            "suite".to_string(),
            vec!["env".to_string()],
            1,
            None,
            run_id.to_string(),
        )
    }

    /// A run is in the process's registry, where the tracing layer looks,
    /// only while a sink is recording it: not once the sink has moved to
    /// the next run, and not once the sink is gone. Otherwise every run a
    /// long-lived process ever recorded would stay in memory.
    #[test]
    fn a_run_is_registered_only_while_it_is_recorded() {
        if !rerun::decide_logging_enabled(true) {
            return;
        }
        let dir = std::env::temp_dir().join(format!("rlevo-rerun-registry-{}", std::process::id()));
        let mut sink = RerunSink::new(RerunConfig::new(&dir, "x")).expect("a sink");
        assert!(registry::recording("00000000000000c1").is_empty());

        sink.on_suite_start(&suite("00000000000000c1"));
        assert_eq!(registry::recording("00000000000000c1").len(), 1);

        sink.on_suite_start(&suite("00000000000000c2"));
        assert!(registry::recording("00000000000000c1").is_empty());
        assert_eq!(registry::recording("00000000000000c2").len(), 1);

        drop(sink);
        assert!(registry::recording("00000000000000c2").is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A trial whose `.rrd` fails to open during logging (`opened() == Some(false)`)
    /// is recorded in `failed_open` during `on_trial_end`, so even if a regular
    /// file exists at that path on disk, `has_checkpointed_recording` returns
    /// `false` and never recovers it as an earlier checkpoint.
    #[test]
    fn failed_open_during_logging_blocks_existing_file_recovery() {
        if !rerun::decide_logging_enabled(true) {
            return;
        }
        let dir = tempfile::tempdir().expect("temp dir");
        let run_id = "00000000000000f1";
        let run_dir = dir.path().join(run_id);
        let rrd_path = run_dir.join("x.0-env.0.rrd");
        std::fs::create_dir_all(&rrd_path).expect("block trial path with dir");

        let mut sink = RerunSink::new(RerunConfig::new(dir.path(), "x")).expect("a sink");
        sink.on_suite_start(&suite(run_id));
        let info = TrialInfo::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "env".to_string(),
            0,
        );
        sink.on_trial_start(&info);
        sink.on_metrics(
            &info,
            Boundary::Generation { generation: 1 },
            &[Metric::Scalar {
                name: "ea/best_fitness".to_string(),
                value: 0.5,
            }],
        );
        let mut report = TrialSummary::new(info.key, "env".to_string(), 0);
        report.scalars.insert("ea/best_fitness".to_string(), 0.5);
        sink.on_trial_end(&info, &report);

        assert!(
            sink.failed_open.contains(&(0, 0)),
            "failed-open trial must be tracked when on_trial_end sees opened() == Some(false)"
        );

        // Replace the blocking directory with a real regular file on disk:
        // `Path::is_file()` is now true, so only `failed_open` prevents
        // misclassifying this trial as a checkpointed earlier recording.
        std::fs::remove_dir(&rrd_path).expect("remove dir");
        std::fs::write(&rrd_path, b"stale").expect("write regular file");
        assert!(rrd_path.is_file());
        assert!(
            !sink.has_checkpointed_recording(&report),
            "failed_open must override an existing regular file at the trial path"
        );
    }

    #[cfg(feature = "live")]
    mod live_tests {
        use super::*;
        use parking_lot::Mutex;
        use rerun::external::re_log_msg::{BlueprintActivationCommand, LogMsg};
        use rerun::external::re_log_types::StoreId;
        use rerun::log::Chunk;
        use rerun::sink::{LogSink, SinkFlushError};
        use rerun::{ChunkStore, ChunkStoreConfig, StoreKind};
        use rlevo_core::environment::EpisodeStatus;
        use rlevo_core::render::{Point2, Scene};

        struct CaptureSink {
            messages: Arc<Mutex<Vec<LogMsg>>>,
        }

        impl LogSink for CaptureSink {
            fn send(&self, msg: LogMsg) {
                self.messages.lock().push(msg);
            }

            fn flush_blocking(&self, _timeout: Duration) -> Result<(), SinkFlushError> {
                Ok(())
            }
        }

        struct DecodedLive {
            recordings: BTreeMap<StoreId, ChunkStore>,
            blueprints: BTreeMap<StoreId, ChunkStore>,
            activations: Vec<BlueprintActivationCommand>,
        }

        impl DecodedLive {
            fn decode(messages: &[LogMsg]) -> Self {
                let mut recordings = BTreeMap::new();
                let mut blueprints = BTreeMap::new();
                let mut activations = Vec::new();
                for msg in messages {
                    match msg {
                        LogMsg::SetStoreInfo(info) => {
                            let id = info.info.store_id.clone();
                            let map = match id.kind() {
                                StoreKind::Recording => &mut recordings,
                                StoreKind::Blueprint => &mut blueprints,
                            };
                            map.entry(id.clone())
                                .or_insert_with(|| ChunkStore::new(id, ChunkStoreConfig::DEFAULT));
                        }
                        LogMsg::ArrowMsg(store_id, arrow_msg) => {
                            let chunk =
                                Chunk::from_arrow_msg(arrow_msg).expect("valid arrow chunk");
                            let map = match store_id.kind() {
                                StoreKind::Recording => &mut recordings,
                                StoreKind::Blueprint => &mut blueprints,
                            };
                            let store = map.entry(store_id.clone()).or_insert_with(|| {
                                ChunkStore::new(store_id.clone(), ChunkStoreConfig::DEFAULT)
                            });
                            store.insert_chunk(&Arc::new(chunk)).expect("insert chunk");
                        }
                        LogMsg::BlueprintActivationCommand(cmd) => {
                            activations.push(cmd.clone());
                        }
                    }
                }
                Self {
                    recordings,
                    blueprints,
                    activations,
                }
            }

            fn recording_entities(&self) -> BTreeSet<String> {
                self.recordings
                    .values()
                    .flat_map(ChunkStore::all_entities_sorted)
                    .map(|e| e.to_string())
                    .collect()
            }

            fn view_titles_and_classes(
                &self,
                cmd: &BlueprintActivationCommand,
            ) -> Vec<(String, String)> {
                let store = self
                    .blueprints
                    .get(&cmd.blueprint_id)
                    .expect("blueprint store present for activation command");
                let mut out = Vec::new();
                for entity in store.all_entities_sorted() {
                    let s = entity.to_string();
                    if entity.len() != 2 || !s.starts_with("/view/") {
                        continue;
                    }
                    let title = store
                        .iter_physical_chunks()
                        .filter(|c| c.entity_path() == &entity)
                        .flat_map(|c| {
                            c.iter_slices::<String>("ViewBlueprint:display_name".into())
                                .flatten()
                                .map(|v| v.to_string())
                                .collect::<Vec<_>>()
                        })
                        .next()
                        .unwrap_or_default();
                    let class = store
                        .iter_physical_chunks()
                        .filter(|c| c.entity_path() == &entity)
                        .flat_map(|c| {
                            c.iter_slices::<String>("ViewBlueprint:class_identifier".into())
                                .flatten()
                                .map(|v| v.to_string())
                                .collect::<Vec<_>>()
                        })
                        .next()
                        .unwrap_or_default();
                    out.push((title, class));
                }
                out
            }

            fn assert_all_activations_default_not_active(&self) {
                assert!(
                    !self.activations.is_empty(),
                    "expected at least one BlueprintActivationCommand"
                );
                assert!(
                    self.activations
                        .iter()
                        .all(|cmd| cmd.make_default && !cmd.make_active),
                    "every live BlueprintActivationCommand must set make_default=true, make_active=false: {:?}",
                    self.activations
                );
            }
        }

        fn start_with_capture(
            dir: &std::path::Path,
            run_id: &str,
            label: &str,
            envs: Vec<String>,
        ) -> (RerunSink, Arc<Mutex<Vec<LogMsg>>>) {
            let captured = Arc::new(Mutex::new(Vec::new()));
            let mut sink = RerunSink::new(RerunConfig::new(dir, label)).expect("sink");
            let suite_info =
                SuiteInfo::new("live-suite".to_string(), envs, 2, None, run_id.to_string());
            sink.on_suite_start(&suite_info);
            let server = Arc::new(LiveServer::from_test_sink(
                9876,
                Box::new(CaptureSink {
                    messages: Arc::clone(&captured),
                }),
            ));
            sink.run.as_mut().expect("active run").live = Some(server);
            (sink, captured)
        }

        fn verify_stage_1_and_2(
            sink: &mut RerunSink,
            captured: &Mutex<Vec<LogMsg>>,
            t0: &TrialInfo,
        ) -> EpisodeSummary {
            // Stage 1: step-0 `on_frame` sets `seen_kind` and pushes the
            // immediate skeleton INCLUDING the step-0 2-D frame view before
            // any trial ends.
            let components = BTreeMap::new();
            let scene = Scene::new().with_points("actor", [Point2::new(0.0, 0.0)]);
            let frame = Frame::new(
                Phase::Evaluation,
                0,
                0,
                0,
                Some(1.0),
                &components,
                Some(&scene),
            );
            sink.on_frame(t0, &frame);

            let stage1 = DecodedLive::decode(&captured.lock());
            assert_eq!(stage1.activations.len(), 1, "Stage 1 sends one skeleton");
            stage1.assert_all_activations_default_not_active();
            let s1_views = stage1.view_titles_and_classes(&stage1.activations[0]);
            assert!(
                s1_views.iter().any(|(_, cls)| cls == "2D"),
                "Stage 1 must include step-0 2D frame view: {s1_views:?}"
            );
            assert!(
                s1_views
                    .iter()
                    .any(|(title, cls)| title == "episode_return (eval)" && cls == "TimeSeries"),
                "Stage 1 must include Overview skeleton metrics: {s1_views:?}"
            );
            assert!(
                !s1_views.iter().any(|(_, cls)| cls == "TextDocument"),
                "Stage 1 must not include Summary tab yet"
            );

            // Stage 2 inside 500 ms debounce window: new custom metric sets
            // `layout_dirty` without sending yet, and does not lose the flag.
            sink.on_metrics(
                t0,
                Boundary::TrainingEpisode { index: 0, step: 5 },
                &[Metric::Scalar {
                    name: "rl/policy_loss".to_string(),
                    value: 0.42,
                }],
            );
            assert_eq!(
                DecodedLive::decode(&captured.lock()).activations.len(),
                1,
                "inside 500 ms debounce window, Stage 2 must not fire yet"
            );

            // Advance `last_sent` past debounce; preserved dirty flag triggers Stage 2.
            let old_instant = Instant::now()
                .checked_sub(Duration::from_secs(2))
                .expect("subtract 2s");
            sink.run.as_mut().unwrap().live_bp.last_sent = Some(old_instant);
            let ep0 = EpisodeSummary::new(Phase::Evaluation, 0, 10.0, 5, EpisodeStatus::Terminated);
            sink.on_episode(t0, &ep0);
            sink.on_metrics(t0, Boundary::EvaluationEpisode { index: 0, step: 10 }, &[]);

            let stage2 = DecodedLive::decode(&captured.lock());
            assert_eq!(stage2.activations.len(), 2, "Stage 2 fired after debounce");
            assert!(
                stage2
                    .view_titles_and_classes(&stage2.activations[1])
                    .iter()
                    .any(|(title, cls)| title == "rl/policy_loss" && cls == "TimeSeries"),
                "Stage 2 must include newly discovered custom metric"
            );

            // No-op refresh check: metric already covered by Stage 1 skeleton
            // must not send a duplicate blueprint or bump `last_sent`.
            let pinned_last_sent = Instant::now()
                .checked_sub(Duration::from_secs(3))
                .expect("subtract 3s");
            sink.run.as_mut().unwrap().live_bp.last_sent = Some(pinned_last_sent);
            let train_ep =
                EpisodeSummary::new(Phase::Training, 0, 3.0, 4, EpisodeStatus::Terminated);
            sink.on_episode(t0, &train_ep);
            sink.on_metrics(t0, Boundary::TrainingEpisode { index: 1, step: 14 }, &[]);
            assert_eq!(
                DecodedLive::decode(&captured.lock()).activations.len(),
                2,
                "unchanged layout must not send a duplicate Stage 2 blueprint"
            );
            assert_eq!(
                sink.run.as_ref().unwrap().live_bp.last_sent,
                Some(pinned_last_sent),
                "no-op Stage 2 check must not bump last_sent"
            );
            ep0
        }

        #[test]
        fn live_three_stage_blueprint_lifecycle_debounce_and_error_isolation() {
            if !rerun::decide_logging_enabled(true) {
                return;
            }
            let dir = tempfile::tempdir().expect("temp dir");
            let run_id = "0000000000000a01";
            let (mut sink, captured) =
                start_with_capture(dir.path(), run_id, "ppo", vec!["cartpole".to_string()]);
            assert_eq!(
                sink.live_url().as_deref(),
                Some("rerun+http://127.0.0.1:9876/relay")
            );

            let t0 = TrialInfo::new(
                TrialKey {
                    env_idx: 0,
                    trial_idx: 0,
                },
                "cartpole".to_string(),
                10,
            );
            let t1 = TrialInfo::new(
                TrialKey {
                    env_idx: 0,
                    trial_idx: 1,
                },
                "cartpole".to_string(),
                20,
            );
            sink.on_trial_start(&t0);
            let ep0 = verify_stage_1_and_2(&mut sink, &captured, &t0);

            // Trial 0 finishes inside debounce window; `finished_dirty` carries
            // across to Trial 1.
            sink.run.as_mut().unwrap().live_bp.last_sent = Some(Instant::now());
            let mut r0 = TrialSummary::new(t0.key, "cartpole".to_string(), 10);
            r0.episodes.push(ep0);
            sink.on_trial_end(&t0, &r0);
            assert!(
                sink.run.as_ref().unwrap().live_bp.finished_dirty,
                "finish() must set finished_dirty when inside debounce window"
            );

            sink.on_trial_start(&t1);
            let ep1 = EpisodeSummary::new(Phase::Evaluation, 0, 14.0, 6, EpisodeStatus::Terminated);
            sink.on_episode(&t1, &ep1);
            sink.on_metrics(
                &t1,
                Boundary::EvaluationEpisode { index: 0, step: 10 },
                &[Metric::Scalar {
                    name: "rl/entropy".to_string(),
                    value: 0.7,
                }],
            );
            let old_instant = Instant::now()
                .checked_sub(Duration::from_secs(2))
                .expect("subtract 2s");
            sink.run.as_mut().unwrap().live_bp.last_sent = Some(old_instant);
            let mut r1 = TrialSummary::new(t1.key, "cartpole".to_string(), 20);
            r1.episodes.push(ep1);
            sink.on_trial_end(&t1, &r1);
            let after_t1 = DecodedLive::decode(&captured.lock());
            assert_eq!(after_t1.activations.len(), 3, "Stage 2 updated");
            assert!(
                after_t1
                    .view_titles_and_classes(&after_t1.activations[2])
                    .iter()
                    .any(|(title, _)| title == "rl/entropy")
            );

            let blocked_rbl = dir.path().join(run_id).join("ppo.rbl");
            std::fs::create_dir_all(&blocked_rbl).expect("block rbl path with dir");

            let mut suite_report = SuiteSummary::new("live-suite".to_string(), 1);
            suite_report.trials = vec![r0, r1];
            sink.on_suite_end(&suite_report);

            verify_stage_3_and_entities(&sink, &captured);
        }

        fn verify_stage_3_and_entities(sink: &RerunSink, captured: &Mutex<Vec<LogMsg>>) {
            assert!(
                sink.blueprint.is_none(),
                "disk .rbl write failed as expected"
            );
            let final_decoded = DecodedLive::decode(&captured.lock());
            assert_eq!(
                final_decoded.activations.len(),
                4,
                "Stage 3 blueprint must still be sent when disk .rbl write fails"
            );
            final_decoded.assert_all_activations_default_not_active();
            let final_views = final_decoded
                .view_titles_and_classes(final_decoded.activations.last().expect("stage 3"));
            assert!(
                final_views
                    .iter()
                    .any(|(title, cls)| title == "Summary" && cls == "TextDocument"),
                "Stage 3 blueprint must include Summary TextDocument view: {final_views:?}"
            );

            let entities = final_decoded.recording_entities();
            for expected in [
                "/metrics/episode_return/eval/cartpole/ppo/0",
                "/metrics/episode_return/eval/cartpole/ppo/1",
                "/metrics/episode_return/eval/cartpole/ppo/band/mean",
                "/metrics/rl/policy_loss/cartpole/ppo/0",
                "/env/cartpole/ppo/0/actor",
                "/summary/ppo",
            ] {
                assert!(
                    entities.contains(expected),
                    "expected live entity {expected} in captured ChunkStore: {entities:?}"
                );
            }
        }

        #[test]
        fn live_stage_1_prefers_coea_skeleton_when_coea_metrics_arrive_first() {
            if !rerun::decide_logging_enabled(true) {
                return;
            }
            let dir = tempfile::tempdir().expect("temp dir");
            let (mut sink, captured) = start_with_capture(
                dir.path(),
                "0000000000000a02",
                "coea",
                vec!["arena".to_string()],
            );
            let t0 = TrialInfo::new(
                TrialKey {
                    env_idx: 0,
                    trial_idx: 0,
                },
                "arena".to_string(),
                1,
            );
            sink.on_trial_start(&t0);
            sink.on_metrics(
                &t0,
                Boundary::Generation { generation: 1 },
                &[Metric::Scalar {
                    name: "coea/binding_fitness".to_string(),
                    value: 0.75,
                }],
            );

            let decoded = DecodedLive::decode(&captured.lock());
            assert_eq!(decoded.activations.len(), 1);
            decoded.assert_all_activations_default_not_active();
            let titles: BTreeSet<String> = decoded
                .view_titles_and_classes(&decoded.activations[0])
                .into_iter()
                .map(|(t, _)| t)
                .collect();
            assert!(
                titles.contains("coea/binding_fitness") && titles.contains("coea/best_fitness_a"),
                "Gen-1 CoEA Stage 1 must use CoEA skeleton: {titles:?}"
            );
            assert!(
                !titles.contains("ea/best_fitness"),
                "Gen-1 CoEA Stage 1 must not populate EA skeleton: {titles:?}"
            );
        }

        #[test]
        fn live_disabled_when_rerun_off_starts_no_server() {
            let dir = tempfile::tempdir().expect("temp dir");
            let mut sink = RerunSink::new(
                RerunConfig::new(dir.path(), "ppo").with_live(LiveConfig::new().with_port(0)),
            )
            .expect("sink");
            sink.enabled = false;
            sink.on_suite_start(&suite("0000000000000a03"));
            assert!(sink.live_url().is_none());
            assert!(sink.run.is_none());
        }

        #[test]
        fn live_stage_2_upgrades_to_3d_view_with_line_grid_and_tracking_entity_before_suite_end() {
            use rlevo_core::render::{Point3, Pose3};

            if !rerun::decide_logging_enabled(true) {
                return;
            }
            let dir = tempfile::tempdir().expect("temp dir");
            let (mut sink, captured) = start_with_capture(
                dir.path(),
                "0000000000000a04",
                "ppo",
                vec!["swimmer".to_string()],
            );
            let t0 = TrialInfo::new(
                TrialKey {
                    env_idx: 0,
                    trial_idx: 0,
                },
                "swimmer".to_string(),
                1,
            );
            sink.on_trial_start(&t0);

            // Frame 0 arrives with a 2-D part first, then Stage 1 fires on episode 0.
            let none = BTreeMap::new();
            let scene_2d = Scene::new().with_points("marker", [Point2::new(0.0, 0.0)]);
            sink.on_frame(
                &t0,
                &Frame::new(Phase::Evaluation, 0, 0, 0, None, &none, Some(&scene_2d)),
            );
            let ep0 = EpisodeSummary::new(Phase::Evaluation, 0, 5.0, 4, EpisodeStatus::Terminated);
            sink.on_episode(&t0, &ep0);

            let stage1 = DecodedLive::decode(&captured.lock());
            assert_eq!(stage1.activations.len(), 1, "Stage 1 sent");
            let stage1_views = stage1.view_titles_and_classes(&stage1.activations[0]);
            assert!(
                stage1_views
                    .iter()
                    .any(|(title, cls)| title == "swimmer, trial 0" && cls == "2D"),
                "Stage 1 starts with 2D frame view: {stage1_views:?}"
            );

            // Expire debounce, then deliver a 3-D frame with `camera_target` before `on_suite_end`.
            let expired = Instant::now()
                .checked_sub(Duration::from_secs(2))
                .expect("subtract 2s");
            sink.run.as_mut().unwrap().live_bp.last_sent = Some(expired);

            let scene_3d = Scene::new()
                .with_capsule3d(
                    "segment0",
                    Point3::new(-0.5, 0.0, 0.0),
                    Point3::new(0.5, 0.0, 0.0),
                    0.1,
                    Pose3::IDENTITY,
                )
                .with_camera_target("segment0");
            sink.on_frame(
                &t0,
                &Frame::new(
                    Phase::Evaluation,
                    0,
                    1,
                    1,
                    Some(1.0),
                    &none,
                    Some(&scene_3d),
                ),
            );

            let stage2 = DecodedLive::decode(&captured.lock());
            assert_eq!(
                stage2.activations.len(),
                2,
                "Stage 2 refresh must fire before on_suite_end when 3-D + camera_target arrive"
            );
            stage2.assert_all_activations_default_not_active();
            let stage2_bp_id = &stage2.activations[1].blueprint_id;
            let stage2_views = stage2.view_titles_and_classes(&stage2.activations[1]);
            assert!(
                stage2_views
                    .iter()
                    .any(|(title, cls)| title == "swimmer, trial 0" && cls == "3D"),
                "Stage 2 must upgrade frame view to 3D: {stage2_views:?}"
            );

            assert_stage2_3d_properties(&stage2, stage2_bp_id, "/env/swimmer/ppo/0/segment0");
        }

        fn assert_stage2_3d_properties(
            decoded: &DecodedLive,
            bp_id: &rerun::external::re_log_types::StoreId,
            expected_target: &str,
        ) {
            let bp_store = decoded.blueprints.get(bp_id).expect("stage 2 store");
            let entities: BTreeSet<String> = bp_store
                .all_entities_sorted()
                .iter()
                .map(ToString::to_string)
                .collect();
            assert!(
                entities.iter().any(|e| e.ends_with("/LineGrid3D")),
                "Stage 2 3-D view must include LineGrid3D: {entities:?}"
            );
            let tracking: Vec<String> = bp_store
                .iter_physical_chunks()
                .filter(|c| c.entity_path().to_string().ends_with("/EyeControls3D"))
                .flat_map(|c| {
                    c.iter_slices::<String>("EyeControls3D:tracking_entity".into())
                        .flatten()
                        .map(|s| s.to_string())
                        .collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(
                tracking,
                vec![expected_target.to_string()],
                "Stage 2 3-D view must track {expected_target}"
            );
        }

        /// Generation `on_scene` upgrades a live Stage 2 blueprint to include a
        /// 3-D spatial view carrying `VisibleTimeRanges` on `"generation"`.
        #[test]
        fn live_stage2_upgrades_on_generation_scene() {
            use rlevo_core::render::{Point3, Scene};

            if !rerun::decide_logging_enabled(true) {
                return;
            }

            let dir = tempfile::tempdir().expect("temp dir");
            let (mut sink, captured) = start_with_capture(
                dir.path(),
                "00000000000000f4",
                "ga",
                vec!["sphere".to_string()],
            );

            let t0 = TrialInfo::new(
                TrialKey {
                    env_idx: 0,
                    trial_idx: 0,
                },
                "sphere".to_string(),
                1,
            );
            sink.on_trial_start(&t0);

            // Stage 1 fires on generation 1 metrics before any scene arrives.
            sink.on_metrics(
                &t0,
                Boundary::Generation { generation: 1 },
                &[Metric::Scalar {
                    name: "ea/best_fitness".to_string(),
                    value: 4.0,
                }],
            );
            let stage1 = DecodedLive::decode(&captured.lock());
            assert_eq!(stage1.activations.len(), 1, "Stage 1 sent");

            // Expire debounce, then deliver a 3-D generation scene.
            let expired = Instant::now()
                .checked_sub(Duration::from_secs(2))
                .expect("subtract 2s");
            sink.run.as_mut().unwrap().live_bp.last_sent = Some(expired);

            let scene = Scene::new().with_valued_points3d(
                "population",
                [
                    (Point3::new(0.0, 0.0, 0.1), 1.0),
                    (Point3::new(1.0, 0.0, 0.5), 2.0),
                ],
            );
            sink.on_scene(&t0, Boundary::Generation { generation: 1 }, &scene);

            let stage2 = DecodedLive::decode(&captured.lock());
            assert_eq!(
                stage2.activations.len(),
                2,
                "Stage 2 must fire when generation scene arrives"
            );
            stage2.assert_all_activations_default_not_active();
            let stage2_bp_id = &stage2.activations[1].blueprint_id;
            let stage2_views = stage2.view_titles_and_classes(&stage2.activations[1]);
            assert!(
                stage2_views
                    .iter()
                    .any(|(title, cls)| title == "sphere, trial 0" && cls == "3D"),
                "Stage 2 must add 3D view for generation scene: {stage2_views:?}"
            );
            let bp_store = stage2.blueprints.get(stage2_bp_id).expect("stage 2 store");
            let entities: BTreeSet<String> = bp_store
                .all_entities_sorted()
                .iter()
                .map(ToString::to_string)
                .collect();
            assert!(
                entities.iter().any(|e| e.ends_with("/VisibleTimeRanges")),
                "Stage 2 generation 3-D view must include VisibleTimeRanges: {entities:?}"
            );
        }
    }
}
