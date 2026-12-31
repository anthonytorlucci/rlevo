//! [`RerunSink`], its configuration and its error.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use rlevo_harness::metrics::{Metric, is_harness_reserved};
use rlevo_harness::sink::{Boundary, Frame, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};

use crate::band::{self, BandFile, EnvSeries};
use crate::blueprint;
use crate::fan::{self, FanView};
use crate::registry::{self, RunState};
use crate::summary::{self, SummaryInput};
use crate::trial::{
    FrameView, TrialIdentity, TrialKind, TrialStream, application_id, env_name, env_names,
    file_safe, sequence, trial_file_name,
};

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
}

impl RerunConfig {
    /// A configuration that writes to `output_dir` under `run_label`.
    #[must_use]
    pub fn new(output_dir: impl Into<PathBuf>, run_label: impl Into<String>) -> Self {
        Self {
            output_dir: output_dir.into(),
            run_label: run_label.into(),
        }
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

/// The run a sink is recording.
#[derive(Debug)]
struct Run {
    id: String,
    dir: PathBuf,
    state: Arc<RunState>,
    /// The process's count of stray update events when the run began.
    strays_before: u64,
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
    metric_names: BTreeMap<String, BTreeSet<(String, Option<&'static str>)>>,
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
        if let Some(run) = self.run.take() {
            registry::unregister(&run.id, &run.state);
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
            match band::write(&path, &file, &bands) {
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
    fn with_earlier_metrics(
        &self,
        report: &SuiteSummary,
    ) -> BTreeMap<String, BTreeSet<(String, Option<&'static str>)>> {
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
        let has_summary = match summary::write(&summary_path, &summary_input) {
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
        match blueprint::write(&path, kind, &app_id, label, &env_layouts, has_summary) {
            Ok(()) => self.blueprint = Some(path),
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
        self.run = Some(Run {
            id: suite.run_id.clone(),
            dir,
            state: registry::register(&suite.run_id),
            strays_before: registry::strays(),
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
        let stream = Arc::new(TrialStream::new(identity, &run.dir));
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
    }

    fn on_metrics(&mut self, trial: &TrialInfo, at: Boundary, metrics: &[Metric]) {
        let (kind, times): (TrialKind, Vec<(&'static str, i64)>) = match at {
            Boundary::TrainingEpisode { index, step } => (
                TrialKind::Episodic,
                vec![
                    ("episode", sequence(index as u64)),
                    ("step", sequence(step)),
                ],
            ),
            Boundary::EvaluationEpisode { index, step } => (
                TrialKind::Episodic,
                vec![
                    ("eval_episode", sequence(index as u64)),
                    ("step", sequence(step)),
                ],
            ),
            Boundary::Generation { generation } => (
                TrialKind::Generation,
                vec![("generation", sequence(generation as u64))],
            ),
            // A boundary this version does not know has no timeline to log on.
            _ => return,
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
    }

    /// `true` while a run is being recorded.
    fn wants_frames(&self) -> bool {
        self.run.is_some()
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
            (_, Some(kind)) => self.finish(&ended, kind),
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
}
