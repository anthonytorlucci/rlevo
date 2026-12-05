//! JSON-file [`RunSink`] that buffers the suite and writes one document on completion.
//!
//! [`JsonSink`] ignores trial-level and episode-level callbacks; it
//! only captures the [`SuiteSummary`] delivered via `on_suite_end` and
//! pretty-prints it to a configurable output path. Parent directories are
//! created automatically.
//!
//! Write failures are surfaced through [`JsonSink::write_error`] rather
//! than propagating an error from `on_suite_end`, because [`RunSink`] trait
//! methods are infallible. Check this accessor after suite completion if
//! confirmation of a successful write is important.
//!
//! Requires the `json` feature (enables `serde` derives on summary types).
//!
//! [`RunSink`]: crate::sink::RunSink
//! [`SuiteSummary`]: crate::summary::SuiteSummary

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::sink::RunSink;
use crate::suite::{SuiteInfo, TrialInfo};
use crate::summary::{EpisodeSummary, SuiteSummary, TrialSummary};

/// [`RunSink`] that serialises the finished suite to a JSON file.
///
/// Only the final [`SuiteSummary`] is captured; intermediate
/// trial/episode events are discarded. The file is written atomically
/// (create → flush) in [`on_suite_end`]; if the write fails the error is
/// stored internally and retrievable via [`write_error`].
///
/// [`RunSink`]: crate::sink::RunSink
/// [`SuiteSummary`]: crate::summary::SuiteSummary
/// [`on_suite_end`]: crate::sink::RunSink::on_suite_end
/// [`write_error`]: JsonSink::write_error
#[derive(Debug)]
pub struct JsonSink {
    output_path: PathBuf,
    last_suite: Option<SuiteInfo>,
    last_summary: Option<SuiteSummary>,
    write_error: Option<String>,
}

impl JsonSink {
    /// Creates a `JsonSink` that will write output to `output_path`.
    ///
    /// Parent directories of `output_path` are created on first write if
    /// they do not already exist.
    #[must_use]
    pub fn new(output_path: impl Into<PathBuf>) -> Self {
        Self {
            output_path: output_path.into(),
            last_suite: None,
            last_summary: None,
            write_error: None,
        }
    }

    /// Returns the buffered summary (available after `on_suite_end`).
    #[must_use]
    pub fn summary(&self) -> Option<&SuiteSummary> {
        self.last_summary.as_ref()
    }

    /// Returns the path the sink will write (or has written) the JSON file to.
    #[must_use]
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// Returns the write error from `on_suite_end`, if one occurred.
    ///
    /// `None` means either the suite has not ended yet or the write succeeded.
    #[must_use]
    pub fn write_error(&self) -> Option<&str> {
        self.write_error.as_deref()
    }

    fn write_document(&self) -> io::Result<()> {
        if let Some(parent) = self.output_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let summary = self
            .last_summary
            .as_ref()
            .ok_or_else(|| io::Error::other("no summary buffered"))?;
        let file = File::create(&self.output_path)?;
        let mut w = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut w, summary).map_err(io::Error::other)?;
        w.flush()?;
        Ok(())
    }
}

impl RunSink for JsonSink {
    fn on_suite_start(&mut self, suite: &SuiteInfo) {
        self.last_suite = Some(suite.clone());
    }

    fn on_trial_start(&mut self, _trial: &TrialInfo) {}

    fn on_episode(&mut self, _trial: &TrialInfo, _ep: &EpisodeSummary) {}

    /// The JSON document holds each trial's last read, which the summary
    /// already carries.
    fn wants_metrics(&self) -> bool {
        false
    }

    fn on_trial_end(&mut self, _trial: &TrialInfo, _summary: &TrialSummary) {}

    fn on_suite_end(&mut self, summary: &SuiteSummary) {
        self.last_summary = Some(summary.clone());
        if let Err(e) = self.write_document() {
            self.write_error = Some(e.to_string());
        }
    }
}
