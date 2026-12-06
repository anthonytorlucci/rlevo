//! Reserved for durable storage of suite summaries.
//!
//! This module is a placeholder for a future queryable backing store that
//! will persist [`SuiteSummary`]s (e.g. an append-only log, an embedded
//! database, or a cloud object-store adapter) beyond the single-file output
//! produced by `sink::json::JsonSink` (feature `json`).
//!
//! No contract exists in 0.1.0 and no public items should be added until
//! one is specified. Consumers should use `JsonSink` and [`checkpoint`]
//! for the summary-persistence paths that ship today.
//!
//! [`SuiteSummary`]: crate::summary::SuiteSummary
//! [`checkpoint`]: crate::checkpoint
