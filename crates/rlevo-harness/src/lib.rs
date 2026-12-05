//! Reproducible evaluation harness for `rlevo`.
//!
//! The umbrella re-exports this crate as `rlevo::harness`. Through 0.5.0 it
//! was named `rlevo-benchmarks` (ADR 0088).
//!
//! The shared trait surface (`Environment`, `Agent`, `GenerationProbe`,
//! `Landscape`, `SeedStream`) lives in
//! `rlevo-core`. This crate provides everything needed to drive those traits
//! and produce structured summaries:
//!
//! - [`evaluator`] — trial-level parallel runner (rayon) with checkpoint resume.
//! - [`suite`] — grouping and factory type for environments under test.
//! - [`metrics`] — core statistics (return, length, throughput), EA metrics, and
//!   RL metric name constants.
//! - [`metrics_registry`] — shared registry for metric name constants used
//!   across evaluator and sinks.
//! - [`sink`] — event-sink trait ([`sink::RunSink`]) plus `logging` and `json` sinks.
//! - [`summary`] — in-memory summary types written by the evaluator.
//! - [`checkpoint`] — atomic partial-summary persistence for crash recovery.
//! - [`task`] — the task fingerprint that says two runs faced the same task.

pub mod checkpoint;
pub mod evaluator;
pub mod metrics;
pub mod metrics_registry;
pub mod sink;
#[doc(hidden)]
pub mod storage;
pub mod suite;
pub mod summary;
pub mod task;

// The build script's commit rules, compiled here only so they are tested.
#[cfg(test)]
mod build_provenance;

/// Flat crate-root re-export of the drive seam for self-paced work.
///
/// Lets callers write `rlevo_harness::GenerationProbe` without navigating
/// to `rlevo_core::evaluation`. Episodic work needs no such re-export: it is
/// driven through `rlevo_core::environment::Environment` directly.
pub use rlevo_core::evaluation::GenerationProbe;
