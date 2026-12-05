---
project: rlevo
status: active
type: decision
date: 2026-12-05
tags: [adr, decision, architecture, rlevo-harness, rlevo-rerun, public-surface, breaking-change]
---

# ADR 0104: Harness results are summaries and event consumers are sinks

## Status

**Accepted (2026-12-05).**

Amends ADR [0088](0088-rename-rlevo-benchmarks-to-rlevo-harness.md) (which
renamed the crate from `rlevo-benchmarks` to `rlevo-harness` while leaving its
internal result and consumer names untouched).

## Context

After ADR 0088 renamed `rlevo-benchmarks` to `rlevo-harness`, and after the
static-HTML report stack and `.rec` recording layer were deleted in favour of
out-of-band telemetry sink crates such as `rlevo-rerun`, two naming
inconsistencies remained in `rlevo-harness`'s public API:

1. **Result types mixed pre-ADR-0088 and post-ADR-0088 terms.**
   `BenchmarkReport` still carried the word `Benchmark` from the old crate name,
   while the evaluator API around it uses `Suite` (`Suite`, `SuiteInfo`,
   `run_suite`) and the leaf result type is `EpisodeSummary`. The module
   `rlevo_harness::report` also sat in a directory (`src/report/mod.rs`) left
   over from the deleted HTML report emitter.
2. **Event consumers split between `Reporter` and `Sink`.**
   The harness callback trait was named `Reporter` with built-in
   implementations `LoggingReporter`, `JsonReporter`, and `MultiReporter`,
   whereas the flagship external implementation is `RerunSink` (and future
   adapters such as OpenTelemetry will follow the `*Sink` convention).

Because 0.7.0 already carries the breaking migration to out-of-band telemetry
sinks, unifying the harness vocabulary before 0.7.0 avoids introducing a second
breaking rename in a later release.

## Decision

1. **Rename `rlevo_harness::report` to `rlevo_harness::summary` (flat
   `src/summary.rs`) and align all result types on `*Summary`:**
   - `BenchmarkReport` → `SuiteSummary`
   - `TrialReport` → `TrialSummary`
   - `EpisodeSummary`, `Phase`, `Provenance` remain unchanged under
     `rlevo_harness::summary`.
   - Serialized JSON field names are unchanged, so 0.6.x JSON checkpoints and
     output files remain readable.
2. **Rename `rlevo_harness::reporter` to `rlevo_harness::sink` and align all
   event consumers on `*Sink`:**
   - `Reporter` → `RunSink` (avoiding collision with `futures::Sink`)
   - `LoggingReporter` (`reporter::logging`) → `LoggingSink` (`sink::logging`)
   - `JsonReporter` (`reporter::json`) → `JsonSink` (`sink::json`), with
     `JsonSink::summary(&self) -> Option<&SuiteSummary>`
   - `MultiReporter` → `MultiSink`
   - `Boundary` and `Frame` remain unchanged under `rlevo_harness::sink`.
3. **No deprecation aliases are kept.** All workspace crates, examples,
   `rlevo-algo` templates, and outside-in probes update in the same change.

## Consequences

- **Uniform hierarchy:** `SuiteSummary` → `TrialSummary` → `EpisodeSummary`,
  matching `Suite` / `Trial` / episode terminology throughout `rlevo-harness`.
- **Uniform sink ecosystem:** `RunSink` is implemented by `LoggingSink`,
  `JsonSink`, `MultiSink`, `RerunSink`, and any future telemetry sink crate.
- **Wire compatibility preserved:** Only Rust module/type names change; the
  JSON schema for `SuiteSummary` and checkpoints is byte-for-byte compatible
  with 0.6.1.
