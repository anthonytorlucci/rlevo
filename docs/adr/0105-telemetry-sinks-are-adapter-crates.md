---
project: rlevo
status: active
type: decision
date: 2026-12-05
tags: [adr, decision, architecture, telemetry, visualisation, rlevo-harness, rlevo-rerun, guards]
---

# ADR 0105: Telemetry sinks are out-of-band adapter crates

## Status

**Accepted (2026-12-05).**

Supersedes the post-run visualisation product of ADR
[0013](0013-metrics-only-live-tui.md) (its part 4 was superseded by ADR
[0103](0103-ascii-renderable-and-styled-text-render-are-removed.md)), ADR
[0014](0014-episode-record-schema-versioning.md) (the `.rec` record schema),
and ADR [0015](0015-canonical-metrics-registry-crate.md) (the
`rlevo-metrics-registry` leaf crate), and retires the remaining viz-tier
mechanisms of ADRs
[0007](0007-visualisation-crates-isolated-from-production-crates.md) and
[0008](0008-three-tier-visualisation-ratatui-live-static-report.md) (previously
narrowed by ADR 0013). ADR
[0009](0009-move-styled-render-into-rlevo-core.md) was superseded by ADR 0103.
ADR [0010](0010-unify-on-parking-lot-across-viz-stack.md)'s `parking_lot` lock
convention continues to apply to sink shared state.

## Context

After ADR [0096](0096-the-live-metrics-tui-is-deleted.md) removed the live
terminal dashboard, `rlevo` still maintained a bespoke post-run visualisation
stack across four crates: an on-disk bincode `.rec` writer in
`rlevo-harness/src/record/`, five per-family payload traits in `rlevo-core`,
35 `RecordedEnvFamily` implementations behind an optional `rlevo-harness`
dependency in `rlevo-environments`, a shared `no_std` metric-name crate
(`rlevo-metrics-registry`), a static-HTML bundler (`rlevo-harness/src/report/{html,replay}.rs`),
and a 6,000-line Leptos/WASM browser client (`rlevo-benchmarks-report-client`).

Maintaining a custom browser viewer and binary wire format inside the
repository pulled engineering time away from evolutionary and reinforcement
learning algorithms, duplicated charting and 2-D playback infrastructure
already solved by dedicated telemetry viewers, and forced every library crate
to carry optional recording plumbing or payload adapters.

Replacing that bespoke stack with pure-data seams in `rlevo-core` and
`rlevo-harness` — consumed by external adapter crates — separates simulation
and evaluation cleanly from visualisation and transport.

## Decision

1. **Telemetry sinks are separate, published adapter crates.**
   A sink implements `rlevo_harness::sink::RunSink` and carries the harness's
   pure-data values — per-episode summaries (`EpisodeSummary`), per-boundary
   metrics (`Metric`), sampled 2-D environment frames
   (`rlevo_core::render::Scene` / `SceneSource`), trial identity, canonical
   task fingerprints (`Suite::with_task` / `TrialUnit::with_task` /
   `task_fingerprint`), and build provenance (`Provenance`) — to a format or
   viewer that `rlevo` does not define.
2. **Each sink depends on `rlevo-core` and `rlevo-harness`, and nothing depends
   on a sink.**
   No library crate and neither `rlevo` nor its optional features depend on a
   sink crate. A consumer adds a sink explicitly beside the umbrella (e.g.,
   `cargo add rlevo rlevo-rerun`). Adding a second sink such as an
   OpenTelemetry adapter (`rlevo-otel`) follows the exact same rule with no
   change to the core or harness contracts.
3. **Backend isolation and independent release lines.**
   Each sink pins its backend with a caret within one minor version, exposes
   none of the backend's types in its public API, and ships on its own release
   line tracking that backend's minor versions (`rlevo-rerun` starts at
   `0.1.0` alongside `rlevo 0.7.0`).
4. **Two artifacts with distinct roles.**
   - **`SuiteSummary` JSON (`JsonSink`):** the durable, sink-free text
     artifact carrying metrics, evaluation episode summaries, task
     fingerprints, and build provenance.
   - **Sink recordings (`.rrd` + `.rbl` blueprints via `rlevo-rerun`):** the
     interactive inspection artifact (curves, cross-seed bands, population
     fans, per-update diagnostics via `UpdateLayer`, and 2-D scene playback).
     Because Rerun guarantees `.rrd` readability across adjacent minor versions
     only, the JSON summary remains the long-term archival record.
5. **Distinguish viz dependencies from telemetry sink dependencies.**
   - **Viz dependencies** draw (own a terminal, window, DOM, or image encoder:
     `ratatui`, `crossterm`, `leptos`, `axum`, `wasm-bindgen`, chart crates).
     They are banned from every production crate (`rlevo-core`,
     `rlevo-environments`, `rlevo-reinforcement-learning`, `rlevo-evolution`,
     `rlevo-hybrid`, `rlevo-harness`, `rlevo`), with no feature-gate exception.
   - **Telemetry sink dependencies** transport (write a file or socket that an
     external viewer reads, such as `rerun` with `sdk` features only). They are
     permitted only inside the dedicated adapter crate named for that backend
     (`rlevo-rerun`, later `rlevo-otel`). Where a transport backend pulls a
     viz-listed package transitively (`rerun` reaches `axum` under its gRPC
     transport and `crossterm` under a table printer), the adapter crate may
     reach that package **only** through its backend, never through a direct or
     alternate path.
6. **Enforced by `cargo xtask guards`.**
   Every pull request runs six automated guards:
   - `evolution-names-no-environment`: `rlevo-evolution` never names the
     environment contract (ADR 0002).
   - `only-umbrella-and-sinks-depend-on-harness`: no published crate depends on
     `rlevo-harness` except `rlevo` and sink adapter crates (`rlevo-rerun`).
   - `umbrella-defaults-carry-no-viz`: `rlevo`'s default features enable no
     viz, recording, or sink feature.
   - `published-graphs-reach-no-viz`: no published crate's normal or dev graph
     at default features reaches `ratatui`, `crossterm`, `leptos`, `axum`,
     `wasm-bindgen`, or `rerun`; `rlevo-rerun` alone may reach `rerun`, and
     may reach a viz-listed package only through `rerun` (verified via
     `cargo tree --prune rerun`).
   - `no-manifest-names-a-terminal-ui`: no workspace manifest names `ratatui`
     or `crossterm` in any section or behind any feature (ADR 0096).
   - `katex-headers-identical`: all crate `katex-header.html` copies stay
     byte-identical.
7. **Retirement of the legacy consumer stack.**
   Once `rlevo-rerun` reached feature parity (verified by read-back tests with
   writer mutants and outside-in BYOE/BYOA probes), the legacy stack was
   removed across four steps: `rlevo-benchmarks-report-client`, the
   static-HTML emitter and `viz-report`, `rlevo_harness::record` +
   `RecordedEnvFamily` + `*PayloadSource` + `AsciiRenderable` (ADR 0103) +
   `PopulationObserver`, and `rlevo-metrics-registry` (which remains unyanked
   at `0.6.1` on crates.io with no successor).

## Dependency Cones

Measured on `aarch64-apple-darwin` (2026-12-05) with
`cargo tree --offline -e normal --prefix none -p <crate> | awk '{print $1}' | sort -u | wc -l`
(unique package names, root crate included):

| Package(s) | Unique normal dependencies |
|---|---:|
| `rlevo-harness` (default) | 32 |
| `rlevo-environments` (default) | 68 |
| `rlevo` (default) | 195 |
| `rlevo-rerun` (default, `rerun = "0.43.2"`, `features = ["sdk"]`) | 348 |
| `rlevo` + `rlevo-rerun` together | 451 (+256 over `rlevo` alone) |

Keeping `rlevo-rerun` outside `rlevo` spares every consumer that does not need
interactive Rerun recordings from compiling those 256 additional packages.

## Consequences

- **Lean library crates:** `rlevo-core` depends on no Burn and no viewer;
  `rlevo-environments` has no dependency on `rlevo-harness`; `rlevo-harness`
  has no optional `record`/`report` features and no visualisation dependencies;
  the workspace drops over 20,000 lines of bespoke reporting/client code.
- **Extensible telemetry:** Adding a new backend (for example OpenTelemetry)
  requires one new adapter crate implementing `RunSink`, with zero changes to
  `rlevo-core`, `rlevo-environments`, `rlevo-evolution`, `rlevo-reinforcement-learning`,
  `rlevo-hybrid`, `rlevo-harness`, or `rlevo`.
- **Trade-off accepted:** There is no built-in single-file offline HTML report
  and no `.rec` (format 7) reader; users inspect `.rrd` files in the Rerun
  viewer (installed via `rerun-cli`) and archive structured results as JSON via
  `JsonSink`.
