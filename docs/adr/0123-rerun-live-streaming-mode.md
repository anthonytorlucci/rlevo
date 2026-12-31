---
project: rlevo
status: active
type: decision
date: 2026-12-31
tags: [adr, decision, architecture, telemetry, rlevo-rerun, live, guards]
---

# ADR 0123: Opt-in loopback live streaming mode for `rlevo-rerun`

## Status

**Accepted (2026-12-31).**

Extends ADR [0105](0105-telemetry-sinks-are-adapter-crates.md) without modifying
its accepted text. Preserves ADR
[0096](0096-the-live-metrics-tui-is-deleted.md) (no in-process terminal or
browser UI), ADR [0010](0010-unify-on-parking-lot-across-viz-stack.md)
(`parking_lot::Mutex` for sink shared state), and `docs/rules.md` §10 (no viz
or sink dependencies in any production library crate or `rlevo` default build).

## Context

ADR [0105](0105-telemetry-sinks-are-adapter-crates.md) established `rlevo-rerun`
as an out-of-band adapter crate that writes `.rrd` trial recordings, cross-seed
bands, static Markdown summaries, and `.rbl` blueprints to disk for post-run
inspection in the external Rerun viewer. For long training runs, however,
researchers often want to watch learning curves and sampled 2-D environment
frames arrive in real time without polling files on disk or waiting for
`on_suite_end`.

Enabling live streaming introduces four constraints that must be reconciled
explicitly:

1. **Zero cost for offline consumers.** Hosting a Rerun gRPC proxy server
   requires `rerun/server` (`re_grpc_server`), which offline `.rrd` writers
   should never compile or link by default.
2. **No network exposure and no data loss.** A local research run must never
   expose an unauthenticated gRPC endpoint on `0.0.0.0`, must always write the
   complete on-disk `.rrd` / `.rbl` artifacts alongside the live stream, and
   must fall back cleanly to file-only mode if the configured port is occupied.
3. **Multi-stream suite fan-in.** `RerunSink` opens one `RecordingStream` per
   trial, plus streams for cross-seed bands and the run summary. Closing one
   trial stream must never tear down the suite's gRPC server.
4. **Bounded memory with zero viewer connected.** A headless run with live mode
   enabled and no viewer attached must remain non-blocking and bound the
   server's in-memory history for late-connecting viewers.

## Decision

### 1. Off-by-default `rlevo-rerun/live` feature and layering guard

- Add an off-by-default `live = ["rerun/server"]` feature to
  `crates/rlevo-rerun/Cargo.toml`. Default features remain empty (`rerun` stays
  at `default-features = false, features = ["sdk"]`).
- Add a 7th automated guard in `xtask/src/commands/guards.rs`,
  `rerun-defaults-reach-no-server`, verifying that `rlevo-rerun`'s default
  resolved dependency graph (`cargo tree -e normal,dev -p rlevo-rerun`) does
  not contain `re_grpc_server`.
- Enable `features: &["live"]` for `rlevo-rerun` in `xtask`'s `FAST_CRATES`
  table (`cargo xtask test-fast`) and add offline (`--no-default-features`) and
  live (`--features live`) clippy/test steps in `.github/workflows/crate-tests.yml`
  (`feature-orthogonality`).

### 2. Public surface and `#[non_exhaustive]` authorization

Under `#[cfg(feature = "live")]`, `rlevo-rerun` exposes:

- `pub struct LiveConfig` (`Debug, Clone, Copy, PartialEq, Eq`), with
  `DEFAULT_PORT: u16 = 9876`, `DEFAULT_MEMORY_LIMIT_BYTES: u64 = 256 * 1024 * 1024`,
  `pub port: u16`, `pub memory_limit_bytes: u64`, `const fn new()`, `Default`,
  and `const fn` setters `with_port(u16)` and `with_memory_limit_bytes(u64)`.
- `RerunConfig::live: Option<LiveConfig>` and `RerunConfig::with_live(LiveConfig) -> Self`.
- `RerunSink::live_url(&self) -> Option<String>`, returning
  `Some("rerun+http://127.0.0.1:<port>/proxy")` while a live suite server is
  active.

No Rerun types appear anywhere in `rlevo-rerun`'s public API (ADR 0105 Decision 3).

- **`#[non_exhaustive]` struct authorization (`docs/rules.md` §2):** This ADR
  explicitly authorizes `#[non_exhaustive]` on `LiveConfig` (extending the same
  pattern already used on `RerunConfig`), so future live-transport options
  (such as configurable debounce intervals, playback behavior, or explicit bind
  policies) can be added without breaking semver. Callers construct values with
  `LiveConfig::new()` / `LiveConfig::default()` and fluent `with_*` setters.
- **No `Validate` impl (`docs/rules.md` §4):** Every `(port: u16,
  memory_limit_bytes: u64)` combination is total and meaningful: `port == 0`
  requests an OS-assigned ephemeral loopback port, and `memory_limit_bytes == 0`
  maps directly to `MemoryLimit::ZERO` (disabling server history buffering while
  still broadcasting to live-connected viewers). Because `LiveConfig` has no
  invalid state, implementing `Validate` would add an always-`Ok` stub.

### 3. Suite-scoped `LiveServer` and `SharedLiveSink` fan-in

- **Loopback-only binding:** A single `const BIND_IP: &str = "127.0.0.1"` drives
  both the synchronous pre-bind `TcpListener` probe and `GrpcServerSink::new`.
  `LiveServer::url()` formats directly from raw `uri.origin.{scheme, host, port}`
  rather than `ProxyUri::to_string()` (which rewrites `0.0.0.0` to `127.0.0.1`),
  ensuring tests directly catch any non-loopback regression.
- **Startup readiness, ephemeral TOCTOU retry, and fixed-port reuse:**
  `LiveServer::start` verifies startup via `GrpcServerSink::flush_blocking(2s)`
  (verified in `re_grpc_server-0.43.2` to run after `ServerListener::bind` and
  drain with zero clients connected). When `port == 0`, transient
  `SinkFlushError::Failed` TOCTOU collisions retry up to 3 times. A
  process-local `parking_lot::Mutex<HashMap<u16, Instant>>` tracks loopback
  ports dropped by `LiveServer::drop` within a `250 ms` grace window so
  consecutive suites on one `RerunSink` or two sequential `RerunSink` instances
  rebind a fixed port cleanly while externally occupied ports fail immediately
  with zero delay.
- **Bind-error fallback and `RERUN=off`:** `LiveServer::start` runs in
  `on_suite_start` only when `self.enabled` (`RERUN != off`) and only after
  `create_dir_all(&run_dir)` succeeds. On bind success, `on_suite_start` logs
  `rerun rerun+http://127.0.0.1:<port>/proxy` via `tracing::info!`. On bind
  failure, it warns once and falls back to file-only mode (`live_url() == None`).
  `viewer_instructions()` remains strictly for opening persisted `.rrd` / `.rbl`
  files.
- **Fan-in without per-stream teardown:** Trial, band, and summary streams open
  via `RecordingStreamBuilder::set_sinks(vec![Box::new(FileSink::new(path)?),
  Box::new(shared.clone())])` where `SharedLiveSink(Arc<LiveServer>)` forwards
  `send`/`send_all`, clamps `flush_blocking` to `5 s` (warning at most once and
  returning `Ok(())` so live hiccups never hang `Duration::MAX` flushes or mask
  `FileSink` errors), reports `defers_finalization_to_shutdown() == false`, and
  treats `request_shutdown()` as a no-op.
- **Server lifetime:** `LiveServer` is owned by `Run` inside `RerunSink`. It
  stays alive after `on_suite_end` so late-connecting viewers can inspect the
  finished suite, and shuts down on the next `on_suite_start` (`leave_run()`) or
  `Drop for RerunSink`. `leave_run()` clears `self.kindless` and
  `run.state.trials` before dropping `run` so no pending or concurrent
  `TrialStream` handle can pin `Arc<LiveServer>` past `leave_run()`.

### 4. Live batching cadence

- Offline mode keeps `flush_tick = 10 s` (`OFFLINE_BATCHING`) for compact
  on-disk `.rrd` chunk framing.
- Live mode switches to `flush_tick = 200 ms` (`LIVE_BATCHING`) so curves and
  frames stream smoothly to connected viewers.
- Both apply `ChunkBatcherConfig::apply_env()`, so `RERUN_FLUSH_TICK_SECS`
  continues to override the batching interval in both modes.

### 5. Three-phase live blueprints

All live blueprints preserve `make_default: true, make_active: false`,
`TimeRange::EVERYTHING` on independent time axes (consistent with `#1228`),
`PlotLegend` pinned at `Corner2D::RightBottom`, and collapsed Selection Panel:

1. **Stage 1 (immediate skeleton):** On the first event that determines
   `TrialKind`, `RerunSink` clears dirty flags before snapshotting open/finished
   trials (pairing `Release`-after-write on `TrialStream::layout_dirty` with
   `AcqRel`-before-read on the consumer), unions observed metrics/frames/fans
   with `blueprint::skeleton_metrics` (`OVERVIEW_EPISODIC`, `ea/*` headlines, or
   `coea/*` headlines when any `coea/*` metric is present), and pushes a
   default blueprint (`has_summary = false`) immediately.
2. **Stage 2 (`500 ms` debounced structural refresh):** Checks elapsed time
   against the internal `500 ms` debounce window *before* draining
   `finished_dirty` or open trials' `layout_dirty` flags so discoveries inside
   the window are never lost. Recomputes `blueprint::layout` only when dirty,
   and sends a refreshed blueprint only when `env_layouts != last_layouts`
   (without bumping `last_sent` on no-op checks).
3. **Stage 3 (final blueprint & unconditional flush):** In `on_suite_end`,
   builds the exact data-matched final blueprint (no speculative skeleton,
   including the Markdown `Summary` tab when `summary::write` succeeds) once,
   writes `<label>.rbl`, and pushes the same built blueprint to `LiveServer`
   even if writing `<label>.rbl` to disk fails, followed by an unconditional
   `server.flush()`.

## Dependency Cones

Measured on `aarch64-apple-darwin` (2026-12-31) with
`cargo tree -e normal --prefix none -f "{p}" -p rlevo-rerun [flags] | awk '{print $1}' | sort -u | wc -l`:

| Configuration | Unique normal packages | Delta vs. default |
|---|---:|---:|
| `rlevo-rerun` (default, `rerun/sdk`) | 348 | — |
| `rlevo-rerun --features live` (`rerun/sdk,server`) | 354 | $+6$ (`re_grpc_server`, `serde_urlencoded`, `signal-hook-registry`, `tonic-web`, `tower-http`, `wildmatch`) |

Offline consumers and the workspace default build compile zero of these 6
server crates, enforced on every PR by `rerun-defaults-reach-no-server`.

## Empirical Verification

### SV2 5-minute `--release` memory soak (no viewer connected)

Run on `aarch64-apple-darwin` (`rustc 1.99.0`, `LiveConfig::default()` at
`127.0.0.1:9876`, `memory_limit_bytes = 256 MiB`, zero connected viewers)
logging continuous RL episodes, 4 scalar metrics per episode, and
incompressible $256 \times 256 \times 3$ RGB + 2-D point frames for $300.7\,\text{s}$:

| Metric | Observed value |
|---|---|
| Duration | $300.7\,\text{s}$ |
| Episodes / scalar series rows logged | $12{,}313$ episodes ($49{,}252$ RL scalar metrics + return/length) |
| Frames logged | $2{,}500$ incompressible $256 \times 256 \times 3$ RGB frames + 2-D points |
| On-disk `.rrd` size | $493.72\,\text{MiB}$ (nearly $2\times$ the $256\,\text{MiB}$ live history cap) |
| Max single-call latency (overall) | $14.935\,\text{ms}$ |
| Steady-state 15 s interval max latency | $0.119$–$3.064\,\text{ms}$ ($0.358\,\text{ms}$ in final window) |
| `phys_footprint` RSS trajectory | $5.95\,\text{MiB}$ ($t=0$) $\to$ $380.70\,\text{MiB}$ ($t=150\,\text{s}$, slope $\approx +35\,\text{MiB}/15\,\text{s}$) $\to$ eviction active $\to$ $541.64\,\text{MiB}$ ($t=300\,\text{s}$, final slope $+7.6\,\text{MiB}/15\,\text{s}$) |
| Post-run `.rrd` integrity (`ChunkStore::from_rrd_reader`) | $2{,}500 / 2{,}500$ frames and $12{,}313 / 12{,}313$ episodes intact; `.rbl` and `.summary.rrd` present |

`re_grpc_server-0.43.2` enforces `memory_limit_bytes` strictly by tracked
protobuf `SizeBytes` FIFO eviction over `disposable` temporal chunks while
retaining `persistent` store headers and blueprints (also verified in `<2 s` by
`tests/live.rs::non_blocking_without_viewer_and_memory_limit_eviction`).
Process `phys_footprint` sits above the `256 MiB` server byte cap due to macOS
allocator arena retention under repeated `200 KiB`–`4 MiB` churn plus
`FileSink`'s per-chunk RRD footer metadata.

### Wire & viewer verification

- Automated loopback gRPC client tests (`crates/rlevo-rerun/tests/live.rs`,
  connecting `re_grpc_client::read::stream` over `127.0.0.1`) verify multi-trial
  fan-in, `UpdateLayer` delivery, cross-seed bands, static Markdown summaries,
  `make_default: true, make_active: false` on every `BlueprintActivationCommand`,
  `200 ms` vs. `RERUN_FLUSH_TICK_SECS=10` cadence, FIFO temporal eviction,
  `RERUN=off`, and fixed-port reuse across consecutive suites, sequential
  `RerunSink` instances, and active gRPC clients.
- All 8 `S111` writer mutants (non-loopback bind, `make_active: true`, omitted
  Stage 1, omitted Stage 2, omitted live fan-in on band/summary, early server
  teardown on Trial 0, `10 s` live cadence, and skipped `FileSink`) were
  verified to fail their respective tests.
- On the verification host, the installed `rerun-cli` binary was `0.47.0`
  (outside Rerun's adjacent-minor compatibility window for SDK `0.43.2`), so
  GUI rendering of sequential `make_default: true, make_active: false` updates
  in `rerun-cli@0.43.2` was not visually captured in this PR; callers running
  the matching `rerun-cli@0.43.2` binary can trigger "Reset to default
  blueprint" in the viewer if an earlier cached layout already exists for the
  application ID.

## Consequences

- **Interactive live monitoring with zero offline penalty:** Researchers who add
  `rlevo-rerun = { ..., features = ["live"] }` can watch multi-seed training
  runs live in the Rerun viewer at `rerun+http://127.0.0.1:<port>/proxy` while
  keeping complete on-disk `.rrd` / `.rbl` recordings; offline consumers pay
  zero server build or dependency cost.
- **No production-crate leakage:** `rlevo-core`, `rlevo-harness`, and `rlevo`
  remain completely unaware of live streaming or gRPC.
- **Trade-off accepted:** At `200 ms` `flush_tick`, live `.rrd` files contain
  more chunks (and slightly larger framing + footer overhead) than `10 s`
  offline files; users who want compact archival files can run `rerun rrd
  optimize` post-run or override `RERUN_FLUSH_TICK_SECS`.

## Alternatives considered

- **Make `live` a default feature of `rlevo-rerun`:** Rejected. Offline batch
  and CI recording users should not compile `re_grpc_server` (`+6` crates) when
  only writing `.rrd` files.
- **Bind `0.0.0.0` by default (matching `GrpcServerSink` docs):** Rejected.
  Training runs carry environment observations, hyperparameters, and provenance;
  binding strictly to `127.0.0.1` avoids accidental LAN exposure.
- **Drop on-disk `FileSink` when live mode is enabled:** Rejected. Live mode
  uses bounded FIFO history (`256 MiB`) and cannot replace durable post-run
  `.rrd` / `.rbl` artifacts.
- **Send live blueprints with `make_active: true`:** Rejected. Forcing active
  blueprints overwrites a researcher's in-progress viewer edits on every Stage 2
  refresh; `make_default: true, make_active: false` matches offline `.rbl`
  semantics.
- **Expose `RerunSink::stop_live()` or `LiveConfig::blueprint_debounce_ms`:**
  Deferred. Tying server lifetime to `Run` (`leave_run()` / `Drop`) and keeping
  the `500 ms` debounce internal avoids premature API surface; `#[non_exhaustive]`
  on `LiveConfig` leaves room to add tuning knobs non-breakingly if real usage
  calls for them.

## References

- ADR [0105](0105-telemetry-sinks-are-adapter-crates.md) — Telemetry sinks are
  out-of-band adapter crates
- ADR [0096](0096-the-live-metrics-tui-is-deleted.md) — The live metrics TUI is
  deleted
- ADR [0010](0010-unify-on-parking-lot-across-viz-stack.md) — Unify on
  `parking_lot` across the viz stack
- Rerun Rust SDK `0.43.2` documentation: `GrpcServerSink`, `ServerOptions`,
  `MemoryLimit`, and `RecordingStreamBuilder::set_sinks`
  (<https://docs.rs/rerun/0.43.2/rerun/>)
