# ADR 0122: `FrameStack<E, const K: usize>` Wrapper with Leading-Axis Layout

- **Status:** Accepted
- **Date:** 2026-12-29
- **Builds on:** [ADR 0044](0044-post-terminal-step-is-an-error.md), [ADR 0064](0064-observation-carries-no-serde-supertrait.md), [ADR 0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md), [ADR 0081](0081-a-public-item-needs-an-implementor-and-a-consumer.md), [ADR 0083](0083-episode-guard-is-a-core-contract-helper.md), [ADR 0090](0090-the-environment-contract-keeps-only-what-generic-code-reads.md), [ADR 0101](0101-observation-carries-no-rank.md), [ADR 0102](0102-the-contract-crate-has-no-tensor-conversion.md), [ADR 0103](0103-ascii-renderable-and-styled-text-render-are-removed.md)

## Context

Partially observable environments such as `MemoryEnv` (`[7, 7, 3]` occluded egocentric grid view) require temporal history to solve. Earlier pruning decisions removed `HistoryRepresentation` and `SufficientStatistic` from the core and replay-buffer contracts (ADR 0090), establishing that fixed-horizon history belongs as an environment wrapper beside `TimeLimit` in `rlevo-environments::wrappers` rather than as an extra trait on experience replay.

Designing a generic `FrameStack<E, const K: usize>` wrapper over rlevo's rank-free `Observation` contract (ADR 0101) poses four concrete design choices:

1. **Stacked tensor layout:** Prepending a leading axis `[K, ..O::SHAPE]` vs. flattening into a 1-D vector `&[K * product(O::SHAPE)]`.
2. **Const shape computation on stable Rust (`1.99.0`):** `Observation::SHAPE` is `const SHAPE: &'static [usize]`, and stable Rust lacks `generic_const_exprs` for `[usize; O::SHAPE.len() + 1]`.
3. **Frame ordering, initialization, and memory sharing:** Minimizing per-step and replay-buffer allocation costs when stacking high-dimensional observations (e.g. $7 \times 7 \times 3$ grids or $96 \times 96 \times 3$ frames), while keeping host-row finiteness checks fast (ADR 0067).
4. **Lifecycle safety:** Preserving `Snapshot` fields (`reward`, `status`, `metadata`) and post-terminal invariants even when wrapping unguarded outside environments or when `inner_mut()` is touched directly.

## Decision

### 1. Placement beside `TimeLimit` in `rlevo-environments::wrappers`

Add `crates/rlevo-environments/src/wrappers/frame_stack.rs`, re-exporting `FrameStack`, `FrameStackObservation`, and `MAX_INNER_RANK` from `rlevo_environments::wrappers`:

- `FrameStack<E: Environment, const K: usize>` wraps any `Environment` (no `HostRow` bound on the wrapper itself), exposing `new(env: E)`, `inner(&self) -> &E`, and `inner_mut(&mut self) -> &mut E` in parity with `TimeLimit`.
- `SceneSource` is forwarded directly to `self.inner.scene()` whenever `E: Environment + SceneSource`, so `Suite::with_scene(SceneSource::scene)` draws wrapped environments identically to unwrapped ones.
- **Rule 4 repetition disclosure:** `FrameStack` repeats `TimeLimit`'s hand-written `Environment` and `SceneSource` forwarding (~15 lines). No generic `EnvWrapper` trait or forwarding macro is introduced for two wrappers (ADR 0081).

### 2. Leading-axis `[K, ..O::SHAPE]` layout computed in a `const`

`FrameStackObservation<O, const K: usize>` implements `Observation` with leading-axis shape `[K, ..O::SHAPE]`:

- A `const fn` writes `[K, O::SHAPE[0], ..., O::SHAPE[r - 1]]` into a fixed-capacity associated constant `[usize; MAX_INNER_RANK + 1]` with `pub const MAX_INNER_RANK: usize = 7` (backing array of $8$ `usize`s, supporting inner ranks $0 \le r \le 7$, stacked observation ranks $1 \le r + 1 \le 8$, and batched model ranks $\text{BOR} \le 9$).
- `Observation::SHAPE` slices that promoted constant via `const { &Self::SHAPE_BUF }.split_at(O::SHAPE.len() + 1).0`, requiring zero `generic_const_exprs` on pinned Rust `1.99.0`.
- Raising the observation rank by $+1$ raises the downstream agent's `BOR` by $+1$ (e.g. `MemoryEnv`'s `[7, 7, 3]` becomes `[4, 7, 7, 3]` with $\text{BOR} = 5$), enforced at build time by each agent constructor's `O::SHAPE.len() + 1 == BOR` assertion (ADR 0101). Default MLP networks (`MlpQNetwork`, `MlpDistributionalQ`, etc.) already flatten arbitrary `BOR >= 2` via `flatten_batch`, while convolutional, 3-D conv, or temporal-attention networks receive intact frame and spatial axes.
- Both `K > 0` and `O::SHAPE.len() <= MAX_INNER_RANK` are enforced in `const` blocks on `FrameStack::new`, `FrameStackObservation`'s `Observation::SHAPE` evaluation, and (`K > 0`) `FrameStackObservation::latest`, making invalid stack depth or rank a build-time error (`E0080`). `compile_fail,E0080` doctests on `FrameStack::new` (both conditions), `FrameStackObservation`'s `SHAPE` (`K > 0`) and `FrameStackObservation::latest` (`K > 0`) verify the errors. The contract has a row in the `docs/rules.md` panic-contract table; `panic_contract_table_guard` checks only that the row names live items.

### 3. Oldest-first `Arc<O>` frame sharing and `HostRow` forwarding

- `FrameStackObservation<O, K>` encapsulates `frames: [Arc<O>; K]` in oldest-first order $[t - (K - 1), \dots, t]$ and exposes `frames(&self) -> &[Arc<O>; K]` and `latest(&self) -> &O`.
- `Clone` is implemented manually without an `O: Clone` bound, bumping $K$ `Arc` reference counts with zero payload copies and zero heap allocation.
- `reset` delegates `self.inner.reset()?` **first** (leaving buffer and guard untouched on error), wraps `obs_0` in a single `Arc<O>`, fills all $K$ slots with `Arc::clone`, resets the wrapper guard, and forwards `reward`, `status`, and `metadata` verbatim.
- `step` checks the wrapper's `EpisodeGuard` before delegating `self.inner.step(action)?` (leaving both `inner` and `frames` untouched on any error or post-terminal call), wraps the new observation in one `Arc<O>`, rotates the window left by $1$ (`buf.rotate_left(1); buf[K - 1] = next`, which is a valid no-op for $K = 1$), records `snap.status`, and forwards `reward`, `status`, and `metadata` verbatim. If `step` is called before `reset` (e.g. wrapping an already-reset environment), the window lazily seeds all $K$ slots with that first step's observation rather than panicking.
- `HostRow` is implemented conditionally for `O: HostRow`:
  - `write_host_row` appends each frame's host row oldest-first without clearing `buf`, emitting exactly $\prod_i \text{SHAPE}_i = K \cdot \prod_j O\text{::SHAPE}_j$ `f32` values in row-major order.
  - `row_is_finite` delegates `self.frames.iter().all(|f| f.row_is_finite(scratch))`, preserving $O(1)$-per-frame zero-write finiteness checks on integer-backed observations (`GridObservation`, `PixelObservation`, `CarRacing`) where agents check `row_is_finite` up to $3\times$ per environment step (ADR 0067).
- `Serialize` and `Deserialize` are omitted on `FrameStackObservation` (ADR 0064; no consumer persists stacked observations).

### 4. Wrapper-owned `EpisodeGuard`

Although `FrameStack` does not synthesise `EpisodeStatus::Truncated`, it holds its own 1-byte `EpisodeGuard`. This guarantees the post-terminal `StepAfterEpisodeEnd` contract even when wrapping an unguarded outside `Environment` and, once an episode has ended, blocks silent stale-frame mixing if a caller resets an inner environment directly via `inner_mut()` (such as `MemoryEnv::reset_with_seed`) without calling `FrameStack::reset()`. It does not detect a direct inner reset in the middle of an episode: the guard is still open, so the next `step` succeeds and its window mixes frames from both episodes. Calling `FrameStack::reset()` after such a reset is the caller's obligation, documented on `inner_mut`.

## Consequences

**Positive.**

- Enables fixed-horizon history on any `Environment` (including `FrameStack<MemoryEnv, 4>` with `DqnAgent` at $\text{BOR} = 5$, and composition with `TimeLimit` in both nesting orders) without reintroducing replay-buffer history traits.
- Preserves spatial/channel dimensions for convolutional and temporal models while staying compatible with rank-polymorphic default MLPs.
- Keeps per-step and replay-buffer memory cost at one `Arc<O>` allocation per step and zero deep clones of `O`.
- Preserves $O(1)$-per-frame `row_is_finite` checks for `u8`-backed grids and pixel observations.

**Public surface delta (`tools/public-surface.sh rlevo-environments`):**

| Crate | Lines before | Lines after | Delta |
|---|---:|---:|---|
| `rlevo-environments` | 1,590 | 1,603 | `+13` (`module frame_stack`, `const MAX_INNER_RANK`, `struct FrameStack`, `struct FrameStackObservation`, `FrameStack::{new, inner}`, `FrameStack::inner_mut` (`function` + `method`), `FrameStackObservation::{frames, latest}`, and the three `wrappers` re-exports) |

**Negative / accepted trade-offs.**

- Inner observations with rank $> 7$ cannot be stacked without raising `MAX_INNER_RANK` (an additive, backwards-compatible constant bump if ever needed).
- `FrameStackObservation` is constructed only by `FrameStack` (no public `from_frames` constructor) and omits `Serialize`/`Deserialize` until a concrete consumer requires them (ADR 0081).
- `FrameStack` duplicates ~15 lines of `TimeLimit`'s forwarding boilerplate rather than introducing a wrapper trait for two types.

## Alternatives considered

- **Flat stacked layout `&[K * product(O::SHAPE)]` ($\text{BOR} = 2$):** Rejected. Discards spatial and temporal axes so a convolutional or temporal-attention model would have to hard-code reshapes, whereas leading-axis `[K, ..O::SHAPE]` preserves structure and `MlpQNetwork` already flattens arbitrary `BOR` via `flatten_batch`.
- **Newest-first frame order `[t, t-1, ..., t-(K-1)]`:** Rejected. Oldest-first `[t-(K-1), ..., t]` matches Gymnasium `FrameStackObservation`, DeepMind Atari preprocessing, and causal sequence order for temporal models.
- **No `EpisodeGuard` on `FrameStack` (pure delegation):** Rejected. Leaves unguarded outside environments non-conformant and allows silent cross-episode frame leakage if `inner_mut().reset()` or `reset_with_seed()` is invoked after termination.
- **Panic on `step()` before `reset()`:** Rejected. Adds a runtime panic contract to `docs/rules.md` §4 for a call sequence `TimeLimit` and stateful environments permit; lazy seeding with `[obs_1; K]` is total and non-panicking while documenting that `reset()` should precede `step()`.
- **Exporting convenience helpers (`into_inner`, `Default`, `from_frames`, `oldest`):** Deferred under ADR 0081 until an in-tree consumer needs them.

## References

- [ADR 0044](0044-post-terminal-step-is-an-error.md) — post-terminal step guard on environments
- [ADR 0064](0064-observation-carries-no-serde-supertrait.md) — serde-free `Observation` and `Action` contracts
- [ADR 0067](0067-non-finite-observations-are-dropped-at-replay-ingestion.md) — `HostRow::row_is_finite` admission guard
- [ADR 0081](0081-a-public-item-needs-an-implementor-and-a-consumer.md) — public surface discipline
- [ADR 0083](0083-episode-guard-is-a-core-contract-helper.md) — shared `EpisodeGuard` in `rlevo-core`
- [ADR 0090](0090-the-environment-contract-keeps-only-what-generic-code-reads.md) — pruned environment contract (`Snapshot<O>`, wrappers beside `TimeLimit`)
- [ADR 0101](0101-observation-carries-no-rank.md) — rank-free `Observation::SHAPE` and `BOR` batch assertion
- [ADR 0102](0102-the-contract-crate-has-no-tensor-conversion.md) — Burn-free `HostRow` in `rlevo-core`
- [ADR 0103](0103-ascii-renderable-and-styled-text-render-are-removed.md) — `Scene` and `SceneSource` render seam
