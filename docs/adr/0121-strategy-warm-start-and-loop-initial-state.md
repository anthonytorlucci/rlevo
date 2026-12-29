# ADR 0121: `WarmStartStrategy` capability trait and `EvolutionaryLoop::with_initial_state`

- **Status:** Accepted
- **Date:** 2026-12-29
- **Builds on:** [ADR 0016](0016-memetic-wrapper-and-local-search-seam.md), [ADR 0021](0021-cma-es-placement-and-self-contained-strategy.md), [ADR 0029](0029-host-rng-seeding-convention.md), [ADR 0080](0080-library-crates-select-no-burn-backend.md), [ADR 0081](0081-a-public-item-needs-an-implementor-and-a-consumer.md), [ADR 0085](0085-the-generation-loop-is-named-evolutionary-loop.md), [ADR 0093](0093-the-backend-is-a-runtime-device.md), [ADR 0120](0120-off-policy-actor-capabilities-erl-and-gradient-local-search.md)

## Context

Receding-horizon evolutionary planners (such as evolutionary Model Predictive Control in E6 `inverted_pendulum_mpc` and world-model planning in E5 `pusht_world_model_mpc`) search over a flat action-sequence genome of length $D = H \cdot \text{shift}$, where $H$ is the planning horizon and $\text{shift}$ is the action component width (`A::COMPONENTS`). At each environment decision step:

1. Re-initializing the search distribution from scratch wastes the converged action plan from the previous decision step and forces a large per-step generation budget.
2. `CmaEsConfig` and `CmsaEsConfig` carry no initial-mean field — `Strategy::init` samples $m^0$ uniformly in `params.bounds`, while all adaptive state lives in `Strategy::State` (ADR 0021).
3. `EvolutionaryLoop::reset()` (and therefore `GenerationProbe::begin()`) always called `Strategy::init`, offering no way to seed a loop from a prepared state while preserving bit-identical replayability across repeated `reset()` / `begin()` calls (ADR 0085).
4. Adding a warm-start method directly to `Strategy` would break every existing and outside strategy implementation (such as `byoa-1b` and `rlevo-algo-strategy`), even though most strategies (binary GA, CGP, GEP, NEAT, ArchNAS) have no receding-horizon warm-start semantics.

## Decision

### 1. Opt-in `WarmStartStrategy` capability trait beside `Strategy`

Add `WarmStartStrategy: Strategy` in `rlevo_evolution::strategy` (re-exported at crate root as `rlevo_evolution::WarmStartStrategy`; not added to `rlevo::prelude`, matching capability traits such as `LocalSearch` and `ProbabilityModel`):

```rust
pub trait WarmStartStrategy: Strategy {
    fn warm_start(
        &self,
        params: &Self::Params,
        prev: &Self::State,
        shift: usize,
        rng: &mut dyn Rng,
        device: &Device,
    ) -> Self::State;
}
```

- `Strategy` itself is unchanged, keeping outside strategy authors (`byoa-1b`, `rlevo-algo-strategy`) unaffected.
- `warm_start` mirrors `Strategy::init` by taking `rng: &mut dyn Rng` and `device: &Device` so `shift >= D` or non-finite prior states can cleanly fall back to `Strategy::init` and so future tensor-state strategies (ES, GA, DE, CEM) can allocate or resample on `device` without a breaking signature change (ADR 0029, ADR 0080).
- Borrowing `prev: &Self::State` lets callers pass `evo_loop.state().expect(...)` directly without an intermediate clone.

### 2. Zero-order-hold mean shift and adaptive-state reset

Shipped evolution strategies share a crate-internal `shift_mean_zoh(prev_mean, shift)` helper:

- **`shift == 0`:** preserves `prev.mean()` verbatim while resetting adaptive state (supports stationary re-optimisation with fresh covariance and step size).
- **$0 < \text{shift} < D$:** shifts left to `prev.mean()[shift..]` and fills the trailing `shift` entries by cycling the surviving tail block `&prev.mean()[D - shift.min(D - shift)..]`. For every $2 \cdot \text{shift} \le D$ (all receding-horizon layouts with $H \ge 2$), this repeats the final `shift`-element action block verbatim (standard zero-order hold in PETS / TD-MPC / MJPC); for $D / 2 < \text{shift} < D$, cycling only the surviving suffix avoids resurrecting discarded prefix coordinates. When $0 \le \text{shift} < D$ and `prev.mean()` is finite, `warm_start` is purely deterministic, draws nothing from `rng`, and never touches `params.bounds` (safe even on unbounded `Bounds`).
- **$\text{shift} \ge D$ or any non-finite entry in `prev.mean()`:** falls back to `self.init(params, rng, device)`, inheriting `init`'s RNG draw and finite-bounds expectation.
- **Dimension mismatch (`prev.mean().len() != params.genome_dim`):** panics loudly as a programming error (documented in `# Panics` and `docs/rules.md` §4).
- **Adaptive reset:** resets `cov` to $I$, `sigma` to `params.initial_sigma`, `generation` to `0` (also required by CMA-ES's Heaviside stall denominator after resetting $p_\sigma = 0$), `best_genome` to `None`, and `best_fitness` to $-\infty$ (plus $p_\sigma = 0$, $p_c = 0$, and `eig = None` on `CmaEs`; `offspring_sigmas = Vec::new()` on `CmsaEs`).

### 3. Implementors (`CmaEs`, `CmsaEs`, `MemeticWrapper`)

- **`CmaEs`** and **`CmsaEs`** provide two distinct concrete production implementors (full CSA + evolution-path eigendecomposition vs. path-free Cholesky + per-individual $\sigma$ self-adaptation), satisfying ADR 0081's multi-implementor rule alongside its audience-seam clause while CEM remains deferred past `v0.7.0`.
- **`MemeticWrapper<S, L, F>`** (where `S: WarmStartStrategy<Genome = Tensor<2>>`) forwards `warm_start` to its inner strategy without acquiring its local-search fitness mutex and resets `MemeticState::generation` to `0`.
- No generic MPC planner struct is promoted in `rlevo-evolution` or `rlevo-hybrid` yet; per example-first discipline, E6 (`inverted_pendulum_mpc`) is the first consumer and promotion waits for a second consumer.

### 4. Replay-safe `EvolutionaryLoop::with_initial_state`

Add a fluent builder method on `EvolutionaryLoop<S, F>`:

```rust
#[must_use]
pub fn with_initial_state(mut self, initial_state: S::State) -> Self
```

- Preserves `EvolutionaryLoop::new`'s 6-argument signature unchanged (zero churn in probes, templates, or existing callers).
- Stores `initial_state: Option<S::State>` separately from `state: Option<S::State>`, clearing any active `state`, `generation`, and `latest_metrics` so `reset()` (or `GenerationProbe::begin()`) is always required before `step()` (ADR 0085).
- `EvolutionaryLoop::reset(&mut self)` clones `self.initial_state` when `Some` instead of calling `Strategy::init`, while re-seeding `self.rng` from `self.seed`, zeroing `self.generation`, and clearing `self.latest_metrics` — preserving bit-identical replay across repeated `reset()` / `begin()` calls.
- Because `EvolutionaryLoop` is generic over opaque `S::State`, callers remain responsible for matching `initial_state` to `params` and `device` (documented on `with_initial_state`, along with the distinction between `EvolutionaryLoop::generation()` and `StrategyMetrics::generation()` when injecting non-zero-generation states).

## Consequences

**Positive.**

- Receding-horizon MPC planners can warm-start `CmaEs`, `CmsaEs`, `MemeticWrapper`, or outside `WarmStartStrategy` implementations through `EvolutionaryLoop` and `GenerationProbe` without losing replay determinism.
- Zero breaking changes to `Strategy`, `EvolutionaryLoop::new`, `byoa-1b`, `byoe-2`, or `rlevo-algo-strategy`.

**Public surface delta (`tools/public-surface.sh rlevo-evolution`):**

| Crate | Lines before | Lines after | Delta |
|---|---:|---:|---|
| `rlevo-evolution` | 1,230 | 1,235 | `+5` (`trait WarmStartStrategy`, `WarmStartStrategy::warm_start`, crate-root `use WarmStartStrategy`, `EvolutionaryLoop::with_initial_state` function + method) |

**Negative / accepted trade-offs.**

- `EvolutionaryLoop::with_initial_state` cannot validate `S::State` compatibility with `params` or `device` at builder time; mismatches surface on the first `step()`.
- No in-tree generic planner bounds on `WarmStartStrategy` until E6 lands in the next phase; the trait is justified under ADR 0081 by two distinct concrete implementors (`CmaEs`, `CmsaEs`), `MemeticWrapper` delegation, and its role as an opt-in strategy capability seam.

## Alternatives considered

- **Omit `rng` and `device` from `WarmStartStrategy::warm_start`:** Rejected; forces panics or zero-fill when `shift >= D` (breaking 1-step horizons $H = 1$) and prevents future tensor-state strategies from implementing the trait without a breaking change.
- **Uniformly sample the trailing `shift` entries from `params.bounds`:** Rejected; introduces terminal-action jitter on converged stationary plans and yields `NaN` on unbounded `Bounds`.
- **Separate 7-argument `EvolutionaryLoop::with_initial_state(...)` constructor or mutable `set_initial_state`:** Rejected; a 7-argument constructor duplicates `new`, and each MPC decision step constructs a fresh loop with its own checkpointed fitness function and derived step seed, making fluent `.with_initial_state(state)` plus existing `.state()` minimal under ADR 0081.
- **Implement `WarmStartStrategy` on `CmaEs` only:** Declined; `CmsaEs` shares the exact host mean/covariance layout, provides a faster Cholesky-based alternative for real-time MPC, and immediately satisfies ADR 0081's two-implementor bar.

## References

- [ADR 0016](0016-memetic-wrapper-and-local-search-seam.md) — `MemeticWrapper` and `LocalSearch` seam
- [ADR 0021](0021-cma-es-placement-and-self-contained-strategy.md) — `CmaEs` and `CmsaEs` state design
- [ADR 0029](0029-host-rng-seeding-convention.md) — host-RNG seeding convention
- [ADR 0080](0080-library-crates-select-no-burn-backend.md) — library crates select no Burn backend
- [ADR 0081](0081-a-public-item-needs-an-implementor-and-a-consumer.md) — public surface discipline
- [ADR 0085](0085-the-generation-loop-is-named-evolutionary-loop.md) — `EvolutionaryLoop` lifecycle and `reset()`/`step()`/`is_done()` contract
- [ADR 0093](0093-the-backend-is-a-runtime-device.md) — runtime `Device` contract
- [ADR 0120](0120-off-policy-actor-capabilities-erl-and-gradient-local-search.md) — Phase 2.4 hybrid orchestration capabilities
