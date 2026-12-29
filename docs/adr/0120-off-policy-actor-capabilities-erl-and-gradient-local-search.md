# ADR 0120: Off-policy actor capabilities, ERL driver, and gradient local search behind `rlevo-hybrid/erl`

- **Status:** Accepted
- **Date:** 2026-12-29
- **Builds on:** [ADR 0016](0016-memetic-wrapper-and-local-search-seam.md), [ADR 0027](0027-bounds-newtype-for-closed-ranges.md), [ADR 0080](0080-library-crates-select-no-burn-backend.md), [ADR 0081](0081-a-public-item-needs-an-implementor-and-a-consumer.md), [ADR 0085](0085-the-generation-loop-is-named-evolutionary-loop.md), [ADR 0093](0093-the-backend-is-a-runtime-device.md), [ADR 0095](0095-the-agent-seam-is-one-agent-trait-with-defaulted-learning-hooks.md), [ADR 0097](0097-a-trial-reads-its-metrics-from-what-it-drives.md), [ADR 0119](0119-frozen-policy-bridge-and-parallel-crn-rollout-scoring.md)

## Context

Phase 2 of `rlevo` couples evolutionary optimisation (`rlevo-evolution`) with gradient-based deep RL (`rlevo-reinforcement-learning`) and Burn autodiff inside `rlevo-hybrid`. Prior to this change:

1. `rlevo-hybrid` was strictly forward-only (`burn = ["std"]`, no `rlevo-reinforcement-learning`), hosting only weight-only neuroevolution (`StatefulPolicy`, `Frozen`, `RolloutFitness`).
2. `rlevo_core::agent::Agent` intentionally couples transition ingestion and learning inside `Agent::on_transition` (ADR 0095). A hybrid driver such as Evolutionary Reinforcement Learning (ERL; Khadka & Tumer, 2018) needs to push externally harvested transitions from an evolutionary population into an off-policy replay buffer *without* learning on every step, run a scheduled budget of off-policy gradient updates separately, and exchange flat actor weights bidirectionally with the evolutionary strategy.
3. `DdpgAgent` and `Td3Agent` exposed `inference_net` and `act_with`, but `SacAgent` lacked both, and none of the three exposed a safe `set_actor` primitive that respects Burn 0.22's runtime autodiff and `ParamId` invariants (ADR 0093).
4. `rlevo-evolution`'s `LocalSearch` seam is host-side and forward-only by design (ADR 0016, ADR 0093). Memetic algorithms with differentiable objectives (e.g., CMA-ES + first-order gradient refinement on Rosenbrock) had no autodiff-backed `LocalSearch` implementation.

## Decision

### 1. Gate RL + autodiff in `rlevo-hybrid` behind an off-by-default `erl` feature; enable it unconditionally in `rlevo`

Default `rlevo-hybrid` remains forward-only (`burn = ["std"]`, depending only on `rlevo-core` and `rlevo-evolution`), preserving zero autodiff / RL overhead for weight-only neuroevolution consumers (ADR 0093).

Add an optional feature `erl` to `crates/rlevo-hybrid/Cargo.toml`:

```toml
[features]
erl = [
    "dep:rlevo-reinforcement-learning",
    "dep:rayon",
    "dep:serde",
    "burn/autodiff",
]
```

- `rlevo-hybrid/Cargo.toml` sets `[package.metadata.docs.rs] all-features = true` and wires `katex-header.html` alongside the other five KaTeX-enabled crates (all six copies kept byte-identical by `cargo xtask guards`).
- Neither default `rlevo-hybrid` nor `rlevo-hybrid/erl` selects a Burn backend (ADR 0080).
- `crates/rlevo/Cargo.toml` enables `rlevo-hybrid = { ..., features = ["erl"] }` unconditionally at zero extra dependency cost, since the umbrella already depends on `rlevo-reinforcement-learning` and `burn/autodiff`.
- `rlevo-hybrid` never depends on `rlevo-harness` (even in `[dev-dependencies]`, enforced by `cargo xtask guards`).

### 2. Actor-exchange primitives on `DdpgAgent`, `Td3Agent`, and `SacAgent`

- Bring `SacAgent` to parity with `DdpgAgent` and `Td3Agent` by adding inherent `inference_net(&self) -> Actor` and `act_with(&self, net: &Actor, obs: &O) -> A` (asserting `net.action_dim() == A::COMPONENTS`, using host `f32::clamp`, and sharing `act_obs_guard`; `SacAgent::select`'s `training == false` branch delegates to `act_with`).
- Add inherent `set_actor(&mut self, actor: Actor)` to `DdpgAgent`, `Td3Agent`, and `SacAgent`:
  - `SacAgent::set_actor` asserts `actor.action_dim() == A::COMPONENTS`.
  - Switches `actor` onto the agent's training autodiff device via `actor.train().fork(&self.device)` (ADR 0093 — calling `train()` first so Burn 0.22 enables gradients even when `actor` arrives on the matching plain device).
  - Refreshes `self.actor_snapshot = actor.valid()`.
  - Resets `self.actor_opt` so stale Adam first/second moments and old `ParamId` entries cannot corrupt updates after a parameter jump.
  - On `DdpgAgent` and `Td3Agent`, hard-syncs `self.target_actor = snapshot` so subsequent `polyak_update` calls cannot fail with `PolyakError` when the installed actor carries freshly minted `ParamId`s.

### 3. Capability traits `OffPolicyLearner` and `ActorParams` (no `Checkpoint` yet)

Behind `rlevo-hybrid/erl` (`rlevo_hybrid::capabilities`), add two narrow capability traits beside `Agent`:

- `OffPolicyLearner<O, A>`:
  - Keeps `type Outcome;` so all six existing `*LearnOutcome` structs remain intact without lossy erasure.
  - `push_transition(&mut self, transition: Transition<O, A>)` takes an **owned** `Transition<O, A>`, letting hybrid drivers move harvested transitions into replay with zero extra observation clones (matching `remember`'s owned `obs` / `next_obs`).
  - `learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError>` delegates to `learn_step`.
  - Implemented for all six off-policy agents (`DdpgAgent`, `Td3Agent`, `SacAgent`, `DqnAgent`, `C51Agent`, `QrDqnAgent`).
- `ActorParams<O, A>`:
  - `type Actor: Module + Send + Sync;`
  - `inference_net(&self) -> Self::Actor`, `set_actor(&mut self, actor: Self::Actor)`, and `act_with(&self, actor: &Self::Actor, obs: &O) -> A`.
  - Implemented for `DdpgAgent`, `Td3Agent`, and `SacAgent`.
- `Checkpoint` remains deferred past `v0.7.0` under ADR 0081 (no current generic consumer).

### 4. `ErlLoop` (`rlevo_hybrid::policy_optimization`)

Implement `ErlConfig` (`Validate`), `ErlMetrics`, and `ErlLoop<S, L, E, LF, EF>` following Khadka & Tumer (2018):

- **Factory-based reset for `GenerationProbe::begin()` replayability:** Because RL agents hold mutable weights, optimizer state, target networks, and replay buffers with no `reset()`, `ErlLoop::new` accepts both `learner_factory: LF: Fn(u64) -> L + Send + Sync` and `env_factory: EF: Fn(u64) -> E + Send + Sync`. `reset()` / `GenerationProbe::begin()` constructs a fresh learner from a seed derived from `self.seed`, guaranteeing bit-identical replay across `begin()`-to-exhaustion runs on `Flex`.
- **Per-generation CRN episode seeding:** Each generation $g$ derives `eval_episodes` environment seeds from `(self.seed, g, SeedPurpose::Rollout)`. Every population individual in generation $g$ (and the RL actor on sync generations) faces the same episode seeds for low-variance within-generation ranking, while generation $g + 1$ draws fresh seeds so the shared RL replay buffer sees diverse initial states across generations.
- **Parallel rollouts with deterministic replay order:** Population actors are evaluated in parallel over `rayon` when `ErlConfig::parallel` is `true` (via `&L: Sync` calling `act_with`), and harvested transitions are pushed into replay in deterministic member order `0..pop_size`, preserving bit-identical trajectories between parallel and serial runs on `Flex`. Every transition preserves `snapshot.status` unchanged (ADR 0048 / ADR 0095).
- **Synchronization (`sync_period` and `elite_sync_tau`):** Every `sync_period` generations, the RL actor is evaluated on the generation's episode seeds and overwrites the worst population slot before `Strategy::tell` (Khadka & Tumer Alg. 1; ties for worst favour the highest index so `best_idx != worst_idx` whenever `pop_size >= 2`, and `pop_size == 1` overwrites only when the RL actor matches or beats the sole individual). When `elite_sync_tau = Some(tau)` with $\tau \in (0, 1]$ (default `None`) and the pre-injection elite is finite, the elite is Polyak-blended into the RL actor in flat parameter space ($\theta_{\text{new}} = (1 - \tau)\theta_{\text{actor}} + \tau\theta_{\text{elite}}$) via `ModuleReshaper` + `ActorParams::set_actor`. Every harvested episode boundary notifies `Agent::on_episode_end` (with `EpisodeStatus::Truncated` on cap-cut episodes) so $n$-step off-policy learners flush tails cleanly.
- **Drive seams and metrics (ADR 0085 / ADR 0097):** Offers both hand-driven (`reset`, `step`, `is_done`, `latest_metrics`) and `GenerationProbe` APIs. `emit_metrics` emits the inner strategy's `ea/*` scalars (including the five-number `ea/fitness/*` fan so `RerunSink` draws the fan and overlays ERL against pure EA baselines), ERL wire-format metrics (`erl/rl_return` as `Scalar`; cumulative `erl/rl_updates`, `erl/env_steps`, `erl/rl_to_ea_syncs`, `erl/ea_to_rl_syncs` as `Counter`), and forwarded learner `rl/*` metrics.

### 5. `GradientLocalSearch<Obj>` (`rlevo_hybrid::gradient_local_search`)

Implement `GradientLocalSearchParams` and `GradientLocalSearch<Obj>` (`Obj: Fn(Tensor<1>) -> Tensor<1> + Send + Sync`) implementing `rlevo_evolution::local_search::LocalSearch`:

- Requires an explicit `ObjectiveSense` in `GradientLocalSearch::new(objective, sense, device)` (no default): descends $-\nabla f(x)$ for `Minimize` and ascends $+\nabla f(x)$ (descending $-\,f(x)$) for `Maximize`.
- Normalises `device` to plain at construction and activates `self.device.clone().autodiff()` strictly inside gradient evaluation (ADR 0093).
- `GradientLocalSearchParams` mirrors `HillClimbingParams` (private fields, `default_for(bounds)` + guarded `with_max_iters`, `with_learning_rate`, `with_step_decay`, `with_grad_clip`, `with_bounds`).
- Uses plain gradient descent/ascent with backtracking `step_decay` (default `0.5`, reverting to `best_x` on non-improving probes; `1.0` for fixed-step), optional L2 gradient-norm clipping, finite-gradient early stop, bounds clamping, and strict `max_iters` evaluation budgeting through `fitness_fn` (preserving all `LocalSearch` invariants including `refine_with_known_fitness`).
- Reuses shared workspace primitives with zero duplication: `rlevo_core::bounds::Bounds::clamp_slice` (completing ADR 0027 and replacing `local_search::clamp_vec` across all five searchers) and `rlevo_evolution::local_search::BudgetedEval` (promoted from `pub(crate)` to `pub` so `GradientLocalSearch` and outside `LocalSearch` authors share the single budget + `NaN`-sanitization chokepoint).

### Scope note

This ADR covers the Phase 2.4 surface shipped in this change. Subsequent Phase 2 items (`Strategy` warm-start and `FrameStack<E, K>`) will land their own focused ADRs when implemented so each accepted ADR stays immutable and grounded in shipped code.

## Consequences

- `rlevo-hybrid` default consumers remain forward-only with zero autodiff or RL dependencies; `rlevo` umbrella consumers get ERL, off-policy capabilities, and `GradientLocalSearch` out of the box with zero added packages.
- `ErlLoop` composes any flat-genome `Strategy` with `DdpgAgent`, `Td3Agent`, or `SacAgent` and plugs directly into `Evaluator::run_trials` and `RerunSink`.
- `MemeticWrapper<CmaEs, GradientLocalSearch<_>, _>` works out of the box on differentiable objectives without leaking `burn/autodiff` into `rlevo-evolution`.
- `docs/rules.md` §1, §4 (Panic Contracts), and §8 are updated to reflect `rlevo-hybrid/erl` and the new guarded panic contracts.
