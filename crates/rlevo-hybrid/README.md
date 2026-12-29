# rlevo-hybrid

![Alt Text](https://raw.githubusercontent.com/anthonytorlucci/rlevo/main/rlevo-logo.png)

Hybrid evolutionary + deep reinforcement learning strategies for the `rlevo` workspace,
built on [Burn](https://burn.dev/) tensor operations.

## Status

**Alpha — weight-only neuroevolution, ERL, and gradient local search shipped.**
This crate marks the boundary between pure evolution (`rlevo-evolution`, which
never names an `Environment` or `burn/autodiff`) and anything that couples
evolution to an `Environment` rollout, an off-policy RL learner, or Burn
autodiff.

### Default features (forward-only, `burn = ["std"]`)

Depends only on `rlevo-core` and `rlevo-evolution` — no `autodiff`, no
`rlevo-reinforcement-learning` (ADR 0093 / ADR 0119):

- `rollout_fitness::RolloutFitness` — a `BatchFitnessFn` that scores a
  population of flat policy parameters in parallel (over `rayon`, via
  `ModuleEvalFn`) using stateless Common Random Numbers (`seed`, `episode_idx`)
  against a seeded `Environment` factory (ADR 0119).
- `policy::StatefulPolicy` — the rollout contract by which a policy module
  carries per-episode state across a `RolloutFitness` rollout (`Hidden = ()`
  for a memoryless policy).
- `frozen::Frozen` — the device-free adapter that wraps any `StatefulPolicy`
  as an `Agent` (lazy `reset()` on first `act`, clearing hidden state on
  `on_episode_end` and `set_training`) so an evolved champion can be evaluated
  through `rlevo-harness` (`Evaluator::run_suite`; ADR 0119).

### `erl` feature (enabled unconditionally by the `rlevo` umbrella; ADR 0120)

Adds `rlevo-reinforcement-learning` and `burn/autodiff`:

- `capabilities::{OffPolicyLearner, ActorParams}` — off-policy replay/learn
  scheduling (all six off-policy RL agents, preserving each agent's
  `LearnOutcome`) and continuous actor snapshot/replace/eval primitives
  (`DdpgAgent`, `Td3Agent`, `SacAgent`).
- `policy_optimization::{ErlConfig, ErlLoop, ErlMetrics}` — Khadka & Tumer
  (2018) Evolutionary Reinforcement Learning driver implementing both the
  hand-driven `reset`/`step`/`is_done` API and `GenerationProbe`, with
  per-generation CRN episode seeding, deterministic parallel transition
  harvesting, unconditional RL → EA worst-slot injection, and optional EA → RL
  flat-vector Polyak blending (`elite_sync_tau`).
- `gradient_local_search::{GradientLocalSearch, GradientLocalSearchParams}` —
  autodiff-backed `LocalSearch` implementation with explicit `ObjectiveSense`,
  internal `device.autodiff()` isolation, backtracking `step_decay`, and
  optional L2 gradient clipping for memetic loops such as
  `MemeticWrapper<CmaEs, GradientLocalSearch<_>, _>`.

## Strategies

| Strategy | Description | Status |
|---|---|---|
| Evolution-Guided Policy Init | Evolve policy weights directly against rollout fitness (`RolloutFitness` in an `EvolutionaryLoop`) | **Shipped** |
| ERL (Evolutionary RL) | Khadka & Tumer: concurrent evolutionary population + gradient-trained off-policy RL actor (`ErlLoop`, feature `erl`) | **Shipped** |
| Memetic Gradient Refinement | Autodiff first-order `LocalSearch` (`GradientLocalSearch`, feature `erl`) composable with `MemeticWrapper` | **Shipped** |
| Population-Based Training (PBT) | Jaderberg et al.'s hyperparameter and weight exploitation/exploration schedule | Planned |
| CEM-RL | Pourchot & Sigaud: interleaved CMA-ES population + TD3 actor | Planned |

## Related crates

- [`rlevo-evolution`](../rlevo-evolution) — tensor-native evolutionary algorithms
- [`rlevo-reinforcement-learning`](../rlevo-reinforcement-learning) — deep RL algorithms (DQN, PPO, SAC, …)
- [`rlevo-core`](../rlevo-core) — shared traits and environment abstractions

## References

- S. Khadka and K. Tumer, "Evolution-guided policy gradient in reinforcement learning," in *Advances in Neural Information Processing Systems*, vol. 31, 2018. [arXiv](https://arxiv.org/abs/1805.07917)
- A. Pourchot and O. Sigaud, "CEM-RL: Combining evolutionary and gradient-based methods for policy search," in *Proc. ICLR*, 2019. [arXiv](https://arxiv.org/abs/1810.01222)
- M. Jaderberg, V. Dalibard, S. Osindero, W. M. Czarnecki, J. Donahue, A. Razavi, O. Vinyals, T. Green, I. Dunning, K. Simonyan, C. Fernando, and K. Kavukcuoglu, "Population based training of neural networks," arXiv:1711.09846, 2017. [arXiv](https://arxiv.org/abs/1711.09846)

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT License](../../LICENSE-MIT) at your option.
