# Evolutionary RL on Pendulum and Gradient-Assisted Memetic Search

Two standalone, consumer-copyable programs demonstrating hybrid evolutionary + gradient optimization in `rlevo`:

- **Evolutionary Reinforcement Learning (ERL):** [`erl_pendulum.rs`](../../crates/rlevo/examples/hybrid/erl_pendulum.rs)
- **Gradient-assisted memetic optimization:** [`memetic_grad_rosenbrock.rs`](../../crates/rlevo/examples/hybrid/memetic_grad_rosenbrock.rs)

## What it is

Pure gradient methods exploit local curvature rapidly but can stall in poor policy basins or local optima under limited exploration, whereas pure evolutionary methods explore globally in parameter space without relying on differentiable dynamics but pay a steep sample cost (Sutton & Barto, 2018; Luke, 2013; Sigaud, 2023). These two programs illustrate both directions of crossing the evolution/gradient boundary:

1. **Evolutionary Reinforcement Learning on `Pendulum-v1`** (`erl_pendulum`): Following Khadka & Tumer (2018), a population of compact `MlpActor` policies (`obs_dim = 3`, `hidden = [8]`, `action_dim = 1`, `41` parameters) evolved by CMA-ES (Hansen, 2016) harvests diverse trajectories into the shared replay buffer of a single Twin Delayed DDPG (`Td3Agent`; Fujimoto et al., 2018). Every generation (`sync_period = 1`), the gradient-trained TD3 actor is injected into the population's worst slot (`RL -> EA`) and the pre-injection evolutionary elite is gently Polyak-blended into the TD3 actor ($\tau = 0.1$, `EA -> RL`). Under an identical `Td3TrainingConfig`, identical `CmaEsConfig`, and strict update-to-data (UTD) parity (`erl_updates <= td3_updates` at every matched checkpoint), ERL escapes the local basins that trap standalone TD3 on compact 41-parameter actors while solving far faster than pure neuroevolution.
2. **Memetic CMA-ES with autodiff local search on 10-D Rosenbrock** (`memetic_grad_rosenbrock`): The $D$-dimensional Rosenbrock "banana" valley

$$
f(x) = \sum_{i=0}^{D-2} \left[100\,(x_{i+1} - x_i^2)^2 + (1 - x_i)^2\right], \qquad x^* = (1, \ldots, 1),\; f(x^*) = 0,
$$

has a narrow, curved, ill-conditioned valley where zero-order covariance adaptation in bare CMA-ES spends thousands of evaluations aligning its $D \times D$ covariance matrix (Hansen, 2016; Hansen et al., 2021). Pairing CMA-ES with reverse-mode automatic differentiation (`GradientLocalSearch`; Baydin et al., 2018) on the elite candidate (`CoveragePolicy::TopK { k: 1 }`, `WritebackPolicy::Lamarckian`, balancing global vs. local effort per Sudholt, 2011) snaps elites onto the valley floor in $O(1)$ backward passes per step, cutting both fitness evaluations and total oracle calls (`fitness_evals + grad_evals`) substantially across five seeds (see `Reproduce` below).

## How it was built

Both programs import exclusively from `rlevo::*` and `std::*` (zero workspace-internal crate paths, zero sibling helper modules, and no hand-added `burn`, `rand`, or `rayon` dependencies), exercising the `rlevo-hybrid/erl` seams landed in [ADR 0120](../adr/0120-off-policy-actor-capabilities-erl-and-gradient-local-search.md) alongside [ADR 0016](../adr/0016-memetic-wrapper-and-local-search-seam.md), [ADR 0093](../adr/0093-the-backend-is-a-runtime-device.md), [ADR 0094](../adr/0094-one-trait-for-every-q-network-and-default-networks.md), and [ADR 0119](../adr/0119-frozen-policy-bridge-and-parallel-crn-rollout-scoring.md):

- **Shared default models & deterministic init (`erl_pendulum`):** Reuses ADR 0094's default `MlpActor` and `MlpCritic` through one shared `make_td3` builder initialized via a host-RNG `ModuleMapper` (`SeededInit(StdRng)`), avoiding Burn Flex's process-wide `Device::seed` mutex so runs replay bit-identically.
- **Why `CmaEs` over `GeneticAlgorithm` in `erl_pendulum`:** `GaConfig::bounds` couples Gen-0 uniform weight initialization with per-generation offspring clamping: wide bounds saturate `MlpActor`'s `tanh` head at Gen 0, whereas narrow bounds clip gradient-trained TD3 weights injected via `RL -> EA`. `CmaEs` decouples initial mean bounds (`[-0.3, 0.3]`, $\sigma_0 = 0.2$) from unbounded evolution, so ERL and EA alone share an identical `CmaEsConfig` without clipping TD3 parameters.
- **Honest UTD parity, CRN & held-out evaluation (`erl_pendulum`):** Precomputes the exact generation-end step schedule `erl_checkpoints` (`1,200` steps/gen for `pop_size = 4`, `eval_episodes = 1`, `rl_episodes_per_gen = 1`, `sync_period = 1`) and simulated cumulative ERL updates matching `ErlLoop::step`'s Step-7-before-Step-8 ordering (`rl_updates_per_gen = 1,136`, giving effective UTD `0.95` vs. standalone TD3's `0.99–1.00`). Both ERL and standalone TD3 share the same low action-space `exploration_noise = 0.02` so parameter-space CMA-ES exploration demonstrates its basin-escaping advantage cleanly across `9` seeds (15-seed calibration: `13/15` ERL vs. `8/15` TD3). Runtime assertions verify `erl_updates <= td3_updates` at every matched checkpoint and `td3_updates == expected_td3_updates(s)` at every TD3 checkpoint (including `MAX_ENV_STEPS` if unaligned). Because `ErlLoop` rotates per-generation CRN episode seeds while `RolloutFitness` uses stateless fixed-seed CRN (ADR 0119; configured with `EA_EVAL_EPISODES = 3` to prevent single-seed overfitting), all three arms are scored on the same `10` unseen held-out `Pendulum` episodes (`200` steps each). For the EA-only arm, a one-field `#[derive(Module, Debug)] struct PendulumPolicy { actor: MlpActor }` (with `use rlevo::burn;` in scope) implements `StatefulPolicy` cleanly outside the workspace without triggering orphan-rule `E0117`, resolving its device via `Module::devices(&self.actor)`.
- **Honest evaluation & gradient-oracle accounting (`memetic_grad_rosenbrock`):** `CountingRosenbrock` wraps `rlevo::envs::landscapes::rosenbrock::Rosenbrock` (`ObjectiveSense::Minimize`, never hand-negated) and shares one `Arc<AtomicUsize>` across both `EvolutionaryLoop`'s fitness instance and `MemeticWrapper`'s internal fitness instance, so every `[1, D]` `BudgetedEval` probe inside `GradientLocalSearch` is billed to the exact same counter as full population evaluations. `GradientLocalSearch::new(make_rosenbrock_tensor(grad_evals), ObjectiveSense::Minimize, device)` switches Burn autodiff on internally via `device.autodiff()` while `rlevo-evolution` remains forward-only (ADR 0093 / ADR 0120), uses wide safety-rail bounds `[-30, 30]` (Rosenbrock's canonical domain, giving no tight domain hint unavailable to unbounded `CmaEs::ask`), and pins `WritebackPolicy::Lamarckian` + `CoveragePolicy::TopK { k: 1 }`. At every first crossing of `best_fitness_ever < 5.0`, the loop breaks immediately, captures both `fitness_evals` and `grad_evals`, and independently verifies `Rosenbrock::evaluate(best_genome) < 5.0` within `1e-3` of the reported cost.

## Why rlevo

Canonical ERL implementations hand-wire custom policy serialization, replay-buffer plumbing, and ad-hoc evolutionary loops, while canonical memetic implementations bolt an external autodiff library onto a black-box optimizer with separate budget accounting. In `rlevo`, `ErlLoop` composes any flat-genome `Strategy` (`CmaEs`, `GeneticAlgorithm`, …) with any off-policy actor-critic implementing `OffPolicyLearner + ActorParams` (`DdpgAgent`, `Td3Agent`, `SacAgent`) using the same `ModuleReshaper` and `GenerationProbe` abstractions used everywhere else. Likewise, `GradientLocalSearch` plugs directly into `rlevo-evolution`'s forward-only `MemeticWrapper` and `BudgetedEval` seam without leaking `burn/autodiff` into pure evolutionary consumers.

## Reproduce

In a standalone crate, `rlevo` at default features (or `features = ["flex"]`) is sufficient — no `burn`, `rand`, or `rayon` entries are required:

```toml
[dependencies]
rlevo = "0.6"
```

From the workspace checkout:

```bash
cargo run --release -p rlevo --example erl_pendulum
cargo run --release -p rlevo --example memetic_grad_rosenbrock
```

### Pinned results (`Apple M2 Pro`, `Flex CPU`)

| Example | Settings | Observed result | Machine / Backend |
|---|---|---|---|
| `erl_pendulum` | `Pendulum-v1` (`200` steps/ep), `MlpActor [8]` (`41` params), `MlpCritic [32, 32]`, shared `CmaEs` (`pop = 4`, `bounds = [-0.3, 0.3]`, $\sigma_0 = 0.2$) & `Td3Agent` (`lr = 1e-3`, `batch = 64`, `learning_starts = 64`, `exploration_noise = 0.02`), `sync_period = 1`, `rl_updates_per_gen = 1,136` (`UTD = 0.95 <= 1.00`), $\tau_{\text{elite}} = 0.1$, `9` seeds (`base_seed = 2026`), `10` held-out episodes, threshold `-250`, cap `18,000` steps | `erl_solved=7/9` vs. `td3_solved=4/9` & `ea_solved=0/9`, `erl_beats_td3=5/9`, `erl_beats_ea=7/9`, `erl_median_steps=12000` vs. `td3_median_steps=unsolved` & `ea_median_steps=unsolved` (`~47.4 s` total) | Apple M2 Pro, Flex CPU |
| `memetic_grad_rosenbrock` | 10-D `Rosenbrock` (`target < 5.0`), shared `CmaEsConfig::default_for(10)` (`init = [-2, 2]`, $\sigma_0 = 1.0$), `Lamarckian`, `TopK(1)`, `GradientLocalSearch` (`bounds = [-30, 30]`, `max_iters = 20`, `lr = 0.005`, `step_decay = 0.5`, `grad_clip = 100.0`), `5` seeds (`base_seed = 2026`) | `memetic_wins=5/5` ($\ge 30\%$ on every seed), `mean_reduction_pct=69.9` (`3,120` vs. `9,310` fitness evals; `5,200` vs. `9,310` total oracle calls = `44.1%` reduction; `~0.06 s` total) | Apple M2 Pro, Flex CPU |

Expected sentinel lines:

```text
RESULT erl_pendulum seeds=9 erl_solved=7/9 td3_solved=4/9 ea_solved=0/9 erl_beats_td3=5/9 erl_beats_ea=7/9 erl_median_steps=12000 td3_median_steps=unsolved ea_median_steps=unsolved threshold=-250
RESULT memetic_grad_rosenbrock dim=10 seeds=5 memetic_wins=5/5 mean_reduction_pct=69.9 target=5
```

Both programs run on `Device::flex()` by design: `erl_pendulum` performs thousands of tiny `[1, 3]` environment-step inferences and `[64, 3]` mini-batch updates where GPU kernel-launch overhead dominates compute, and `memetic_grad_rosenbrock` differentiates 10-element rank-1 tensors whose host round-trips dominate device compute (while `Flex` guarantees bit-identical replay determinism across runs).

## Next

- **Harder continuous control & `SacAgent`:** Swap `Td3Agent` for `SacAgent` in `ErlLoop` (both implement `OffPolicyLearner + ActorParams` per ADR 0120) and scale to 3-D Rapier3D locomotion tasks (`InvertedPendulum`, `Reacher`, `Swimmer`) where larger policy networks benefit from `wgpu`.
- **Rerun observability:** Pass `ErlLoop` inside `GenerationTrial` to `Evaluator::run_trials` with `RerunSink` from `rlevo-rerun` to visualize `ea/fitness/*` population fans alongside `erl/*` and `rl/*` curves in one blueprint.
- **Second-order memetic local search:** Implement a quasi-Newton (L-BFGS) or conjugate-gradient `LocalSearch` on the same `rlevo::evo::local_search::LocalSearch` + `BudgetedEval` seam to handle extreme Hessian ill-conditioning along narrow valleys like Rosenbrock even faster than backtracking steepest descent.

## References

### Research Articles

1. Khadka, S., & Tumer, K. (2018). *Evolution-Guided Policy Gradient in Reinforcement Learning.* NeurIPS 2018. https://arxiv.org/abs/1805.07917
2. Fujimoto, S., van Hoof, H., & Meger, D. (2018). *Addressing Function Approximation Error in Actor-Critic Methods.* ICML 2018. https://arxiv.org/abs/1802.09477
3. Sigaud, O. (2023). *Combining Evolution and Deep Reinforcement Learning for Policy Search: A Survey.* ACM Transactions on Evolutionary Learning and Optimization. https://arxiv.org/abs/2203.14009
4. Hansen, N. (2016). *The CMA Evolution Strategy: A Tutorial.* https://arxiv.org/abs/1604.00772
5. Sudholt, D. (2011). *Memetic Algorithms: Parametrization and Balancing Local and Global Search.* Preprint of chapter in *Handbook of Memetic Algorithms* (Springer). https://arxiv.org/abs/1109.6441
6. Baydin, A. G., Pearlmutter, B. A., Radul, A. A., & Siskind, J. M. (2018). *Automatic Differentiation in Machine Learning: a Survey.* Journal of Machine Learning Research, 18(153), 1–43. https://jmlr.org/papers/v18/17-468.html (preprint: https://arxiv.org/abs/1502.05767)
7. Hansen, N., Auger, A., Ros, R., Mersmann, O., Tušar, T., & Brockhoff, D. (2021). *COCO: A Platform for Comparing Continuous Optimizers in a Black-Box Setting.* Optimization Methods and Software, 36(1), 114–144. https://arxiv.org/abs/1603.08785

### Open-Access Books

8. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press (free author edition). http://incompleteideas.net/book/the-book-2nd.html
9. Luke, S. (2013). *Essentials of Metaheuristics* (2nd ed.). George Mason University (Creative Commons open-access edition). https://cs.gmu.edu/~sean/book/metaheuristics/
