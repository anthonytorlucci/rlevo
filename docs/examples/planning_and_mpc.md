# Model-Based Planning and Evolutionary MPC

Two standalone, consumer-copyable programs demonstrating model-based planning in `rlevo`:

- **Tabular lookahead planner:** [`frozen_lake_planner.rs`](../../crates/rlevo/examples/planning/frozen_lake_planner.rs)
- **Receding-horizon evolutionary MPC:** [`inverted_pendulum_mpc.rs`](../../crates/rlevo/examples/planning/inverted_pendulum_mpc.rs)

## What it is

Model-based control replaces or augments model-free trial-and-error with explicit forward simulation from the current state (Sutton & Barto, 2018, Ch. 8):

1. **Deterministic lookahead on $4 \times 4$ `FrozenLake`** (`frozen_lake_planner`): Given a tabular transition model of the canonical $4 \times 4$ frozen-lake grid (`SFFF / FHFH / FFFH / HFFG`, non-slippery), a depth-limited Bellman lookahead planner searches forward from the agent's live observation to select an optimal action at every step. The shortest path from start (`0`) to goal (`15`) is $6$ steps and achieves the exact undiscounted optimal return of $+1.0$.
2. **Receding-horizon evolutionary MPC on `InvertedPendulum`** (`inverted_pendulum_mpc`): On the 3-D Rapier3D cart-pole (`InvertedPendulumConfig::default()`, $\Delta t = 0.01\ \text{s}$, healthy band $\lvert\theta\rvert < 0.2\ \text{rad}$, $\text{max\_steps} = 1000$), a derivative-free shooting planner checkpoints the live physics engine at every decision step, optimizes a finite horizon of $H = 12$ continuous actions with CMA-ES (Hansen, 2016), executes only the first planned action, and warm-starts the next decision step's distribution by shifting the prior plan left by one action (Pinneri et al., 2020; Howell et al., 2022).

## How it was built

Both programs import exclusively from `rlevo::*` and `std::*` (no workspace-internal paths or sibling helper modules), using two seams restored under [ADR 0090 Decision 6](../adr/0090-the-environment-contract-keeps-only-what-generic-code-reads.md) alongside warm-starting from [ADR 0121](../adr/0121-strategy-warm-start-and-loop-initial-state.md):

- **Sampling dynamics seam (`rlevo::core::dynamics`):** `TransitionDynamics<S, A>` exposes `step(&mut self, state: &S, action: &A, rng: &mut dyn Rng) -> ModelStep<S>` and a pure `reward(&self, state: &S, action: &A, next_state: &S) -> ScalarReward`. `ModelStep<S>` carries `EpisodeStatus` (`Running`, `Terminated`, `Truncated`) rather than a boolean `done` flag so planners distinguish true termination from step-limit truncation (Pardo et al., 2018), while keeping `reward` separate so the same trait supports future hindsight relabelling (Andrychowicz et al., 2017) and stochastic MCTS.
- **Lookahead planner (`frozen_lake_planner`):** `FrozenLakeModel` implements `TransitionDynamics<u16, FrozenLakeAction>` with absorbing zero-reward self-loops on terminal tiles (`Hole`/`Goal`) and out-of-range state ids so `step` and `reward` stay total and mutually consistent. A generic `LookaheadPlanner<M>` implements `Agent` with `act` only, memoizing value backups strictly by `(state_id, remaining_depth)` at depth $8$ ($\gamma = 0.99$) and stopping recursion immediately on `step.status.is_done()`. Evaluation runs through `Evaluator::run_suite`.
- **Physics checkpoint/rewind (`InvertedPendulum::{checkpoint, rewind}`):** `InvertedPendulum::checkpoint` returns an opaque `PhysicsSnapshot` cloning every stateful `Rapier3D` arena, parameter, and quarantine flag (`RigidBodySet`, `ColliderSet`, `ImpulseJointSet`, `MultibodyJointSet`, `SoftBodySet`, `IntegrationParameters`, `BroadPhaseBvh`, `NarrowPhase`, `IslandManager`, `CCDSolver`, gravity, `frame_skip`, and `quarantined`) plus `InvertedPendulumState` (body/joint handles and `last_obs`), `InvertedPendulumConfig`, `steps`, `EpisodeGuard`, and the ratcheted RNG key. `InvertedPendulum::rewind` restores all of them and resets `PhysicsPipeline` scratch buffers for bit-identical branching on both the live instance and a scratch rollout copy.
- **Warm-started CMA-ES MPC (`inverted_pendulum_mpc`):** `MpcRolloutFitness` implements `BatchFitnessFn<Tensor<2>>` (`ObjectiveSense::Maximize`), rewinding a reusable scratch `InvertedPendulum` to `&PhysicsSnapshot` for each candidate sequence. Unbounded CMA-ES coordinates $u \in \mathbb{R}^H$ are squashed smoothly via $3.0 \tanh(u)$ (preventing mean drift onto `action_clip`'s hard plateau), with narrowed initial `bounds = [-0.5, 0.5]` and $\sigma_0 = 0.25$ so step $0$ stays in the linear region of $\tanh$. On each healthy step, the planner adds a horizon-scaled posture bonus:

$$
r_{\text{plan}}(s) = 1.0 + \frac{1}{H + 1} \cdot \frac{1}{1 + 10\theta^2 + \dot{\theta}^2 + 0.01 x^2} \in \left(1.0,\; 1.0 + \frac{1}{H + 1}\right]
$$

Because the cumulative bonus over at most $H$ steps is strictly less than $1.0$, any trajectory surviving $k + 1$ steps strictly outscores any trajectory surviving $\le k$ steps regardless of cart drift or peak angular velocity, while stopping cleanly on `EpisodeStatus::Truncated` at `max_steps = 1000`. All reported metrics strictly record the unmodified environment return. Between decision steps, `CmaEs::warm_start` shifts the search mean left by `InvertedPendulumAction::COMPONENTS = 1` via zero-order hold and injects the resulting `CmaEsState` through `EvolutionaryLoop::with_initial_state`, with deterministic per-step seeds drawn from `SeedStream`.

## Why rlevo

Canonical RL treatments split discrete dynamic programming, physics-simulator trajectory optimization, and evolutionary search into separate toolkits with incompatible interfaces. In `rlevo`, the same `Agent` and `Evaluator` harness drives the tabular lookahead planner, while the same stateless `Strategy` + `EvolutionaryLoop` engine that optimizes black-box landscapes also drives receding-horizon continuous-control MPC simply by pairing `WarmStartStrategy` with a `BatchFitnessFn` over `PhysicsSnapshot`. Swapping `CmaEs` for `CmsaEs` or `MemeticWrapper` is a one-line type change, and host-seeded RNG streams keep every rollout bit-identical on CPU (`Flex`).

## Reproduce

In a standalone crate, add `rlevo` (with `locomotion` for the MPC program):

```toml
[dependencies]
rlevo = { version = "0.6", features = ["locomotion"] }
```

From the workspace checkout:

```bash
cargo run --release -p rlevo --example frozen_lake_planner
cargo run --release -p rlevo --features locomotion --example inverted_pendulum_mpc
```

### Pinned results (`Apple M2 Pro`, `Flex CPU`)

| Example | Settings | Observed result | Machine / Backend |
|---|---|---|---|
| `frozen_lake_planner` | $4 \times 4$ deterministic `FrozenLake`, depth $8$, $\gamma = 0.99$, $2$ trials $\times$ $5$ episodes (`base_seed = 2026`) | `mean_return=1.000`, `min_return=1.000`, `mean_length=6.0`, `episodes=10` | Apple M2 Pro, Flex CPU |
| `inverted_pendulum_mpc` | Default `InvertedPendulum` (`max_steps = 1000`), $5$ seeded episodes (`base_seed = 2026`), $H = 12$, $\lambda = 20$, $6$ gens/step, $\sigma_0 = 0.25$ | `mean_return=1000.0`, `min_return=1000.0`, `solved=5/5` vs. zero-action baseline mean `95.0` (~`15.9 s` total) | Apple M2 Pro, Flex CPU |

Expected sentinel lines:

```text
RESULT frozen_lake_planner mean_return=1.000 min_return=1.000 episodes=10
RESULT inverted_pendulum_mpc mean_return=1000.0 min_return=1000.0 solved=5/5 max_steps=1000
```

Both programs run on `Device::flex()` by design: `frozen_lake_planner` uses no tensors, and `inverted_pendulum_mpc` spends nearly all wall-clock time stepping Rapier3D physics on CPU while CMA-ES evolves small $[20, 12]$ tensors that pull to host every generation (and `Flex` guarantees bit-exact replay determinism).

## Next

- **Stochastic planning & MCTS:** Implement `TransitionDynamics` for a slippery `FrozenLake` or board game (e.g. Connect Four) and pair it with UCT / Monte Carlo Tree Search using the `&mut dyn Rng` parameter on `step`.
- **Learned world models:** Replace the exact `PhysicsSnapshot` simulator in `MpcRolloutFitness` with a learned latent dynamics model trained from logged `Transition`s, keeping the exact same `WarmStartStrategy` + `EvolutionaryLoop` MPC outer loop.
- **Hindsight replay:** Reuse `TransitionDynamics::reward(s, a, s_next)` to relabel achieved goals in sparse-reward multi-goal environments.

## References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed., Ch. 8: Planning and Learning with Tabular Methods). MIT Press. http://incompleteideas.net/book/the-book-2nd.html
2. Pardo, F., Tavakoli, A., Levdik, V., & Kormushev, P. (2018). *Time Limits in Reinforcement Learning.* ICML 2018. https://arxiv.org/abs/1712.00378
3. Andrychowicz, M., Wolski, F., Ray, A., Schneider, J., Fong, R., Welinder, P., McGrew, B., Tobin, J., Abbeel, P., & Zaremba, W. (2017). *Hindsight Experience Replay.* NeurIPS 2017. https://arxiv.org/abs/1707.01495
4. Hansen, N. (2016). *The CMA Evolution Strategy: A Tutorial.* https://arxiv.org/abs/1604.00772
5. Pinneri, C., Sawant, S., Blaes, S., Achterhold, J., Stückler, J., Rolínek, M., & Martius, G. (2020). *Sample-Efficient Cross-Entropy Method for Real-Time Planning.* CoRL 2020. https://arxiv.org/abs/2008.06389
6. Howell, T., Gileadi, N., Tunyasuvunakool, S., Zakka, K., Erez, T., & Tassa, Y. (2022). *Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo.* https://arxiv.org/abs/2212.00541
