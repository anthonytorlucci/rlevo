//! Sampling transition-dynamics contract: [`TransitionDynamics`] and [`ModelStep`].
//!
//! Defines the model-side planning seam introduced in ADR 0090 Decision 6:
//! a single sampling interface serving deterministic lookahead planners,
//! stochastic Monte Carlo tree search, and hindsight reward relabelling.
//!
//! Unlike [`Environment`](crate::environment::Environment), which hides its
//! internal state behind observations and advances a single live trajectory,
//! a [`TransitionDynamics`] model takes an explicit state reference `&S` and
//! returns a [`ModelStep<S>`] without requiring a `State` trait bound.
//!
//! [`TransitionDynamics`]: crate::dynamics::TransitionDynamics
//! [`ModelStep`]: crate::dynamics::ModelStep

use rand::Rng;

use crate::environment::EpisodeStatus;
use crate::reward::ScalarReward;

/// Plain-data result of one [`TransitionDynamics::step`] call: the successor
/// state, immediate reward, and episode lifecycle status.
///
/// Mirrors [`Snapshot`](crate::environment::Snapshot) for model-side planning
/// without carrying [`SnapshotMetadata`](crate::environment::SnapshotMetadata)
/// allocation overhead inside tight tree-search or shooting-MPC inner loops.
/// Construct with [`running`](Self::running), [`terminated`](Self::terminated),
/// or [`truncated`](Self::truncated), or by struct literal.
///
/// # Examples
///
/// ```
/// use rlevo_core::dynamics::ModelStep;
/// use rlevo_core::environment::EpisodeStatus;
/// use rlevo_core::reward::ScalarReward;
///
/// let step = ModelStep::terminated(15_u16, ScalarReward::new(1.0));
/// assert_eq!(step.next_state, 15);
/// assert_eq!(step.reward, ScalarReward::new(1.0));
/// assert_eq!(step.status, EpisodeStatus::Terminated);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelStep<S> {
    /// Successor state reached after applying the action.
    pub next_state: S,
    /// Immediate reward emitted by the transition.
    pub reward: ScalarReward,
    /// Episode lifecycle status after the transition.
    pub status: EpisodeStatus,
}

impl<S> ModelStep<S> {
    /// Model step for a transition where the episode remains in progress.
    #[must_use]
    pub const fn running(next_state: S, reward: ScalarReward) -> Self {
        Self {
            next_state,
            reward,
            status: EpisodeStatus::Running,
        }
    }

    /// Model step for a transition that reached an intrinsic terminal MDP state.
    #[must_use]
    pub const fn terminated(next_state: S, reward: ScalarReward) -> Self {
        Self {
            next_state,
            reward,
            status: EpisodeStatus::Terminated,
        }
    }

    /// Model step for a transition cut short by an external step limit.
    #[must_use]
    pub const fn truncated(next_state: S, reward: ScalarReward) -> Self {
        Self {
            next_state,
            reward,
            status: EpisodeStatus::Truncated,
        }
    }
}

/// Sampling transition-dynamics model for planning and model-based RL
/// (ADR 0090 Decision 6).
///
/// Represents a sample model `$(s', r, \text{status}) \sim P(\cdot \mid s, a)$`
/// paired with a pure reward evaluator `$R(s, a, s')$`:
///
/// - [`step`](Self::step) takes `&mut self` so simulator-backed models can
///   mutate reusable scratch state (such as rewinding a physics world) and
///   takes `&mut dyn Rng` so stochastic models sample from the caller's seeded
///   stream while keeping the trait `dyn`-compatible.
/// - [`reward`](Self::reward) is exposed separately on `&self` so callers such
///   as hindsight experience replay can recompute rewards for relabelled goals
///   without re-simulating dynamics.
///
/// State `S` and action `A` are deliberately unbounded, matching
/// [`Agent`](crate::agent::Agent): a tabular model can use `u16` state ids, a
/// physics model can use an opaque snapshot, and a learned world model can use
/// a latent vector.
///
/// # Invariants
///
/// - **Domain preconditions and terminal states:** Both [`step`](Self::step)
///   and [`reward`](Self::reward) are infallible. Any domain precondition on
///   valid `(state, action)` inputs applies to both methods, and implementations
///   must not panic on valid domain inputs (document any panicking
///   precondition explicitly). Calling `step` from an already-terminal state
///   either acts as an absorbing self-loop (`next_state == *state`,
///   `ScalarReward(0.0)`, [`EpisodeStatus::Terminated`]) or documents its
///   non-terminal precondition.
/// - **Reward consistency and finiteness:** For deterministic reward functions,
///   `step(s, a, rng).reward` must agree with
///   `reward(s, a, &step.next_state)` — including on already-terminal
///   absorbing self-loops. Emitted rewards must be finite, following
///   [`ScalarReward`]'s `# Finiteness` obligation.
/// - **Host-RNG purity:** Every random draw inside [`step`](Self::step) must
///   come exclusively from the supplied `rng`, making transitions reproducible
///   given `(state, action, rng)`. `&mut dyn Rng` is used instead of a generic
///   `R: Rng + ?Sized` specifically so `TransitionDynamics<S, A>` remains
///   object-safe (`dyn TransitionDynamics<S, A>`). [`reward`](Self::reward)
///   must be pure and deterministic.
///
/// # Examples
///
/// ```
/// use rlevo_core::dynamics::{ModelStep, TransitionDynamics};
/// use rlevo_core::environment::EpisodeStatus;
/// use rlevo_core::rand::rngs::StdRng;
/// use rlevo_core::rand::{Rng, SeedableRng};
/// use rlevo_core::reward::ScalarReward;
///
/// /// A 1-D corridor `0..=3` where reaching `3` ends the episode with `+1.0`.
/// struct Corridor;
///
/// impl TransitionDynamics<u8, bool> for Corridor {
///     fn step(&mut self, state: &u8, move_right: &bool, _rng: &mut dyn Rng) -> ModelStep<u8> {
///         if *state >= 3 {
///             return ModelStep::terminated(*state, ScalarReward::new(0.0));
///         }
///         let next = if *move_right { state + 1 } else { state.saturating_sub(1) };
///         let reward = self.reward(state, move_right, &next);
///         if next >= 3 {
///             ModelStep::terminated(next, reward)
///         } else {
///             ModelStep::running(next, reward)
///         }
///     }
///
///     fn reward(&self, state: &u8, _action: &bool, next_state: &u8) -> ScalarReward {
///         if *state < 3 && *next_state >= 3 {
///             ScalarReward::new(1.0)
///         } else {
///             ScalarReward::new(0.0)
///         }
///     }
/// }
///
/// let mut model = Corridor;
/// let mut rng = StdRng::seed_from_u64(0);
/// let s1 = model.step(&2, &true, &mut rng);
/// assert_eq!(s1, ModelStep::terminated(3, ScalarReward::new(1.0)));
/// assert_eq!(s1.reward, model.reward(&2, &true, &s1.next_state));
///
/// // Already-terminal state acts as an absorbing zero-reward self-loop.
/// let s2 = model.step(&3, &true, &mut rng);
/// assert_eq!(s2.status, EpisodeStatus::Terminated);
/// assert_eq!(s2.reward, model.reward(&3, &true, &s2.next_state));
/// ```
pub trait TransitionDynamics<S, A> {
    /// Samples one successor state, reward, and episode status from `(state, action)`.
    fn step(&mut self, state: &S, action: &A, rng: &mut dyn Rng) -> ModelStep<S>;

    /// Evaluates the immediate reward for the transition `(state, action, next_state)`.
    fn reward(&self, state: &S, action: &A, next_state: &S) -> ScalarReward;
}

#[cfg(test)]
mod tests {
    // Exact float checks verify literal reward values stored and returned
    // without arithmetic.
    #![allow(clippy::float_cmp)]

    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::*;

    /// Simple deterministic 4-cell line `0..=3` with goal at `3`.
    #[derive(Debug, Clone)]
    struct MockLineModel {
        goal: u8,
    }

    impl TransitionDynamics<u8, bool> for MockLineModel {
        fn step(&mut self, state: &u8, right: &bool, _rng: &mut dyn Rng) -> ModelStep<u8> {
            if *state >= self.goal {
                return ModelStep::terminated(*state, ScalarReward::new(0.0));
            }
            let next = if *right {
                state.saturating_add(1).min(self.goal)
            } else {
                state.saturating_sub(1)
            };
            let reward = self.reward(state, right, &next);
            if next >= self.goal {
                ModelStep::terminated(next, reward)
            } else {
                ModelStep::running(next, reward)
            }
        }

        fn reward(&self, state: &u8, _action: &bool, next_state: &u8) -> ScalarReward {
            if *state < self.goal && *next_state >= self.goal {
                ScalarReward::new(1.0)
            } else {
                ScalarReward::new(0.0)
            }
        }
    }

    /// Stochastic coin-flip transition model exercising caller-provided `rng`.
    #[derive(Debug, Clone)]
    struct MockSlipModel {
        success_prob: f64,
    }

    impl TransitionDynamics<i32, i32> for MockSlipModel {
        fn step(&mut self, state: &i32, delta: &i32, rng: &mut dyn Rng) -> ModelStep<i32> {
            let applied = if rng.random_bool(self.success_prob) {
                *delta
            } else {
                -*delta
            };
            let next = state + applied;
            let reward = self.reward(state, delta, &next);
            ModelStep::running(next, reward)
        }

        fn reward(&self, _state: &i32, _action: &i32, next_state: &i32) -> ScalarReward {
            // Test trace stays in [-16, 16], well within exact f32 integer precision.
            #[allow(clippy::cast_precision_loss)]
            ScalarReward::new(*next_state as f32)
        }
    }

    #[test]
    fn test_model_step_constructors_set_expected_status() {
        let running = ModelStep::running(1_u8, ScalarReward::new(0.5));
        assert_eq!(
            running.status,
            EpisodeStatus::Running,
            "running() must set EpisodeStatus::Running"
        );
        assert_eq!(running.next_state, 1);
        assert_eq!(running.reward, ScalarReward::new(0.5));

        let terminated = ModelStep::terminated(2_u8, ScalarReward::new(1.0));
        assert_eq!(
            terminated.status,
            EpisodeStatus::Terminated,
            "terminated() must set EpisodeStatus::Terminated"
        );

        let truncated = ModelStep::truncated(3_u8, ScalarReward::new(-0.25));
        assert_eq!(
            truncated.status,
            EpisodeStatus::Truncated,
            "truncated() must set EpisodeStatus::Truncated"
        );
    }

    #[test]
    fn test_model_step_copy_and_equality() {
        let step = ModelStep::running(7_u16, ScalarReward::new(2.0));
        let copied = step;
        assert_eq!(step, copied, "ModelStep<Copy> must preserve value on copy");
    }

    #[test]
    fn test_transition_dynamics_deterministic_and_terminal_self_loop() {
        let mut model = MockLineModel { goal: 3 };
        let mut rng = StdRng::seed_from_u64(42);

        let s1 = model.step(&1, &true, &mut rng);
        assert_eq!(s1, ModelStep::running(2, ScalarReward::new(0.0)));
        assert_eq!(
            s1.reward,
            model.reward(&1, &true, &s1.next_state),
            "step reward must agree with reward() on running transitions"
        );

        let s2 = model.step(&2, &true, &mut rng);
        assert_eq!(s2, ModelStep::terminated(3, ScalarReward::new(1.0)));
        assert_eq!(
            s2.reward,
            model.reward(&2, &true, &s2.next_state),
            "step reward must agree with reward() on goal-entering transitions"
        );

        // Already-terminal absorbing self-loop must agree across step() and reward().
        let s3 = model.step(&3, &true, &mut rng);
        assert_eq!(s3, ModelStep::terminated(3, ScalarReward::new(0.0)));
        assert_eq!(
            s3.reward,
            model.reward(&3, &true, &s3.next_state),
            "step(terminal) reward must agree with reward(terminal, a, terminal)"
        );
    }

    #[test]
    fn test_transition_dynamics_stochastic_is_reproducible_from_caller_rng() {
        let mut model = MockSlipModel { success_prob: 0.5 };
        let mut rollout = |seed: u64| {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut state = 0_i32;
            let mut trace = Vec::with_capacity(16);
            for _ in 0..16 {
                let step = model.step(&state, &1, &mut rng);
                assert_eq!(step.reward, model.reward(&state, &1, &step.next_state));
                state = step.next_state;
                trace.push(state);
            }
            trace
        };

        assert_eq!(
            rollout(99),
            rollout(99),
            "identical caller RNG seeds must produce identical stochastic traces"
        );
        assert_ne!(
            rollout(99),
            rollout(100),
            "distinct caller RNG seeds must sample different stochastic traces"
        );
    }

    #[test]
    fn test_transition_dynamics_is_dyn_compatible() {
        let mut concrete = MockLineModel { goal: 2 };
        let model: &mut dyn TransitionDynamics<u8, bool> = &mut concrete;
        let mut rng = StdRng::seed_from_u64(0);

        let step = model.step(&1, &true, &mut rng);
        assert_eq!(step, ModelStep::terminated(2, ScalarReward::new(1.0)));
        assert_eq!(
            step.reward,
            model.reward(&1, &true, &step.next_state),
            "dyn TransitionDynamics must dispatch step() and reward() consistently"
        );
    }
}
