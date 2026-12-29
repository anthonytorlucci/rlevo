//! Fixed-horizon observation frame-stacking wrapper ([`FrameStack`]).
//!
//! [`FrameStack`] augments any [`Environment`] by keeping a sliding window of
//! the `K` most recent observations in oldest-first order,
//! `[t - (K - 1), ..., t]`, exposed as [`FrameStackObservation`]. The stacked
//! observation prepends a leading axis of length `K` to the inner observation's
//! [`Observation::SHAPE`], producing `[K, ..O::SHAPE]` and raising a downstream
//! RL agent's batched input rank `BOR` by one (ADR 0101, ADR 0122).
//!
//! Frames are stored as [`Arc<O>`] so each step allocates one wrapper instead of
//! cloning `K` full observations, and cloning a [`FrameStackObservation`] into
//! a replay buffer bumps `K` reference counts rather than copying payloads.

use std::fmt::Debug;
use std::sync::Arc;

use rlevo_core::base::{HostRow, Observation};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::episode::EpisodeGuard;
use rlevo_core::render::{Scene, SceneSource};

/// Maximum inner observation rank supported by [`FrameStack`] and
/// [`FrameStackObservation`].
///
/// Prepending the stack axis yields a stacked observation of rank
/// `O::SHAPE.len() + 1 <= MAX_INNER_RANK + 1` (and a batched model input rank
/// `BOR = O::SHAPE.len() + 2 <= MAX_INNER_RANK + 2`).
pub const MAX_INNER_RANK: usize = 7;

/// Backing buffer capacity for compile-time stacked-shape construction.
const MAX_STACKED_RANK: usize = MAX_INNER_RANK + 1;

const fn assert_stack_invariants(k: usize, inner_rank: usize) {
    assert!(k > 0, "FrameStack requires stack depth K >= 1");
    assert!(
        inner_rank <= MAX_INNER_RANK,
        "FrameStack inner observation rank exceeds MAX_INNER_RANK"
    );
}

const fn compute_stacked_shape(k: usize, inner: &[usize]) -> [usize; MAX_STACKED_RANK] {
    assert_stack_invariants(k, inner.len());
    let mut out = [0_usize; MAX_STACKED_RANK];
    out[0] = k;
    let mut i = 0;
    while i < inner.len() {
        out[i + 1] = inner[i];
        i += 1;
    }
    out
}

/// A fixed-depth stack of `K` shared observations emitted by [`FrameStack`].
///
/// Frames are stored oldest-first: index `0` is the oldest frame (`t - (K - 1)`)
/// and index `K - 1` is the most recent frame (`t`). Each frame is held behind
/// an [`Arc<O>`] so cloning a stacked observation (for example, into an
/// off-policy replay buffer) only bumps `K` reference counts rather than
/// deep-cloning the underlying observation payloads.
///
/// # Shape and host-row layout
///
/// - [`Observation::SHAPE`] is `[K, ..O::SHAPE]`, computed at compile time for
///   any inner observation with `O::SHAPE.len() <= MAX_INNER_RANK` and `K >= 1`.
///   For example, wrapping [`GridObservation`](crate::grids::core::observation::GridObservation)
///   (`SHAPE = &[7, 7, 3]`) with `K = 4` yields `SHAPE = &[4, 7, 7, 3]`, which
///   pairs with a rank-5 batched model (`BOR = 5`).
/// - [`HostRow::write_host_row`] appends each frame's host row in oldest-first
///   order without clearing `buf`, matching row-major `[K, ..O::SHAPE]`.
/// - [`HostRow::row_is_finite`] delegates to each inner frame, preserving
///   `$O(1)$`-per-frame finiteness checks on integer-backed observations such as
///   [`GridObservation`](crate::grids::core::observation::GridObservation) and
///   [`PixelObservation`](crate::pixel_grid::PixelObservation).
///
/// # Examples
///
/// ```rust
/// use rlevo_core::base::Observation;
/// use rlevo_core::environment::Environment;
/// use rlevo_environments::classic::cartpole::{CartPole, CartPoleAction, CartPoleObservation};
/// use rlevo_environments::wrappers::{FrameStack, FrameStackObservation};
///
/// assert_eq!(FrameStackObservation::<CartPoleObservation, 4>::SHAPE, &[4, 4]);
///
/// let mut env = FrameStack::<CartPole, 4>::new(CartPole::default());
/// let snap = env.reset().expect("reset");
/// assert_eq!(snap.observation.frames().len(), 4);
/// let _ = env.step(CartPoleAction::Right).expect("step");
/// ```
///
/// # Build errors
///
/// Reading [`Observation::SHAPE`] with `K == 0`, or with an inner rank above
/// [`MAX_INNER_RANK`], fails at build time (`cargo build` / `cargo test`, not
/// `cargo check`):
///
/// ```compile_fail,E0080
/// use rlevo_core::base::Observation;
/// use rlevo_environments::classic::cartpole::CartPoleObservation;
/// use rlevo_environments::wrappers::FrameStackObservation;
///
/// let _ = FrameStackObservation::<CartPoleObservation, 0>::SHAPE;
/// ```
#[derive(Debug, PartialEq, Eq)]
pub struct FrameStackObservation<O, const K: usize> {
    frames: [Arc<O>; K],
}

impl<O, const K: usize> Clone for FrameStackObservation<O, K> {
    fn clone(&self) -> Self {
        Self {
            frames: self.frames.clone(),
        }
    }
}

impl<O: Observation, const K: usize> FrameStackObservation<O, K> {
    const SHAPE_BUF: [usize; MAX_STACKED_RANK] = compute_stacked_shape(K, O::SHAPE);
}

impl<O, const K: usize> FrameStackObservation<O, K> {
    /// Returns the `K` stacked frames in oldest-first order,
    /// `[t - (K - 1), ..., t]`.
    #[must_use]
    pub const fn frames(&self) -> &[Arc<O>; K] {
        &self.frames
    }

    /// Returns the most recent frame (`t`), stored at index `K - 1`.
    ///
    /// # Build errors
    ///
    /// `K` must be at least `1`. Instantiating `latest` with `K == 0` fails at
    /// build time (`cargo build` / `cargo test`, not `cargo check`):
    ///
    /// ```compile_fail,E0080
    /// use rlevo_environments::classic::cartpole::CartPoleObservation;
    /// use rlevo_environments::wrappers::FrameStackObservation;
    ///
    /// let f: fn(&FrameStackObservation<CartPoleObservation, 0>) -> &CartPoleObservation =
    ///     FrameStackObservation::latest;
    /// let _ = f;
    /// ```
    #[must_use]
    pub fn latest(&self) -> &O {
        const {
            assert!(K > 0, "FrameStack requires stack depth K >= 1");
        };
        &self.frames[K - 1]
    }
}

impl<O: Observation, const K: usize> Observation for FrameStackObservation<O, K> {
    const SHAPE: &'static [usize] = const { &Self::SHAPE_BUF }.split_at(O::SHAPE.len() + 1).0;
}

impl<O: HostRow, const K: usize> HostRow for FrameStackObservation<O, K> {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        for frame in &self.frames {
            frame.write_host_row(buf);
        }
    }

    fn row_is_finite(&self, scratch: &mut Vec<f32>) -> bool {
        self.frames.iter().all(|frame| frame.row_is_finite(scratch))
    }
}

/// Wraps an [`Environment`] and stacks its last `K` observations along a new
/// leading axis (`[K, ..O::SHAPE]`).
///
/// On [`Environment::reset`], the inner environment is reset first; on success,
/// the stack is filled with `K` shared references ([`Arc`]) to the initial
/// observation `obs_0`. On each [`Environment::step`], the oldest frame is
/// dropped and the new observation is pushed into slot `K - 1`, preserving
/// oldest-first order `[t - (K - 1), ..., t]`.
///
/// Both [`reset`](Environment::reset) and [`step`](Environment::step) preserve
/// the inner snapshot's `reward`, `status`, and `metadata` verbatim.
/// [`SceneSource`] is forwarded directly to the wrapped environment.
///
/// # Post-terminal contract and `inner_mut`
///
/// `FrameStack` holds its own [`EpisodeGuard`], checked before delegating
/// [`Environment::step`], recorded on `Ok`, and reset only after a successful
/// [`Environment::reset`]. This guarantees post-terminal rejection even when
/// wrapping an unguarded outside environment, and prevents stale frames from a
/// finished episode leaking if the inner environment is reset directly through
/// [`inner_mut`](Self::inner_mut). Any failed `reset` or `step` leaves both the
/// frame buffer and guard untouched.
///
/// Calling [`Environment::step`] before [`Environment::reset`] (for example,
/// when wrapping an already-reset environment) lazily seeds all `K` slots with
/// that first step's observation rather than panicking; call
/// [`Environment::reset`] before stepping whenever `obs_0` should seed the
/// history.
///
/// # Examples
///
/// ```rust
/// use rlevo_core::base::Observation;
/// use rlevo_core::environment::Environment;
/// use rlevo_environments::grids::memory::MemoryEnv;
/// use rlevo_environments::grids::core::action::GridAction;
/// use rlevo_environments::wrappers::FrameStack;
///
/// let mut env = FrameStack::<MemoryEnv, 4>::new(MemoryEnv::default());
/// let snap0 = env.reset().expect("reset");
/// assert_eq!(
///     <<FrameStack<MemoryEnv, 4> as Environment>::ObservationType as Observation>::SHAPE,
///     &[4, 7, 7, 3]
/// );
/// assert_eq!(snap0.observation.frames().len(), 4);
///
/// let snap1 = env.step(GridAction::Forward).expect("step");
/// assert_eq!(snap1.observation.latest(), snap1.observation.frames()[3].as_ref());
/// ```
pub struct FrameStack<E: Environment, const K: usize> {
    inner: E,
    frames: Option<[Arc<E::ObservationType>; K]>,
    guard: EpisodeGuard,
}

impl<E: Environment, const K: usize> FrameStack<E, K> {
    /// Wrap `env` in a `K`-frame sliding window.
    ///
    /// # Build errors
    ///
    /// `K` must be at least `1`, and `E::ObservationType::SHAPE.len()` must be
    /// at most [`MAX_INNER_RANK`]. Both are checked in a `const` block, so a
    /// violation fails `cargo build` and `cargo test` (`cargo check` does not
    /// instantiate the block):
    ///
    /// ```compile_fail,E0080
    /// use rlevo_environments::classic::cartpole::CartPole;
    /// use rlevo_environments::wrappers::FrameStack;
    ///
    /// let _ = FrameStack::<CartPole, 0>::new(CartPole::default());
    /// ```
    ///
    /// ```compile_fail,E0080
    /// use rlevo_core::base::{Action, Observation};
    /// use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
    /// use rlevo_core::reward::ScalarReward;
    /// use rlevo_environments::wrappers::{FrameStack, MAX_INNER_RANK};
    ///
    /// #[derive(Debug, Clone)]
    /// struct TooDeepObs;
    /// impl Observation for TooDeepObs {
    ///     const SHAPE: &'static [usize] = &[1; MAX_INNER_RANK + 1];
    /// }
    ///
    /// #[derive(Debug, Clone)]
    /// struct DummyAction;
    /// impl Action for DummyAction {
    ///     fn is_valid(&self) -> bool {
    ///         true
    ///     }
    /// }
    ///
    /// struct TooDeepEnv;
    /// impl Environment for TooDeepEnv {
    ///     type ObservationType = TooDeepObs;
    ///     type ActionType = DummyAction;
    ///     fn reset(&mut self) -> Result<Snapshot<TooDeepObs>, EnvironmentError> {
    ///         Ok(Snapshot::running(TooDeepObs, ScalarReward(0.0)))
    ///     }
    ///     fn step(&mut self, _: DummyAction) -> Result<Snapshot<TooDeepObs>, EnvironmentError> {
    ///         Ok(Snapshot::running(TooDeepObs, ScalarReward(0.0)))
    ///     }
    /// }
    ///
    /// let _ = FrameStack::<TooDeepEnv, 4>::new(TooDeepEnv);
    /// ```
    #[must_use]
    pub fn new(env: E) -> Self {
        const {
            assert_stack_invariants(K, E::ObservationType::SHAPE.len());
        };
        Self {
            inner: env,
            frames: None,
            guard: EpisodeGuard::new(),
        }
    }

    /// Access the inner environment.
    #[must_use]
    pub const fn inner(&self) -> &E {
        &self.inner
    }

    /// Mutably access the inner environment.
    ///
    /// Mutating or resetting the inner environment directly bypasses the
    /// wrapper's frame buffer and [`EpisodeGuard`]; call
    /// [`Environment::reset`] on the `FrameStack` itself to start a fresh
    /// episode with a clean frame window.
    pub const fn inner_mut(&mut self) -> &mut E {
        &mut self.inner
    }
}

impl<E, const K: usize> Debug for FrameStack<E, K>
where
    E: Environment + Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameStack")
            .field("stack_depth", &K)
            .field("guard", &self.guard)
            .field("buffered", &self.frames.is_some())
            .field("inner", &self.inner)
            .finish()
    }
}

impl<E: Environment, const K: usize> Environment for FrameStack<E, K> {
    type ObservationType = FrameStackObservation<E::ObservationType, K>;
    type ActionType = E::ActionType;

    fn reset(&mut self) -> Result<Snapshot<Self::ObservationType>, EnvironmentError> {
        // Delegate first so a failed inner reset leaves the existing frame
        // buffer and episode guard untouched.
        let snap = self.inner.reset()?;
        let first = Arc::new(snap.observation);
        let stack: [Arc<E::ObservationType>; K] = std::array::from_fn(|_| Arc::clone(&first));
        self.frames = Some(stack.clone());
        self.guard.reset();
        Ok(Snapshot {
            observation: FrameStackObservation { frames: stack },
            reward: snap.reward,
            status: snap.status,
            metadata: snap.metadata,
        })
    }

    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<Self::ObservationType>, EnvironmentError> {
        self.guard.check()?;

        // Delegate before mutating the buffer so an invalid action or inner
        // error leaves the frame window and guard unchanged.
        let snap = self.inner.step(action)?;
        let next = Arc::new(snap.observation);
        let stack = if let Some(buf) = &mut self.frames {
            buf.rotate_left(1);
            buf[K - 1] = next;
            buf.clone()
        } else {
            let init: [Arc<E::ObservationType>; K] = std::array::from_fn(|_| Arc::clone(&next));
            self.frames = Some(init.clone());
            init
        };
        self.guard.record(snap.status);
        Ok(Snapshot {
            observation: FrameStackObservation { frames: stack },
            reward: snap.reward,
            status: snap.status,
            metadata: snap.metadata,
        })
    }
}

impl<E, const K: usize> SceneSource for FrameStack<E, K>
where
    E: Environment + SceneSource,
{
    fn scene(&self) -> Scene {
        self.inner.scene()
    }
}

#[cfg(test)]
mod tests {
    // Exact float checks here verify bit-for-bit row copying without
    // arithmetic, so equality is the invariant under test.
    #![allow(clippy::float_cmp)]

    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::classic::cartpole::{CartPole, CartPoleAction, CartPoleConfig};
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::base::Action;
    use rlevo_core::environment::{EpisodeStatus, SnapshotMetadata};
    use rlevo_core::reward::ScalarReward;

    // ── Shape tests across ranks ─────────────────────────────────────────────

    #[derive(Debug, Clone)]
    struct TestRank0Obs;
    impl Observation for TestRank0Obs {
        const SHAPE: &'static [usize] = &[];
    }

    #[derive(Debug, Clone)]
    struct TestRank1Obs;
    impl Observation for TestRank1Obs {
        const SHAPE: &'static [usize] = &[4];
    }

    #[derive(Debug, Clone)]
    struct TestRank2Obs;
    impl Observation for TestRank2Obs {
        const SHAPE: &'static [usize] = &[2, 3];
    }

    #[derive(Debug, Clone)]
    struct TestRank3Obs;
    impl Observation for TestRank3Obs {
        const SHAPE: &'static [usize] = &[7, 7, 3];
    }

    #[derive(Debug, Clone)]
    struct TestMaxRankObs;
    impl Observation for TestMaxRankObs {
        const SHAPE: &'static [usize] = &[2, 3, 4, 5, 6, 7, 8];
    }

    #[test]
    fn test_frame_stack_observation_shape_prepends_leading_axis_for_all_valid_ranks() {
        assert_eq!(
            FrameStackObservation::<TestRank0Obs, 3>::SHAPE,
            &[3],
            "rank-0 inner obs must become rank-1 [K]"
        );
        assert_eq!(
            FrameStackObservation::<TestRank1Obs, 4>::SHAPE,
            &[4, 4],
            "rank-1 inner obs must become [K, 4]"
        );
        assert_eq!(
            FrameStackObservation::<TestRank2Obs, 5>::SHAPE,
            &[5, 2, 3],
            "rank-2 inner obs must become [K, 2, 3]"
        );
        assert_eq!(
            FrameStackObservation::<TestRank3Obs, 4>::SHAPE,
            &[4, 7, 7, 3],
            "rank-3 inner obs must become [K, 7, 7, 3]"
        );
        assert_eq!(
            TestMaxRankObs::SHAPE.len(),
            MAX_INNER_RANK,
            "boundary fixture must exercise exact MAX_INNER_RANK"
        );
        assert_eq!(
            FrameStackObservation::<TestMaxRankObs, 2>::SHAPE,
            &[2, 2, 3, 4, 5, 6, 7, 8],
            "inner rank == MAX_INNER_RANK must succeed with rank MAX_INNER_RANK + 1"
        );
        assert_eq!(
            FrameStackObservation::<FrameStackObservation<TestRank2Obs, 2>, 3>::SHAPE,
            &[3, 2, 2, 3],
            "nested FrameStackObservation must prepend outer K ahead of inner K"
        );
    }

    // ── Clone-counting / stub fixtures ───────────────────────────────────────

    #[derive(Debug)]
    struct TestCountingObs {
        values: [f32; 2],
        clone_count: Arc<AtomicUsize>,
    }

    impl PartialEq for TestCountingObs {
        fn eq(&self, other: &Self) -> bool {
            self.values == other.values
        }
    }

    impl Clone for TestCountingObs {
        fn clone(&self) -> Self {
            self.clone_count.fetch_add(1, Ordering::Relaxed);
            Self {
                values: self.values,
                clone_count: Arc::clone(&self.clone_count),
            }
        }
    }

    impl Observation for TestCountingObs {
        const SHAPE: &'static [usize] = &[2];
    }

    impl HostRow for TestCountingObs {
        fn write_host_row(&self, buf: &mut Vec<f32>) {
            buf.extend_from_slice(&self.values);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum TestAction {
        Ok,
        Invalid,
    }

    impl Action for TestAction {
        fn is_valid(&self) -> bool {
            matches!(self, Self::Ok)
        }
    }

    #[derive(Debug, Clone)]
    struct StubEnv {
        step_idx: usize,
        end_at: usize,
        end_status: EpisodeStatus,
        reset_should_fail: bool,
        emit_metadata: bool,
        reset_reward: f32,
        step_calls: usize,
        next_override: Option<[f32; 2]>,
        clone_count: Arc<AtomicUsize>,
    }

    impl StubEnv {
        fn new(end_at: usize, end_status: EpisodeStatus) -> Self {
            Self {
                step_idx: 0,
                end_at,
                end_status,
                reset_should_fail: false,
                emit_metadata: false,
                reset_reward: 0.0,
                step_calls: 0,
                next_override: None,
                clone_count: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn values_for(idx: usize) -> [f32; 2] {
            let base = (idx * 10) as f32;
            [base, base + 1.0]
        }

        fn obs_for(&self, idx: usize) -> TestCountingObs {
            TestCountingObs {
                values: Self::values_for(idx),
                clone_count: Arc::clone(&self.clone_count),
            }
        }
    }

    impl Environment for StubEnv {
        type ObservationType = TestCountingObs;
        type ActionType = TestAction;

        fn reset(&mut self) -> Result<Snapshot<TestCountingObs>, EnvironmentError> {
            if self.reset_should_fail {
                return Err(EnvironmentError::RenderFailed(
                    "stub reset failure".to_string(),
                ));
            }
            self.step_idx = 0;
            let mut snap = Snapshot::running(self.obs_for(0), ScalarReward(self.reset_reward));
            if self.emit_metadata {
                snap = snap.with_metadata(SnapshotMetadata::new().with("phase", 1.0));
            }
            Ok(snap)
        }

        fn step(
            &mut self,
            action: TestAction,
        ) -> Result<Snapshot<TestCountingObs>, EnvironmentError> {
            if !action.is_valid() {
                return Err(EnvironmentError::InvalidAction(
                    "invalid stub action".to_string(),
                ));
            }
            self.step_calls += 1;
            self.step_idx += 1;
            let obs = self.next_override.take().map_or_else(
                || self.obs_for(self.step_idx),
                |values| TestCountingObs {
                    values,
                    clone_count: Arc::clone(&self.clone_count),
                },
            );
            let status = if self.step_idx >= self.end_at {
                self.end_status
            } else {
                EpisodeStatus::Running
            };
            let reward = ScalarReward(self.step_idx as f32);
            let mut snap = Snapshot {
                observation: obs,
                reward,
                status,
                metadata: None,
            };
            if self.emit_metadata {
                snap = snap
                    .with_metadata(SnapshotMetadata::new().with("step_tag", self.step_idx as f32));
            }
            Ok(snap)
        }
    }

    // ── Ordering, sharing, and K == 1 ────────────────────────────────────────

    #[test]
    fn test_frame_stack_oldest_first_window_and_arc_sharing() {
        let mut env = FrameStack::<StubEnv, 4>::new(StubEnv::new(100, EpisodeStatus::Terminated));
        let clone_count = Arc::clone(&env.inner().clone_count);

        let s0 = env.reset().expect("reset must succeed");
        let f0 = s0.observation.frames();
        assert_eq!(
            f0.iter().map(|a| a.values).collect::<Vec<_>>(),
            vec![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
            "reset must fill all K slots with obs_0"
        );
        for slot in &f0[1..] {
            assert!(
                Arc::ptr_eq(&f0[0], slot),
                "reset must share one Arc<O> allocation across all K slots"
            );
        }
        assert_eq!(
            s0.observation.latest().values,
            [0.0, 1.0],
            "latest() after reset must return obs_0"
        );

        // Clone the stacked observation (as a replay buffer does) and step 5 times.
        let s0_clone = s0.observation.clone();
        assert_eq!(s0_clone, s0.observation, "cloned stack must equal original");
        assert!(
            Arc::ptr_eq(&s0_clone.frames()[0], &s0.observation.frames()[0]),
            "cloning FrameStackObservation must share underlying Arc<O>"
        );

        let mut prev = s0.observation;
        for step in 1..=5_usize {
            let snap = env.step(TestAction::Ok).expect("step must succeed");
            let cur = snap.observation;
            for i in 0..3 {
                assert!(
                    Arc::ptr_eq(&prev.frames()[i + 1], &cur.frames()[i]),
                    "step {step}: slot {i} must share Arc pointer with previous slot {}",
                    i + 1
                );
            }
            let expected_latest = StubEnv::values_for(step);
            assert_eq!(
                cur.latest().values,
                expected_latest,
                "step {step}: latest() must be the new observation"
            );
            prev = cur;
        }

        // After 5 steps with K=4, window must be [obs_2, obs_3, obs_4, obs_5].
        assert_eq!(
            prev.frames().iter().map(|a| a.values).collect::<Vec<_>>(),
            vec![[20.0, 21.0], [30.0, 31.0], [40.0, 41.0], [50.0, 51.0]],
            "window after 5 steps must be oldest-first [t-3, t-2, t-1, t]"
        );

        assert_eq!(
            clone_count.load(Ordering::Relaxed),
            0,
            "FrameStack reset, step, and observation clone must perform zero inner O::clone calls"
        );
    }

    #[test]
    fn test_frame_stack_depth_one_replaces_single_slot() {
        let mut env = FrameStack::<StubEnv, 1>::new(StubEnv::new(10, EpisodeStatus::Terminated));
        let s0 = env.reset().expect("reset must succeed");
        assert_eq!(
            FrameStackObservation::<TestCountingObs, 1>::SHAPE,
            &[1, 2],
            "K=1 must still prepend the leading axis of length 1"
        );
        assert_eq!(s0.observation.latest().values, [0.0, 1.0]);

        let s1 = env.step(TestAction::Ok).expect("step must succeed");
        assert_eq!(s1.observation.frames().len(), 1);
        assert_eq!(s1.observation.latest().values, [10.0, 11.0]);
    }

    #[test]
    fn test_frame_stack_reset_discards_previous_episode_window() {
        let mut env = FrameStack::<StubEnv, 3>::new(StubEnv::new(10, EpisodeStatus::Terminated));
        env.reset().expect("first reset");
        env.step(TestAction::Ok).expect("step 1");
        env.step(TestAction::Ok).expect("step 2");

        // The step after the reset reads the stored window, which the snapshot
        // `reset` returns does not show.
        env.reset().expect("second reset");
        let s1 = env.step(TestAction::Ok).expect("first step after reset");
        assert_eq!(
            s1.observation
                .frames()
                .iter()
                .map(|a| a.values)
                .collect::<Vec<_>>(),
            vec![[0.0, 1.0], [0.0, 1.0], [10.0, 11.0]],
            "a frame from the previous episode must not survive reset"
        );
    }

    // ── HostRow serialization and finiteness ─────────────────────────────────

    #[test]
    fn test_frame_stack_host_row_appends_oldest_first_without_clearing() {
        let mut env = FrameStack::<StubEnv, 3>::new(StubEnv::new(10, EpisodeStatus::Terminated));
        env.reset().expect("reset");
        env.step(TestAction::Ok).expect("step 1");
        let s2 = env.step(TestAction::Ok).expect("step 2");

        // Window is [obs_0, obs_1, obs_2] => [0, 1, 10, 11, 20, 21].
        let mut buf = vec![-99.0_f32];
        s2.observation.write_host_row(&mut buf);

        let expected_row_len: usize = FrameStackObservation::<TestCountingObs, 3>::SHAPE
            .iter()
            .product();
        assert_eq!(
            buf.len(),
            1 + expected_row_len,
            "write_host_row must append exactly SHAPE.iter().product() floats without clearing buf"
        );
        assert_eq!(
            buf,
            vec![-99.0, 0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
            "row must preserve prefix and append frames in oldest-first row-major order"
        );
    }

    #[test]
    fn test_frame_stack_row_is_finite_detects_non_finite_in_any_slot() {
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut env =
                FrameStack::<StubEnv, 3>::new(StubEnv::new(10, EpisodeStatus::Terminated));
            let mut scratch = Vec::new();

            let s0 = env.reset().expect("reset");
            assert!(
                s0.observation.row_is_finite(&mut scratch),
                "clean reset stack must be finite"
            );

            // Inject non-finite on step 1 -> newest slot (index 2).
            env.inner_mut().next_override = Some([1.0, bad]);
            let s1 = env.step(TestAction::Ok).expect("step 1");
            assert!(
                !s1.observation.row_is_finite(&mut scratch),
                "non-finite value {bad:?} in newest slot must be rejected"
            );

            // Step 2 -> non-finite shifts to middle slot (index 1).
            let s2 = env.step(TestAction::Ok).expect("step 2");
            assert!(
                !s2.observation.row_is_finite(&mut scratch),
                "non-finite value {bad:?} in middle slot must be rejected"
            );

            // Step 3 -> non-finite shifts to oldest slot (index 0).
            let s3 = env.step(TestAction::Ok).expect("step 3");
            assert!(
                !s3.observation.row_is_finite(&mut scratch),
                "non-finite value {bad:?} in oldest slot must be rejected"
            );

            // Step 4 -> non-finite evicted; stack is clean again.
            let s4 = env.step(TestAction::Ok).expect("step 4");
            assert!(
                s4.observation.row_is_finite(&mut scratch),
                "stack must be finite again once non-finite frame {bad:?} is evicted"
            );
        }
    }

    #[derive(Debug, Clone)]
    struct TestFastFiniteObs(u8);

    impl Observation for TestFastFiniteObs {
        const SHAPE: &'static [usize] = &[1];
    }

    impl HostRow for TestFastFiniteObs {
        fn write_host_row(&self, buf: &mut Vec<f32>) {
            buf.push(f32::from(self.0));
        }

        fn row_is_finite(&self, _scratch: &mut Vec<f32>) -> bool {
            let _: &u8 = &self.0;
            true
        }
    }

    #[derive(Debug)]
    struct TestFastFiniteEnv(u8);

    impl Environment for TestFastFiniteEnv {
        type ObservationType = TestFastFiniteObs;
        type ActionType = TestAction;

        fn reset(&mut self) -> Result<Snapshot<TestFastFiniteObs>, EnvironmentError> {
            self.0 = 0;
            Ok(Snapshot::running(TestFastFiniteObs(0), ScalarReward(0.0)))
        }

        fn step(
            &mut self,
            _action: TestAction,
        ) -> Result<Snapshot<TestFastFiniteObs>, EnvironmentError> {
            self.0 = self.0.wrapping_add(1);
            Ok(Snapshot::running(
                TestFastFiniteObs(self.0),
                ScalarReward(0.0),
            ))
        }
    }

    #[test]
    fn test_frame_stack_row_is_finite_preserves_zero_write_fast_path() {
        let mut env = FrameStack::<TestFastFiniteEnv, 4>::new(TestFastFiniteEnv(0));
        let snap = env.reset().expect("reset");
        let mut scratch = Vec::new();
        assert!(
            snap.observation.row_is_finite(&mut scratch),
            "integer-backed stacked obs must report finite"
        );
        assert!(
            scratch.is_empty(),
            "delegating row_is_finite must preserve the inner O(1) zero-write fast path"
        );
    }

    // ── Snapshot passthrough (reward, status, metadata) ──────────────────────

    #[test]
    fn test_frame_stack_preserves_reward_status_and_metadata_on_reset_and_step() {
        let mut stub = StubEnv::new(2, EpisodeStatus::Truncated);
        stub.emit_metadata = true;
        stub.reset_reward = 0.25;
        let mut env = FrameStack::<StubEnv, 2>::new(stub);

        let s0 = env.reset().expect("reset");
        assert_eq!(
            s0.reward,
            ScalarReward(0.25),
            "reset reward must pass through"
        );
        assert_eq!(
            s0.status,
            EpisodeStatus::Running,
            "reset status must pass through"
        );
        assert_eq!(
            s0.metadata
                .as_ref()
                .and_then(|m| m.components.get("phase"))
                .copied(),
            Some(1.0),
            "reset metadata must pass through verbatim"
        );

        let s1 = env.step(TestAction::Ok).expect("step 1");
        assert_eq!(
            s1.reward,
            ScalarReward(1.0),
            "step 1 reward must pass through"
        );
        assert_eq!(
            s1.status,
            EpisodeStatus::Running,
            "step 1 status must pass through"
        );
        assert_eq!(
            s1.metadata
                .as_ref()
                .and_then(|m| m.components.get("step_tag"))
                .copied(),
            Some(1.0),
            "step 1 metadata must pass through verbatim"
        );

        let s2 = env.step(TestAction::Ok).expect("step 2");
        assert_eq!(
            s2.reward,
            ScalarReward(2.0),
            "step 2 reward must pass through"
        );
        assert_eq!(
            s2.status,
            EpisodeStatus::Truncated,
            "step 2 terminal status must pass through unchanged"
        );
        assert_eq!(
            s2.metadata
                .as_ref()
                .and_then(|m| m.components.get("step_tag"))
                .copied(),
            Some(2.0),
            "step 2 metadata must pass through verbatim"
        );
    }

    // ── Failure handling, post-terminal guard, and buffer preservation ───────

    #[test]
    fn test_frame_stack_failed_step_preserves_buffer_and_guard() {
        let mut env = FrameStack::<StubEnv, 3>::new(StubEnv::new(10, EpisodeStatus::Terminated));
        env.reset().expect("reset");
        let s1 = env.step(TestAction::Ok).expect("step 1");
        let frames_before = env.frames.clone().expect("buffer populated");

        let err = env
            .step(TestAction::Invalid)
            .expect_err("invalid action must fail");
        assert!(
            matches!(err, EnvironmentError::InvalidAction(_)),
            "wrapper must propagate InvalidAction, got {err:?}"
        );
        assert_eq!(
            env.frames.as_ref(),
            Some(&frames_before),
            "failed step must leave the internal frame buffer untouched"
        );

        // Subsequent valid step must still see s1's window shifted by one.
        let s2 = env.step(TestAction::Ok).expect("step 2");
        assert!(
            Arc::ptr_eq(&s1.observation.frames()[2], &s2.observation.frames()[1]),
            "after a rejected step, the next valid step must build on the preserved window"
        );
    }

    #[test]
    fn test_frame_stack_rejects_post_terminal_step_for_terminated_and_truncated() {
        for end_status in [EpisodeStatus::Terminated, EpisodeStatus::Truncated] {
            let mut env = FrameStack::<StubEnv, 2>::new(StubEnv::new(2, end_status));
            assert_rejects_post_terminal_step(
                &mut env,
                |e| {
                    e.reset().expect("reset");
                    let mut snap = e.step(TestAction::Ok).expect("step 1");
                    while !snap.status.is_done() {
                        snap = e.step(TestAction::Ok).expect("step until done");
                    }
                    snap
                },
                TestAction::Ok,
            );
        }
    }

    #[test]
    fn test_frame_stack_post_terminal_rejection_preserves_buffer_and_skips_inner() {
        let mut env = FrameStack::<StubEnv, 2>::new(StubEnv::new(1, EpisodeStatus::Terminated));
        env.reset().expect("reset");
        let terminal = env.step(TestAction::Ok).expect("terminal step");
        assert_eq!(terminal.status, EpisodeStatus::Terminated);

        let calls_before = env.inner().step_calls;
        let frames_before = env.frames.clone().expect("buffer populated");

        let err = env
            .step(TestAction::Ok)
            .expect_err("step after termination must be rejected");
        assert!(
            matches!(
                err,
                EnvironmentError::StepAfterEpisodeEnd {
                    status: EpisodeStatus::Terminated
                }
            ),
            "expected StepAfterEpisodeEnd(Terminated), got {err:?}"
        );
        assert_eq!(
            env.inner().step_calls,
            calls_before,
            "rejected post-terminal step must not reach the inner environment"
        );
        assert_eq!(
            env.frames.as_ref(),
            Some(&frames_before),
            "rejected post-terminal step must leave frame buffer untouched"
        );
    }

    #[test]
    fn test_frame_stack_failed_reset_preserves_closed_guard_and_buffer() {
        let mut env = FrameStack::<StubEnv, 2>::new(StubEnv::new(1, EpisodeStatus::Terminated));
        env.reset().expect("reset");
        env.step(TestAction::Ok).expect("terminal step");
        let frames_before = env.frames.clone().expect("buffer populated");

        env.inner_mut().reset_should_fail = true;
        let err = env.reset().expect_err("reset must propagate inner error");
        assert!(
            matches!(err, EnvironmentError::RenderFailed(_)),
            "expected RenderFailed, got {err:?}"
        );
        assert_eq!(
            env.frames.as_ref(),
            Some(&frames_before),
            "failed reset must not wipe or alter prior frame buffer"
        );
        assert!(
            matches!(
                env.step(TestAction::Ok),
                Err(EnvironmentError::StepAfterEpisodeEnd {
                    status: EpisodeStatus::Terminated
                })
            ),
            "failed reset must not re-open a terminated episode"
        );

        // Once disarmed, a successful reset re-opens the guard and refreshes frames.
        env.inner_mut().reset_should_fail = false;
        let fresh = env.reset().expect("reset must succeed once disarmed");
        assert_eq!(fresh.observation.latest().values, [0.0, 1.0]);
        assert!(env.step(TestAction::Ok).is_ok());
    }

    #[test]
    fn test_frame_stack_guard_blocks_stale_frames_after_direct_inner_reset() {
        let mut env = FrameStack::<StubEnv, 2>::new(StubEnv::new(1, EpisodeStatus::Terminated));
        env.reset().expect("reset");
        env.step(TestAction::Ok).expect("terminal step");

        // Reset inner env behind the wrapper's back.
        env.inner_mut().reset().expect("direct inner reset");

        // Wrapper's own guard must still reject so stale frames cannot leak.
        let err = env
            .step(TestAction::Ok)
            .expect_err("wrapper guard must reject step until wrapper reset() is called");
        assert!(
            matches!(
                err,
                EnvironmentError::StepAfterEpisodeEnd {
                    status: EpisodeStatus::Terminated
                }
            ),
            "expected StepAfterEpisodeEnd(Terminated), got {err:?}"
        );
    }

    #[test]
    fn test_frame_stack_step_before_reset_lazily_seeds_all_slots() {
        let mut env = FrameStack::<StubEnv, 3>::new(StubEnv::new(10, EpisodeStatus::Terminated));
        let s1 = env
            .step(TestAction::Ok)
            .expect("pre-reset step must succeed");
        let f = s1.observation.frames();
        assert_eq!(
            f.iter().map(|a| a.values).collect::<Vec<_>>(),
            vec![[10.0, 11.0], [10.0, 11.0], [10.0, 11.0]],
            "pre-reset step must lazily seed all K slots with obs_1"
        );
        assert!(
            Arc::ptr_eq(&f[0], &f[1]) && Arc::ptr_eq(&f[1], &f[2]),
            "lazy pre-reset seed must share one Arc<O> allocation"
        );
    }

    // ── SceneSource forwarding & Debug ───────────────────────────────────────

    #[test]
    fn test_frame_stack_forwards_scene_source_and_implements_debug() {
        let cartpole = CartPole::with_config(CartPoleConfig::default()).expect("valid config");
        let mut stacked = FrameStack::<CartPole, 4>::new(cartpole);
        let debug_str = format!("{stacked:?}");
        assert!(
            debug_str.contains("FrameStack"),
            "Debug output must name FrameStack, got {debug_str}"
        );

        stacked.reset().expect("reset");
        assert!(
            !stacked.scene().is_empty(),
            "wrapped CartPole must emit a non-empty scene"
        );
        assert_eq!(
            stacked.scene(),
            stacked.inner().scene(),
            "FrameStack::scene must match inner env after reset"
        );
        stacked.step(CartPoleAction::Right).expect("step");
        assert_eq!(
            stacked.scene(),
            stacked.inner().scene(),
            "FrameStack::scene must match inner env after step"
        );
    }
}
