//! Sliding-window `$n$`-step discounted return accumulator for off-policy
//! value-based agents (DQN, C51, QR-DQN).
//!
//! Accumulates up to `n_step` consecutive transitions within an episode and
//! emits [`DiscountedDiscreteTransition`]s carrying the folded `$k$`-step
//! return `$\sum_{j=0}^{k-1} \gamma^j r_{t+j}$` (computed in `f64` and
//! narrowed once to `f32`) together with the exact effective bootstrap
//! discount `$\gamma^k$` (`$1 \le k \le n$`).
//!
//! # Episode boundaries
//!
//! - When `n_step == 1`, no window capacity is allocated and every pushed step
//!   emits immediately with `discount = gamma as f32`.
//! - When `n_step > 1`:
//!   - Each `Running` step buffers until `n_step` steps are queued, then pops
//!     and emits the front `$n$`-step transition with `discount = gamma^n`.
//!   - A step with `status.is_done()` (`Terminated` or `Truncated`) flushes
//!     all `$1 \le k \le L$` suffix windows in `$O(L)$` time in chronological
//!     order, each with `status` and its own effective `$\gamma^k$`.
//!   - [`NStepAccumulator::flush`] drains any open partial tail (`$1 \le k < n$`)
//!     when the driver cuts an episode (`Agent::on_episode_end`), switches
//!     training phase (`Agent::set_training`), or drops a mid-episode non-finite
//!     step (ADR 0113 analogy), preventing trajectories from stitching across
//!     episode boundaries.

use std::collections::VecDeque;

use rlevo_core::environment::EpisodeStatus;

use crate::replay::DiscountedDiscreteTransition;

/// Cap on initial [`VecDeque`] pre-allocation so an arbitrarily large validated
/// `n_step` (e.g. `usize::MAX` for Monte Carlo returns) never aborts on
/// allocation at agent construction.
const PREALLOC_CAP: usize = 1024;

/// Computes `base^exp` in `f64` for any `usize` exponent without narrowing
/// `exp` to `i32`.
#[must_use]
pub(crate) fn pow_usize(mut base: f64, mut exp: usize) -> f64 {
    if exp == 0 {
        return 1.0;
    }
    if exp == 1 {
        return base;
    }
    let mut acc = 1.0_f64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc *= base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base;
        }
    }
    acc
}

#[derive(Debug)]
struct PendingStep<O> {
    obs: O,
    action: usize,
    reward: f32,
    next_obs: O,
}

/// Sliding-window accumulator for `$n$`-step discounted returns.
#[derive(Debug)]
pub(crate) struct NStepAccumulator<O> {
    n_step: usize,
    gamma: f64,
    /// Precomputed `$\gamma^n$` narrowed to `f32` (exact `gamma as f32` at `n == 1`).
    gamma_n: f32,
    window: VecDeque<PendingStep<O>>,
}

impl<O> NStepAccumulator<O> {
    /// Creates an accumulator for `n_step`-step returns with discount `gamma`.
    ///
    /// # Panics
    ///
    /// Panics if `n_step == 0`. Every caller validates `n_step >= 1` via its
    /// config's `Validate` impl first.
    // `gamma` is validated in `[0.0, 1.0]`, so `gamma^n` lies in `[0.0, 1.0]`
    // and narrows intentionally from `f64` to the replay/tensor `f32` dtype.
    #[allow(clippy::cast_possible_truncation)]
    #[must_use]
    pub(crate) fn new(n_step: usize, gamma: f64) -> Self {
        assert!(n_step >= 1, "n_step must be at least 1, got 0");
        let cap = if n_step == 1 {
            0
        } else {
            n_step.min(PREALLOC_CAP)
        };
        Self {
            n_step,
            gamma,
            gamma_n: pow_usize(gamma, n_step) as f32,
            window: VecDeque::with_capacity(cap),
        }
    }

    /// Appends one validated environment step and invokes `emit` for every
    /// completed transition (0 or 1 mid-episode; `$1..=L$` when `status.is_done()`).
    pub(crate) fn push(
        &mut self,
        obs: O,
        action: usize,
        reward: f32,
        next_obs: O,
        status: EpisodeStatus,
        mut emit: impl FnMut(DiscountedDiscreteTransition<O>),
    ) where
        O: Clone,
    {
        if self.n_step == 1 {
            emit(DiscountedDiscreteTransition {
                obs,
                action,
                reward,
                discount: self.gamma_n,
                next_obs,
                status,
            });
            return;
        }

        self.window.push_back(PendingStep {
            obs,
            action,
            reward,
            next_obs,
        });

        if status.is_done() {
            self.flush_with_status(status, emit);
            return;
        }

        if self.window.len() == self.n_step {
            let folded_reward = self.fold_window_reward();
            let last_next_obs = self
                .window
                .back()
                .expect("window has n_step >= 2 elements")
                .next_obs
                .clone();
            let first = self
                .window
                .pop_front()
                .expect("window has n_step >= 2 elements");
            emit(DiscountedDiscreteTransition {
                obs: first.obs,
                action: first.action,
                reward: folded_reward,
                discount: self.gamma_n,
                next_obs: last_next_obs,
                status: EpisodeStatus::Running,
            });
        }
    }

    /// Flushes any pending `$1 \le k < n$` partial windows in chronological
    /// order, marking each with `status` (or [`EpisodeStatus::Truncated`] if a
    /// caller passes [`EpisodeStatus::Running`]). No-op when empty.
    pub(crate) fn flush(
        &mut self,
        status: EpisodeStatus,
        emit: impl FnMut(DiscountedDiscreteTransition<O>),
    ) where
        O: Clone,
    {
        if self.window.is_empty() {
            return;
        }
        let end_status = if status.is_done() {
            status
        } else {
            EpisodeStatus::Truncated
        };
        self.flush_with_status(end_status, emit);
    }

    /// Folds the rewards currently in `self.window` via reverse Horner scan in
    /// `f64`, narrowing once to `f32`.
    // Accumulates in `f64` to avoid intermediate cancellation and narrows once
    // to `f32`; any overflow to `±inf` is caught downstream by `FiniteRewardGuard`.
    #[allow(clippy::cast_possible_truncation)]
    fn fold_window_reward(&self) -> f32 {
        let mut acc = 0.0_f64;
        for step in self.window.iter().rev() {
            acc = f64::from(step.reward) + self.gamma * acc;
        }
        acc as f32
    }

    /// Single `$O(L)$` reverse-suffix pass computing `(reward, gamma^k)` for
    /// every suffix `i..L`, then draining the deque front-to-back so replay
    /// receives transitions in chronological order.
    // Discounts lie in `[0.0, 1.0]` and rewards intentionally narrow once from
    // `f64` to `f32` ahead of `FiniteRewardGuard`.
    #[allow(clippy::cast_possible_truncation)]
    fn flush_with_status(
        &mut self,
        status: EpisodeStatus,
        mut emit: impl FnMut(DiscountedDiscreteTransition<O>),
    ) where
        O: Clone,
    {
        let len = self.window.len();
        if len == 0 {
            return;
        }

        // Compute suffix returns and effective discounts in reverse (O(L) total).
        let mut suffixes = Vec::with_capacity(len);
        let mut ret = 0.0_f64;
        let mut disc = 1.0_f64;
        for step in self.window.iter().rev() {
            ret = f64::from(step.reward) + self.gamma * ret;
            disc *= self.gamma;
            suffixes.push((ret as f32, disc as f32));
        }
        suffixes.reverse();

        let last_next_obs = self
            .window
            .back()
            .expect("window is non-empty")
            .next_obs
            .clone();

        for (idx, (reward, discount)) in suffixes.into_iter().enumerate() {
            let step = self
                .window
                .pop_front()
                .expect("suffixes matches window length");
            let next_obs = if idx + 1 == len {
                step.next_obs
            } else {
                last_next_obs.clone()
            };
            emit(DiscountedDiscreteTransition {
                obs: step.obs,
                action: step.action,
                reward,
                discount,
                next_obs,
                status,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_push(
        acc: &mut NStepAccumulator<usize>,
        obs: usize,
        action: usize,
        reward: f32,
        next_obs: usize,
        status: EpisodeStatus,
    ) -> Vec<DiscountedDiscreteTransition<usize>> {
        let mut out = Vec::new();
        acc.push(obs, action, reward, next_obs, status, |t| out.push(t));
        out
    }

    #[test]
    fn test_pow_usize_matches_exact_cases_and_large_exponents() {
        assert_eq!(pow_usize(0.0, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(pow_usize(0.99, 1).to_bits(), 0.99_f64.to_bits());
        assert!((pow_usize(0.9, 3) - 0.729).abs() < 1e-15);
        assert_eq!(pow_usize(0.0, 5), 0.0);
        assert_eq!(pow_usize(1.0, usize::MAX), 1.0);
        assert_eq!(pow_usize(0.99, usize::MAX), 0.0);
    }

    #[test]
    fn test_n_step_one_emits_immediately_with_exact_gamma_and_zero_deque_cap() {
        let gamma = 0.99_f64;
        let mut acc = NStepAccumulator::<usize>::new(1, gamma);
        assert_eq!(acc.window.capacity(), 0);

        let emitted = collect_push(&mut acc, 0, 1, 2.5, 1, EpisodeStatus::Running);
        assert_eq!(emitted.len(), 1);
        assert_eq!(emitted[0].obs, 0);
        assert_eq!(emitted[0].action, 1);
        assert_eq!(emitted[0].reward.to_bits(), 2.5_f32.to_bits());
        assert_eq!(emitted[0].discount.to_bits(), 0.99_f32.to_bits());
        assert_eq!(emitted[0].next_obs, 1);
        assert_eq!(emitted[0].status, EpisodeStatus::Running);
    }

    #[test]
    fn test_n_step_three_folds_steady_state_and_flushes_tail_on_done() {
        let gamma = 0.5_f64;
        let mut acc = NStepAccumulator::<usize>::new(3, gamma);

        // Steps 0, 1 buffer without emitting.
        assert_eq!(
            collect_push(&mut acc, 0, 0, 1.0, 1, EpisodeStatus::Running),
            Vec::new()
        );
        assert_eq!(
            collect_push(&mut acc, 1, 1, 2.0, 2, EpisodeStatus::Running),
            Vec::new()
        );

        // Step 2 completes the first 3-step window [0, 1, 2].
        let e2 = collect_push(&mut acc, 2, 0, 4.0, 3, EpisodeStatus::Running);
        assert_eq!(e2.len(), 1);
        // 1 + 0.5*2 + 0.25*4 = 3.0, discount = 0.5^3 = 0.125
        assert_eq!(e2[0].obs, 0);
        assert_eq!(e2[0].action, 0);
        assert!((e2[0].reward - 3.0).abs() < 1e-6);
        assert!((e2[0].discount - 0.125).abs() < 1e-6);
        assert_eq!(e2[0].next_obs, 3);
        assert_eq!(e2[0].status, EpisodeStatus::Running);

        // Step 3 terminates: flushes [1, 2, 3], [2, 3], [3] in chronological order.
        let e3 = collect_push(&mut acc, 3, 1, 8.0, 4, EpisodeStatus::Terminated);
        assert_eq!(e3.len(), 3);
        // [1, 2, 3]: 2 + 0.5*4 + 0.25*8 = 6.0, disc = 0.125
        assert_eq!((e3[0].obs, e3[0].action, e3[0].next_obs), (1, 1, 4));
        assert!((e3[0].reward - 6.0).abs() < 1e-6);
        assert!((e3[0].discount - 0.125).abs() < 1e-6);
        assert_eq!(e3[0].status, EpisodeStatus::Terminated);
        // [2, 3]: 4 + 0.5*8 = 8.0, disc = 0.25
        assert_eq!((e3[1].obs, e3[1].action, e3[1].next_obs), (2, 0, 4));
        assert!((e3[1].reward - 8.0).abs() < 1e-6);
        assert!((e3[1].discount - 0.25).abs() < 1e-6);
        assert_eq!(e3[1].status, EpisodeStatus::Terminated);
        // [3]: 8.0, disc = 0.5
        assert_eq!((e3[2].obs, e3[2].action, e3[2].next_obs), (3, 1, 4));
        assert!((e3[2].reward - 8.0).abs() < 1e-6);
        assert!((e3[2].discount - 0.5).abs() < 1e-6);
        assert_eq!(e3[2].status, EpisodeStatus::Terminated);
        assert!(acc.window.is_empty());
    }

    #[test]
    fn test_n_step_short_episode_and_external_flush_preserve_variable_discounts() {
        let gamma = 0.5_f64;
        let mut acc = NStepAccumulator::<usize>::new(5, gamma);

        assert_eq!(
            collect_push(&mut acc, 10, 0, 1.0, 11, EpisodeStatus::Running),
            Vec::new()
        );
        assert_eq!(
            collect_push(&mut acc, 11, 1, 2.0, 12, EpisodeStatus::Running),
            Vec::new()
        );

        let mut flushed = Vec::new();
        acc.flush(EpisodeStatus::Truncated, |t| flushed.push(t));
        assert_eq!(flushed.len(), 2);
        // [10, 11]: 1 + 0.5*2 = 2.0, disc = 0.25, next_obs = 12, Truncated
        assert_eq!((flushed[0].obs, flushed[0].next_obs), (10, 12));
        assert!((flushed[0].reward - 2.0).abs() < 1e-6);
        assert!((flushed[0].discount - 0.25).abs() < 1e-6);
        assert_eq!(flushed[0].status, EpisodeStatus::Truncated);
        // [11]: 2.0, disc = 0.5, next_obs = 12, Truncated
        assert_eq!((flushed[1].obs, flushed[1].next_obs), (11, 12));
        assert!((flushed[1].reward - 2.0).abs() < 1e-6);
        assert!((flushed[1].discount - 0.5).abs() < 1e-6);
        assert_eq!(flushed[1].status, EpisodeStatus::Truncated);
        assert!(acc.window.is_empty());
    }

    #[test]
    fn test_huge_n_step_caps_preallocation_and_flushes_linearly() {
        let mut acc = NStepAccumulator::<usize>::new(usize::MAX, 0.99);
        assert!(
            acc.window.capacity() <= PREALLOC_CAP * 2,
            "deque pre-allocation must be capped, got {}",
            acc.window.capacity()
        );
        for i in 0..2_000 {
            let status = if i == 1_999 {
                EpisodeStatus::Truncated
            } else {
                EpisodeStatus::Running
            };
            let emitted = collect_push(&mut acc, i, 0, 1.0, i + 1, status);
            if i < 1_999 {
                assert_eq!(emitted, Vec::new());
            } else {
                assert_eq!(emitted.len(), 2_000);
                assert_eq!(emitted[0].obs, 0);
                assert_eq!(emitted[1_999].obs, 1_999);
                assert_eq!(emitted[0].next_obs, 2_000);
                assert!((emitted[1_999].discount - 0.99).abs() < 1e-6);
            }
        }
    }

    #[test]
    #[should_panic(expected = "n_step must be at least 1, got 0")]
    fn test_n_step_accumulator_new_rejects_zero() {
        let _ = NStepAccumulator::<usize>::new(0, 0.99);
    }

    #[test]
    fn test_gamma_zero_folds_immediate_reward_with_zero_discount() {
        let mut acc = NStepAccumulator::<usize>::new(3, 0.0);
        assert_eq!(
            collect_push(&mut acc, 0, 0, 5.0, 1, EpisodeStatus::Running),
            Vec::new()
        );
        assert_eq!(
            collect_push(&mut acc, 1, 0, 7.0, 2, EpisodeStatus::Running),
            Vec::new()
        );
        let emitted = collect_push(&mut acc, 2, 0, 9.0, 3, EpisodeStatus::Terminated);
        assert_eq!(emitted.len(), 3);
        assert_eq!(emitted[0].reward, 5.0);
        assert_eq!(emitted[1].reward, 7.0);
        assert_eq!(emitted[2].reward, 9.0);
        assert!(emitted.iter().all(|t| t.discount == 0.0));
    }
}
