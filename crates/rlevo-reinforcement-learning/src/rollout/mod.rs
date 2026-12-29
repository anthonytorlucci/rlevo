//! Crate-internal rollout storage and return helpers.
//!
//! Consolidates the on-policy rollout buffer, GAE, non-finite rollout guard
//! ([`buffer`], used by PPO and PPG) alongside the sliding-window `$n$`-step
//! return accumulator ([`n_step`], used by DQN, C51, and QR-DQN). Kept
//! `pub(crate)` per ADR 0095 Decision 6 and ADR 0081.

mod buffer;
mod n_step;

pub(crate) use buffer::{
    Minibatch, RolloutBuffer, RolloutError, RolloutGuard, StepEnd, check_indices,
};
pub(crate) use n_step::NStepAccumulator;
