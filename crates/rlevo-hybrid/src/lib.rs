//! Hybrid evolutionary + reinforcement-learning strategies for `rlevo`.
//!
//! This crate marks the boundary between pure evolution and anything that
//! couples evolution to an [`Environment`](rlevo_core::environment::Environment),
//! an off-policy RL learner, or Burn autodiff: strictly evolutionary code lives
//! in `rlevo-evolution` (forward-only, never naming `Environment`), while
//! hybrid drivers and autodiff local search live here.
//!
//! # Feature gates
//!
//! - **Default features (forward-only, ADR 0093 / ADR 0120):** depends only on
//!   `burn` (`std`), `rlevo-core`, and `rlevo-evolution` — no `autodiff` and no
//!   `rlevo-reinforcement-learning`. Ships [`rollout_fitness`], [`policy`], and
//!   [`frozen`].
//! - **`erl` feature (enabled unconditionally by the `rlevo` umbrella):** adds
//!   `rlevo-reinforcement-learning` and `burn/autodiff`, shipping
//!   `capabilities`, `policy_optimization`, and `gradient_local_search`.
//!
//! # Surface area
//!
//! - [`rollout_fitness`] — [`RolloutFitness`], a
//!   [`BatchFitnessFn`](rlevo_evolution::fitness::BatchFitnessFn) that scores a
//!   population of flat policy parameters in parallel by running seeded
//!   episodes against an [`Environment`](rlevo_core::environment::Environment).
//! - [`policy`] — [`StatefulPolicy`], the rollout contract by which a policy
//!   module carries per-episode state across a [`RolloutFitness`] rollout
//!   (`Hidden = ()` for a memoryless one).
//! - [`frozen`] — [`Frozen`], the device-free adapter that turns any
//!   [`StatefulPolicy`] into an [`Agent`](rlevo_core::agent::Agent) so an
//!   evolved policy can be evaluated through the harness.
//! - `capabilities` (`erl`) — `OffPolicyLearner` and `ActorParams` capability
//!   traits bridging off-policy RL agents and hybrid drivers.
//! - `policy_optimization` (`erl`) — `ErlConfig`, `ErlLoop`, and `ErlMetrics`
//!   coupling a flat-genome `Strategy` with an off-policy RL learner
//!   (Khadka & Tumer, 2018).
//! - `gradient_local_search` (`erl`) — `GradientLocalSearch` and
//!   `GradientLocalSearchParams`, an autodiff-backed `LocalSearch` for memetic
//!   optimisation.

#[cfg(feature = "erl")]
pub mod capabilities;
pub mod frozen;
#[cfg(feature = "erl")]
pub mod gradient_local_search;
pub mod policy;
#[cfg(feature = "erl")]
pub mod policy_optimization;
pub mod rollout_fitness;

#[cfg(feature = "erl")]
pub use capabilities::{ActorParams, OffPolicyLearner};
pub use frozen::Frozen;
#[cfg(feature = "erl")]
pub use gradient_local_search::{GradientLocalSearch, GradientLocalSearchParams};
pub use policy::StatefulPolicy;
#[cfg(feature = "erl")]
pub use policy_optimization::{ErlConfig, ErlLoop, ErlMetrics};
pub use rollout_fitness::RolloutFitness;
