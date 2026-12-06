//! Rerun recording and heavyweight algorithm examples for `rlevo`.
//!
//! This crate contains application-tier examples that depend on `rlevo-rerun`
//! or exercise heavyweight multi-family configurations. Lightweight
//! single-subcrate demos live in `crates/rlevo/examples/` instead.
//!
//! # Running examples
//!
//! ```bash
//! # Train PPO on CartPole and write a Rerun recording (.rrd + .rbl blueprint)
//! cargo run -p rlevo-examples --example rerun_ppo_cartpole \
//!     --features rerun --release
//! ```
