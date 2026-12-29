//! Environment wrappers that augment existing environments without modifying them.
//!
//! Shipped wrappers:
//! - [`TimeLimit`]: truncates episodes after a configurable step cap.
//! - [`FrameStack`]: stacks the `K` most recent observations oldest-first along
//!   a new leading axis (`[K, ..O::SHAPE]`) as [`FrameStackObservation`].

pub mod frame_stack;
pub mod time_limit;

pub use frame_stack::{FrameStack, FrameStackObservation, MAX_INNER_RANK};
pub use time_limit::TimeLimit;
