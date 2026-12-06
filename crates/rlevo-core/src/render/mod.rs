//! Pure-data rendering abstractions for environment visualization.
//!
//! Contains [`Scene`] and [`SceneSource`] (in [`scene`]): what an environment
//! draws as named parts of geometry (points, line strips, boxes, RGB images,
//! and named scalars) for an external viewer adapter such as `rlevo-rerun`.
//!
//! # Module layout
//!
//! | Submodule | What it provides |
//! |-----------|------------------|
//! | [`scene`] | [`Scene`], [`SceneSource`], [`Point2`], [`Rect`], [`Image`], and [`Primitive`] |

pub mod scene;

pub use scene::{Image, Point2, Primitive, Rect, Scene, SceneSource};
