//! Pure-data rendering abstractions for environment visualization.
//!
//! Contains [`Scene`] and [`SceneSource`] (in [`scene`]): what an environment
//! draws as named parts of geometry (2-D points, line strips, boxes, RGB
//! images, 3-D rigid bodies, and named scalars) for an external viewer adapter
//! such as `rlevo-rerun`.
//!
//! # Module layout
//!
//! | Submodule | What it provides |
//! |-----------|------------------|
//! | [`scene`] | [`Scene`], [`SceneSource`], [`Point2`], [`Rect`], [`Image`], [`Point3`], [`Quaternion`], [`Pose3`], [`Shape3D`], and [`Primitive`] |

pub mod scene;

pub use scene::{
    Image, Point2, Point3, Pose3, Primitive, Quaternion, Rect, Scene, SceneSource, Shape3D,
};
