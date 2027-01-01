//! What an environment draws: a [`Scene`] of named parts, and the
//! [`SceneSource`] trait an environment implements to supply one.
//!
//! A scene is a frame of an environment or generation trial as geometry: 2-D
//! points, line strips, boxes, an RGB image, 3-D rigid bodies ([`Shape3D`] +
//! [`Pose3`]), 3-D point clouds, 3-D triangle meshes, and named scalars, each
//! a *part* with a name. It carries no colours, sizes or styles. A viewer
//! adapter (the rerun adapter, `rlevo-rerun`) decides how each part looks, so
//! an environment or search author describes *what* is there and never *how*
//! it is drawn, and depends on no viewer.
//!
//! # Coordinates
//!
//! 2-D points, line strips, boxes and bounds are in the environment's own
//! units, with **`+y` up**: a pole that stands upright has its tip above its
//! hinge. A grid environment whose rows count down from the top turns row `r`
//! into `y = height - 1 - r`. An [`Image`] is not geometry: its row 0 is its
//! top row, as in the environment's own pixel observation.
//!
//! 3-D primitives ([`Primitive::Body3D`], [`Primitive::Points3D`], and
//! [`Primitive::Mesh3D`]) use right-handed **`+z` up** coordinates in the
//! scene's own units (matching `Rapier3D` locomotion worlds and 3-D landscape
//! heightfields): `x` right, `y` forward, `z` up, with unit quaternions stored
//! scalar-first as `(w, x, y, z)` in [`Quaternion`].
//!
//! # Parts and their names
//!
//! Each part has a name, and `/` in a name makes a level: `tiles/wall` and
//! `tiles/lava` are two parts under `tiles`. Separate kinds into parts of
//! their own (walls, lava, the goal, the agent), since a viewer tells parts
//! apart, not the items within one. A name given twice in one scene names
//! one part: the later replaces the earlier. Names are free text; the
//! adapter turns them into whatever its viewer accepts.
//!
//! Part names should be the same from frame to frame. An adapter may log a
//! part only when it changes, and clear a part that a frame no longer has,
//! so a layout that holds still for an episode costs one row. For 3-D bodies
//! whose geometry is logged statically and poses temporally, removing a body
//! from a later frame clears its temporal pose while the static shape remains
//! in the viewer's static store.
//!
//! # Example
//!
//! ```
//! use rlevo_core::render::{Point2, Rect, Scene};
//!
//! // A cart on a track with a pole, +y up.
//! let x = 0.3;
//! let scene = Scene::new()
//!     .with_line_strips("track", [[Point2::new(-2.4, 0.0), Point2::new(2.4, 0.0)]])
//!     .with_boxes("cart", [Rect::new(Point2::new(x - 0.25, 0.0), Point2::new(x + 0.25, 0.3))])
//!     .with_line_strips("pole", [[Point2::new(x, 0.3), Point2::new(x + 0.1, 1.3)]])
//!     .with_points("hinge", [Point2::new(x, 0.3)])
//!     .with_scalar("x_position", f64::from(x))
//!     .with_bounds(Rect::new(Point2::new(-2.6, -0.3), Point2::new(2.6, 1.5)));
//! assert_eq!(scene.parts().count(), 5);
//! ```

use serde::{Deserialize, Serialize};

/// A point in an environment's own units, `+y` up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point2 {
    /// Horizontal coordinate.
    pub x: f32,
    /// Vertical coordinate, `+y` up.
    pub y: f32,
}

impl Point2 {
    /// Constructs a [`Point2`] from its `x` and `y` coordinates.
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// A 3-D point in an environment's own units, right-handed `+z` up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Point3 {
    /// Rightward coordinate.
    pub x: f32,
    /// Forward coordinate.
    pub y: f32,
    /// Vertical coordinate, `+z` up.
    pub z: f32,
}

impl Point3 {
    /// Constructs a [`Point3`] from its `x`, `y`, and `z` coordinates.
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
}

/// A 3-D orientation as a scalar-first unit quaternion `(w, x, y, z)`.
///
/// [`Default`] returns [`Quaternion::IDENTITY`] (`w = 1`, `x = y = z = 0`),
/// never the degenerate all-zero quaternion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quaternion {
    /// Scalar (real) component.
    pub w: f32,
    /// Imaginary `i` component.
    pub x: f32,
    /// Imaginary `j` component.
    pub y: f32,
    /// Imaginary `k` component.
    pub z: f32,
}

impl Quaternion {
    /// The identity rotation (`w = 1`, `x = y = z = 0`).
    pub const IDENTITY: Self = Self {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Constructs a [`Quaternion`] from scalar-first components `(w, x, y, z)`.
    #[must_use]
    pub const fn new(w: f32, x: f32, y: f32, z: f32) -> Self {
        Self { w, x, y, z }
    }

    /// Constructs a [`Quaternion`] from a scalar-first `[w, x, y, z]` array.
    #[must_use]
    pub const fn from_wxyz([w, x, y, z]: [f32; 4]) -> Self {
        Self { w, x, y, z }
    }

    /// Constructs a [`Quaternion`] from a scalar-last `[x, y, z, w]` array.
    #[must_use]
    pub const fn from_xyzw([x, y, z, w]: [f32; 4]) -> Self {
        Self { w, x, y, z }
    }
}

impl Default for Quaternion {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// A 3-D rigid-body pose: world-frame translation and orientation (`+z` up).
///
/// [`Default`] returns [`Pose3::IDENTITY`] (origin, identity rotation).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pose3 {
    /// World-frame translation (`+z` up).
    pub position: Point3,
    /// World-frame orientation as a unit [`Quaternion`].
    pub orientation: Quaternion,
}

impl Pose3 {
    /// The identity pose at the origin with no rotation.
    pub const IDENTITY: Self = Self {
        position: Point3::new(0.0, 0.0, 0.0),
        orientation: Quaternion::IDENTITY,
    };

    /// Constructs a [`Pose3`] from a position and orientation.
    #[must_use]
    pub const fn new(position: Point3, orientation: Quaternion) -> Self {
        Self {
            position,
            orientation,
        }
    }

    /// Constructs a [`Pose3`] at `position` with [`Quaternion::IDENTITY`].
    #[must_use]
    pub const fn from_position(position: Point3) -> Self {
        Self {
            position,
            orientation: Quaternion::IDENTITY,
        }
    }
}

impl Default for Pose3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Body-local 3-D geometry for a [`Primitive::Body3D`] part.
///
/// Construct via [`Shape3D::cuboid`], [`Shape3D::capsule`], or
/// [`Shape3D::sphere`]; match with a wildcard arm because later shapes and
/// fields are non-breaking additions.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Shape3D {
    /// A cuboid centered at the body origin with local half-extents `[hx, hy, hz]`.
    #[non_exhaustive]
    Box {
        /// Half-extents along the body-local `x`, `y`, and `z` axes.
        half_extents: [f32; 3],
    },
    /// A capsule around the body-local segment from `a` to `b` with hemisphere `radius`.
    #[non_exhaustive]
    Capsule {
        /// First local segment endpoint.
        a: Point3,
        /// Second local segment endpoint.
        b: Point3,
        /// Radius of the cylinder and hemispherical caps.
        radius: f32,
    },
    /// A sphere centered at the body origin with `radius`.
    #[non_exhaustive]
    Sphere {
        /// Sphere radius.
        radius: f32,
    },
}

impl Shape3D {
    /// A cuboid centered at the body origin with local `half_extents` `[hx, hy, hz]`.
    #[must_use]
    pub const fn cuboid(half_extents: [f32; 3]) -> Self {
        Self::Box { half_extents }
    }

    /// A capsule extending between body-local endpoints `a` and `b` with `radius`.
    #[must_use]
    pub const fn capsule(a: Point3, b: Point3, radius: f32) -> Self {
        Self::Capsule { a, b, radius }
    }

    /// A sphere centered at the body origin with `radius`.
    #[must_use]
    pub const fn sphere(radius: f32) -> Self {
        Self::Sphere { radius }
    }
}

/// An axis-aligned rectangle, given by two opposite corners.
///
/// Used for a scene's boxes and for its [`bounds`](Scene::bounds). The
/// corners may be given in either order; [`min`](Self::min) and
/// [`max`](Self::max) read them sorted.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    a: Point2,
    b: Point2,
}

impl Rect {
    /// A rectangle with corners `a` and `b`, in either order.
    #[must_use]
    pub const fn new(a: Point2, b: Point2) -> Self {
        Self { a, b }
    }

    /// The corner with the smaller `x` and the smaller `y`.
    #[must_use]
    pub fn min(&self) -> Point2 {
        Point2::new(self.a.x.min(self.b.x), self.a.y.min(self.b.y))
    }

    /// The corner with the larger `x` and the larger `y`.
    #[must_use]
    pub fn max(&self) -> Point2 {
        Point2::new(self.a.x.max(self.b.x), self.a.y.max(self.b.y))
    }
}

/// An 8-bit RGB image, row 0 at the top, three bytes per pixel.
///
/// The only image layout a scene carries: an environment whose observation
/// is already an RGB frame hands it over as it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Image {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

impl Image {
    /// An image `width` pixels wide and `height` high from its bytes, row by
    /// row from the top, each pixel red, green, blue.
    ///
    /// Returns `None` when `rgb` does not hold exactly `width × height × 3`
    /// bytes.
    ///
    /// ```
    /// use rlevo_core::render::Image;
    ///
    /// assert!(Image::rgb24(2, 1, vec![255, 0, 0, 0, 0, 255]).is_some());
    /// assert!(Image::rgb24(2, 2, vec![0; 6]).is_none());
    /// ```
    #[must_use]
    pub fn rgb24(width: u32, height: u32, rgb: Vec<u8>) -> Option<Self> {
        let expected = u64::from(width) * u64::from(height) * 3;
        (rgb.len() as u64 == expected).then_some(Self { width, height, rgb })
    }

    /// Width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// The pixels, row by row from the top, three bytes each.
    #[must_use]
    pub fn rgb(&self) -> &[u8] {
        &self.rgb
    }
}

/// One part of a [`Scene`]: what it is and its data.
///
/// Built only through [`Scene`]'s `with_*` methods, which keep each
/// variant's invariants: a `labels` or `names` list is either empty or holds
/// one entry per item. Read with a wildcard arm, since later primitives and
/// fields are not breaking changes.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Primitive {
    /// Points, optionally each with a label.
    #[non_exhaustive]
    Points {
        /// The points.
        positions: Vec<Point2>,
        /// One label per point, or empty.
        labels: Vec<String>,
    },
    /// Line strips: each a polyline through its points in order.
    #[non_exhaustive]
    LineStrips {
        /// The strips.
        strips: Vec<Vec<Point2>>,
    },
    /// Axis-aligned boxes, optionally each with a label.
    #[non_exhaustive]
    Boxes {
        /// The boxes.
        boxes: Vec<Rect>,
        /// One label per box, or empty.
        labels: Vec<String>,
    },
    /// An RGB image.
    #[non_exhaustive]
    Image {
        /// The image.
        image: Image,
    },
    /// A 3-D rigid body: body-local [`Shape3D`] paired with its world-frame [`Pose3`] (`+z` up).
    #[non_exhaustive]
    Body3D {
        /// Body-local geometry.
        shape: Shape3D,
        /// World-frame pose (`+z` up).
        pose: Pose3,
    },
    /// 3-D points in right-handed `+z` up coordinates, optionally with one
    /// scalar value per point for adapter colormapping.
    #[non_exhaustive]
    Points3D {
        /// Point positions (`+z` up).
        positions: Vec<Point3>,
        /// One scalar value per point (e.g. fitness) for adapter colormapping,
        /// or empty when unvalued.
        values: Vec<f32>,
    },
    /// A 3-D triangle mesh in right-handed `+z` up coordinates, optionally
    /// with one scalar value per vertex for adapter colormapping.
    #[non_exhaustive]
    Mesh3D {
        /// Vertex positions (`+z` up).
        vertices: Vec<Point3>,
        /// Triangle vertex indices (`[i0, i1, i2]`, CCW outward normal under `+z` up).
        triangles: Vec<[u32; 3]>,
        /// One scalar value per vertex for adapter colormapping, or empty when unvalued.
        values: Vec<f32>,
    },
    /// A value per step, or several values each with a name.
    ///
    /// A viewer shows a scalar part as series over time, not in the frame:
    /// one part is one view, its named values its series.
    #[non_exhaustive]
    Scalar {
        /// The values.
        values: Vec<f64>,
        /// One name per value, or empty for a single unnamed value.
        names: Vec<String>,
    },
}

/// A frame of an environment, as named parts of geometry.
///
/// Built with [`Scene::new`] and the `with_*` methods, which keep the parts
/// in the order first given. The module docs say what the coordinates and
/// the names mean.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
pub struct Scene {
    parts: Vec<(String, Primitive)>,
    bounds: Option<Rect>,
    camera_target: Option<String>,
}

impl Scene {
    /// An empty scene.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn with(mut self, name: impl Into<String>, primitive: Primitive) -> Self {
        let name = name.into();
        match self.parts.iter_mut().find(|(n, _)| *n == name) {
            Some(part) => part.1 = primitive,
            None => self.parts.push((name, primitive)),
        }
        self
    }

    /// Adds points as the part `name`.
    #[must_use]
    pub fn with_points(
        self,
        name: impl Into<String>,
        positions: impl IntoIterator<Item = Point2>,
    ) -> Self {
        let positions = positions.into_iter().collect();
        self.with(
            name,
            Primitive::Points {
                positions,
                labels: Vec::new(),
            },
        )
    }

    /// Adds points as the part `name`, each with its label.
    #[must_use]
    pub fn with_labeled_points<L: Into<String>>(
        self,
        name: impl Into<String>,
        points: impl IntoIterator<Item = (Point2, L)>,
    ) -> Self {
        let (positions, labels) = points
            .into_iter()
            .map(|(point, label)| (point, label.into()))
            .unzip();
        self.with(name, Primitive::Points { positions, labels })
    }

    /// Adds line strips as the part `name`: each strip a polyline through
    /// its points in order. Close a polygon by repeating its first point.
    #[must_use]
    pub fn with_line_strips<S: IntoIterator<Item = Point2>>(
        self,
        name: impl Into<String>,
        strips: impl IntoIterator<Item = S>,
    ) -> Self {
        let strips = strips
            .into_iter()
            .map(|strip| strip.into_iter().collect())
            .collect();
        self.with(name, Primitive::LineStrips { strips })
    }

    /// Adds boxes as the part `name`.
    #[must_use]
    pub fn with_boxes(
        self,
        name: impl Into<String>,
        boxes: impl IntoIterator<Item = Rect>,
    ) -> Self {
        let boxes = boxes.into_iter().collect();
        self.with(
            name,
            Primitive::Boxes {
                boxes,
                labels: Vec::new(),
            },
        )
    }

    /// Adds boxes as the part `name`, each with its label.
    #[must_use]
    pub fn with_labeled_boxes<L: Into<String>>(
        self,
        name: impl Into<String>,
        boxes: impl IntoIterator<Item = (Rect, L)>,
    ) -> Self {
        let (boxes, labels) = boxes
            .into_iter()
            .map(|(rect, label)| (rect, label.into()))
            .unzip();
        self.with(name, Primitive::Boxes { boxes, labels })
    }

    /// Adds an RGB image as the part `name`.
    #[must_use]
    pub fn with_image(self, name: impl Into<String>, image: Image) -> Self {
        self.with(name, Primitive::Image { image })
    }

    /// Adds a 3-D rigid body (`shape` at world-frame `pose`, `+z` up) as the part `name`.
    #[must_use]
    pub fn with_body3d(self, name: impl Into<String>, shape: Shape3D, pose: Pose3) -> Self {
        self.with(name, Primitive::Body3D { shape, pose })
    }

    /// Adds a 3-D cuboid centered at its local origin with `half_extents` at world-frame `pose`.
    #[must_use]
    pub fn with_box3d(self, name: impl Into<String>, half_extents: [f32; 3], pose: Pose3) -> Self {
        self.with_body3d(name, Shape3D::cuboid(half_extents), pose)
    }

    /// Adds a 3-D capsule around local segment `a`..`b` with `radius` at world-frame `pose`.
    #[must_use]
    pub fn with_capsule3d(
        self,
        name: impl Into<String>,
        a: Point3,
        b: Point3,
        radius: f32,
        pose: Pose3,
    ) -> Self {
        self.with_body3d(name, Shape3D::capsule(a, b, radius), pose)
    }

    /// Adds a 3-D sphere centered at its local origin with `radius` at world-frame `pose`.
    #[must_use]
    pub fn with_sphere3d(self, name: impl Into<String>, radius: f32, pose: Pose3) -> Self {
        self.with_body3d(name, Shape3D::sphere(radius), pose)
    }

    /// Adds unvalued 3-D points (`+z` up) as the part `name`.
    #[must_use]
    pub fn with_points3d(
        self,
        name: impl Into<String>,
        positions: impl IntoIterator<Item = Point3>,
    ) -> Self {
        let positions = positions.into_iter().collect();
        self.with(
            name,
            Primitive::Points3D {
                positions,
                values: Vec::new(),
            },
        )
    }

    /// Adds 3-D points (`+z` up) as the part `name`, each paired with a scalar
    /// value for adapter colormapping.
    #[must_use]
    pub fn with_valued_points3d(
        self,
        name: impl Into<String>,
        points: impl IntoIterator<Item = (Point3, f32)>,
    ) -> Self {
        let (positions, values) = points.into_iter().unzip();
        self.with(name, Primitive::Points3D { positions, values })
    }

    /// Adds an unvalued 3-D triangle mesh (`+z` up) as the part `name`.
    #[must_use]
    pub fn with_mesh3d(
        self,
        name: impl Into<String>,
        vertices: impl IntoIterator<Item = Point3>,
        triangles: impl IntoIterator<Item = [u32; 3]>,
    ) -> Self {
        let vertices = vertices.into_iter().collect();
        let triangles = triangles.into_iter().collect();
        self.with(
            name,
            Primitive::Mesh3D {
                vertices,
                triangles,
                values: Vec::new(),
            },
        )
    }

    /// Adds a 3-D triangle mesh (`+z` up) as the part `name`, each vertex
    /// paired with a scalar value for adapter colormapping.
    #[must_use]
    pub fn with_valued_mesh3d(
        self,
        name: impl Into<String>,
        vertices: impl IntoIterator<Item = (Point3, f32)>,
        triangles: impl IntoIterator<Item = [u32; 3]>,
    ) -> Self {
        let (vertices, values) = vertices.into_iter().unzip();
        let triangles = triangles.into_iter().collect();
        self.with(
            name,
            Primitive::Mesh3D {
                vertices,
                triangles,
                values,
            },
        )
    }

    /// Adds one value as the scalar part `name`.
    #[must_use]
    pub fn with_scalar(self, name: impl Into<String>, value: f64) -> Self {
        self.with(
            name,
            Primitive::Scalar {
                values: vec![value],
                names: Vec::new(),
            },
        )
    }

    /// Adds several values as the scalar part `name`, each with its own
    /// name: one part, shown as one view with a series per value.
    ///
    /// ```
    /// use rlevo_core::render::Scene;
    ///
    /// let means = [0.2, -0.3, 0.8];
    /// let scene = Scene::new().with_scalars(
    ///     "arm_mean",
    ///     means.iter().enumerate().map(|(arm, &m)| (format!("arm {arm}"), m)),
    /// );
    /// assert_eq!(scene.parts().count(), 1);
    /// ```
    #[must_use]
    pub fn with_scalars<N: Into<String>>(
        self,
        name: impl Into<String>,
        values: impl IntoIterator<Item = (N, f64)>,
    ) -> Self {
        let (names, values) = values
            .into_iter()
            .map(|(name, value)| (name.into(), value))
            .unzip();
        self.with(name, Primitive::Scalar { values, names })
    }

    /// Sets the region a viewer shows the scene in, in the scene's units.
    /// Without it the viewer fits its view to the geometry.
    #[must_use]
    pub const fn with_bounds(mut self, bounds: Rect) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// Hints which part a 3-D viewer's camera should follow (e.g., `"cart"` or
    /// `"segment0"`). Without it the viewer uses its default origin orbit.
    #[must_use]
    pub fn with_camera_target(mut self, part_name: impl Into<String>) -> Self {
        self.camera_target = Some(part_name.into());
        self
    }

    /// The parts, in the order first given, each with its name.
    pub fn parts(&self) -> impl ExactSizeIterator<Item = (&str, &Primitive)> {
        self.parts.iter().map(|(name, part)| (name.as_str(), part))
    }

    /// The region set with [`with_bounds`](Self::with_bounds), if any.
    #[must_use]
    pub const fn bounds(&self) -> Option<Rect> {
        self.bounds
    }

    /// The part name set with [`with_camera_target`](Self::with_camera_target), if any.
    #[must_use]
    pub fn camera_target(&self) -> Option<&str> {
        self.camera_target.as_deref()
    }

    /// Whether the scene has no parts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
}

/// An environment that can draw itself as a [`Scene`].
///
/// Optional, and not a supertrait of
/// [`Environment`](crate::environment::Environment): an environment that
/// does not implement it runs everywhere the same, and is simply not drawn.
/// A harness that samples frames calls [`scene`](Self::scene) after `reset`
/// and after a step, through `&self`, so drawing cannot change the
/// dynamics. An environment the author cannot change is drawn just as well
/// by any function from `&E` to `Scene`; this trait names the usual one.
///
/// # Implementing it
///
/// Return the same part names every frame, in the environment's own units
/// with `+y` up in 2-D or right-handed `+z` up in 3-D (the [module docs](self)
/// have the conventions). Keep it a read: copy or compute from the state,
/// never step or reseed.
///
/// ```
/// use rlevo_core::render::{Point2, Scene, SceneSource};
///
/// struct Thermostat {
///     temperature: f32,
///     setpoint: f32,
/// }
///
/// impl SceneSource for Thermostat {
///     fn scene(&self) -> Scene {
///         Scene::new()
///             .with_points("reading", [Point2::new(0.0, self.temperature)])
///             .with_line_strips(
///                 "setpoint",
///                 [[Point2::new(-1.0, self.setpoint), Point2::new(1.0, self.setpoint)]],
///             )
///             .with_scalar("temperature", f64::from(self.temperature))
///     }
/// }
///
/// let scene = Thermostat { temperature: 19.5, setpoint: 21.0 }.scene();
/// assert_eq!(scene.parts().count(), 3);
/// ```
pub trait SceneSource {
    /// The environment as it is now, drawn.
    fn scene(&self) -> Scene;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: f32, y: f32) -> Point2 {
        Point2::new(x, y)
    }

    #[test]
    fn parts_keep_the_order_first_given() {
        let scene = Scene::new()
            .with_points("b", [p(0.0, 0.0)])
            .with_points("a", [p(1.0, 1.0)])
            .with_scalar("c", 1.0);
        let names: Vec<&str> = scene.parts().map(|(name, _)| name).collect();
        assert_eq!(names, ["b", "a", "c"]);
    }

    #[test]
    fn a_name_given_twice_is_one_part_holding_the_later() {
        let scene = Scene::new()
            .with_points("agent", [p(0.0, 0.0)])
            .with_scalar("other", 2.0)
            .with_points("agent", [p(3.0, 4.0)]);
        let parts: Vec<_> = scene.parts().collect();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].0, "agent", "the part keeps its first place");
        assert_eq!(
            parts[0].1,
            &Primitive::Points {
                positions: vec![p(3.0, 4.0)],
                labels: vec![],
            }
        );
    }

    #[test]
    fn labeled_points_and_boxes_hold_one_label_per_item() {
        let scene = Scene::new()
            .with_labeled_points("cards", [(p(0.0, 0.0), "A"), (p(1.0, 0.0), "7")])
            .with_labeled_boxes(
                "arms",
                [
                    (Rect::new(p(0.0, 0.0), p(1.0, 2.0)), "arm 0".to_string()),
                    (Rect::new(p(2.0, 0.0), p(3.0, 1.0)), "arm 1".to_string()),
                ],
            );
        for (_, part) in scene.parts() {
            match part {
                Primitive::Points {
                    positions, labels, ..
                } => assert_eq!(positions.len(), labels.len()),
                Primitive::Boxes { boxes, labels, .. } => assert_eq!(boxes.len(), labels.len()),
                other => panic!("unexpected part {other:?}"),
            }
        }
    }

    #[test]
    fn unlabeled_points_and_boxes_hold_no_labels() {
        let scene = Scene::new()
            .with_points("p", [p(0.0, 0.0), p(1.0, 1.0)])
            .with_boxes("b", [Rect::new(p(0.0, 0.0), p(1.0, 1.0))]);
        for (_, part) in scene.parts() {
            match part {
                Primitive::Points { labels, .. } | Primitive::Boxes { labels, .. } => {
                    assert_eq!(labels.as_slice(), [] as [String; 0]);
                }
                other => panic!("unexpected part {other:?}"),
            }
        }
    }

    #[test]
    fn named_scalars_hold_one_name_per_value_in_order() {
        let scene = Scene::new().with_scalars("arm_mean", [("arm 0", 0.5), ("arm 1", -0.25)]);
        let (_, part) = scene.parts().next().expect("one part");
        assert_eq!(
            part,
            &Primitive::Scalar {
                values: vec![0.5, -0.25],
                names: vec!["arm 0".into(), "arm 1".into()],
            }
        );
    }

    #[test]
    fn a_single_scalar_has_no_names() {
        let scene = Scene::new().with_scalar("x_position", 1.5);
        let (_, part) = scene.parts().next().expect("one part");
        assert_eq!(
            part,
            &Primitive::Scalar {
                values: vec![1.5],
                names: vec![],
            }
        );
    }

    #[test]
    fn line_strips_keep_each_strip_and_its_point_order() {
        let scene = Scene::new().with_line_strips(
            "bodies",
            [
                vec![p(0.0, 0.0), p(1.0, 0.0)],
                vec![p(2.0, 2.0), p(2.0, 3.0), p(3.0, 3.0)],
            ],
        );
        let (_, part) = scene.parts().next().expect("one part");
        assert_eq!(
            part,
            &Primitive::LineStrips {
                strips: vec![
                    vec![p(0.0, 0.0), p(1.0, 0.0)],
                    vec![p(2.0, 2.0), p(2.0, 3.0), p(3.0, 3.0)],
                ],
            }
        );
    }

    #[test]
    fn an_image_needs_exactly_three_bytes_per_pixel() {
        assert!(Image::rgb24(96, 96, vec![0; 96 * 96 * 3]).is_some());
        assert!(Image::rgb24(96, 96, vec![0; 96 * 96 * 3 - 1]).is_none());
        assert!(Image::rgb24(96, 96, vec![0; 96 * 96 * 3 + 1]).is_none());
        assert!(Image::rgb24(96, 96, vec![0; 96 * 96 * 4]).is_none());
        assert!(Image::rgb24(0, 0, vec![]).is_some());
    }

    #[test]
    fn an_image_keeps_its_size_and_bytes() {
        let bytes: Vec<u8> = (0..12).collect();
        let image = Image::rgb24(2, 2, bytes.clone()).expect("12 bytes for 2 × 2");
        assert_eq!((image.width(), image.height()), (2, 2));
        assert_eq!(image.rgb(), bytes.as_slice());
        let scene = Scene::new().with_image("frame", image.clone());
        assert_eq!(
            scene.parts().next().map(|(_, part)| part),
            Some(&Primitive::Image { image })
        );
    }

    #[test]
    fn a_rect_reads_its_corners_sorted_whatever_their_order() {
        let rect = Rect::new(p(2.0, -1.0), p(-3.0, 4.0));
        assert_eq!(rect.min(), p(-3.0, -1.0));
        assert_eq!(rect.max(), p(2.0, 4.0));
        assert_eq!(Rect::new(p(-3.0, -1.0), p(2.0, 4.0)).min(), rect.min());
    }

    #[test]
    fn bounds_are_absent_until_set() {
        assert_eq!(Scene::new().bounds(), None);
        let bounds = Rect::new(p(-1.0, -1.0), p(1.0, 1.0));
        assert_eq!(Scene::new().with_bounds(bounds).bounds(), Some(bounds));
    }

    #[test]
    fn an_empty_scene_is_empty() {
        assert!(Scene::new().is_empty());
        assert!(!Scene::new().with_scalar("x", 0.0).is_empty());
    }

    #[test]
    fn point2_const_constructor() {
        const P: Point2 = Point2::new(1.5, -2.5);
        assert!((P.x - 1.5).abs() < f32::EPSILON);
        assert!((P.y + 2.5).abs() < f32::EPSILON);
    }

    #[test]
    fn point3_quaternion_and_pose3_defaults_and_constructors() {
        const P: Point3 = Point3::new(1.0, -2.0, 3.5);
        assert_eq!(Point3::default(), Point3::new(0.0, 0.0, 0.0));
        assert_eq!(
            P,
            Point3 {
                x: 1.0,
                y: -2.0,
                z: 3.5
            }
        );

        assert_eq!(Quaternion::default(), Quaternion::IDENTITY);
        assert_eq!(Quaternion::IDENTITY, Quaternion::new(1.0, 0.0, 0.0, 0.0));
        assert_eq!(
            Quaternion::from_wxyz([0.6, 0.2, -0.4, 0.66]),
            Quaternion::from_xyzw([0.2, -0.4, 0.66, 0.6])
        );

        assert_eq!(Pose3::default(), Pose3::IDENTITY);
        assert_eq!(Pose3::from_position(P), Pose3::new(P, Quaternion::IDENTITY));
    }

    #[test]
    fn scene_3d_builders_preserve_order_replace_in_place_and_keep_camera_target() {
        let q = Quaternion::from_wxyz([0.6, 0.2, -0.4, 0.66]);
        let cart_pose = Pose3::new(Point3::new(0.5, 0.0, 0.1), Quaternion::IDENTITY);
        let pole_pose = Pose3::new(Point3::new(0.5, 0.0, 0.6), q);
        let target_pose = Pose3::from_position(Point3::new(1.0, 2.0, 0.0));

        let scene = Scene::new()
            .with_box3d("cart", [0.2, 0.1, 0.05], cart_pose)
            .with_capsule3d(
                "pole",
                Point3::new(0.0, 0.0, -0.3),
                Point3::new(0.0, 0.0, 0.3),
                0.04,
                pole_pose,
            )
            .with_sphere3d("target", 0.01, target_pose)
            .with_body3d("cart", Shape3D::cuboid([0.3, 0.1, 0.05]), cart_pose)
            .with_camera_target("cart");

        let parts: Vec<_> = scene.parts().collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].0, "cart", "replacement keeps original slot");
        assert_eq!(
            parts[0].1,
            &Primitive::Body3D {
                shape: Shape3D::cuboid([0.3, 0.1, 0.05]),
                pose: cart_pose,
            }
        );
        assert_eq!(
            parts[1],
            (
                "pole",
                &Primitive::Body3D {
                    shape: Shape3D::capsule(
                        Point3::new(0.0, 0.0, -0.3),
                        Point3::new(0.0, 0.0, 0.3),
                        0.04,
                    ),
                    pose: pole_pose,
                }
            )
        );
        assert_eq!(
            parts[2],
            (
                "target",
                &Primitive::Body3D {
                    shape: Shape3D::sphere(0.01),
                    pose: target_pose,
                }
            )
        );
        assert_eq!(Scene::new().camera_target(), None);
        assert_eq!(scene.camera_target(), Some("cart"));
        assert_eq!(
            scene.with_camera_target("pole").camera_target(),
            Some("pole")
        );
    }

    #[test]
    fn points3d_and_mesh3d_builders_keep_order_replace_and_enforce_value_lengths() {
        let p0 = Point3::new(0.0, 0.0, 0.0);
        let p1 = Point3::new(1.0, 0.0, 0.5);
        let p2 = Point3::new(0.0, 1.0, 1.0);

        let scene = Scene::new()
            .with_mesh3d("landscape", [p0, p1, p2], [[0, 1, 2]])
            .with_points3d("population", [p0, p1])
            .with_valued_mesh3d("landscape", [(p0, 0.0), (p1, 0.5), (p2, 1.0)], [[0, 1, 2]])
            .with_valued_points3d("population", [(p1, 2.5), (p2, -1.0)])
            .with_points3d("unvalued_pts", [p2])
            .with_mesh3d("unvalued_mesh", [p0, p1, p2], [[0, 1, 2]]);

        let parts: Vec<_> = scene.parts().collect();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0].0, "landscape", "replacement keeps original slot");
        assert_eq!(
            parts[0].1,
            &Primitive::Mesh3D {
                vertices: vec![p0, p1, p2],
                triangles: vec![[0, 1, 2]],
                values: vec![0.0, 0.5, 1.0],
            }
        );
        assert_eq!(parts[1].0, "population");
        assert_eq!(
            parts[1].1,
            &Primitive::Points3D {
                positions: vec![p1, p2],
                values: vec![2.5, -1.0],
            }
        );
        assert_eq!(
            parts[2],
            (
                "unvalued_pts",
                &Primitive::Points3D {
                    positions: vec![p2],
                    values: vec![],
                }
            )
        );
        assert_eq!(
            parts[3],
            (
                "unvalued_mesh",
                &Primitive::Mesh3D {
                    vertices: vec![p0, p1, p2],
                    triangles: vec![[0, 1, 2]],
                    values: vec![],
                }
            )
        );
    }
}
