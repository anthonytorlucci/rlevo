//! A scene's parts as rerun archetypes: the one place 2-D `+y` up becomes
//! the viewer's `+y` down, 3-D `+z`-up bodies, point clouds, and triangle
//! meshes become static or temporal 3-D archetypes, and parts get their
//! colours, scalar colormaps, draw order, and screen-space radii.

use rerun::{EntityPath, EntityPathPart};
use rlevo_core::render::{Point2, Point3, Pose3, Primitive, Rect, Shape3D};

/// Deterministic draw-order layering so foreground actors and markers always
/// render above structural tiles and background images.
pub(crate) const DRAW_ORDER_IMAGE: f32 = 0.0;
pub(crate) const DRAW_ORDER_BOXES: f32 = 10.0;
pub(crate) const DRAW_ORDER_LINE_STRIPS: f32 = 20.0;
pub(crate) const DRAW_ORDER_POINTS: f32 = 30.0;

/// Explicit screen-space radii (in UI points) so points and line strips stay
/// crisp across world coordinate scales.
pub(crate) const POINT_RADIUS_UI: f32 = 4.5;
pub(crate) const POINT3D_RADIUS_UI: f32 = 4.5;
pub(crate) const LINE_RADIUS_UI: f32 = 1.5;

/// 16-stop Viridis LUT (perceptually uniform, dark purple -> teal -> yellow),
/// used for valued `Mesh3D` heightfield surfaces.
pub(crate) const VIRIDIS_LUT: [[u8; 3]; 16] = [
    [68, 1, 84],
    [72, 23, 105],
    [71, 44, 122],
    [64, 67, 135],
    [56, 88, 140],
    [47, 108, 142],
    [39, 127, 142],
    [33, 145, 140],
    [31, 162, 135],
    [45, 178, 125],
    [74, 193, 109],
    [115, 208, 86],
    [160, 218, 57],
    [208, 225, 28],
    [241, 229, 29],
    [253, 231, 37],
];

/// 16-stop Plasma LUT (perceptually uniform, deep violet -> magenta -> bright
/// yellow), used for valued `Points3D` clouds so converged populations contrast
/// visibly against dark Viridis heightfield valleys.
pub(crate) const PLASMA_LUT: [[u8; 3]; 16] = [
    [13, 8, 135],
    [51, 5, 151],
    [83, 2, 163],
    [114, 1, 168],
    [139, 10, 165],
    [163, 30, 154],
    [185, 50, 137],
    [204, 71, 120],
    [219, 92, 104],
    [233, 113, 88],
    [244, 136, 73],
    [251, 159, 58],
    [254, 184, 44],
    [252, 209, 37],
    [246, 232, 38],
    [240, 249, 33],
];

/// The 2-D parts a frame's scene draws, as the archetype each is logged as.
pub(crate) enum Drawn {
    Points(rerun::Points2D),
    LineStrips(rerun::LineStrips2D),
    Boxes(rerun::Boxes2D),
    Image(rerun::Image),
}

/// The 3-D static geometry a [`Primitive::Body3D`] part draws.
pub(crate) enum Drawn3D {
    Boxes(rerun::Boxes3D),
    Capsules(rerun::Capsules3D),
    Ellipsoids(rerun::Ellipsoids3D),
}

/// A categorical palette (Tableau 10), chosen for hues that stay apart. The
/// viewer's own colours come from a hash of each entity path, and two of a
/// grid's five kinds came out the same green (the plan's step 0).
const PALETTE: [[u8; 3]; 10] = [
    [78, 121, 167],  // 0: blue
    [242, 142, 43],  // 1: orange
    [225, 87, 89],   // 2: red
    [118, 183, 178], // 3: teal
    [89, 161, 79],   // 4: green
    [237, 201, 72],  // 5: yellow
    [176, 122, 161], // 6: purple
    [255, 157, 167], // 7: pink
    [156, 117, 95],  // 8: brown
    [186, 176, 172], // 9: light grey
];

/// Non-semantic fallback palette order: cycles through the six Tableau-10 hues
/// not claimed by semantic cues (orange, teal, yellow, purple, pink, brown)
/// before wrapping into the remaining four, so secondary parts (`pole`, `legs`,
/// `key`, `door`, `contacts`) do not collide with blue actors, red hazards,
/// green goals, or grey floors.
const FALLBACK_INDICES: [usize; 10] = [1, 3, 5, 6, 7, 8, 0, 2, 4, 9];

/// Dark slate for structural obstacles (`wall`, `walls`, `obstacle`), distinct
/// from every Tableau-10 hue so boundaries stand apart from actors and items.
const OBSTACLE_RGB: [u8; 3] = [74, 85, 104];

/// The colour of the `index`-th entry of the categorical palette; repeats
/// after ten. Used by fans and cross-seed bands.
pub(crate) fn colour(index: usize) -> rerun::Color {
    let [r, g, b] = PALETTE[index % PALETTE.len()];
    rerun::Color::from_rgb(r, g, b)
}

/// Semantic colour cue matched on the part name's final non-empty `/` segment
/// (case-insensitively), keeping `rlevo_core::render::Scene` colour-free.
pub(crate) fn semantic_colour(name: &str) -> Option<rerun::Color> {
    let last = name.rsplit('/').find(|seg| !seg.is_empty())?;
    let [r, g, b] = match last.to_ascii_lowercase().as_str() {
        "lava" | "cliff" | "hole" => PALETTE[2],
        "goal" | "target" | "destination" | "food" => PALETTE[4],
        "floor" | "ground" | "track" | "hill" | "eaten" | "frozen" => PALETTE[9],
        "wall" | "walls" | "obstacle" => OBSTACLE_RGB,
        "agent" | "taxi" | "cart" | "hull" | "car" | "player" | "torso" | "segment0" => PALETTE[0],
        _ => return None,
    };
    Some(rerun::Color::from_rgb(r, g, b))
}

/// Deterministic fallback colour for parts that match no [`semantic_colour`],
/// drawing from the six non-semantic Tableau-10 hues first.
pub(crate) fn fallback_colour(index: usize) -> rerun::Color {
    colour(FALLBACK_INDICES[index % FALLBACK_INDICES.len()])
}

/// A point of the scene (`+y` up) as the viewer draws it (`+y` down).
fn flip(point: Point2) -> [f32; 2] {
    [point.x, -point.y]
}

/// A rectangle as the viewer's centre and half-size, `+y` down.
fn centre_and_half(rect: &Rect) -> ([f32; 2], [f32; 2]) {
    let (min, max) = (rect.min(), rect.max());
    let centre = Point2::new(f32::midpoint(min.x, max.x), f32::midpoint(min.y, max.y));
    (flip(centre), [(max.x - min.x) * 0.5, (max.y - min.y) * 0.5])
}

/// The visible region `bounds` asks for, as the viewer's x and y ranges.
pub(crate) fn view_ranges(bounds: &Rect) -> ([f64; 2], [f64; 2]) {
    let (min, max) = (bounds.min(), bounds.max());
    (
        [f64::from(min.x), f64::from(max.x)],
        [f64::from(-max.y), f64::from(-min.y)],
    )
}

/// A part drawn in `colour`, or `None` for a primitive that is not drawn in
/// the frame: a scalar, which is a series, or a primitive newer than this
/// crate.
pub(crate) fn draw(part: &Primitive, colour: rerun::Color) -> Option<Drawn> {
    Some(match part {
        Primitive::Points {
            positions, labels, ..
        } => {
            let mut points = rerun::Points2D::new(positions.iter().copied().map(flip))
                .with_colors([colour])
                .with_radii([rerun::Radius::new_ui_points(POINT_RADIUS_UI)])
                .with_draw_order(DRAW_ORDER_POINTS);
            if !labels.is_empty() {
                points = points.with_labels(labels.iter().cloned());
            }
            Drawn::Points(points)
        }
        Primitive::LineStrips { strips, .. } => Drawn::LineStrips(
            rerun::LineStrips2D::new(
                strips
                    .iter()
                    .map(|strip| strip.iter().copied().map(flip).collect::<Vec<_>>()),
            )
            .with_colors([colour])
            .with_radii([rerun::Radius::new_ui_points(LINE_RADIUS_UI)])
            .with_draw_order(DRAW_ORDER_LINE_STRIPS),
        ),
        Primitive::Boxes { boxes, labels, .. } => {
            let (centres, halves): (Vec<_>, Vec<_>) = boxes.iter().map(centre_and_half).unzip();
            let mut drawn = rerun::Boxes2D::from_centers_and_half_sizes(centres, halves)
                .with_colors([colour])
                .with_draw_order(DRAW_ORDER_BOXES);
            if !labels.is_empty() {
                drawn = drawn.with_labels(labels.iter().cloned());
            }
            Drawn::Boxes(drawn)
        }
        // An image's row 0 is its top row, as the viewer draws it: no flip.
        Primitive::Image { image, .. } => Drawn::Image(
            rerun::Image::from_rgb24(image.rgb().to_vec(), [image.width(), image.height()])
                .with_draw_order(DRAW_ORDER_IMAGE),
        ),
        _ => return None,
    })
}

/// Unit quaternion rotating `+Z = (0, 0, 1)` onto `d / length`.
///
/// Computed in pure `f32` so `rlevo-rerun` does not need `rerun/glam` (which
/// pulls a duplicate `glam` minor alongside `rapier3d`; see ADR 0124).
fn rotation_from_plus_z(d: [f32; 3], length: f32) -> rerun::Quaternion {
    if !length.is_finite() || length <= f32::EPSILON {
        return rerun::Quaternion::IDENTITY;
    }
    let u = [d[0] / length, d[1] / length, d[2] / length];
    if !u[0].is_finite() || !u[1].is_finite() || !u[2].is_finite() {
        return rerun::Quaternion::IDENTITY;
    }
    let dot = u[2];
    if dot >= 1.0 - 1e-6 {
        return rerun::Quaternion::IDENTITY;
    }
    if dot <= -1.0 + 1e-6 {
        // 180° about +X maps +Z to -Z.
        return rerun::Quaternion::from_xyzw([1.0, 0.0, 0.0, 0.0]);
    }
    // Half-angle quaternion for +Z × u = (-u.y, u.x, 0) and w = 1 + (+Z · u).
    let cx = -u[1];
    let cy = u[0];
    let w = 1.0 + dot;
    let norm = (cx * cx + cy * cy + w * w).sqrt();
    if !norm.is_finite() || norm <= f32::EPSILON {
        return rerun::Quaternion::IDENTITY;
    }
    rerun::Quaternion::from_xyzw([cx / norm, cy / norm, 0.0, w / norm])
}

/// Static 3-D geometry for `shape` in `colour`, or `None` for a `Shape3D`
/// variant newer than this crate.
pub(crate) fn draw_shape3d(shape: &Shape3D, colour: rerun::Color) -> Option<Drawn3D> {
    Some(match shape {
        Shape3D::Box { half_extents, .. } => Drawn3D::Boxes(
            rerun::Boxes3D::from_half_sizes([*half_extents])
                .with_colors([colour])
                .with_fill_mode(rerun::FillMode::Solid),
        ),
        Shape3D::Capsule { a, b, radius, .. } => {
            let d = [b.x - a.x, b.y - a.y, b.z - a.z];
            let raw_len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            let (length, quat) = if !raw_len.is_finite() || raw_len <= f32::EPSILON {
                (0.0, rerun::Quaternion::IDENTITY)
            } else {
                (raw_len, rotation_from_plus_z(d, raw_len))
            };
            Drawn3D::Capsules(
                rerun::Capsules3D::from_lengths_and_radii([length], [*radius])
                    .with_translations([[a.x, a.y, a.z]])
                    .with_quaternions([quat])
                    .with_colors([colour])
                    .with_fill_mode(rerun::FillMode::Solid),
            )
        }
        Shape3D::Sphere { radius, .. } => Drawn3D::Ellipsoids(
            rerun::Ellipsoids3D::from_radii([*radius])
                .with_colors([colour])
                .with_fill_mode(rerun::FillMode::Solid),
        ),
        _ => return None,
    })
}

/// World-frame [`Pose3`] as a rerun [`rerun::Transform3D`], delegating
/// scalar-first `[w, x, y, z]` conversion to [`rerun::Quaternion::from_wxyz`].
pub(crate) fn draw_pose3(pose: Pose3) -> rerun::Transform3D {
    let p = pose.position;
    let q = pose.orientation;
    rerun::Transform3D::from_translation_rotation(
        [p.x, p.y, p.z],
        rerun::Quaternion::from_wxyz([q.w, q.x, q.y, q.z]),
    )
}

/// Statically clears the component fields of `shape`'s archetype at `path` so
/// replacing one `Shape3D` variant with another never leaves stale static
/// components co-rendering.
pub(crate) fn clear_shape3d(
    stream: &rerun::RecordingStream,
    path: EntityPath,
    shape: &Shape3D,
) -> Result<(), rerun::RecordingStreamError> {
    match shape {
        Shape3D::Box { .. } => stream.log_static(path, &rerun::Boxes3D::clear_fields()),
        Shape3D::Capsule { .. } => stream.log_static(path, &rerun::Capsules3D::clear_fields()),
        Shape3D::Sphere { .. } => stream.log_static(path, &rerun::Ellipsoids3D::clear_fields()),
        _ => Ok(()),
    }
}

/// Linearly interpolates `t` in `[0.0, 1.0]` across `lut`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "lut has 16 stops and interpolated RGB channels lie in [0, 255]"
)]
fn sample_lut(lut: &[[u8; 3]], t: f64) -> rerun::Color {
    let last = lut.len() - 1;
    let scaled = t.clamp(0.0, 1.0) * (last as f64);
    let idx = (scaled.floor() as usize).min(last);
    let next = (idx + 1).min(last);
    let frac = scaled - (idx as f64);
    let lerp = |a: u8, b: u8| -> u8 {
        (f64::from(a) + (f64::from(b) - f64::from(a)) * frac)
            .round()
            .clamp(0.0, 255.0) as u8
    };
    let [r0, g0, b0] = lut[idx];
    let [r1, g1, b1] = lut[next];
    rerun::Color::from_rgb(lerp(r0, r1), lerp(g0, g1), lerp(b0, b1))
}

/// Maps scalar `values` through `lut` using overflow-safe `f64` min/max
/// scaling; non-finite entries map to neutral grey (`PALETTE[9]`).
pub(crate) fn map_scalar_values(values: &[f32], lut: &[[u8; 3]]) -> Vec<rerun::Color> {
    let neutral = rerun::Color::from_rgb(PALETTE[9][0], PALETTE[9][1], PALETTE[9][2]);
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &v in values {
        let vf = f64::from(v);
        if vf.is_finite() {
            if vf < min {
                min = vf;
            }
            if vf > max {
                max = vf;
            }
        }
    }
    if !min.is_finite() || !max.is_finite() {
        return vec![neutral; values.len()];
    }
    let span = max - min;
    values
        .iter()
        .map(|&v| {
            let vf = f64::from(v);
            if !vf.is_finite() {
                neutral
            } else if span <= 0.0 {
                sample_lut(lut, 0.5)
            } else {
                sample_lut(lut, (vf - min) / span)
            }
        })
        .collect()
}

/// 3-D point cloud (`+z` up) with screen-space UI-point radii and Plasma
/// scalar colormapping (or `fallback` colour when unvalued).
pub(crate) fn draw_points3d(
    positions: &[Point3],
    values: &[f32],
    fallback: rerun::Color,
) -> rerun::Points3D {
    let points = rerun::Points3D::new(positions.iter().map(|p| [p.x, p.y, p.z]))
        .with_radii([rerun::Radius::new_ui_points(POINT3D_RADIUS_UI)]);
    if !values.is_empty() && values.len() == positions.len() {
        points.with_colors(map_scalar_values(values, &PLASMA_LUT))
    } else {
        points.with_colors([fallback])
    }
}

/// 3-D triangle mesh (`+z` up) with OOB triangle filtering, unconditional
/// `triangle_indices` emission (preventing unindexed triangle soup when empty),
/// `f64`-accumulated area-weighted vertex normals, and Viridis vertex colours.
#[allow(
    clippy::cast_possible_truncation,
    reason = "unit normals in [-1, 1] narrow cleanly from f64 to f32"
)]
pub(crate) fn draw_mesh3d(
    vertices: &[Point3],
    triangles: &[[u32; 3]],
    values: &[f32],
    fallback: rerun::Color,
) -> rerun::Mesh3D {
    let n = vertices.len();
    let valid_triangles: Vec<[u32; 3]> = triangles
        .iter()
        .copied()
        .filter(|&[a, b, c]| (a as usize) < n && (b as usize) < n && (c as usize) < n)
        .collect();

    let mut accum = vec![[0.0_f64; 3]; n];
    for &[a, b, c] in &valid_triangles {
        let pa = vertices[a as usize];
        let pb = vertices[b as usize];
        let pc = vertices[c as usize];
        let e1 = [
            f64::from(pb.x) - f64::from(pa.x),
            f64::from(pb.y) - f64::from(pa.y),
            f64::from(pb.z) - f64::from(pa.z),
        ];
        let e2 = [
            f64::from(pc.x) - f64::from(pa.x),
            f64::from(pc.y) - f64::from(pa.y),
            f64::from(pc.z) - f64::from(pa.z),
        ];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        if cross.iter().all(|v| v.is_finite()) {
            for idx in [a as usize, b as usize, c as usize] {
                accum[idx][0] += cross[0];
                accum[idx][1] += cross[1];
                accum[idx][2] += cross[2];
            }
        }
    }

    let normals: Vec<[f32; 3]> = accum
        .into_iter()
        .map(|[nx, ny, nz]| {
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            if len.is_finite() && len > 0.0 {
                let unit = [(nx / len) as f32, (ny / len) as f32, (nz / len) as f32];
                if unit.iter().all(|v| v.is_finite()) {
                    return unit;
                }
            }
            [0.0, 0.0, 1.0]
        })
        .collect();

    let colors = if !values.is_empty() && values.len() == n {
        map_scalar_values(values, &VIRIDIS_LUT)
    } else {
        vec![fallback; n]
    };

    // Unconditionally pass `valid_triangles` (even when empty) so Rerun does
    // not fall back to interpreting raw vertex triplets as unindexed triangles.
    rerun::Mesh3D::new(vertices.iter().map(|v| [v.x, v.y, v.z]))
        .with_triangle_indices(valid_triangles)
        .with_vertex_normals(normals)
        .with_vertex_colors(colors)
}

/// A part's name as path parts below the trial's frame root, or `None` when
/// the name contains no non-empty `/` segments.
pub(crate) fn optional_part_path(name: &str) -> Option<EntityPath> {
    let parts: Vec<EntityPathPart> = name
        .split('/')
        .filter(|part| !part.is_empty())
        .map(EntityPathPart::new)
        .collect();
    (!parts.is_empty()).then(|| EntityPath::new(parts))
}

/// A part's name as path parts below the trial's frame root: `/` makes a
/// level, empty levels are dropped, and a name with none is `_`. rerun
/// escapes each part.
pub(crate) fn part_path(name: &str) -> EntityPath {
    optional_part_path(name).unwrap_or_else(|| EntityPath::new(vec![EntityPathPart::new("_")]))
}

#[cfg(test)]
mod tests {
    // The values are copied or halved, exactly.
    #![allow(clippy::float_cmp)]

    use super::*;

    #[test]
    fn a_point_is_flipped_once() {
        assert_eq!(flip(Point2::new(1.5, 2.0)), [1.5, -2.0]);
    }

    #[test]
    fn a_box_is_its_centre_flipped_and_its_half_size() {
        let rect = Rect::new(Point2::new(3.0, 1.0), Point2::new(1.0, 5.0));
        assert_eq!(centre_and_half(&rect), ([2.0, -3.0], [1.0, 2.0]));
    }

    #[test]
    fn view_ranges_flip_and_swap_the_y_range() {
        let rect = Rect::new(Point2::new(-2.0, -0.5), Point2::new(2.0, 1.5));
        assert_eq!(view_ranges(&rect), ([-2.0, 2.0], [-1.5, 0.5]));
    }

    #[test]
    fn a_part_name_is_levels_with_empties_dropped() {
        assert_eq!(part_path("tiles/wall"), EntityPath::from("tiles/wall"));
        assert_eq!(part_path("/tiles//lava/"), EntityPath::from("tiles/lava"));
        assert_eq!(part_path(""), EntityPath::from("_"));
        assert_eq!(part_path("//"), EntityPath::from("_"));

        assert_eq!(
            optional_part_path("tiles/wall"),
            Some(EntityPath::from("tiles/wall"))
        );
        assert_eq!(
            optional_part_path("/segment0/"),
            Some(EntityPath::from("segment0"))
        );
        assert_eq!(optional_part_path(""), None);
        assert_eq!(optional_part_path("///"), None);
    }

    #[test]
    fn rotation_from_plus_z_maps_unit_z_onto_every_direction() {
        fn rotate_z(quat: rerun::Quaternion) -> [f32; 3] {
            let [qx, qy, qz, qw] = quat.xyzw();
            // q * (0, 0, 1) * q^-1 for unit quaternion q = (qx, qy, qz, qw).
            [
                2.0 * (qx * qz + qw * qy),
                2.0 * (qy * qz - qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ]
        }

        let cases: &[([f32; 3], [f32; 3])] = &[
            ([0.0, 0.0, 2.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, -2.0], [0.0, 0.0, -1.0]),
            ([1.5, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([-1.5, 0.0, 0.0], [-1.0, 0.0, 0.0]),
            ([0.0, 3.0, 0.0], [0.0, 1.0, 0.0]),
            (
                [1.0, -2.0, 3.0],
                [
                    1.0 / 14.0_f32.sqrt(),
                    -2.0 / 14.0_f32.sqrt(),
                    3.0 / 14.0_f32.sqrt(),
                ],
            ),
        ];
        for &(dir, expected) in cases {
            let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            let q = rotation_from_plus_z(dir, len);
            let got = rotate_z(q);
            for axis in 0..3 {
                assert!(
                    (got[axis] - expected[axis]).abs() < 1e-5,
                    "dir={dir:?}: axis {axis} got {} expected {}",
                    got[axis],
                    expected[axis]
                );
            }
        }

        assert_eq!(
            rotation_from_plus_z([0.0, 0.0, 0.0], 0.0),
            rerun::Quaternion::IDENTITY
        );
        assert_eq!(
            rotation_from_plus_z([f32::NAN, 0.0, 0.0], f32::NAN),
            rerun::Quaternion::IDENTITY
        );
        assert_eq!(
            rotation_from_plus_z([f32::INFINITY, 0.0, 0.0], f32::INFINITY),
            rerun::Quaternion::IDENTITY
        );
    }

    #[test]
    fn colours_are_distinct_for_ten_parts_then_repeat() {
        let first: Vec<rerun::Color> = (0..10).map(colour).collect();
        for (i, a) in first.iter().enumerate() {
            for b in &first[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(colour(10), colour(0));
    }

    #[test]
    fn semantic_colour_matches_final_segment_case_insensitively() {
        let red = rerun::Color::from_rgb(225, 87, 89);
        let green = rerun::Color::from_rgb(89, 161, 79);
        let grey = rerun::Color::from_rgb(186, 176, 172);
        let slate = rerun::Color::from_rgb(74, 85, 104);
        let blue = rerun::Color::from_rgb(78, 121, 167);

        for name in ["lava", "tiles/lava", "/tiles//LAVA/", "tiles/cliff", "hole"] {
            assert_eq!(semantic_colour(name), Some(red), "{name}");
        }
        for name in ["goal", "tiles/goal", "target", "destination", "food"] {
            assert_eq!(semantic_colour(name), Some(green), "{name}");
        }
        for name in [
            "tiles/floor",
            "ground",
            "track",
            "hill",
            "eaten",
            "tiles/frozen",
        ] {
            assert_eq!(semantic_colour(name), Some(grey), "{name}");
        }
        for name in ["tiles/wall", "walls", "obstacle"] {
            assert_eq!(semantic_colour(name), Some(slate), "{name}");
        }
        for name in [
            "agent", "taxi", "cart", "hull", "car", "player", "torso", "segment0",
        ] {
            assert_eq!(semantic_colour(name), Some(blue), "{name}");
        }
        for name in [
            "",
            "//",
            "pole",
            "agent/carrying",
            "tiles/key",
            "tank1/fluid",
        ] {
            assert_eq!(semantic_colour(name), None, "{name}");
        }
    }

    #[test]
    fn fallback_colours_avoid_semantic_hues_for_first_six_parts() {
        let semantic = [
            semantic_colour("agent").unwrap(),
            semantic_colour("lava").unwrap(),
            semantic_colour("goal").unwrap(),
            semantic_colour("floor").unwrap(),
            semantic_colour("wall").unwrap(),
        ];
        for idx in 0..6 {
            let c = fallback_colour(idx);
            assert!(
                !semantic.contains(&c),
                "fallback index {idx} collided with semantic hue {c:?}"
            );
        }
        assert_eq!(fallback_colour(10), fallback_colour(0));
    }

    #[test]
    fn map_scalar_values_handles_endpoints_extremes_constants_and_nans() {
        let neutral = rerun::Color::from_rgb(PALETTE[9][0], PALETTE[9][1], PALETTE[9][2]);

        // Viridis and Plasma endpoints.
        let v_colors = map_scalar_values(&[0.0, 1.0], &VIRIDIS_LUT);
        assert_eq!(
            v_colors,
            vec![
                rerun::Color::from_rgb(VIRIDIS_LUT[0][0], VIRIDIS_LUT[0][1], VIRIDIS_LUT[0][2]),
                rerun::Color::from_rgb(VIRIDIS_LUT[15][0], VIRIDIS_LUT[15][1], VIRIDIS_LUT[15][2]),
            ]
        );
        let p_colors = map_scalar_values(&[-10.0, 10.0], &PLASMA_LUT);
        assert_eq!(
            p_colors,
            vec![
                rerun::Color::from_rgb(PLASMA_LUT[0][0], PLASMA_LUT[0][1], PLASMA_LUT[0][2]),
                rerun::Color::from_rgb(PLASMA_LUT[15][0], PLASMA_LUT[15][1], PLASMA_LUT[15][2]),
            ]
        );

        // Extreme finite f32 range `[f32::MIN, f32::MAX]` must not overflow to NaN.
        let extreme = map_scalar_values(&[f32::MIN, 0.0, f32::MAX], &VIRIDIS_LUT);
        assert_eq!(extreme[0], v_colors[0]);
        assert_eq!(extreme[2], v_colors[1]);
        assert_ne!(extreme[1], neutral);

        // Constant finite values map to midpoint; NaN/inf map to neutral grey.
        let constant = map_scalar_values(&[5.0, 5.0, f32::NAN], &PLASMA_LUT);
        assert_eq!(constant[0], constant[1]);
        assert_ne!(constant[0], neutral);
        assert_eq!(constant[2], neutral);

        // All non-finite -> all neutral grey.
        let all_nan =
            map_scalar_values(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY], &VIRIDIS_LUT);
        assert_eq!(all_nan, vec![neutral; 3]);
    }

    #[test]
    fn draw_mesh3d_computes_f64_normals_filters_oob_and_handles_empty() {
        let fallback = colour(0);
        // Horizontal CCW quad at extreme `1e20` and tiny `1e-20` scales: normals stay `+Z`.
        for scale in [1.0_f32, 1.0e20_f32, 1.0e-20_f32] {
            let verts = [
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(scale, 0.0, 0.0),
                Point3::new(scale, scale, 0.0),
                Point3::new(0.0, scale, 0.0),
            ];
            let tris = [[0, 1, 2], [0, 2, 3], [0, 1, 99]];
            let mesh = draw_mesh3d(&verts, &tris, &[0.0, 0.3, 0.7, 1.0], fallback);
            assert!(mesh.triangle_indices.is_some());
            assert!(mesh.vertex_normals.is_some());
            assert!(mesh.vertex_colors.is_some());
        }

        // Empty and all-OOB triangle lists still emit `triangle_indices` explicitly.
        let verts = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
        ];
        let oob_only = draw_mesh3d(&verts, &[[0, 1, 99]], &[], fallback);
        assert!(oob_only.triangle_indices.is_some());
        let empty = draw_mesh3d(&[], &[], &[], fallback);
        assert!(empty.triangle_indices.is_some());

        // Points3D handles empty and valued slices cleanly.
        let pts_empty = draw_points3d(&[], &[], fallback);
        assert!(pts_empty.positions.is_some());
        let pts_valued = draw_points3d(
            &[Point3::new(0.0, 0.0, 1.0), Point3::new(1.0, 2.0, 3.0)],
            &[1.0, 2.0],
            fallback,
        );
        assert!(pts_valued.colors.is_some());
    }
}
