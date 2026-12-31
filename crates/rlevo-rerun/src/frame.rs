//! A scene's parts as rerun archetypes: the one place the scene's `+y` up
//! becomes the viewer's `+y` down, and where parts get their colours,
//! draw order, and screen-space radii.

use rerun::{EntityPath, EntityPathPart};
use rlevo_core::render::{Point2, Primitive, Rect};

/// Deterministic draw-order layering so foreground actors and markers always
/// render above structural tiles and background images.
pub(crate) const DRAW_ORDER_IMAGE: f32 = 0.0;
pub(crate) const DRAW_ORDER_BOXES: f32 = 10.0;
pub(crate) const DRAW_ORDER_LINE_STRIPS: f32 = 20.0;
pub(crate) const DRAW_ORDER_POINTS: f32 = 30.0;

/// Explicit screen-space radii (in UI points) so points and line strips stay
/// crisp across world coordinate scales.
pub(crate) const POINT_RADIUS_UI: f32 = 4.5;
pub(crate) const LINE_RADIUS_UI: f32 = 1.5;

/// The parts a frame's scene draws, as the archetype each is logged as.
pub(crate) enum Drawn {
    Points(rerun::Points2D),
    LineStrips(rerun::LineStrips2D),
    Boxes(rerun::Boxes2D),
    Image(rerun::Image),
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
        "agent" | "taxi" | "cart" | "hull" | "car" | "player" => PALETTE[0],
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

/// A part's name as path parts below the trial's frame root: `/` makes a
/// level, empty levels are dropped, and a name with none is `_`. rerun
/// escapes each part.
pub(crate) fn part_path(name: &str) -> EntityPath {
    let mut parts: Vec<EntityPathPart> = name
        .split('/')
        .filter(|part| !part.is_empty())
        .map(EntityPathPart::new)
        .collect();
    if parts.is_empty() {
        parts.push(EntityPathPart::new("_"));
    }
    EntityPath::new(parts)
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
        for name in ["agent", "taxi", "cart", "hull", "car", "player"] {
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
}
