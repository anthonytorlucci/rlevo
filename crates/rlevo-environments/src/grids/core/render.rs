//! Minimal ASCII renderer for grid environments.
//!
//! This is intentionally pure: callers pass a `(Grid, AgentState)` pair
//! and receive a `String` or `StyledFrame`. No terminal control sequences,
//! no curses, no blocking IO — printing is the caller's responsibility.

use super::agent::AgentState;
use super::color::Color as GridEntityColor;
use super::entity::{DoorState, Entity};
use super::grid::Grid;
use crate::direction::Direction;
use crate::render::palette::{
    AGENT_FG, AGENT_MODIFIER, GOAL_FG, GOAL_MODIFIER, HAZARD_FG, HAZARD_MODIFIER, WALL_FG,
};
use crate::render::{SpanStyle, StyledFrame, StyledLine, StyledSpan};
use rlevo_core::render::payload::{
    GridAgentMarker, GridColor, GridDir, GridDoorState, GridSnapshot, GridTile,
};

/// Project a `(Grid, AgentState)` pair into a structured [`GridSnapshot`]
/// for the report tier (ADR-0013). Pure data — the env-side `Entity` /
/// `Color` / `Direction` types map onto the wire-neutral payload enums in
/// `rlevo-core::render::payload`.
///
/// Grid dimensions are stored as `u16`; grids larger than 65 535 cells in
/// either dimension are not supported in practice (all built-in environments
/// are far smaller).
#[must_use]
pub fn grid_snapshot(grid: &Grid, agent: &AgentState) -> GridSnapshot {
    let width = grid.width();
    let height = grid.height();
    let mut tiles = Vec::with_capacity(width * height);
    for y in 0..height as i32 {
        for x in 0..width as i32 {
            tiles.push(entity_to_tile(grid.get(x, y)));
        }
    }
    GridSnapshot {
        width: width as u16,
        height: height as u16,
        tiles,
        agent: GridAgentMarker {
            x: agent.x.max(0) as u16,
            y: agent.y.max(0) as u16,
            dir: dir_to_payload(agent.direction),
            carrying: agent.carrying.map(entity_to_tile),
        },
    }
}

/// Half the side of a drawn tile, in cells. A 2-D box is drawn as an
/// outline, so tiles inset from the cell edge keep their own edges instead of
/// sharing them with their neighbours.
const TILE_HALF: f32 = 0.45;

/// How far the agent's heading line reaches from its centre, in cells.
const HEADING_REACH: f32 = 0.4;

/// A grid size or coordinate in drawing units. Exact below 2^24, far past
/// any grid this crate builds, and never wraps.
#[allow(clippy::cast_precision_loss)]
fn coord(v: i64) -> f32 {
    v as f32
}

/// The centre of cell `(x, y)` with `+y` up: row 0, the grid's top row, is
/// drawn at the top. Cells outside the grid are placed by the same rule, so
/// an off-grid agent is drawn where it is.
pub(crate) fn cell_centre(height: usize, x: i32, y: i32) -> rlevo_core::render::Point2 {
    let height = i64::try_from(height).unwrap_or(i64::MAX);
    rlevo_core::render::Point2::new(
        coord(i64::from(x)) + 0.5,
        coord(height - i64::from(y)) - 0.5,
    )
}

/// The tile drawn for cell `(x, y)` of a grid `height` cells tall: a box
/// inset to a half-size of 0.45 around the cell's centre.
pub(crate) fn cell_tile(height: usize, x: i32, y: i32) -> rlevo_core::render::Rect {
    use rlevo_core::render::{Point2, Rect};
    let c = cell_centre(height, x, y);
    Rect::new(
        Point2::new(c.x - TILE_HALF, c.y - TILE_HALF),
        Point2::new(c.x + TILE_HALF, c.y + TILE_HALF),
    )
}

/// The part a non-empty entity is drawn in, by kind and, for a door, state.
/// `None` for empty cells, which are not drawn.
const fn tile_part(entity: Entity) -> Option<&'static str> {
    match entity {
        Entity::Empty => None,
        Entity::Floor => Some("tiles/floor"),
        Entity::Wall => Some("tiles/wall"),
        Entity::Goal => Some("tiles/goal"),
        Entity::Lava => Some("tiles/lava"),
        Entity::Door(_, DoorState::Open) => Some("tiles/door/open"),
        Entity::Door(_, DoorState::Closed) => Some("tiles/door/closed"),
        Entity::Door(_, DoorState::Locked) => Some("tiles/door/locked"),
        Entity::Key(_) => Some("tiles/key"),
        Entity::Ball(_) => Some("tiles/ball"),
        Entity::Box(_) => Some("tiles/box"),
    }
}

/// The colour name of a coloured entity, its label in a scene, or `""`.
const fn color_name(c: GridEntityColor) -> &'static str {
    match c {
        GridEntityColor::Red => "red",
        GridEntityColor::Green => "green",
        GridEntityColor::Blue => "blue",
        GridEntityColor::Purple => "purple",
        GridEntityColor::Yellow => "yellow",
        GridEntityColor::Grey => "grey",
    }
}

/// The label an entity carries in a scene: its colour, for the entities that
/// have one.
const fn tile_label(entity: Entity) -> &'static str {
    match entity {
        Entity::Door(c, _) | Entity::Key(c) | Entity::Ball(c) | Entity::Box(c) => color_name(c),
        _ => "",
    }
}

/// What the agent carries, as a label: kind then colour (`key red`).
fn carried_label(entity: Entity) -> String {
    let kind = match entity {
        Entity::Key(_) => "key",
        Entity::Ball(_) => "ball",
        Entity::Box(_) => "box",
        Entity::Door(..) => "door",
        _ => "item",
    };
    match tile_label(entity) {
        "" => kind.to_string(),
        color => format!("{kind} {color}"),
    }
}

/// The unit step a direction points along, `+y` up.
const fn heading(d: Direction) -> (f32, f32) {
    match d {
        Direction::East => (1.0, 0.0),
        Direction::South => (0.0, -1.0),
        Direction::West => (-1.0, 0.0),
        Direction::North => (0.0, 1.0),
    }
}

/// Adds an agent at cell `(x, y)` of a grid `height` cells tall: the point
/// `agent` and its facing, the line strip `agent/heading`.
pub(crate) fn with_agent(
    scene: rlevo_core::render::Scene,
    height: usize,
    x: i32,
    y: i32,
    direction: Direction,
) -> rlevo_core::render::Scene {
    use rlevo_core::render::Point2;
    let at = cell_centre(height, x, y);
    let (dx, dy) = heading(direction);
    scene.with_points("agent", [at]).with_line_strips(
        "agent/heading",
        [[
            at,
            Point2::new(at.x + dx * HEADING_REACH, at.y + dy * HEADING_REACH),
        ]],
    )
}

/// Draws a grid and its agent as a [`Scene`](rlevo_core::render::Scene), `+y`
/// up, one unit per cell, row 0 at the top.
///
/// Each non-empty cell is a box inset to a half-size of 0.45, in a part named
/// by its kind and, for a door, its state (`tiles/wall`, `tiles/door/locked`).
/// A door, key, ball or box is labelled with its colour, which the task
/// depends on and a scene does not otherwise carry. The agent is the point
/// `agent`, its facing the line strip `agent/heading`, and what it carries the
/// labelled point `agent/carrying`. An agent off the grid is drawn where it
/// is, not moved onto it. The bounds are the whole grid.
pub(crate) fn grid_scene(grid: &Grid, agent: &AgentState) -> rlevo_core::render::Scene {
    use rlevo_core::render::{Point2, Rect, Scene};
    use std::collections::BTreeMap;

    let (width, height) = (grid.width(), grid.height());
    let mut parts: BTreeMap<&'static str, Vec<(Rect, &'static str)>> = BTreeMap::new();
    for y in 0..i32::try_from(height).unwrap_or(i32::MAX) {
        for x in 0..i32::try_from(width).unwrap_or(i32::MAX) {
            let entity = grid.get(x, y);
            if let Some(part) = tile_part(entity) {
                let tile = cell_tile(height, x, y);
                parts
                    .entry(part)
                    .or_default()
                    .push((tile, tile_label(entity)));
            }
        }
    }

    let mut scene = Scene::new();
    for (part, tiles) in parts {
        scene = if tiles.iter().any(|(_, label)| !label.is_empty()) {
            scene.with_labeled_boxes(part, tiles)
        } else {
            scene.with_boxes(part, tiles.into_iter().map(|(tile, _)| tile))
        };
    }

    scene = with_agent(scene, height, agent.x, agent.y, agent.direction);
    if let Some(carried) = agent.carrying {
        let at = cell_centre(height, agent.x, agent.y);
        scene = scene.with_labeled_points("agent/carrying", [(at, carried_label(carried))]);
    }
    let extent = |n: usize| coord(i64::try_from(n).unwrap_or(i64::MAX));
    scene.with_bounds(Rect::new(
        Point2::new(0.0, 0.0),
        Point2::new(extent(width), extent(height)),
    ))
}

const fn entity_to_tile(entity: Entity) -> GridTile {
    match entity {
        Entity::Empty => GridTile::Empty,
        Entity::Floor => GridTile::Floor,
        Entity::Wall => GridTile::Wall,
        Entity::Goal => GridTile::Goal,
        Entity::Lava => GridTile::Lava,
        Entity::Door(c, s) => GridTile::Door(color_to_payload(c), door_to_payload(s)),
        Entity::Key(c) => GridTile::Key(color_to_payload(c)),
        Entity::Ball(c) => GridTile::Ball(color_to_payload(c)),
        Entity::Box(c) => GridTile::Box(color_to_payload(c)),
    }
}

const fn color_to_payload(c: GridEntityColor) -> GridColor {
    match c {
        GridEntityColor::Red => GridColor::Red,
        GridEntityColor::Green => GridColor::Green,
        GridEntityColor::Blue => GridColor::Blue,
        GridEntityColor::Purple => GridColor::Purple,
        GridEntityColor::Yellow => GridColor::Yellow,
        GridEntityColor::Grey => GridColor::Grey,
    }
}

const fn door_to_payload(s: DoorState) -> GridDoorState {
    match s {
        DoorState::Open => GridDoorState::Open,
        DoorState::Closed => GridDoorState::Closed,
        DoorState::Locked => GridDoorState::Locked,
    }
}

const fn dir_to_payload(d: Direction) -> GridDir {
    match d {
        Direction::East => GridDir::East,
        Direction::South => GridDir::South,
        Direction::West => GridDir::West,
        Direction::North => GridDir::North,
    }
}

/// Render the grid and the agent's position to a multi-line ASCII string.
///
/// Each cell is two characters wide (glyph + space) and each row ends with
/// `'\n'`. The agent's position overrides the underlying entity glyph.
/// Glyph mapping:
///
/// | Glyph | Entity |
/// |-------|--------|
/// | `#`   | Wall |
/// | `.`   | Empty or Floor |
/// | `G`   | Goal |
/// | `L`   | Lava |
/// | `/`   | Door (open) |
/// | `+`   | Door (closed) |
/// | `*`   | Door (locked) |
/// | `k`   | Key |
/// | `o`   | Ball |
/// | `[`   | Box |
/// | `>` `v` `<` `^` | Agent facing East / South / West / North |
#[must_use]
pub fn render_ascii(grid: &Grid, agent: &AgentState) -> String {
    let mut out = String::with_capacity(grid.width() * grid.height() * 2);
    #[allow(clippy::cast_possible_wrap)]
    let height = grid.height() as i32;
    #[allow(clippy::cast_possible_wrap)]
    let width = grid.width() as i32;
    for y in 0..height {
        for x in 0..width {
            let ch = if x == agent.x && y == agent.y {
                agent_char(agent)
            } else {
                entity_char(grid.get(x, y))
            };
            out.push(ch);
            out.push(' ');
        }
        out.push('\n');
    }
    out
}

/// Render the grid and the agent's position into a [`StyledFrame`].
///
/// The output's glyphs are identical to [`render_ascii`] — projecting each
/// styled line back to a plain string via `StyledFrame::plain_text` yields
/// the same characters in the same order. The styling rules are:
///
/// - **walls (`#`)** carry `WALL_FG` so they fade into the background;
/// - **goal (`G`)** carries `GOAL_FG | GOAL_MODIFIER`;
/// - **lava / hazard (`L`)** carries `HAZARD_FG | HAZARD_MODIFIER` — the
///   `REVERSED` modifier ensures the cell flashes as a solid block, giving
///   a hue-redundant signal for deuteranopic users (paired with red/green
///   goal–hazard glyphs);
/// - **agent (`< > ^ v`)** carries `AGENT_FG | AGENT_MODIFIER`;
/// - **interactive entities (doors, keys, balls, boxes) and empty cells**
///   are emitted unstyled — entity colour is preserved in the
///   `family_payload` channel of `FrameRecord` and rendered by the report
///   tier rather than collapsing it into a single ANSI cell here.
#[must_use]
pub fn render_styled(grid: &Grid, agent: &AgentState) -> StyledFrame {
    #[allow(clippy::cast_possible_wrap)]
    let height = grid.height() as i32;
    #[allow(clippy::cast_possible_wrap)]
    let width = grid.width() as i32;

    let mut lines = Vec::with_capacity(grid.height());
    for y in 0..height {
        let mut spans: Vec<StyledSpan> = Vec::new();
        let mut current_style = SpanStyle::default();
        let mut current_text = String::with_capacity(grid.width() * 2);
        for x in 0..width {
            let (ch, style) = if x == agent.x && y == agent.y {
                (agent_char(agent), agent_style())
            } else {
                glyph_for_entity(grid.get(x, y))
            };
            if style != current_style && !current_text.is_empty() {
                spans.push(StyledSpan::new(
                    std::mem::take(&mut current_text),
                    current_style,
                ));
            }
            current_style = style;
            current_text.push(ch);
            current_text.push(' ');
        }
        if !current_text.is_empty() {
            spans.push(StyledSpan::new(current_text, current_style));
        }
        lines.push(StyledLine::from_spans(spans));
    }
    StyledFrame { lines }
}

fn agent_style() -> SpanStyle {
    SpanStyle::default()
        .fg(AGENT_FG)
        .with_modifier(AGENT_MODIFIER)
}

fn glyph_for_entity(e: Entity) -> (char, SpanStyle) {
    let ch = entity_char(e);
    let style = match e {
        Entity::Wall => SpanStyle::default().fg(WALL_FG),
        Entity::Goal => SpanStyle::default()
            .fg(GOAL_FG)
            .with_modifier(GOAL_MODIFIER),
        Entity::Lava => SpanStyle::default()
            .fg(HAZARD_FG)
            .with_modifier(HAZARD_MODIFIER),
        Entity::Empty
        | Entity::Floor
        | Entity::Door(_, _)
        | Entity::Key(_)
        | Entity::Ball(_)
        | Entity::Box(_) => SpanStyle::default(),
    };
    (ch, style)
}

const fn agent_char(agent: &AgentState) -> char {
    match agent.direction {
        Direction::East => '>',
        Direction::South => 'v',
        Direction::West => '<',
        Direction::North => '^',
    }
}

const fn entity_char(e: Entity) -> char {
    match e {
        Entity::Empty | Entity::Floor => '.',
        Entity::Wall => '#',
        Entity::Goal => 'G',
        Entity::Lava => 'L',
        Entity::Door(_, DoorState::Open) => '/',
        Entity::Door(_, DoorState::Closed) => '+',
        Entity::Door(_, DoorState::Locked) => '*',
        Entity::Key(_) => 'k',
        Entity::Ball(_) => 'o',
        Entity::Box(_) => '[',
    }
}

#[cfg(test)]
mod tests {
    use super::super::color::Color;
    use super::*;

    #[test]
    fn renders_walls_and_agent() {
        let mut g = Grid::new(3, 3);
        g.draw_walls();
        let a = AgentState::new(1, 1, Direction::East);
        let s = render_ascii(&g, &a);
        // Expected rows: "# # # \n", "# > # \n", "# # # \n"
        assert!(s.contains('>'));
        assert!(s.contains('#'));
        assert_eq!(s.lines().count(), 3);
    }

    #[test]
    fn grid_snapshot_projects_tiles_and_agent() {
        use rlevo_core::render::payload::{GridColor, GridDir, GridTile};

        let mut g = Grid::new(3, 2);
        g.set(0, 0, Entity::Wall);
        g.set(2, 1, Entity::Goal);
        g.set(1, 0, Entity::Key(Color::Blue));
        let a = AgentState::new(1, 1, Direction::North);

        let snap = grid_snapshot(&g, &a);

        assert_eq!(snap.width, 3);
        assert_eq!(snap.height, 2);
        assert_eq!(snap.tiles.len(), 6);
        // Row-major: (x, y) -> tiles[y * width + x].
        assert_eq!(snap.tiles[0], GridTile::Wall); // (0,0)
        assert_eq!(snap.tiles[1], GridTile::Key(GridColor::Blue)); // (1,0)
        assert_eq!(snap.tiles[2 + 3], GridTile::Goal); // (2,1)
        assert_eq!(snap.agent.x, 1);
        assert_eq!(snap.agent.y, 1);
        assert_eq!(snap.agent.dir, GridDir::North);
        assert_eq!(snap.agent.carrying, None);
    }

    #[test]
    fn distinct_chars_for_distinct_entities() {
        let mut g = Grid::new(5, 1);
        g.set(0, 0, Entity::Wall);
        g.set(1, 0, Entity::Goal);
        g.set(2, 0, Entity::Lava);
        g.set(3, 0, Entity::Key(Color::Red));
        g.set(4, 0, Entity::Door(Color::Blue, DoorState::Locked));
        let agent = AgentState::new(100, 100, Direction::East); // off-grid so not drawn
        let s = render_ascii(&g, &agent);
        assert!(s.contains('#'));
        assert!(s.contains('G'));
        assert!(s.contains('L'));
        assert!(s.contains('k'));
        assert!(s.contains('*'));
    }

    #[test]
    fn render_styled_matches_render_ascii() {
        let mut g = Grid::new(5, 3);
        g.draw_walls();
        g.set(2, 1, Entity::Goal);
        let agent = AgentState::new(1, 1, Direction::North);

        let plain = render_ascii(&g, &agent);
        let styled = render_styled(&g, &agent);
        assert_eq!(styled.plain_text(), plain.trim_end_matches('\n'));
    }

    #[test]
    fn render_styled_classifies_glyphs_by_palette() {
        let mut g = Grid::new(5, 1);
        g.set(0, 0, Entity::Wall);
        g.set(1, 0, Entity::Goal);
        g.set(2, 0, Entity::Lava);
        g.set(3, 0, Entity::Empty);
        g.set(4, 0, Entity::Key(Color::Red));
        let agent = AgentState::new(100, 100, Direction::East); // off-grid

        let styled = render_styled(&g, &agent);
        assert_eq!(styled.lines.len(), 1);

        let wall = styled.lines[0]
            .spans
            .iter()
            .find(|s| s.text.starts_with('#'))
            .expect("wall span present");
        assert_eq!(wall.style.fg, Some(WALL_FG));

        let goal = styled.lines[0]
            .spans
            .iter()
            .find(|s| s.text.starts_with('G'))
            .expect("goal span present");
        assert_eq!(goal.style.fg, Some(GOAL_FG));
        assert!(goal.style.modifier.contains(GOAL_MODIFIER));

        let lava = styled.lines[0]
            .spans
            .iter()
            .find(|s| s.text.starts_with('L'))
            .expect("lava span present");
        assert_eq!(lava.style.fg, Some(HAZARD_FG));
        assert!(lava.style.modifier.contains(HAZARD_MODIFIER));
    }

    #[test]
    fn render_styled_agent_glyph_uses_agent_palette() {
        let mut g = Grid::new(3, 3);
        g.draw_walls();
        let agent = AgentState::new(1, 1, Direction::East);

        let styled = render_styled(&g, &agent);
        let agent_span = styled
            .lines
            .iter()
            .flat_map(|l| l.spans.iter())
            .find(|s| s.text.starts_with('>'))
            .expect("agent glyph span present");
        assert_eq!(agent_span.style.fg, Some(AGENT_FG));
        assert!(agent_span.style.modifier.contains(AGENT_MODIFIER));
    }
}

#[cfg(test)]
mod scene_tests {
    // Cell centres are integers plus 0.5 and inset edges add or subtract
    // 0.45 to them: equal inputs give bit-equal outputs.
    #![allow(clippy::float_cmp)]

    use super::super::color::Color;
    use super::*;
    use rlevo_core::render::{Point2, Primitive, Rect, Scene};

    /// The boxes and labels of the part `name`, or `None` if absent.
    fn boxes<'a>(scene: &'a Scene, name: &str) -> Option<(&'a [Rect], &'a [String])> {
        scene
            .parts()
            .find(|(n, _)| *n == name)
            .map(|(_, part)| match part {
                Primitive::Boxes { boxes, labels, .. } => (boxes.as_slice(), labels.as_slice()),
                _ => panic!("{name} is not boxes"),
            })
    }

    /// The points and labels of the part `name`, or `None` if absent.
    fn points<'a>(scene: &'a Scene, name: &str) -> Option<(&'a [Point2], &'a [String])> {
        scene
            .parts()
            .find(|(n, _)| *n == name)
            .map(|(_, part)| match part {
                Primitive::Points {
                    positions, labels, ..
                } => (positions.as_slice(), labels.as_slice()),
                _ => panic!("{name} is not points"),
            })
    }

    /// The strips of the part `name`.
    fn strips<'a>(scene: &'a Scene, name: &str) -> &'a [Vec<Point2>] {
        match scene.parts().find(|(n, _)| *n == name).map(|(_, p)| p) {
            Some(Primitive::LineStrips { strips, .. }) => strips,
            other => panic!("{name} is not line strips: {other:?}"),
        }
    }

    fn centre(rect: &Rect) -> Point2 {
        Point2::new(
            f32::midpoint(rect.min().x, rect.max().x),
            f32::midpoint(rect.min().y, rect.max().y),
        )
    }

    /// Every door state is its own part, and every direction points its
    /// own way: a wrong arm in either mapping fails here.
    #[test]
    fn door_states_and_directions_map_one_to_one() {
        let states = [
            (DoorState::Open, "tiles/door/open"),
            (DoorState::Closed, "tiles/door/closed"),
            (DoorState::Locked, "tiles/door/locked"),
        ];
        for (state, part) in states {
            let mut g = Grid::new(1, 1);
            g.set(0, 0, Entity::Door(Color::Blue, state));
            let scene = grid_scene(&g, &AgentState::new(0, 0, Direction::East));
            let (tiles, labels) = boxes(&scene, part).unwrap_or_else(|| panic!("{part} drawn"));
            assert_eq!(tiles.len(), 1, "{state:?}");
            assert_eq!(labels, ["blue"], "{state:?}");
            let others = states.iter().filter(|(_, p)| *p != part);
            for (_, other) in others {
                assert!(
                    boxes(&scene, other).is_none(),
                    "{state:?} also drawn as {other}"
                );
            }
        }
        let headings = [
            (Direction::East, (0.4, 0.0)),
            (Direction::South, (0.0, -0.4)),
            (Direction::West, (-0.4, 0.0)),
            (Direction::North, (0.0, 0.4)),
        ];
        for (direction, (dx, dy)) in headings {
            let g = Grid::new(3, 3);
            let scene = grid_scene(&g, &AgentState::new(1, 1, direction));
            let line = &strips(&scene, "agent/heading")[0];
            assert_eq!(line[0], Point2::new(1.5, 1.5), "{direction:?}");
            assert_eq!(line[1], Point2::new(1.5 + dx, 1.5 + dy), "{direction:?}");
        }
    }

    /// Row 0 is drawn at the top, `+y` up, and a tile is inset from its
    /// cell's edges.
    #[test]
    fn the_top_row_is_drawn_at_the_top_and_tiles_are_inset() {
        let mut g = Grid::new(3, 4);
        g.set(2, 0, Entity::Wall);
        g.set(0, 3, Entity::Goal);
        let scene = grid_scene(&g, &AgentState::new(1, 1, Direction::East));
        let (wall, _) = boxes(&scene, "tiles/wall").expect("a wall");
        assert_eq!(centre(&wall[0]), Point2::new(2.5, 3.5));
        let side = wall[0].max().x - wall[0].min().x;
        assert!((side - 0.9).abs() < 1e-5, "a tile is 0.9 wide, not {side}");
        let (goal, _) = boxes(&scene, "tiles/goal").expect("a goal");
        assert_eq!(centre(&goal[0]), Point2::new(0.5, 0.5));
        assert_eq!(
            points(&scene, "agent").expect("the agent").0,
            [Point2::new(1.5, 2.5)]
        );
        assert_eq!(
            scene.bounds(),
            Some(Rect::new(Point2::new(0.0, 0.0), Point2::new(3.0, 4.0)))
        );
    }

    /// An agent off the grid is drawn where it is, not moved onto the grid,
    /// and a grid wider than `u16::MAX` cells is drawn at its full width.
    #[test]
    fn an_off_grid_agent_and_a_wide_grid_are_drawn_where_they_are() {
        let g = Grid::new(5, 5);
        let scene = grid_scene(&g, &AgentState::new(100, 100, Direction::East));
        assert_eq!(
            points(&scene, "agent").expect("the agent").0,
            [Point2::new(100.5, -95.5)]
        );
        let scene = grid_scene(&g, &AgentState::new(-3, -1, Direction::East));
        assert_eq!(
            points(&scene, "agent").expect("the agent").0,
            [Point2::new(-2.5, 5.5)]
        );

        let width = 70_000;
        let mut wide = Grid::new(width, 1);
        wide.set(69_999, 0, Entity::Wall);
        let scene = grid_scene(&wide, &AgentState::new(0, 0, Direction::East));
        let (wall, _) = boxes(&scene, "tiles/wall").expect("a wall");
        assert_eq!(centre(&wall[0]), Point2::new(69_999.5, 0.5));
        assert_eq!(
            scene.bounds().map(|b| b.max()),
            Some(Point2::new(70_000.0, 1.0))
        );
    }

    /// Coloured things are labelled with their colour; walls are not; what
    /// the agent carries is a labelled point at the agent, and only then.
    #[test]
    fn colours_are_labels_and_carrying_is_drawn() {
        let mut g = Grid::new(4, 1);
        g.set(0, 0, Entity::Wall);
        g.set(1, 0, Entity::Key(Color::Red));
        g.set(2, 0, Entity::Ball(Color::Green));
        g.set(3, 0, Entity::Box(Color::Purple));
        let mut agent = AgentState::new(1, 0, Direction::East);
        let scene = grid_scene(&g, &agent);
        assert_eq!(boxes(&scene, "tiles/key").expect("a key").1, ["red"]);
        assert_eq!(boxes(&scene, "tiles/ball").expect("a ball").1, ["green"]);
        assert_eq!(boxes(&scene, "tiles/box").expect("a box").1, ["purple"]);
        assert_eq!(
            boxes(&scene, "tiles/wall").expect("a wall").1,
            [] as [String; 0]
        );
        assert!(points(&scene, "agent/carrying").is_none());

        agent.carrying = Some(Entity::Key(Color::Yellow));
        let scene = grid_scene(&g, &agent);
        let (at, label) = points(&scene, "agent/carrying").expect("carrying");
        assert_eq!(at, [Point2::new(1.5, 0.5)]);
        assert_eq!(label, ["key yellow"]);
    }

    /// Empty cells are not drawn.
    #[test]
    fn empty_cells_are_not_drawn() {
        let g = Grid::new(4, 4);
        let scene = grid_scene(&g, &AgentState::new(0, 0, Direction::East));
        let names: Vec<&str> = scene.parts().map(|(n, _)| n).collect();
        assert_eq!(names, ["agent", "agent/heading"]);
    }
}
