//! Santa Fe Trail artificial-ant environment — a dependency-free POMDP benchmark.
//!
//! The artificial ant (Koza 1992, pp. 147–155, following the toroidal-grid ant-trail paradigm of
//! Jefferson et al.'s 1991 "John Muir Trail") walks a `$32 \times 32$` **toroidal** grid carrying
//! food pellets laid out along the canonical *Santa Fe Trail*. The ant perceives a single bit — *is
//! there food in the cell directly ahead?* — and may [`Move`](SantaFeAntAction::Move) forward,
//! [`TurnLeft`](SantaFeAntAction::TurnLeft), or [`TurnRight`](SantaFeAntAction::TurnRight). The
//! episode lasts a fixed step budget (default 600); the goal is to eat all 89 pellets.
//!
//! # Why this is a POMDP (and why it needs memory)
//!
//! The one-bit percept is a massive cardinality reduction of the true state at
//! **constant tensor order** — an information-reducing projection exactly like
//! dropping the velocities from `CartPole`, *not* a modality change. Crucially,
//! perceptual aliasing makes the *optimal* policy provably require internal
//! memory: a memoryless reactive map `$\{0, 1\} \to \text{action}$` cannot cross the trail's
//! single, double, and L-shaped gaps, where the ant must step forward over an
//! empty cell to reach food beyond it. The percept is therefore not a Markov
//! state for the agent: it must stack observations or carry recurrent memory.
//!
//! Because the projection keeps the tensor order at 1, the environment is a
//! plain [`Environment`] and touches **no** new core trait.
//!
//! # Example
//!
//! ```rust
//! use rlevo_core::environment::{Environment, Snapshot};
//! use rlevo_environments::classic::{SantaFeAnt, SantaFeAntAction};
//!
//! let mut env: SantaFeAnt = SantaFeAnt::default();
//! let snap = <SantaFeAnt as Environment>::reset(&mut env).expect("reset");
//! assert!(!snap.status.is_done());
//!
//! // Eating the food directly ahead yields +1.0.
//! let snap = <SantaFeAnt as Environment>::step(&mut env, SantaFeAntAction::Move)
//!     .expect("valid action");
//! assert_eq!(f32::from(snap.reward), 1.0);
//! ```

use rlevo_core::action::DiscreteAction;
use rlevo_core::base::{Action, HostRow, Observation};
use rlevo_core::config::{self, ConfigError, Validate};
use rlevo_core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo_core::reward::ScalarReward;
use serde::{Deserialize, Serialize};

use crate::direction::Direction;
use rlevo_core::episode::EpisodeGuard;

/// Side length of the (square, toroidal) trail grid.
pub const GRID_SIZE: usize = 32;

/// Number of motor primitives the ant exposes ([`Move`](SantaFeAntAction::Move),
/// [`TurnLeft`](SantaFeAntAction::TurnLeft), [`TurnRight`](SantaFeAntAction::TurnRight)).
pub const ACTION_COUNT: usize = 3;

/// Total food pellets on the canonical Santa Fe Trail.
pub const TOTAL_PELLETS: u32 = 89;

/// Default per-episode step budget (Koza's 600-move limit).
pub const DEFAULT_MAX_STEPS: usize = 600;

// ---------------------------------------------------------------------------
// Action
// ---------------------------------------------------------------------------

/// The ant's three motor primitives. Each consumes exactly one time step.
///
/// Note the genetic-programming *control* nodes of the classic formulation —
/// `IF-FOOD-AHEAD`, `PROGN2`, `PROGN3` — are **policy** constructs, not
/// environment actions, and are intentionally absent here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SantaFeAntAction {
    /// Step forward one cell (toroidal), eating any food there.
    Move,
    /// Rotate `$90^\circ$` counter-clockwise in place (no translation).
    TurnLeft,
    /// Rotate `$90^\circ$` clockwise in place (no translation).
    TurnRight,
}

impl Action for SantaFeAntAction {
    fn is_valid(&self) -> bool {
        // Every variant is always a legal move.
        true
    }
}

impl DiscreteAction for SantaFeAntAction {
    const ACTION_COUNT: usize = ACTION_COUNT;

    /// Map a flat index to an action: `0 → Move`, `1 → TurnLeft`, `2 → TurnRight`.
    ///
    /// # Panics
    ///
    /// Panics if `index >= ACTION_COUNT` (i.e. `index >= 3`).
    fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Move,
            1 => Self::TurnLeft,
            2 => Self::TurnRight,
            other => panic!("SantaFeAntAction index {other} out of range [0, {ACTION_COUNT})"),
        }
    }

    fn to_index(&self) -> usize {
        match self {
            Self::Move => 0,
            Self::TurnLeft => 1,
            Self::TurnRight => 2,
        }
    }
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

/// The single food-ahead bit: `true` iff the cell directly ahead holds food.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SantaFeAntObservation {
    /// Whether the cell one step ahead (in the current heading) holds a pellet.
    pub food_ahead: bool,
}

impl Observation for SantaFeAntObservation {
    const SHAPE: &'static [usize] = &[1];
}

impl HostRow for SantaFeAntObservation {
    /// Encode the food-ahead bit as a single element (`1.0` / `0.0`).
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        let value: f32 = if self.food_ahead { 1.0 } else { 0.0 };
        buf.push(value);
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Full environment state: the remaining-food grid plus the ant's pose.
///
/// The `$32 \times 32$` `food` grid and the pose are **internal** — they are not part of the
/// observation, whose shape is `[1]` (the food-ahead bit). This is what keeps the env at order 1
/// while the true state is far larger, the defining feature of the POMDP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SantaFeAntState {
    /// Remaining pellets; `food[row][col] == true` means a pellet is present.
    food: [[bool; GRID_SIZE]; GRID_SIZE],
    /// Ant row (toroidal, `0..GRID_SIZE`), increasing downward (south).
    row: usize,
    /// Ant column (toroidal, `0..GRID_SIZE`), increasing rightward (east).
    col: usize,
    /// Heading the ant currently faces.
    heading: Direction,
    /// Pellets still on the grid (`== count(food)`).
    pellets_remaining: u32,
    /// Steps elapsed this episode.
    steps: u32,
}

impl SantaFeAntState {
    /// The `(row, col)` of the cell one step ahead, wrapping toroidally.
    fn cell_ahead(&self) -> (usize, usize) {
        let (dx, dy): (i32, i32) = self.heading.delta();
        let ahead_col: usize = wrap_step(self.col, dx);
        let ahead_row: usize = wrap_step(self.row, dy);
        (ahead_row, ahead_col)
    }

    /// The ant's `(row, col)` position.
    #[must_use]
    pub fn position(&self) -> (usize, usize) {
        (self.row, self.col)
    }

    /// The ant's current heading.
    #[must_use]
    pub fn heading(&self) -> Direction {
        self.heading
    }

    /// Pellets still remaining on the grid.
    #[must_use]
    pub fn pellets_remaining(&self) -> u32 {
        self.pellets_remaining
    }

    /// Steps elapsed in the current episode.
    #[must_use]
    pub fn steps(&self) -> u32 {
        self.steps
    }
}

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Construction parameters for [`SantaFeAnt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SantaFeAntConfig {
    /// Per-episode step budget; the episode truncates once it is reached.
    pub max_steps: usize,
    /// Retained for configuration compatibility; structured rendering is
    /// provided through [`SceneSource`](rlevo_core::render::SceneSource)
    /// regardless of this flag.
    pub render: bool,
}

impl Default for SantaFeAntConfig {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_MAX_STEPS,
            render: false,
        }
    }
}

impl Validate for SantaFeAntConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "SantaFeAntConfig";
        config::nonzero(C, "max_steps", self.max_steps)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// The Santa Fe Trail artificial-ant environment.
///
/// A deterministic [`Environment`] (no RNG in its dynamics): given the
/// same action sequence it reproduces the same trajectory, and
/// [`reset`](Environment::reset) always restores the identical start state.
///
/// # Example: a memoryless reflex policy plateaus below 89
///
/// The pedagogical payoff. The reflex map "if food ahead, move; else turn
/// right" has no memory, so it spins in place at the first gap it cannot see
/// across and eats only a handful of the 89 pellets before the step budget runs
/// out — a concrete demonstration of why the optimal policy needs memory:
///
/// ```rust
/// use rlevo_core::environment::{Environment, Snapshot};
/// use rlevo_environments::classic::{SantaFeAnt, SantaFeAntAction, SantaFeAntObservation};
///
/// let mut env: SantaFeAnt = SantaFeAnt::default();
/// let mut snap = <SantaFeAnt as Environment>::reset(&mut env).expect("reset");
///
/// let mut eaten: f32 = 0.0;
/// loop {
///     let obs: &SantaFeAntObservation = &snap.observation;
///     let action = if obs.food_ahead {
///         SantaFeAntAction::Move
///     } else {
///         SantaFeAntAction::TurnRight
///     };
///     snap = <SantaFeAnt as Environment>::step(&mut env, action).expect("step");
///     eaten += f32::from(snap.reward);
///     if snap.status.is_done() {
///         break;
///     }
/// }
/// assert!(eaten < 89.0, "a memoryless reflex cannot clear the trail (got {eaten})");
/// ```
///
/// # Episode lifecycle
///
/// Two routes end an episode: clearing the trail *terminates* it, exhausting
/// [`max_steps`](SantaFeAntConfig::max_steps) *truncates* it. After either, a
/// further [`step`](Environment::step) returns
/// [`EnvironmentError::StepAfterEpisodeEnd`] carrying the status that ended the
/// episode — call [`reset`](Environment::reset) first.
#[derive(Debug, Clone)]
pub struct SantaFeAnt {
    state: SantaFeAntState,
    config: SantaFeAntConfig,
    /// Rejects a `step()` taken after the episode ended. Without it the ant
    /// keeps walking past the end: a post-terminal `Move` advances `steps`
    /// beyond the budget and re-emits `Truncated` forever, and a post-truncation
    /// `Move` can still eat pellets — scoring reward for an episode that was
    /// already over. It also preserves the terminal/truncated distinction the
    /// error carries back, which callers use to decide whether to bootstrap.
    guard: EpisodeGuard,
}

impl SantaFeAnt {
    /// Build the env from an explicit [`SantaFeAntConfig`].
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`]
    /// (`max_steps == 0`).
    pub fn with_config(config: SantaFeAntConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self {
            state: Self::fresh_state(),
            config,
            guard: EpisodeGuard::new(),
        })
    }

    /// The pristine start state: the full Santa Fe Trail, ant at the `S` marker
    /// facing east, zero steps elapsed.
    fn fresh_state() -> SantaFeAntState {
        let (food, (row, col)): ([[bool; GRID_SIZE]; GRID_SIZE], (usize, usize)) = *ORIGINAL_TRAIL;
        let pellets: usize = food.iter().flatten().filter(|&&cell| cell).count();
        let pellets_remaining: u32 = u32::try_from(pellets).unwrap_or(u32::MAX);
        SantaFeAntState {
            food,
            row,
            col,
            heading: Direction::East,
            pellets_remaining,
            steps: 0,
        }
    }

    /// Borrow the current state (pose, remaining food, step count).
    #[must_use]
    pub fn state(&self) -> &SantaFeAntState {
        &self.state
    }

    /// Borrow the configuration.
    #[must_use]
    pub fn config(&self) -> &SantaFeAntConfig {
        &self.config
    }
}

impl Default for SantaFeAnt {
    fn default() -> Self {
        Self::with_config(SantaFeAntConfig {
            render: false,
            ..SantaFeAntConfig::default()
        })
        .expect("default config must validate")
    }
}

impl SantaFeAnt {
    /// Emits the one-bit food-ahead percept for the cell in front of the ant in
    /// the current state, a pure function of that state.
    fn observe(&self) -> SantaFeAntObservation {
        santa_fe_ant_observation(&self.state)
    }
}

/// Builds the one-bit food-ahead observation from a state, reading the cell one
/// step ahead of the ant's current pose (toroidally wrapped).
fn santa_fe_ant_observation(state: &SantaFeAntState) -> SantaFeAntObservation {
    let (ahead_row, ahead_col): (usize, usize) = state.cell_ahead();
    SantaFeAntObservation {
        food_ahead: state.food[ahead_row][ahead_col],
    }
}

impl Environment for SantaFeAnt {
    type ObservationType = SantaFeAntObservation;
    type ActionType = SantaFeAntAction;

    /// Restores the pristine trail, pose, and step counter, and re-opens the
    /// [`EpisodeGuard`] for a new episode.
    ///
    /// # Errors
    ///
    /// Currently infallible; always returns `Ok`.
    fn reset(&mut self) -> Result<Snapshot<SantaFeAntObservation>, EnvironmentError> {
        self.guard.reset();
        self.state = Self::fresh_state();
        Ok(Snapshot::running(self.observe(), ScalarReward::new(0.0)))
    }

    /// Applies one motor primitive and returns the resulting snapshot.
    ///
    /// The episode terminates once the last pellet is eaten and truncates once
    /// the step budget is exhausted.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already terminated or truncated.
    fn step(
        &mut self,
        action: Self::ActionType,
    ) -> Result<Snapshot<SantaFeAntObservation>, EnvironmentError> {
        // Guard first: before the heading/pose mutation and the step counter, so
        // a rejected call leaves the ant exactly where the terminal snapshot left
        // it. The dynamics draw no randomness, but the ordering rule is the same
        // one ADR 0029 imposes on the seeded environments.
        self.guard.check()?;

        let reward: ScalarReward = match action {
            SantaFeAntAction::TurnLeft => {
                self.state.heading = self.state.heading.left();
                ScalarReward::new(0.0)
            }
            SantaFeAntAction::TurnRight => {
                self.state.heading = self.state.heading.right();
                ScalarReward::new(0.0)
            }
            SantaFeAntAction::Move => {
                let (new_row, new_col): (usize, usize) = self.state.cell_ahead();
                self.state.row = new_row;
                self.state.col = new_col;
                if self.state.food[new_row][new_col] {
                    self.state.food[new_row][new_col] = false;
                    self.state.pellets_remaining -= 1;
                    ScalarReward::new(1.0)
                } else {
                    ScalarReward::new(0.0)
                }
            }
        };
        self.state.steps += 1;

        let obs: SantaFeAntObservation = self.observe();
        let limit: u32 = u32::try_from(self.config.max_steps).unwrap_or(u32::MAX);
        // Single exit: all three routes build exactly one snapshot, and the guard
        // is fed that snapshot's own status, so no branch can forget to record —
        // and the guard cannot disagree with what the caller was handed.
        let snapshot: Snapshot<SantaFeAntObservation> = if self.state.pellets_remaining == 0 {
            // Goal reached — the whole trail is cleared.
            Snapshot::terminated(obs, reward)
        } else if self.state.steps >= limit {
            // Time-limit reached — truncation, not a true terminal state.
            Snapshot::truncated(obs, reward)
        } else {
            Snapshot::running(obs, reward)
        };

        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

// ---------------------------------------------------------------------------
// Trail literal + parsing
// ---------------------------------------------------------------------------

/// One toroidal step of `pos` (in `0..GRID_SIZE`) along one axis.
///
/// `delta` is the per-axis component from [`Direction::delta`], one of
/// `-1`, `0`, or `+1`. Computing the wrap with modular `usize` arithmetic avoids
/// sign-changing casts.
const fn wrap_step(pos: usize, delta: i32) -> usize {
    match delta {
        1 => (pos + 1) % GRID_SIZE,
        -1 => (pos + GRID_SIZE - 1) % GRID_SIZE,
        _ => pos,
    }
}

/// The canonical Santa Fe Trail: 89 pellets on a `$32 \times 32$` grid.
///
/// Transcribed from DEAP `examples/gp/ant/santafe_trail.txt` (`#` = food,
/// `.` = empty, `S` = start, ant facing east), audited against Koza 1992
/// Fig. 7.1.
///
/// **Defect note (row 24).** The DEAP source file is malformed on this row: it is 33 columns wide
/// with a stray space byte (`0x20`) at column 6 (`...##.·.#####....#...`). The canonical Koza 1992
/// Fig. 7.1 grid has no such cell; the space is dropped here, yielding the correct 32-column
/// `...##..#####....#...............`. This preserves the 89-pellet count and a true
/// `$32 \times 32$` grid; the invariant tests below lock it in.
const SANTA_FE_TRAIL: &str = "\
S###............................
...#............................
...#.....................###....
...#....................#....#..
...#....................#....#..
...####.#####........##.........
............#................#..
............#.......#...........
............#.......#........#..
............#.......#...........
....................#...........
............#................#..
............#...................
............#.......#.....###...
............#.......#..#........
.................#..............
................................
............#...........#.......
............#...#..........#....
............#...#...............
............#...#...............
............#...#.........#.....
............#..........#........
............#...................
...##..#####....#...............
.#..............#...............
.#..............#...............
.#......#######.................
.#.....#........................
.......#........................
..####..........................
................................";

/// A parsed trail: where food is, by row then column, and the start cell.
type Trail = ([[bool; GRID_SIZE]; GRID_SIZE], (usize, usize));

/// [`SANTA_FE_TRAIL`] parsed once: where food starts, and the start cell.
/// The renderers read it to tell an eaten cell from one that never held food.
static ORIGINAL_TRAIL: std::sync::LazyLock<Trail> =
    std::sync::LazyLock::new(|| parse_trail(SANTA_FE_TRAIL));

/// Parse the ASCII trail into a food grid plus the derived `S` start position.
///
/// The `S` cell is treated as empty (no phantom pellet at the start). The start
/// pose is the single source of truth for where the ant begins — never assume
/// `(0, 0)`; it is read from the marker.
///
/// # Panics
///
/// Panics if the literal is not exactly `GRID_SIZE` rows of `GRID_SIZE` columns,
/// contains a character other than `#`/`.`/`S`, or does not contain exactly one
/// `S` marker. These are compile-fixed invariants of [`SANTA_FE_TRAIL`].
fn parse_trail(ascii: &str) -> ([[bool; GRID_SIZE]; GRID_SIZE], (usize, usize)) {
    let mut food: [[bool; GRID_SIZE]; GRID_SIZE] = [[false; GRID_SIZE]; GRID_SIZE];
    let mut start: Option<(usize, usize)> = None;

    let lines: Vec<&str> = ascii.lines().collect();
    assert!(
        lines.len() == GRID_SIZE,
        "trail must have {GRID_SIZE} rows, got {}",
        lines.len()
    );
    for (row, line) in lines.iter().enumerate() {
        assert!(
            line.len() == GRID_SIZE,
            "row {row} must have {GRID_SIZE} columns, got {}",
            line.len()
        );
        for (col, ch) in line.chars().enumerate() {
            match ch {
                '#' => food[row][col] = true,
                'S' => {
                    assert!(
                        start.is_none(),
                        "trail must contain exactly one start marker"
                    );
                    start = Some((row, col));
                }
                '.' => {}
                other => panic!("unexpected trail character {other:?} at ({row}, {col})"),
            }
        }
    }

    let start: (usize, usize) = start.expect("trail must contain a start marker 'S'");
    (food, start)
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// Draws the trail and the ant, `+y` up, one unit per cell, row 0 at the
/// top: `food` for the pellets still there, `eaten` for the cells that held
/// one, and the ant as every grid environment draws its agent.
impl rlevo_core::render::SceneSource for SantaFeAnt {
    fn scene(&self) -> rlevo_core::render::Scene {
        use crate::grids::core::render::{cell_centre, with_agent};
        use rlevo_core::render::{Point2, Rect, Scene};

        let cell = |row: usize, col: usize| {
            cell_centre(
                GRID_SIZE,
                i32::try_from(col).unwrap_or(i32::MAX),
                i32::try_from(row).unwrap_or(i32::MAX),
            )
        };
        let (mut food, mut eaten) = (Vec::new(), Vec::new());
        for (row, (live_row, original_row)) in self
            .state
            .food
            .iter()
            .zip(ORIGINAL_TRAIL.0.iter())
            .enumerate()
        {
            for (col, (live, original)) in live_row.iter().zip(original_row).enumerate() {
                if *live {
                    food.push(cell(row, col));
                } else if *original {
                    eaten.push(cell(row, col));
                }
            }
        }
        let (row, col) = self.state.position();
        let side = f32::from(u8::try_from(GRID_SIZE).unwrap_or(u8::MAX));
        with_agent(
            Scene::new()
                .with_points("food", food)
                .with_points("eaten", eaten),
            GRID_SIZE,
            i32::try_from(col).unwrap_or(i32::MAX),
            i32::try_from(row).unwrap_or(i32::MAX),
            self.state.heading,
        )
        .with_bounds(Rect::new(Point2::new(0.0, 0.0), Point2::new(side, side)))
    }
}

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::environment::EpisodeStatus;

    #[test]
    fn default_config_validates() {
        assert!(SantaFeAntConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_zero_max_steps() {
        let bad = SantaFeAntConfig {
            max_steps: 0,
            render: false,
        };
        assert!(SantaFeAnt::with_config(bad).is_err());
    }

    fn env() -> SantaFeAnt {
        SantaFeAnt::default()
    }

    // -- Trail literal invariants ------------------------------------------

    #[test]
    fn trail_has_exactly_89_pellets_on_32x32() {
        let (food, _start): ([[bool; GRID_SIZE]; GRID_SIZE], (usize, usize)) =
            parse_trail(SANTA_FE_TRAIL);
        // `parse_trail` itself asserts the `$32 \times 32$` shape (it would panic above otherwise),
        // so reaching here already proves the grid dimensions.
        let count: usize = food.iter().flatten().filter(|&&c| c).count();
        assert_eq!(count, 89);
    }

    #[test]
    fn start_is_derived_at_origin_and_empty() {
        let (food, start): ([[bool; GRID_SIZE]; GRID_SIZE], (usize, usize)) =
            parse_trail(SANTA_FE_TRAIL);
        // Verified against DEAP examples/gp/ant/santafe_trail.txt.
        assert_eq!(start, (0, 0));
        let (row, col): (usize, usize) = start;
        assert!(!food[row][col], "start cell must hold no pellet");
    }

    #[test]
    fn known_gap_cells_are_empty_with_food_neighbours() {
        let (food, _start): ([[bool; GRID_SIZE]; GRID_SIZE], (usize, usize)) =
            parse_trail(SANTA_FE_TRAIL);
        // Row 0: the `###` pellets immediately right of the start.
        assert!(food[0][1] && food[0][2] && food[0][3]);
        // Row 5 single horizontal gap: `...####.#####` — col 7 empty between food.
        assert!(!food[5][7] && food[5][6] && food[5][8]);
        // Row 24 (the corrected DEAP-defect row): cols 5,6 empty, 4 and 7 food.
        assert!(!food[24][5] && !food[24][6]);
        assert!(food[24][4] && food[24][7]);
    }

    // -- Dynamics ----------------------------------------------------------

    #[test]
    fn turns_rotate_without_translation_and_cost_a_step() {
        let mut e = env();
        let start_pos: (usize, usize) = e.state().position();
        assert_eq!(e.state().heading(), Direction::East);

        let _ =
            <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight).expect("step");
        assert_eq!(e.state().heading(), Direction::South);
        assert_eq!(e.state().position(), start_pos);
        assert_eq!(e.state().steps(), 1);

        let _ =
            <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnLeft).expect("step");
        assert_eq!(e.state().heading(), Direction::East);
        assert_eq!(e.state().position(), start_pos);
        assert_eq!(e.state().steps(), 2);
    }

    #[test]
    fn move_eats_food_emits_reward_and_decrements() {
        let mut e = env();
        let before: u32 = e.state().pellets_remaining();
        // Facing east from (0,0); (0,1) holds a pellet.
        let snap = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move).expect("step");
        assert_eq!(f32::from(snap.reward), 1.0);
        assert_eq!(e.state().position(), (0, 1));
        assert_eq!(e.state().pellets_remaining(), before - 1);
    }

    #[test]
    fn re_entering_an_eaten_cell_yields_no_reward() {
        let mut e = env();
        // Eat (0,1) then (0,2) moving east.
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move);
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move);
        let pellets: u32 = e.state().pellets_remaining();
        // Turn around (`$180^\circ$`) and step back onto the now-eaten (0,1).
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnLeft);
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnLeft);
        let snap = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move).expect("step");
        assert_eq!(e.state().position(), (0, 1));
        assert_eq!(f32::from(snap.reward), 0.0);
        assert_eq!(e.state().pellets_remaining(), pellets);
    }

    #[test]
    fn move_into_empty_cell_yields_zero_reward() {
        let mut e = env();
        // Turn to face north; (31,0) wraps and is empty (row 31 is all dots).
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnLeft);
        assert_eq!(e.state().heading(), Direction::North);
        let snap = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move).expect("step");
        assert_eq!(e.state().position(), (GRID_SIZE - 1, 0));
        assert_eq!(f32::from(snap.reward), 0.0);
    }

    // -- Toroidal wrap on both axes ---------------------------------------

    #[test]
    fn move_wraps_west_edge_to_east_edge() {
        let mut e = env();
        // Face west; from (0,0) a forward move wraps the column to GRID_SIZE-1.
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight);
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight);
        assert_eq!(e.state().heading(), Direction::West);
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move).expect("step");
        assert_eq!(e.state().position(), (0, GRID_SIZE - 1));
        assert_eq!(e.state().heading(), Direction::West);
    }

    #[test]
    fn move_wraps_north_edge_to_south_edge() {
        let mut e = env();
        // Face north; from row 0 a forward move wraps the row to GRID_SIZE-1.
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnLeft);
        assert_eq!(e.state().heading(), Direction::North);
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move).expect("step");
        assert_eq!(e.state().position(), (GRID_SIZE - 1, 0));
    }

    // -- Observation under wrap, all four headings -------------------------

    #[test]
    fn observation_matches_cell_ahead_for_all_headings() {
        // From (0,0): east → (0,1) food; south → (1,0) empty;
        // west → (0,31) empty (wrap); north → (31,0) empty (wrap).
        let mut e = env();
        assert!(
            <SantaFeAnt as Environment>::reset(&mut e)
                .expect("reset")
                .observation
                .food_ahead
        ); // east, (0,1) is food

        let mut e = env();
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight);
        assert!(!e.observe().food_ahead); // south, (1,0) empty

        let mut e = env();
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight);
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight);
        assert!(!e.observe().food_ahead); // west, (0,31) empty

        let mut e = env();
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnLeft);
        assert!(!e.observe().food_ahead); // north, (31,0) empty
    }

    // -- Termination -------------------------------------------------------

    #[test]
    fn episode_truncates_at_max_steps() {
        let mut e = SantaFeAnt::with_config(SantaFeAntConfig {
            max_steps: 5,
            render: false,
        })
        .expect("valid config");
        let mut snap = <SantaFeAnt as Environment>::reset(&mut e).expect("reset");
        // Spin in place so no early termination from clearing the trail.
        for _ in 0..5 {
            assert!(!snap.status.is_done());
            snap = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight)
                .expect("step");
        }
        assert!(snap.status.is_truncated());
        assert!(snap.status.is_done());
        assert_eq!(e.state().steps(), 5);
    }

    #[test]
    fn episode_terminates_when_last_pellet_eaten() {
        let mut e = env();
        // White-box (same-module access): clear the trail to a single pellet
        // directly ahead of the ant — east of (0,0) is (0,1) — so the next
        // Move drives `pellets_remaining` to zero.
        e.state.food = [[false; GRID_SIZE]; GRID_SIZE];
        e.state.food[0][1] = true;
        e.state.pellets_remaining = 1;
        let snap = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move).expect("step");
        assert_eq!(f32::from(snap.reward), 1.0);
        assert_eq!(e.state().pellets_remaining(), 0);
        assert!(snap.status.is_terminated());
        assert!(snap.status.is_done());
    }

    // -- Post-terminal step guard (ADR 0044) --------------------------------

    /// Clears the trail down to the single pellet directly ahead of the ant and
    /// eats it, so the returned snapshot is `Terminated` (white-box: same module).
    fn drive_to_last_pellet(e: &mut SantaFeAnt) -> Snapshot<SantaFeAntObservation> {
        let _ = <SantaFeAnt as Environment>::reset(e).expect("reset");
        e.state.food = [[false; GRID_SIZE]; GRID_SIZE];
        e.state.food[0][1] = true;
        e.state.pellets_remaining = 1;
        <SantaFeAnt as Environment>::step(e, SantaFeAntAction::Move).expect("step")
    }

    /// Spins in place until the step budget truncates the episode, so the
    /// returned snapshot is `Truncated` (turning never eats, so the trail
    /// cannot clear first).
    fn drive_to_truncation(e: &mut SantaFeAnt) -> Snapshot<SantaFeAntObservation> {
        let mut snap = <SantaFeAnt as Environment>::reset(e).expect("reset");
        while !snap.status.is_done() {
            snap = <SantaFeAnt as Environment>::step(e, SantaFeAntAction::TurnRight)
                .expect("step must succeed until the budget runs out");
        }
        snap
    }

    #[test]
    /// Verifies `SantaFeAnt` satisfies the shared post-terminal conformance check on
    /// its *terminating* route: once the trail is cleared, a further legal `step()`
    /// fails with `StepAfterEpisodeEnd { status: Terminated }`.
    fn test_santa_fe_ant_rejects_post_terminal_step() {
        let mut e = env();
        assert_rejects_post_terminal_step(&mut e, drive_to_last_pellet, SantaFeAntAction::Move);
    }

    #[test]
    /// Verifies the *truncating* route is guarded too, and — the part that matters —
    /// that the error carries `Truncated`, not `Terminated`. A caller bootstraps the
    /// value of the final observation on truncation but not on termination, so
    /// collapsing the two would silently corrupt its returns.
    fn test_santa_fe_ant_rejects_post_truncation_step() {
        let mut e = SantaFeAnt::with_config(SantaFeAntConfig {
            max_steps: 5,
            render: false,
        })
        .expect("valid config");
        assert_rejects_post_terminal_step(&mut e, drive_to_truncation, SantaFeAntAction::Move);
    }

    #[test]
    /// Verifies a rejected post-truncation `Move` mutates nothing: the pose, the step
    /// counter, and the pellet count must all match the terminal snapshot's state.
    /// Without the guard the ant would keep walking (and eating) past the budget.
    fn test_santa_fe_ant_rejected_step_does_not_mutate_state() {
        let mut e = SantaFeAnt::with_config(SantaFeAntConfig {
            max_steps: 5,
            render: false,
        })
        .expect("valid config");
        let terminal = drive_to_truncation(&mut e);
        assert!(terminal.status.is_truncated());
        let frozen: SantaFeAntState = e.state().clone();

        let err = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move)
            .expect_err("a step after truncation must return Err, not a fresh snapshot");
        assert!(matches!(
            err,
            EnvironmentError::StepAfterEpisodeEnd {
                status: EpisodeStatus::Truncated
            }
        ));
        assert_eq!(
            e.state(),
            &frozen,
            "a rejected step must not move the ant, eat a pellet, or advance the step counter"
        );
    }

    #[test]
    /// Verifies `reset()` re-opens an ended episode: the next `step()` succeeds and the
    /// trail is pristine again.
    fn test_santa_fe_ant_reset_reopens_ended_episode() {
        let mut e = env();
        drive_to_last_pellet(&mut e);
        assert!(
            <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move).is_err(),
            "the episode has terminated; a step must be rejected before reset()"
        );

        <SantaFeAnt as Environment>::reset(&mut e).expect("reset must succeed");
        let snap = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move)
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    // -- Host rows ---------------------------------------------------------

    #[test]
    fn observation_row_encodes_food_ahead_as_one_or_zero() {
        for (food_ahead, expected) in [(false, 0.0_f32), (true, 1.0)] {
            let mut row = Vec::new();
            SantaFeAntObservation { food_ahead }.write_host_row(&mut row);
            assert_eq!(row, vec![expected], "food_ahead = {food_ahead}");
        }
    }

    #[test]
    fn action_discrete_index_round_trips() {
        for index in 0..ACTION_COUNT {
            let action = SantaFeAntAction::from_index(index);
            assert_eq!(action.to_index(), index);
        }
        assert_eq!(SantaFeAntAction::ACTION_COUNT, 3);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn action_from_index_panics_out_of_range() {
        let _ = SantaFeAntAction::from_index(ACTION_COUNT);
    }

    // -- Determinism -------------------------------------------------------

    #[test]
    fn reset_reproduces_identical_start_state() {
        let mut e = env();
        let s0: SantaFeAntState = e.state().clone();
        // Perturb, then reset.
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::Move);
        let _ = <SantaFeAnt as Environment>::step(&mut e, SantaFeAntAction::TurnRight);
        let _ = <SantaFeAnt as Environment>::reset(&mut e).expect("reset");
        assert_eq!(e.state(), &s0);
    }

    #[test]
    fn same_action_sequence_is_deterministic() {
        let actions = [
            SantaFeAntAction::Move,
            SantaFeAntAction::TurnRight,
            SantaFeAntAction::Move,
            SantaFeAntAction::TurnLeft,
        ];
        let run = || {
            let mut e = env();
            let _ = <SantaFeAnt as Environment>::reset(&mut e).expect("reset");
            for &a in &actions {
                let _ = <SantaFeAnt as Environment>::step(&mut e, a).expect("step");
            }
            e.state().clone()
        };
        assert_eq!(run(), run());
    }
}

#[cfg(test)]
mod scene_tests {
    // Cell centres are integers plus 0.5: exact.
    #![allow(clippy::float_cmp)]

    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point2, Primitive, SceneSource};

    use super::{SantaFeAnt, SantaFeAntAction};

    fn points(env: &SantaFeAnt, name: &str) -> Vec<Point2> {
        match env
            .scene()
            .parts()
            .find(|(n, _)| *n == name)
            .map(|(_, p)| p)
        {
            Some(Primitive::Points { positions, .. }) => positions.clone(),
            other => panic!("{name}: {other:?}"),
        }
    }

    /// The trail's 89 pellets are drawn as food at the start. Three moves
    /// east along row 0, which holds food in columns 1 to 3, turn those three
    /// cells into eaten ones, drawn on the top row, and the ant is drawn at
    /// column 3.
    #[test]
    fn eaten_cells_are_drawn_apart_from_food() {
        let mut env = SantaFeAnt::default();
        env.reset().expect("reset");
        assert_eq!(points(&env, "food").len(), 89);
        assert_eq!(points(&env, "eaten"), Vec::<Point2>::new());
        for _ in 0..3 {
            env.step(SantaFeAntAction::Move).expect("step");
        }
        assert_eq!(points(&env, "food").len(), 86);
        assert_eq!(
            points(&env, "eaten"),
            [
                Point2::new(1.5, 31.5),
                Point2::new(2.5, 31.5),
                Point2::new(3.5, 31.5)
            ]
        );
        assert_eq!(points(&env, "agent"), [Point2::new(3.5, 31.5)]);
    }
}
