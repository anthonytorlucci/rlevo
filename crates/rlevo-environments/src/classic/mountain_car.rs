//! MountainCar-v0 environment.
//!
//! A car starting near the bottom of a valley must reach the flag at the top
//! of the right hill. Direct acceleration is insufficient; the agent must learn
//! to swing left first to build enough momentum. The update rule matches the
//! Gymnasium `MountainCar-v0` reference implementation exactly. Reference:
//! Moore (1990) and Sutton & Barto §10.1.
//!
//! ## Physical model
//!
//! The car moves along a one-dimensional track whose height profile is the
//! sinusoidal hill `$y(x) = \sin(3x)$`, with the position `$x$` confined to
//! `$[x_{\min}, x_{\max}] = [-1.2,\, 0.6]$` (the position bounds
//! [`MountainCarConfig::pos_bounds`]). The valley floor sits near `$x = -\tfrac{\pi}{6}$`
//! and the goal flag is at `$x_\text{goal} = 0.5$`. The state is the 2-vector
//!
//! ```math
//! \mathbf{s} = \left(x,\; \frac{dx}{dt}\right),
//! ```
//!
//! the car's position and velocity. Each step the agent picks a discrete action
//! `$a \in \{0, 1, 2\}$` mapping to a directional force `$a - 1 \in \{-1, 0, +1\}$`.
//!
//! ## Equations of motion
//!
//! This is a discrete-time map (no sub-step integrator). Writing the velocity at
//! step `$t$` as `$v_t = \tfrac{dx}{dt}\big|_t$`, force magnitude `$F$`
//! ([`MountainCarConfig::force`]) and gravity coefficient `$g$`
//! ([`MountainCarConfig::gravity`]), each step updates velocity then position:
//!
//! ```math
//! \begin{aligned}
//! v_{t+1} &= \operatorname{clip}\!\Big( v_t + (a - 1)\,F - g\cos(3 x_t),\;
//!            -v_{\max},\; v_{\max} \Big), \\[4pt]
//! x_{t+1} &= \operatorname{clip}\!\big( x_t + v_{t+1},\; x_{\min},\; x_{\max} \big).
//! \end{aligned}
//! ```
//!
//! The `$-g\cos(3 x_t)$` term is the gravitational pull along the track: the hill
//! slope is `$\tfrac{dy}{dx} = 3\cos(3x)$`, and the restoring acceleration is
//! taken proportional to `$\cos(3x)$` (the factor of `$3$` absorbed into `$g$`).
//! The speed is capped at `$v_{\max} = 0.07$` ([`MountainCarConfig::max_speed`]).
//! The left wall at `$x_{\min}$` is fully inelastic: if the position update
//! clamps against it, the velocity is reset to `$0$`. These are evaluated each
//! step in `MountainCar::apply_physics`.
//!
//! ## Reward and termination
//!
//! An episode **terminates** when `$x \ge x_\text{goal}$` **and**
//! `$v \ge v_\text{goal}$` ([`MountainCarConfig::goal_velocity`], default `$0$`).
//! The reward is `$-1$` on **every** step, including the terminal one, so the
//! undiscounted return equals the negative number of steps taken — minimising
//! cost is equivalent to reaching the flag as fast as possible. The minimum
//! achievable return depends on the initial position.
//!
//! Termination ends the episode: a further [`Environment::step`] returns
//! [`EnvironmentError::StepAfterEpisodeEnd`] rather than continuing to simulate
//! a car that has already crossed the flag — call [`Environment::reset`] first.
//!
//! ## Step limit
//!
//! This environment has **no intrinsic episode limit**. The standard
//! Gymnasium cap of 200 steps should be added externally:
//!
//! ```no_run,ignore
//! use rlevo_environments::{classic::mountain_car::MountainCar, wrappers::TimeLimit};
//!
//! let env = TimeLimit::new(MountainCar::default(), 200);
//! ```
//!
//! ## Quick start
//!
//! ```rust
//! use rlevo_core::environment::Environment;
//! use rlevo_environments::classic::mountain_car::{MountainCar, MountainCarAction};
//!
//! let mut env = MountainCar::default();
//! let _snap = env.reset().unwrap();
//! let snap = env.step(MountainCarAction::Right).unwrap();
//! println!("{snap:?}");
//! ```
use std::fmt;

use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Uniform};
use rlevo_core::episode::EpisodeGuard;
use rlevo_core::{
    action::DiscreteAction,
    base::{Action, HostRow, Observation},
    bounds::Bounds,
    config::{self, ConfigError, Validate},
    environment::{Environment, EnvironmentError, Snapshot},
    reward::ScalarReward,
};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/// Configuration for [`MountainCar`].
///
/// All fields are public so they can be set with struct-update syntax.
/// Use `MountainCarConfig::default()` for Gymnasium-compatible defaults.
///
/// # Examples
///
/// ```
/// use rlevo_environments::classic::mountain_car::MountainCarConfig;
///
/// let cfg = MountainCarConfig { seed: 42, ..MountainCarConfig::default() };
/// assert_eq!(cfg.seed, 42);
/// assert!((cfg.gravity - 0.0025).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MountainCarConfig {
    /// Acceleration applied per step. Default: `0.001`.
    pub force: f32,
    /// Gravity pulling the car back (slope factor). Default: `0.0025`.
    pub gravity: f32,
    /// Inclusive position bounds `[min, max]` (m). Default: `[-1.2, 0.6]`.
    pub pos_bounds: Bounds,
    /// Maximum absolute velocity (m/s). Default: `0.07`.
    pub max_speed: f32,
    /// X position considered the goal. Default: `0.5`.
    pub goal_position: f32,
    /// Minimum velocity at goal for termination. Default: `0.0`.
    pub goal_velocity: f32,
    /// RNG seed; `reset()` re-seeds from this value. Default: `0`.
    pub seed: u64,
}

impl Default for MountainCarConfig {
    fn default() -> Self {
        Self {
            force: 0.001,
            gravity: 0.0025,
            pos_bounds: Bounds::new(-1.2, 0.6),
            max_speed: 0.07,
            goal_position: 0.5,
            goal_velocity: 0.0,
            seed: 0,
        }
    }
}

impl Validate for MountainCarConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "MountainCarConfig";
        config::in_range(
            C,
            "goal_position",
            f64::from(self.pos_bounds.lo()),
            f64::from(self.pos_bounds.hi()),
            f64::from(self.goal_position),
        )?;
        config::positive(C, "max_speed", f64::from(self.max_speed))?;
        config::positive(C, "force", f64::from(self.force))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// Internal state of the `MountainCar`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MountainCarState {
    /// Horizontal position (m).
    pub position: f32,
    /// Velocity (m/s).
    pub velocity: f32,
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

/// Observation returned by [`MountainCar`] at each step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MountainCarObservation {
    /// Horizontal position (m).
    pub position: f32,
    /// Velocity (m/s).
    pub velocity: f32,
}

impl MountainCarObservation {
    /// Flatten to a `[f32; 2]` array for tensor conversion.
    #[must_use]
    pub fn to_array(&self) -> [f32; 2] {
        [self.position, self.velocity]
    }
}

impl Observation for MountainCarObservation {
    const SHAPE: &'static [usize] = &[2];
}

// ---------------------------------------------------------------------------
// Action
// ---------------------------------------------------------------------------

/// Discrete action for [`MountainCar`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MountainCarAction {
    /// Accelerate left (index 0).
    Left,
    /// No acceleration (index 1).
    NoAccel,
    /// Accelerate right (index 2).
    Right,
}

impl Action for MountainCarAction {
    fn is_valid(&self) -> bool {
        true
    }
}

impl DiscreteAction for MountainCarAction {
    const ACTION_COUNT: usize = 3;

    /// Constructs an action from its integer index.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not `0` (Left), `1` (`NoAccel`), or `2` (Right).
    fn from_index(index: usize) -> Self {
        match index {
            0 => Self::Left,
            1 => Self::NoAccel,
            2 => Self::Right,
            _ => panic!("MountainCarAction index out of range: {index}"),
        }
    }

    fn to_index(&self) -> usize {
        match self {
            Self::Left => 0,
            Self::NoAccel => 1,
            Self::Right => 2,
        }
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// MountainCar-v0: escape the valley by building momentum.
///
/// Reaching the flag terminates the episode; a [`step`](Environment::step) taken
/// afterwards is rejected with [`EnvironmentError::StepAfterEpisodeEnd`] — see
/// the [`EpisodeGuard`] field.
#[derive(Debug)]
pub struct MountainCar {
    state: MountainCarState,
    config: MountainCarConfig,
    rng: StdRng,
    steps: usize,
    /// Rejects a `step()` taken after the car crested the hill. Without it the physics keep
    /// integrating past the flag: the car rolls on, `steps` keeps climbing, and every extra call
    /// emits another `$-1$` on a *`Running`* snapshot — inflating the episode's return past the
    /// true cost of solving it and resurrecting a finished episode.
    guard: EpisodeGuard,
}

impl MountainCar {
    /// Construct with an explicit config.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g. a
    /// `goal_position` outside `pos_bounds`, or non-positive `max_speed` /
    /// `force`).
    pub fn with_config(config: MountainCarConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let rng = StdRng::seed_from_u64(config.seed);
        Ok(Self {
            state: MountainCarState {
                position: -0.5,
                velocity: 0.0,
            },
            config,
            rng,
            steps: 0,
            guard: EpisodeGuard::new(),
        })
    }

    /// Re-seed the persistent RNG to `seed`, then [`reset`](Environment::reset).
    ///
    /// Ordinary [`reset`](Environment::reset) advances the persistent stream so
    /// successive episodes differ; use this when you need a *specific* episode
    /// to reproduce bit-for-bit (e.g. replaying a failure). Run-level
    /// reproducibility is already guaranteed by the construction seed.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`reset`](Environment::reset) (currently none).
    pub fn reset_with_seed(
        &mut self,
        seed: u64,
    ) -> Result<Snapshot<MountainCarObservation>, EnvironmentError> {
        self.rng = StdRng::seed_from_u64(seed);
        self.reset()
    }

    /// Current step count within the episode.
    #[must_use]
    pub fn steps(&self) -> usize {
        self.steps
    }

    fn sample_init_state(&mut self) -> MountainCarState {
        let pos = Uniform::new_inclusive(-0.6_f32, -0.4_f32)
            .unwrap()
            .sample(&mut self.rng);
        MountainCarState {
            position: pos,
            velocity: 0.0,
        }
    }

    fn apply_physics(
        state: MountainCarState,
        action: MountainCarAction,
        cfg: &MountainCarConfig,
    ) -> MountainCarState {
        let action_val = action.to_index() as f32 - 1.0; // -1, 0, or +1
        let mut vel =
            state.velocity + action_val * cfg.force - (3.0 * state.position).cos() * cfg.gravity;
        vel = vel.clamp(-cfg.max_speed, cfg.max_speed);
        let mut pos = state.position + vel;
        pos = cfg.pos_bounds.clamp(pos);
        // Inelastic left wall
        if pos <= cfg.pos_bounds.lo() {
            vel = 0.0;
        }
        MountainCarState {
            position: pos,
            velocity: vel,
        }
    }

    fn is_terminal(state: MountainCarState, cfg: &MountainCarConfig) -> bool {
        state.position >= cfg.goal_position && state.velocity >= cfg.goal_velocity
    }
}

impl fmt::Display for MountainCar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "MountainCar(step={}, pos={:.3}, vel={:.4})",
            self.steps, self.state.position, self.state.velocity
        )
    }
}

impl Default for MountainCar {
    fn default() -> Self {
        Self::with_config(MountainCarConfig::default()).expect("default config must validate")
    }
}

impl MountainCar {
    /// Projects the current state directly onto the 2-D `[position, velocity]`
    /// observation.
    fn observe(&self) -> MountainCarObservation {
        mountain_car_observation(self.state)
    }
}

/// Builds the 2-D `MountainCar` observation `[position, velocity]` from a state.
fn mountain_car_observation(state: MountainCarState) -> MountainCarObservation {
    MountainCarObservation {
        position: state.position,
        velocity: state.velocity,
    }
}

impl Environment for MountainCar {
    type ObservationType = MountainCarObservation;
    type ActionType = MountainCarAction;

    /// Resets the environment to a random initial state and returns the first snapshot.
    ///
    /// The initial position in `[-0.6, -0.4]` is drawn from the environment's
    /// persistent RNG. The stream **advances** across resets, so successive
    /// episodes see independent initial positions. For deterministic replay of
    /// a specific initial state, use [`MountainCar::reset_with_seed`].
    ///
    /// # Errors
    ///
    /// Currently infallible; always returns `Ok`.
    fn reset(&mut self) -> Result<Snapshot<MountainCarObservation>, EnvironmentError> {
        self.guard.reset();
        self.state = self.sample_init_state();
        self.steps = 0;
        Ok(Snapshot::running(self.observe(), ScalarReward(0.0)))
    }

    /// Advances the simulation by one time step and returns the resulting snapshot.
    ///
    /// Applies the discrete-action physics (velocity update → clamp → position
    /// update → left-wall inelastic collision), then checks whether the car has
    /// reached `goal_position` with at least `goal_velocity`. Reward is `-1.0`
    /// on every step, including the terminal step.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has
    /// already ended; call [`reset`](Environment::reset) first. The physics
    /// themselves are infallible.
    fn step(
        &mut self,
        action: MountainCarAction,
    ) -> Result<Snapshot<MountainCarObservation>, EnvironmentError> {
        // Guard first: before the physics update and before `steps` advances, so
        // a rejected call leaves position, velocity, step count and the RNG
        // stream exactly as the terminal step left them (ADR 0029).
        self.guard.check()?;

        self.state = Self::apply_physics(self.state, action, &self.config);
        self.steps += 1;

        // Single exit: both branches build exactly one snapshot, and the guard is
        // fed that snapshot's own status, so no branch can forget to record.
        let terminated = Self::is_terminal(self.state, &self.config);
        let obs = self.observe();
        let snap = if terminated {
            Snapshot::terminated(obs, ScalarReward(-1.0))
        } else {
            Snapshot::running(obs, ScalarReward(-1.0))
        };

        self.guard.record(snap.status);
        Ok(snap)
    }
}

// ---------------------------------------------------------------------------
// ASCII renderer
// ---------------------------------------------------------------------------

impl crate::render::AsciiRenderable for MountainCar {
    fn render_ascii(&self) -> String {
        let width = 40_usize;
        let span = self.config.pos_bounds.span();
        let frac = ((self.state.position - self.config.pos_bounds.lo()) / span).clamp(0.0, 1.0);
        let col = (frac * (width as f32 - 1.0)) as usize;
        let mut track = vec!['.'; width];
        track[col] = 'A';
        let track_str: String = track.iter().collect();
        format!(
            "[{track_str}]  pos={:.3}  vel={:.4}  step={}",
            self.state.position, self.state.velocity, self.steps
        )
    }

    fn render_styled(&self) -> crate::render::StyledFrame {
        let line = self.render_ascii();
        crate::render::StyledFrame {
            lines: vec![style_mountain_car_line(&line)],
        }
    }
}

/// Convert one `render_ascii` line into a styled line.
///
/// Splits the line into spans: brackets and track dots take [`WALL_FG`],
/// the agent glyph `A` takes [`AGENT_FG`] with [`AGENT_MODIFIER`], and the
/// trailing numeric annotations are emitted unstyled.
fn style_mountain_car_line(line: &str) -> crate::render::StyledLine {
    use crate::render::palette::{AGENT_FG, AGENT_MODIFIER, WALL_FG};
    use crate::render::{SpanStyle, StyledLine, StyledSpan};

    let wall_style = SpanStyle::default().fg(WALL_FG);
    let agent_style = SpanStyle::default()
        .fg(AGENT_FG)
        .with_modifier(AGENT_MODIFIER);

    let Some(close_idx) = line.find(']') else {
        return StyledLine::unstyled(line);
    };
    let track_segment = &line[..=close_idx];
    let suffix = &line[close_idx + 1..];

    let Some(agent_col) = track_segment.find('A') else {
        return StyledLine::unstyled(line);
    };

    let mut spans = Vec::with_capacity(4);
    spans.push(StyledSpan::new(
        track_segment[..agent_col].to_string(),
        wall_style,
    ));
    spans.push(StyledSpan::new("A", agent_style));
    spans.push(StyledSpan::new(
        track_segment[agent_col + 1..].to_string(),
        wall_style,
    ));
    if !suffix.is_empty() {
        spans.push(StyledSpan::raw(suffix.to_string()));
    }
    StyledLine::from_spans(spans)
}

// ---------------------------------------------------------------------------
// Host rows
// ---------------------------------------------------------------------------

impl HostRow for MountainCarObservation {
    fn write_host_row(&self, buf: &mut Vec<f32>) {
        buf.extend_from_slice(&self.to_array());
    }
}

impl rlevo_core::render::payload::Classic2DPayloadSource for MountainCar {
    fn classic2d_snapshot(&self) -> rlevo_core::render::payload::Classic2DSnapshot {
        use rlevo_core::render::payload::{
            Classic2DBody, Classic2DRole, Classic2DSnapshot, Point2,
        };
        // Terrain profile y = sin(3x), sampled across the track.
        const SAMPLES: usize = 48;
        let (lo, hi) = (self.config.pos_bounds.lo(), self.config.pos_bounds.hi());
        let terrain: Vec<Point2> = (0..=SAMPLES)
            .map(|i| {
                let x = lo + (hi - lo) * (i as f32 / SAMPLES as f32);
                Point2::new(x, (3.0 * x).sin())
            })
            .collect();
        let px = self.state.position;
        let py = (3.0 * px).sin();
        // Car as a small square sitting on the hill.
        let r = 0.04;
        let car = vec![
            Point2::new(px - r, py - r),
            Point2::new(px + r, py - r),
            Point2::new(px + r, py + r),
            Point2::new(px - r, py + r),
        ];
        Classic2DSnapshot {
            bodies: vec![
                Classic2DBody {
                    points: terrain,
                    role: Classic2DRole::Track,
                    closed: false,
                },
                Classic2DBody {
                    points: car,
                    role: Classic2DRole::Car,
                    closed: true,
                },
            ],
            bounds: (Point2::new(lo - 0.1, -1.1), Point2::new(hi + 0.1, 1.1)),
        }
    }
}

/// The drawing both mountain cars share, `+y` up: the hill `y = sin(3x)` as
/// the line strip `hill`, sampled across `[lo, hi]`; the car as a closed line
/// strip `car`, a box sitting on the hill and tilted to its slope; and the
/// goal as a short flagpole `goal` at `goal`.
pub(super) fn mountain_scene(
    lo: f32,
    hi: f32,
    position: f32,
    goal: f32,
) -> rlevo_core::render::Scene {
    use rlevo_core::render::{Point2, Rect, Scene};
    const SAMPLES: u16 = 48;
    const CAR_HALF_LENGTH: f32 = 0.06;
    const CAR_HEIGHT: f32 = 0.06;
    const FLAG_HEIGHT: f32 = 0.15;
    let hill = (0..=SAMPLES).map(|i| {
        let x = lo + (hi - lo) * f32::from(i) / f32::from(SAMPLES);
        Point2::new(x, (3.0 * x).sin())
    });
    // Tangent and normal of the hill under the car.
    let slope = (3.0 * (3.0 * position).cos()).atan();
    let (t, n) = ((slope.cos(), slope.sin()), (-slope.sin(), slope.cos()));
    let base = Point2::new(position, (3.0 * position).sin());
    let corner = |along: f32, up: f32| {
        Point2::new(
            base.x + t.0 * along + n.0 * up,
            base.y + t.1 * along + n.1 * up,
        )
    };
    let car = [
        corner(-CAR_HALF_LENGTH, 0.0),
        corner(CAR_HALF_LENGTH, 0.0),
        corner(CAR_HALF_LENGTH, CAR_HEIGHT),
        corner(-CAR_HALF_LENGTH, CAR_HEIGHT),
        corner(-CAR_HALF_LENGTH, 0.0),
    ];
    let foot = (3.0 * goal).sin();
    Scene::new()
        .with_line_strips("hill", [hill])
        .with_line_strips("car", [car])
        .with_line_strips(
            "goal",
            [[
                Point2::new(goal, foot),
                Point2::new(goal, foot + FLAG_HEIGHT),
            ]],
        )
        .with_bounds(Rect::new(
            Point2::new(lo - 0.1, -1.1),
            Point2::new(hi + 0.1, 1.2),
        ))
}

/// Draws the hill `y = sin(3x)` as `hill`, the car as `car`, a box on the
/// hill tilted to its slope, and the goal's flagpole as `goal`.
impl rlevo_core::render::SceneSource for MountainCar {
    fn scene(&self) -> rlevo_core::render::Scene {
        mountain_scene(
            self.config.pos_bounds.lo(),
            self.config.pos_bounds.hi(),
            self.state.position,
            self.config.goal_position,
        )
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    // Exact comparison is intentional throughout this test module: the values
    // are literals or seeds read back without arithmetic, or two identically
    // seeded runs that must agree bit-for-bit. A tolerance would let a real
    // regression pass. Reviewed as a class, not site-by-site.
    #![allow(clippy::float_cmp)]

    //! Unit tests for [`MountainCar`] covering observation shape, action
    //! indexing, reset bounds, left-wall physics, goal termination, reward
    //! value, and determinism.

    use super::*;
    use crate::episode::assert_rejects_post_terminal_step;
    use rlevo_core::environment::EpisodeStatus;

    fn default_env() -> MountainCar {
        MountainCar::with_config(MountainCarConfig::default()).expect("valid config")
    }

    /// Maximum steps the energy-pumping policy may take before the test calls it
    /// a regression. Bang-bang control crests the hill in ~120 steps from any
    /// initial position in `[-0.6, -0.4]`; the slack is generous so a legitimate
    /// physics tweak does not turn the test flaky, but bounded so a broken
    /// termination check fails loudly instead of hanging.
    const PUMP_STEP_CAP: usize = 1_000;

    /// Drives the car to the flag with the classic energy-pumping policy — push
    /// in the direction the car is already moving — and returns the terminal
    /// snapshot. This reaches the goal *legitimately*, through the real physics,
    /// rather than by writing `state` directly, so the guard is exercised on the
    /// same path an agent takes.
    fn drive_to_goal(env: &mut MountainCar) -> Snapshot<MountainCarObservation> {
        let mut snap = env.reset().expect("reset must succeed");
        for _ in 0..PUMP_STEP_CAP {
            // Velocity 0 (the reset state) pumps right: any direction works, the
            // hill returns the car with more energy either way.
            let action = if snap.observation.velocity < 0.0 {
                MountainCarAction::Left
            } else {
                MountainCarAction::Right
            };
            snap = env
                .step(action)
                .expect("step must succeed while the episode is running");
            if snap.status.is_done() {
                return snap;
            }
        }
        panic!("energy pumping must crest the hill within {PUMP_STEP_CAP} steps");
    }

    #[test]
    fn default_config_validates() {
        assert!(MountainCarConfig::default().validate().is_ok());
    }

    #[test]
    fn rejects_goal_outside_pos_bounds() {
        let bad = MountainCarConfig {
            goal_position: 5.0,
            ..Default::default()
        };
        let err = bad.validate().unwrap_err();
        assert_eq!(err.field, "goal_position");
        assert!(MountainCar::with_config(bad).is_err());
    }

    #[test]
    fn reset_initialises_correctly() {
        use rlevo_core::environment::EpisodeStatus;

        let mut env = default_env();
        let snap = env.reset().unwrap();
        assert_eq!(snap.status, EpisodeStatus::Running);
        let obs = snap.observation;
        assert!(
            obs.position >= -0.6 && obs.position <= -0.4,
            "position {}",
            obs.position
        );
        assert_eq!(obs.velocity, 0.0);
    }

    #[test]
    fn observation_shape() {
        assert_eq!(MountainCarObservation::SHAPE, &[2]);
    }

    #[test]
    fn action_count() {
        assert_eq!(MountainCarAction::ACTION_COUNT, 3);
        assert_eq!(MountainCarAction::from_index(0), MountainCarAction::Left);
        assert_eq!(MountainCarAction::from_index(2), MountainCarAction::Right);
    }

    #[test]
    fn left_wall_kills_velocity() {
        let cfg = MountainCarConfig::default();
        let state = MountainCarState {
            position: -1.19,
            velocity: -0.05,
        };
        let next = MountainCar::apply_physics(state, MountainCarAction::Left, &cfg);
        assert_eq!(next.position, cfg.pos_bounds.lo());
        assert_eq!(next.velocity, 0.0);
    }

    #[test]
    fn goal_terminates() {
        let mut env = default_env();
        env.reset().unwrap();
        env.state = MountainCarState {
            position: 0.55,
            velocity: 0.01,
        };
        let snap = env.step(MountainCarAction::Right).unwrap();
        assert!(snap.status.is_terminated());
    }

    #[test]
    fn reward_is_minus_one_per_step() {
        let mut env = default_env();
        env.reset().unwrap();
        let snap = env.step(MountainCarAction::NoAccel).unwrap();
        assert_eq!(snap.reward, ScalarReward(-1.0));
    }

    #[test]
    fn determinism() {
        let mut a = MountainCar::with_config(MountainCarConfig {
            seed: 7,
            ..Default::default()
        })
        .expect("valid config");
        let mut b = MountainCar::with_config(MountainCarConfig {
            seed: 7,
            ..Default::default()
        })
        .expect("valid config");
        a.reset().unwrap();
        b.reset().unwrap();
        for action in [
            MountainCarAction::Right,
            MountainCarAction::Left,
            MountainCarAction::NoAccel,
        ] {
            let sa = a.step(action).unwrap();
            let sb = b.step(action).unwrap();
            assert_eq!(sa.observation.to_array(), sb.observation.to_array());
        }
    }

    #[test]
    fn render_styled_matches_ascii() {
        use crate::render::AsciiRenderable;

        let mut env = default_env();
        env.reset().unwrap();
        let plain = env.render_ascii();
        let styled = env.render_styled();
        assert_eq!(styled.lines.len(), 1);
        assert_eq!(styled.plain_text(), plain);
    }

    #[test]
    fn render_styled_uses_palette_consts() {
        use crate::render::AsciiRenderable;
        use crate::render::palette::{AGENT_FG, AGENT_MODIFIER, WALL_FG};

        let mut env = default_env();
        env.reset().unwrap();
        let styled = env.render_styled();
        let line = &styled.lines[0];

        let agent_span = line
            .spans
            .iter()
            .find(|s| s.text == "A")
            .expect("agent glyph span present");
        assert_eq!(agent_span.style.fg, Some(AGENT_FG));
        assert!(agent_span.style.modifier.contains(AGENT_MODIFIER));

        let bracket_span = line
            .spans
            .iter()
            .find(|s| s.text.starts_with('['))
            .expect("track-opening span present");
        assert_eq!(bracket_span.style.fg, Some(WALL_FG));
    }

    #[test]
    fn render_ascii_within_width_budget() {
        use crate::render::AsciiRenderable;

        let mut env = default_env();
        env.reset().unwrap();
        for line in env.render_ascii().lines() {
            assert!(
                line.chars().count() <= 80,
                "line exceeds 80 cols: {line:?} ({} chars)",
                line.chars().count()
            );
        }
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets (reset draws the initial
        // position from U(-0.6, -0.4)), so back-to-back resets must sample
        // independent initial states.
        let mut env = default_env();
        let first = env.reset().unwrap().observation.to_array();
        let second = env.reset().unwrap().observation.to_array();
        assert_ne!(
            first, second,
            "successive resets must draw independent initial states"
        );
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env = default_env();
        let a = env.reset_with_seed(999).unwrap().observation.to_array();
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        let b = env.reset_with_seed(999).unwrap().observation.to_array();
        assert_eq!(
            a, b,
            "reset_with_seed must reproduce the same initial state"
        );
    }

    // ── post-terminal step guard (ADR 0044) ──────────────────────────────────

    #[test]
    /// Verifies `MountainCar` satisfies the shared post-terminal conformance check:
    /// once the car has crested the hill, a further legal `step()` fails with
    /// `StepAfterEpisodeEnd { status: Terminated }` instead of simulating on.
    fn test_mountain_car_rejects_post_terminal_step() {
        let mut env = default_env();
        assert_rejects_post_terminal_step(&mut env, drive_to_goal, MountainCarAction::Right);
    }

    #[test]
    /// Verifies a rejected post-terminal step is a true no-op: the physics do not advance, the step
    /// counter does not tick, and the guard stays closed. An unguarded `step()` would silently keep
    /// integrating past the flag and add another `$-1$` to the return.
    fn test_mountain_car_post_terminal_step_does_not_mutate_state() {
        let mut env = default_env();
        let terminal = drive_to_goal(&mut env);
        assert!(
            terminal.status.is_terminated(),
            "the flag must terminate the episode"
        );

        let state_before = env.state;
        let steps_before = env.steps();

        env.step(MountainCarAction::Left)
            .expect_err("a step after termination must return Err, not another -1 snapshot");

        assert_eq!(
            env.state, state_before,
            "a rejected step must not advance the physics"
        );
        assert_eq!(
            env.steps(),
            steps_before,
            "a rejected step must not tick the step counter"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Terminated,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    /// Verifies `reset()` re-opens a terminated environment, so an agent can run
    /// a second episode without rebuilding the environment.
    fn test_mountain_car_reset_reopens_terminated_episode() {
        let mut env = default_env();
        drive_to_goal(&mut env);
        assert!(
            env.step(MountainCarAction::Right).is_err(),
            "the episode has terminated; a step must be rejected before reset()"
        );

        env.reset().expect("reset must succeed after termination");
        let snap = env
            .step(MountainCarAction::Right)
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point2, Primitive, SceneSource};

    use super::{MountainCar, MountainCarConfig};

    fn strips(env: &MountainCar, name: &str) -> Vec<Vec<Point2>> {
        match env
            .scene()
            .parts()
            .find(|(n, _)| *n == name)
            .map(|(_, p)| p)
        {
            Some(Primitive::LineStrips { strips, .. }) => strips.clone(),
            other => panic!("{name}: {other:?}"),
        }
    }

    fn close(a: Point2, b: Point2) -> bool {
        (a.x - b.x).abs() < 1e-5 && (a.y - b.y).abs() < 1e-5
    }

    /// The hill is `sin(3x)`; the car sits on it at its position, tilted to
    /// the slope (its uphill corner higher); the goal stands at
    /// `goal_position`.
    #[test]
    fn the_car_sits_on_the_hill_and_the_goal_is_drawn() {
        let mut env = MountainCar::with_config(MountainCarConfig::default()).expect("valid");
        env.reset().expect("reset");
        for p in &strips(&env, "hill")[0] {
            assert!(close(*p, Point2::new(p.x, (3.0 * p.x).sin())));
        }
        env.state.position = -0.2; // the slope rises to the right here
        let car = &strips(&env, "car")[0];
        assert_eq!(car.len(), 5);
        assert_eq!(car[0], car[4], "closed");
        let base = Point2::new(
            f32::midpoint(car[0].x, car[1].x),
            f32::midpoint(car[0].y, car[1].y),
        );
        assert!(close(base, Point2::new(-0.2, (-0.6_f32).sin())), "{base:?}");
        assert!(car[1].y > car[0].y, "tilted up the slope: {car:?}");
        let goal = &strips(&env, "goal")[0];
        assert!(
            goal.iter()
                .all(|p| (p.x - env.config.goal_position).abs() < 1e-6)
        );
        assert!(goal[1].y > goal[0].y);
    }
}
