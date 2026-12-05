//! A day of heating control, written the way a third party would write an
//! environment: from the contract crate's documentation and nothing else.
//!
//! One episode is 24 hourly steps. The boiler is on or off; the room loses
//! heat to the outside in proportion to the temperature difference (Newton
//! cooling); the reward is the distance from the target, with a charge for
//! running the boiler.
//!
//! This file names nothing outside `rlevo::core`. The `consumer-core` probe
//! builds a copy of it against `rlevo-core` alone, so every path here is
//! written in full as `rlevo::core::...`.

use rlevo::core::base::{Action, Observation};
use rlevo::core::environment::{Environment, EnvironmentError, Snapshot};
use rlevo::core::episode::EpisodeGuard;
use rlevo::core::render::{Point2, Rect, Scene, SceneSource};
use rlevo::core::reward::ScalarReward;

/// The name this environment is registered under.
pub const ENV_ID: &str = "thermostat";

/// Steps in one episode: the hours of a day.
pub const HORIZON: usize = 24;

/// The temperature the room should hold, in degrees Celsius.
pub const TARGET_C: f32 = 21.0;

/// Degrees gained in an hour with the boiler on.
const HEAT_PER_HOUR: f32 = 3.0;

/// Fraction of the indoor-outdoor difference lost in an hour.
const LOSS_RATE: f32 = 0.25;

/// Reward charged for an hour with the boiler on.
const BOILER_COST: f32 = 0.4;

/// What the controller sees: both temperatures, in degrees Celsius.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomObs {
    pub indoor_c: f32,
    pub outdoor_c: f32,
}

impl Observation for RoomObs {
    const SHAPE: &'static [usize] = &[2];
}

/// The environment's own state: the indoor temperature and the hour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoomState {
    pub indoor_c: f32,
    pub hour: usize,
}

/// The boiler switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boiler {
    Off,
    On,
}

impl Action for Boiler {
    fn is_valid(&self) -> bool {
        true
    }
}

/// The room, its weather and the episode guard.
#[derive(Debug)]
pub struct Thermostat {
    outdoor_c: f32,
    state: RoomState,
    guard: EpisodeGuard,
}

impl Thermostat {
    /// A room whose outdoor temperature is fixed by `seed`, between 2 and 12
    /// degrees, for the life of the environment.
    pub fn with_seed(seed: u64) -> Self {
        let outdoor_c = 2.0 + (seed % 11) as f32;
        Self {
            outdoor_c,
            state: RoomState {
                indoor_c: outdoor_c,
                hour: 0,
            },
            guard: EpisodeGuard::new(),
        }
    }

    /// The state as it stands, for a caller that wants to check it.
    pub fn state(&self) -> RoomState {
        self.state
    }

    fn observe(&self) -> RoomObs {
        RoomObs {
            indoor_c: self.state.indoor_c,
            outdoor_c: self.outdoor_c,
        }
    }
}

impl Environment for Thermostat {
    type ObservationType = RoomObs;
    type ActionType = Boiler;

    fn reset(&mut self) -> Result<Snapshot<RoomObs>, EnvironmentError> {
        self.state = RoomState {
            indoor_c: self.outdoor_c,
            hour: 0,
        };
        self.guard.reset();
        Ok(Snapshot::running(self.observe(), ScalarReward::new(0.0)))
    }

    fn step(&mut self, action: Boiler) -> Result<Snapshot<RoomObs>, EnvironmentError> {
        // A step after the episode ended is an error and changes nothing.
        self.guard.check()?;

        let heat = match action {
            Boiler::On => HEAT_PER_HOUR,
            Boiler::Off => 0.0,
        };
        let loss = LOSS_RATE * (self.state.indoor_c - self.outdoor_c);
        self.state.indoor_c += heat - loss;
        self.state.hour += 1;

        let cost = match action {
            Boiler::On => BOILER_COST,
            Boiler::Off => 0.0,
        };
        let reward = ScalarReward::new(-(self.state.indoor_c - TARGET_C).abs() - cost);

        // The horizon is the task's own, so the episode terminates; it is
        // never truncated.
        let snapshot = if self.state.hour >= HORIZON {
            Snapshot::terminated(self.observe(), reward)
        } else {
            Snapshot::running(self.observe(), reward)
        };
        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

impl SceneSource for Thermostat {
    fn scene(&self) -> Scene {
        let indoor_top = self.state.indoor_c.clamp(0.0, 30.0);
        let outdoor_top = self.outdoor_c.clamp(0.0, 30.0);
        Scene::new()
            .with_bounds(Rect::new(Point2::new(0.0, 0.0), Point2::new(3.0, 30.0)))
            .with_line_strips(
                "room/target",
                [[Point2::new(0.0, TARGET_C), Point2::new(3.0, TARGET_C)]],
            )
            .with_boxes(
                "room/indoor",
                [Rect::new(
                    Point2::new(0.3, 0.0),
                    Point2::new(1.3, indoor_top),
                )],
            )
            .with_boxes(
                "room/outdoor",
                [Rect::new(
                    Point2::new(1.7, 0.0),
                    Point2::new(2.7, outdoor_top),
                )],
            )
            .with_scalar("indoor_c", f64::from(self.state.indoor_c))
    }
}
