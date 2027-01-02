//! `InvertedPendulum` environment implementation.

use rand::rngs::StdRng;
use rand::{Rng, RngExt, SeedableRng};
use rapier3d::prelude::*;
use rlevo_core::config::{ConfigError, Validate};
use rlevo_core::environment::{
    Environment, EnvironmentError, EpisodeStatus, Snapshot, SnapshotMetadata,
};
use rlevo_core::reward::ScalarReward;

use crate::locomotion::backend::rapier3d::Rapier3DSnapshot;
use crate::locomotion::backend::{Rapier3DBackend, Rapier3DWorld};
use crate::locomotion::common::wrap_to_pi;
use rlevo_core::episode::EpisodeGuard;

use super::action::InvertedPendulumAction;
use super::config::InvertedPendulumConfig;
use super::observation::InvertedPendulumObservation;
use super::state::InvertedPendulumState;

/// Reward-component metadata key: `+1` if alive at this step, `0` otherwise.
pub const METADATA_KEY_ALIVE: &str = "alive";

/// Opaque simulation checkpoint for [`InvertedPendulum`] (ADR 0090 Decision 6).
///
/// Captures the full simulation state needed for deterministic branching and
/// receding-horizon planning (such as evolutionary MPC): every stateful
/// `Rapier3D` arena, body and joint handles, the cached observation, the
/// environment configuration, the episode step counter, the [`EpisodeGuard`],
/// and the persistent RNG stream.
///
/// Obtain a snapshot with [`InvertedPendulum::checkpoint`] and restore it with
/// [`InvertedPendulum::rewind`]. Because the configuration and body handles
/// travel inside the snapshot, rewinding is sound both on the original
/// environment (even across `reset()` calls or after episode termination) and
/// on a separate scratch [`InvertedPendulum`] instance used for candidate
/// rollouts.
#[derive(Debug, Clone)]
pub struct PhysicsSnapshot {
    world: Rapier3DSnapshot,
    state: InvertedPendulumState,
    config: InvertedPendulumConfig,
    steps: usize,
    guard: EpisodeGuard,
    rng_key: [u8; 32],
}

/// `InvertedPendulum` — cart-pole balance in 3D, with the cart restricted to
/// the world-x axis and the pole free to rotate about the world-y axis.
///
/// A [`step`](Environment::step) taken after the episode ended is rejected with
/// [`EnvironmentError::StepAfterEpisodeEnd`] — see the [`EpisodeGuard`] field.
#[derive(Debug)]
pub struct InvertedPendulum {
    world: Rapier3DWorld,
    state: InvertedPendulumState,
    config: InvertedPendulumConfig,
    /// Persistent 256-bit key ratcheted by `StdRng` on every `reset()`.
    ///
    /// `rand` 0.10 removed `Clone` from `StdRng`; keeping the 32-byte key
    /// explicit preserves full `StdRng` quality across resets while allowing
    /// [`PhysicsSnapshot`] to clone and restore the exact stream state.
    rng_key: [u8; 32],
    steps: usize,
    /// Rejects a `step()` taken after the pole fell (or the episode was
    /// truncated). Neither status is a latch the physics enforces: the
    /// healthiness test is a live read of the current pole angle and the step
    /// counter keeps climbing, so an unguarded post-terminal step integrates
    /// another frame, ticks `steps` and emits a fresh alive bonus — a toppled
    /// pole that swings back through `$|\theta| < 0.2$` even re-earns `+1` on a
    /// `Running` snapshot, silently resurrecting the episode.
    guard: EpisodeGuard,
}

impl InvertedPendulum {
    /// Create with an explicit configuration.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `config` fails [`Validate`] (e.g.
    /// non-positive `dt`, inverted `action_clip`, or non-positive body
    /// dimensions).
    pub fn with_config(config: InvertedPendulumConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        let mut rng = StdRng::seed_from_u64(config.seed);
        let (world, state) = Self::build_world(&config, &mut rng);
        let mut rng_key = [0u8; 32];
        rng.fill_bytes(&mut rng_key);
        Ok(Self {
            world,
            state,
            config,
            rng_key,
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
    /// Delegates to [`reset`](Environment::reset) for the rebuild, so it
    /// re-opens the [`EpisodeGuard`] on exactly the same terms — there is no
    /// second reset path that could forget to clear it.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`reset`](Environment::reset) (currently none).
    pub fn reset_with_seed(
        &mut self,
        seed: u64,
    ) -> Result<Snapshot<InvertedPendulumObservation>, EnvironmentError> {
        let mut rng = StdRng::seed_from_u64(seed);
        rng.fill_bytes(&mut self.rng_key);
        self.reset()
    }

    /// Captures a complete, self-contained [`PhysicsSnapshot`] of the
    /// environment's current physics world, handles, configuration, step
    /// counter, [`EpisodeGuard`], and RNG stream (ADR 0090 Decision 6).
    ///
    /// Pass the returned snapshot to [`rewind`](Self::rewind) on this instance
    /// (or on a scratch [`InvertedPendulum`] used for model-based rollouts) to
    /// resume bit-identically from this exact state.
    #[must_use]
    pub fn checkpoint(&self) -> PhysicsSnapshot {
        PhysicsSnapshot {
            world: self.world.snapshot(),
            state: self.state.clone(),
            config: self.config.clone(),
            steps: self.steps,
            guard: self.guard,
            rng_key: self.rng_key,
        }
    }

    /// Restores the environment to a previously captured [`PhysicsSnapshot`]
    /// (ADR 0090 Decision 6).
    ///
    /// Restores every stateful `Rapier3D` arena (resetting pipeline scratch
    /// buffers), body/joint handles and `last_obs`, configuration, `steps`,
    /// [`EpisodeGuard`], and the persistent RNG stream. Subsequent `step()`,
    /// `scene()`, and `reset()` calls match the checkpointed trajectory
    /// bit-for-bit.
    pub fn rewind(&mut self, snapshot: &PhysicsSnapshot) {
        self.world.restore(&snapshot.world);
        self.state = snapshot.state.clone();
        self.config = snapshot.config.clone();
        self.steps = snapshot.steps;
        self.guard = snapshot.guard;
        self.rng_key = snapshot.rng_key;
    }

    // Justified: paired per-joint initial values differ only by joint index.
    #[allow(clippy::similar_names)]
    fn build_world(
        config: &InvertedPendulumConfig,
        rng: &mut StdRng,
    ) -> (Rapier3DWorld, InvertedPendulumState) {
        let mut world = Rapier3DWorld::new(
            Vector::new(0.0, 0.0, config.gravity),
            config.dt,
            config.frame_skip,
        );

        // Reset-noise sampling — Gymnasium uses U(-scale, scale) on qpos/qvel.
        let n = config.reset_noise_scale;
        let init_cart_x: f32 = rng.random_range(-n..=n);
        let init_angle: f32 = rng.random_range(-n..=n);
        let init_cart_vx: f32 = rng.random_range(-n..=n);
        let init_pole_angvel: f32 = rng.random_range(-n..=n);

        let cart_z = config.cart_half_extents[2]; // rest cart on z = half-height
        let pole_half = config.pole_length * 0.5;

        // Cart: dynamic, x-only translation, no rotation. Mass is derived from the collider's
        // density `$\times$` volume so the body has a valid inertia tensor (important for the
        // attached pole's joint reactions).
        let cart_volume = config.cart_half_extents[0]
            * config.cart_half_extents[1]
            * config.cart_half_extents[2]
            * 8.0;
        let cart_density = config.cart_mass / cart_volume.max(f32::EPSILON);
        let cart_builder = RigidBodyBuilder::dynamic()
            .translation(Vector::new(init_cart_x, 0.0, cart_z))
            .linvel(Vector::new(init_cart_vx, 0.0, 0.0))
            .enabled_translations(true, false, false)
            .enabled_rotations(false, false, false);
        let cart = world.add_body(cart_builder);
        world.add_collider(
            ColliderBuilder::cuboid(
                config.cart_half_extents[0],
                config.cart_half_extents[1],
                config.cart_half_extents[2],
            )
            .density(cart_density),
            cart,
        );

        // Pole: dynamic, attached to cart by a revolute joint about world-y one
        // frame-anchor length above the cart's origin. Leave all three rotational
        // DOFs enabled on the rigid body so its inverse inertia tensor stays
        // full-rank: locking X/Z on *both* the body and the revolute joint
        // makes the locked angular rows' effective mass `$J I^{-1} J^T$` pure
        // floating-point noise (`$\sim 10^{-20}$`), which crosses Rapier's
        // `INV_EPSILON` (`1e-20`) threshold and hijacks the free Y hinge axis
        // with `$\sim 10^5$` phantom impulses.
        // Mass comes from the collider density so the inertia tensor is
        // populated (a point mass without a tensor would refuse to rotate).
        let pole_initial_z = cart_z + cart_half_z(config) + pole_half;
        let pole_volume = std::f32::consts::PI
            * config.pole_radius.powi(2)
            * (2.0 * pole_half + (4.0 / 3.0) * config.pole_radius);
        let pole_density = config.pole_mass / pole_volume.max(f32::EPSILON);
        let pole_builder = RigidBodyBuilder::dynamic()
            .translation(Vector::new(init_cart_x, 0.0, pole_initial_z))
            // AxisAngle (scaled-axis form) — rotate about world-y by `init_angle`.
            .rotation(Vector::new(0.0, init_angle, 0.0))
            .angvel(Vector::new(0.0, init_pole_angvel, 0.0))
            .enabled_translations(true, true, true);
        let pole = world.add_body(pole_builder);
        world.add_collider(
            ColliderBuilder::capsule_z(pole_half, config.pole_radius).density(pole_density),
            pole,
        );

        // Revolute joint about the y-axis. Local anchor on cart is top face;
        // local anchor on pole is its bottom (i.e. -pole_half along local z).
        // Disable jointed-neighbour contacts: the cart top face and the pole's
        // bottom cap overlap at the shared anchor, which would otherwise seed
        // permanent internal contacts (MuJoCo parent–child filter parity, ADR 0041).
        let y_axis: Vector = Vector::new(0.0, 1.0, 0.0);
        let joint = RevoluteJointBuilder::new(y_axis)
            .local_anchor1(Vector::new(0.0, 0.0, config.cart_half_extents[2]))
            .local_anchor2(Vector::new(0.0, 0.0, -pole_half))
            .contacts_enabled(false)
            .build();
        let joint_handle = world.add_impulse_joint(cart, pole, joint);

        let state = InvertedPendulumState {
            cart,
            pole,
            joint: joint_handle,
            last_obs: InvertedPendulumObservation::default(),
        };
        (world, state)
    }

    fn extract_observation(&self) -> InvertedPendulumObservation {
        let cart_pose = Rapier3DBackend::get_pose(&self.world, self.state.cart);
        let cart_vel = Rapier3DBackend::get_vel(&self.world, self.state.cart);
        let pole_pose = Rapier3DBackend::get_pose(&self.world, self.state.pole);
        let pole_vel = Rapier3DBackend::get_vel(&self.world, self.state.pole);

        // Pole orientation is pure rotation about world-y. Its quaternion is
        // `$(\cos(\theta/2), 0, \sin(\theta/2), 0)$` in `[w, x, y, z]` order. Recover `$\theta$`:
        let [w, _, y, _] = pole_pose.orientation;
        let pole_angle = 2.0 * y.atan2(w);
        // Normalise to `$(-\pi, \pi]$`.
        let pole_angle = wrap_to_pi(pole_angle);

        InvertedPendulumObservation([
            cart_pose.position[0],
            pole_angle,
            cart_vel.linear[0],
            pole_vel.angular[1],
        ])
    }

    /// Compute the world-x cart force for `action` (clip → gear). Pure: the
    /// force is *applied* inside the `step_actuated` closure so it is re-applied
    /// fresh each substep (ADR 0037 force-lifetime contract).
    fn control_force(&self, action: InvertedPendulumAction) -> f32 {
        let (lo, hi): (f32, f32) = self.config.action_clip.into();
        let clipped = [action.0[0].clamp(lo, hi)];
        let torques = self.config.gear.apply(&clipped);
        torques[0]
    }
}

impl InvertedPendulum {
    /// Judges one read of the world: the alive bonus and the status of the
    /// step that produced `obs`.
    ///
    /// World motion finiteness (including Rapier 0.36 quarantine) and the
    /// whole observation are checked, not the pole angle alone. A quarantined
    /// body or a non-finite cart position or velocity beside a finite angle is
    /// a diverged simulation all the same, and it earns no bonus and ends the
    /// episode whatever `config.termination` says (ADRs 0106, 0107).
    ///
    /// Split from `step` so the rule can be tested on an observation no
    /// physics step produces.
    fn judge(&self, obs: &InvertedPendulumObservation) -> (f32, EpisodeStatus) {
        let diverged = !self.world.motion_is_finite() || !obs.is_finite();
        let healthy = !diverged
            && self.config.healthy.is_healthy(
                /* torso_z (unused) */ 0.0,
                obs.pole_angle(),
                &obs.0,
            );
        let alive_bonus = if healthy { 1.0 } else { 0.0 };
        let status =
            self.config
                .termination
                .status(diverged, healthy, self.steps, self.config.max_steps);
        (alive_bonus, status)
    }

    /// Emission model: reads `[cart_x, pole_angle, cart_vx, pole_angvel_y]`
    /// directly from the physics world through the state's body handles; the
    /// world is the source of truth.
    fn observe(&self) -> InvertedPendulumObservation {
        self.extract_observation()
    }
}

impl Default for InvertedPendulum {
    /// Constructs the environment with [`InvertedPendulumConfig::default`].
    ///
    /// The `render` flag is accepted for interface conformance but has no
    /// effect; this environment has no built-in renderer. Use
    /// [`InvertedPendulum::with_config`] for full control.
    fn default() -> Self {
        Self::with_config(InvertedPendulumConfig::default()).expect("default config must validate")
    }
}

impl Environment for InvertedPendulum {
    type ObservationType = InvertedPendulumObservation;
    type ActionType = InvertedPendulumAction;

    /// Resets the environment to a new initial state sampled from
    /// `U(-reset_noise_scale, reset_noise_scale)` on each of the four state
    /// variables, drawn from the environment's persistent RNG. The stream
    /// **advances** across resets, so successive episodes see independent
    /// initial states. For deterministic replay of a specific initial state,
    /// use [`InvertedPendulum::reset_with_seed`].
    ///
    /// Returns a `Running` snapshot with reward `0.0` and the initial
    /// observation. The `METADATA_KEY_ALIVE` component is set to `0.0` on
    /// reset regardless of pole angle.
    ///
    /// Re-opens the [`EpisodeGuard`], so an environment whose pole fell (or
    /// whose episode was truncated) becomes steppable again. The guard is
    /// cleared only after the new world is in hand: nothing here is fallible
    /// today, but the ordering keeps the ADR 0044 §6 rule ("clear the guard only
    /// once the rebuild has succeeded") true by construction if `build_world`
    /// ever becomes so.
    ///
    /// # Errors
    ///
    /// This implementation is currently infallible, but returns `Result` for
    /// trait conformance.
    fn reset(&mut self) -> Result<Snapshot<InvertedPendulumObservation>, EnvironmentError> {
        let mut rng = StdRng::from_seed(self.rng_key);
        let (world, mut state) = Self::build_world(&self.config, &mut rng);
        rng.fill_bytes(&mut self.rng_key);
        self.world = world;
        state.last_obs = InvertedPendulumObservation::default();
        self.state = state;
        self.steps = 0;
        self.guard.reset();

        let obs = self.observe();
        self.state.last_obs = obs;
        let meta = SnapshotMetadata::new().with(METADATA_KEY_ALIVE, 0.0);
        Ok(Snapshot::running(obs, ScalarReward(0.0)).with_metadata(meta))
    }

    /// Advances the simulation by one timestep (`dt * frame_skip` seconds).
    ///
    /// Steps:
    /// 1. Clips the action to `config.action_clip`, multiplies by `config.gear`,
    ///    and applies the result as a world-x force on the cart, re-applied
    ///    fresh before each physics substep (ADR 0037 force-lifetime contract;
    ///    `frame_skip = 1` here so this is one application per env step).
    /// 2. Advances the physics via `Rapier3DWorld::step_actuated`.
    /// 3. Extracts a new observation `[cart_x, pole_angle, cart_vx, pole_angvel_y]`.
    /// 4. Computes reward: `+1.0` if `|pole_angle| < 0.2`, else `0.0`.
    /// 5. Determines episode status:
    ///    - `Terminated` if unhealthy and `termination == OnUnhealthy`, or if
    ///      any element of the observation is non-finite, in either
    ///      termination mode (ADR 0106). That step's reward is `0.0`.
    ///    - `Truncated` if `steps >= max_steps`.
    ///    - `Running` otherwise.
    ///
    /// The snapshot metadata includes the `"alive"` component (0 or 1).
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentError::StepAfterEpisodeEnd`] if the episode has already ended (the pole
    /// fell, the step diverged, or `max_steps` was reached); call [`reset`](Environment::reset) first. Returns
    /// [`EnvironmentError::InvalidAction`] if the action value is non-finite (`NaN` or
    /// `$\pm\infty$`).
    ///
    /// # Panics
    ///
    /// Panics if a body handle the environment holds names no body in its
    /// world. No public call reaches that state: it takes a programming
    /// error in this crate (ADR 0109).
    fn step(
        &mut self,
        action: InvertedPendulumAction,
    ) -> Result<Snapshot<InvertedPendulumObservation>, EnvironmentError> {
        // Guard first — ahead of even the finiteness check: the episode being
        // over is a fact about the *call sequence*, independent of whether the
        // action itself is well-formed, so a caller replaying a malformed action
        // past the terminal must hear about the finished episode, not get
        // `InvalidAction` and the wrong diagnosis. It also runs before
        // `step_actuated`, the `steps` tick and the observation refresh, so a
        // rejected call leaves the physics world, the counter and the RNG stream
        // exactly as the terminal step left them (ADR 0029).
        self.guard.check()?;

        if !action.0[0].is_finite() {
            return Err(EnvironmentError::InvalidAction(format!(
                "InvertedPendulum action must be finite, got {}",
                action.0[0]
            )));
        }

        // Re-apply the constant cart force before every substep so it is held
        // across the frame skip and cannot accumulate (ADR 0037). The handle is
        // `Copy` and `force` is precomputed, so the closure borrows only the
        // world — not `self`.
        let force = self.control_force(action);
        let cart_handle = self.state.cart;
        self.world.step_actuated(|w| {
            w.body_mut(cart_handle)
                .add_force(Vector::new(force, 0.0, 0.0), true);
        });
        self.steps += 1;

        let obs = self.observe();
        self.state.last_obs = obs;

        let (alive_bonus, status) = self.judge(&obs);
        let reward = ScalarReward(alive_bonus);

        let meta = SnapshotMetadata::new().with(METADATA_KEY_ALIVE, alive_bonus);
        // Single exit: exactly one snapshot is built, and the guard is fed that
        // snapshot's own status, so no branch can forget to record.
        let snapshot = Snapshot {
            observation: obs,
            reward,
            status,
            metadata: Some(meta),
        };
        self.guard.record(snapshot.status);
        Ok(snapshot)
    }
}

fn cart_half_z(config: &InvertedPendulumConfig) -> f32 {
    config.cart_half_extents[2]
}

/// Draws the cart and pole in right-handed `+z`-up 3-D world coordinates via
/// `Rapier3DWorld::draw_bodies`: `cart` (cuboid), `pole` (Z-aligned
/// capsule), the scalar `x_position` (cart world `x`), and `camera_target =
/// "cart"` (ADR 0124).
///
/// # Panics
///
/// `scene` panics if a body handle names no body in its world, a body's
/// collider handle is missing, or a collider has an unsupported shape — each
/// requiring a programming error in this crate (ADRs 0109, 0124).
impl rlevo_core::render::SceneSource for InvertedPendulum {
    fn scene(&self) -> rlevo_core::render::Scene {
        let cart_x = f64::from(Rapier3DBackend::get_pose(&self.world, self.state.cart).position[0]);
        self.world
            .draw_bodies(&[("cart", self.state.cart), ("pole", self.state.pole)])
            .with_scalar("x_position", cart_x)
            .with_camera_target("cart")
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
    use crate::locomotion::common::Gear;
    use crate::locomotion::common::TerminationMode;
    use rlevo_core::base::Action;
    use rlevo_core::base::Observation;

    #[test]
    fn action_validity() {
        assert!(InvertedPendulumAction::new(0.0).is_valid());
        assert!(InvertedPendulumAction::new(3.0).is_valid());
        assert!(!InvertedPendulumAction::new(3.5).is_valid());
        assert!(!InvertedPendulumAction::new(f32::NAN).is_valid());
    }

    #[test]
    fn observation_shape() {
        assert_eq!(InvertedPendulumObservation::SHAPE, [4]);
    }

    #[test]
    fn reset_returns_running_with_near_zero_obs() {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            seed: 7,
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .expect("valid config");
        let snap = env.reset().unwrap();
        assert!(!snap.status.is_done());
        for v in snap.observation.0 {
            assert!(v.abs() < 1e-5, "zero reset noise should give ~zero obs");
        }
    }

    #[test]
    fn ctrl_cost_not_paid() {
        // InvertedPendulum's Gymnasium reward is +1 alive, not a quadratic cost.
        let mut env =
            InvertedPendulum::with_config(InvertedPendulumConfig::default()).expect("valid config");
        env.reset().unwrap();
        let snap = env.step(InvertedPendulumAction::new(3.0)).unwrap();
        // Reward is +1 per step while healthy regardless of action magnitude.
        let total: f32 = snap.metadata.as_ref().unwrap().components.values().sum();
        assert!((total - snap.reward.0).abs() < 1e-5);
    }

    #[test]
    fn reward_roundtrip_matches_components() {
        let mut env =
            InvertedPendulum::with_config(InvertedPendulumConfig::default()).expect("valid config");
        env.reset().unwrap();
        for _ in 0..5 {
            let snap = env.step(InvertedPendulumAction::new(0.0)).unwrap();
            let meta = snap.metadata.as_ref().unwrap();
            let total: f32 = meta.components.values().sum();
            assert!(
                (total - snap.reward.0).abs() < 1e-5,
                "components sum ({total}) must equal reward ({})",
                snap.reward.0
            );
        }
    }

    #[test]
    fn terminates_when_pole_angle_leaves_band() {
        // Start with a mild tilt (within healthy band), no reset noise, then apply force in the
        // tilt direction. Gravity does the rest: the pole must reach
        // `$\lvert\theta\rvert \geq 0.2$` and terminate.
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            reset_noise_scale: 0.0,
            max_steps: 2000,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().unwrap();
        // Kick the pole with one sharp +x impulse on the cart, then let it fall.
        let mut terminated = false;
        let mut max_abs_angle: f32 = 0.0;
        let mut cart_x_max: f32 = 0.0;
        for i in 0..2000 {
            let action = if i < 20 { 3.0 } else { 0.0 };
            let snap = env.step(InvertedPendulumAction::new(action)).unwrap();
            max_abs_angle = max_abs_angle.max(snap.observation.pole_angle().abs());
            cart_x_max = cart_x_max.max(snap.observation.cart_position().abs());
            if snap.status.is_terminated() {
                terminated = true;
                break;
            }
        }
        assert!(
            terminated,
            "pushing the cart must eventually drop the pole outside (-0.2, 0.2); \
             max |angle| observed = {max_abs_angle}, max |cart_x| = {cart_x_max}"
        );
    }

    #[test]
    fn truncates_at_max_steps() {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            max_steps: 5,
            termination: TerminationMode::Never,
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().unwrap();
        let mut status = EpisodeStatus::Running;
        for _ in 0..5 {
            let snap = env.step(InvertedPendulumAction::new(0.0)).unwrap();
            status = snap.status;
        }
        assert_eq!(status, EpisodeStatus::Truncated);
    }

    #[test]
    fn determinism_across_reset() {
        let cfg = InvertedPendulumConfig {
            seed: 123,
            ..Default::default()
        };
        let rollout = |actions: &[f32]| {
            let mut env = InvertedPendulum::with_config(cfg.clone()).expect("valid config");
            env.reset().unwrap();
            let mut last = InvertedPendulumObservation::default();
            for &a in actions {
                if let Ok(snap) = env.step(InvertedPendulumAction::new(a)) {
                    last = snap.observation;
                }
            }
            last
        };
        let actions = [0.0, 1.0, -1.0, 0.5, 0.0];
        assert_eq!(rollout(&actions), rollout(&actions));
    }

    #[test]
    fn invalid_action_is_error() {
        let mut env =
            InvertedPendulum::with_config(InvertedPendulumConfig::default()).expect("valid config");
        env.reset().unwrap();
        let bad = InvertedPendulumAction::new(f32::NAN);
        assert!(env.step(bad).is_err());
    }

    #[test]
    fn obs_is_finite_after_rollout() {
        let mut env =
            InvertedPendulum::with_config(InvertedPendulumConfig::default()).expect("valid config");
        env.reset().unwrap();
        for _ in 0..50 {
            let snap = env.step(InvertedPendulumAction::new(0.1)).unwrap();
            assert!(snap.observation.is_finite());
            if snap.status.is_done() {
                break;
            }
        }
    }

    #[test]
    fn constant_force_does_not_accumulate() {
        // Regression test (ADR 0037): a constant action must produce a stationary per-step
        // cart-velocity increment. Rapier does not auto-clear applied forces each step despite the
        // vendored 0.32 doc comment's claim to the contrary, so an unguarded `add_force` call
        // accumulated across steps and silently corrupted the control dynamics; qualitative "did
        // the joint move" tests stayed green throughout. Fixed once in `RapierWorld::step()` (reset
        // forces and torques every step) with per-env force constants re-tuned afterward. Without
        // that fix, `$\Delta v_x$` grows ~linearly instead of holding steady.
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            reset_noise_scale: 0.0,
            termination: TerminationMode::Never,
            max_steps: 10_000,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().unwrap();

        let mut prev_vx = 0.0f32;
        let mut deltas: Vec<f32> = Vec::new();
        for _ in 0..40 {
            let snap = env.step(InvertedPendulumAction::new(1.0)).unwrap();
            assert!(snap.observation.is_finite(), "obs must stay finite");
            let vx = snap.observation.cart_velocity();
            deltas.push(vx - prev_vx);
            prev_vx = vx;
        }

        // Early vs late per-step increment. Constant force `$\Rightarrow$` ratio `$\approx 1$`
        // (plus mild pole coupling); the accumulation bug drives it well above `$5\times$`.
        let early: f32 = deltas[0..5].iter().sum::<f32>() / 5.0;
        let late: f32 = deltas[35..40].iter().sum::<f32>() / 5.0;
        assert!(
            early > 0.0,
            "force should accelerate the cart (early Δv={early})"
        );
        assert!(
            late < early * 5.0,
            "per-step Δvx must not grow under constant force: early={early}, late={late}"
        );
    }

    #[test]
    fn two_successive_resets_differ() {
        // The persistent RNG advances across resets (default reset noise > 0),
        // so back-to-back resets must sample independent initial states.
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            seed: 7,
            ..Default::default()
        })
        .expect("valid config");
        let first = env.reset().unwrap().observation.0;
        let second = env.reset().unwrap().observation.0;
        assert_ne!(
            first, second,
            "successive resets must draw independent initial states"
        );
    }

    #[test]
    fn reset_with_seed_is_reproducible() {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            seed: 7,
            ..Default::default()
        })
        .expect("valid config");
        let a = env.reset_with_seed(999).unwrap().observation.0;
        // Advance the stream with an ordinary reset, then re-seed identically.
        env.reset().unwrap();
        let b = env.reset_with_seed(999).unwrap().observation.0;
        assert_eq!(
            a, b,
            "reset_with_seed must reproduce the same initial state"
        );
    }

    // ── post-terminal step guard (ADR 0044) ───────────────────────────────────
    //
    // `step` used to check only `action.is_valid()`; nothing rejected a call
    // made after the episode had already ended. A post-terminal step kept
    // integrating the Rapier simulation, so the observation drifted past the
    // point where the episode should have stopped. The fix — shared across
    // the whole locomotion family (`inverted_double_pendulum`, `reacher`,
    // `swimmer`) — holds an `EpisodeGuard` per environment: `step` calls
    // `guard.check()?` before touching the physics world (see the ordering
    // rationale above `step`, ADR 0029), and `guard.record(status)` on the
    // single snapshot-producing exit path; `reset` reopens the guard. The
    // tests below drive that behavior through
    // `crate::episode::assert_rejects_post_terminal_step` plus a direct
    // no-mutation check.

    /// Upper bound on the steps the kicked pendulum may take before the test
    /// calls it a regression. `max_steps` is set well above it so truncation
    /// cannot pre-empt the termination the test is driving to.
    const FALL_STEP_CAP: usize = 2000;

    /// Config that lets the episode end by a genuine `Terminated`: no reset
    /// noise (deterministic tilt), `OnUnhealthy` termination, and a truncation
    /// budget far beyond `FALL_STEP_CAP`.
    fn terminating_cfg() -> InvertedPendulumConfig {
        InvertedPendulumConfig {
            reset_noise_scale: 0.0,
            termination: TerminationMode::OnUnhealthy,
            max_steps: 10_000,
            ..Default::default()
        }
    }

    /// Drives a fresh episode to a real **`Terminated`** — not a truncation:
    /// a short +x kick on the cart topples the pole, gravity carries `$|\theta|$`
    /// past the healthy band `(-0.2, 0.2)`, and the `OnUnhealthy` rule ends
    /// the episode through the same physics path an agent would hit.
    fn drive_to_pole_fall(env: &mut InvertedPendulum) -> Snapshot<InvertedPendulumObservation> {
        env.reset().expect("reset must succeed");
        for i in 0..FALL_STEP_CAP {
            let force = if i < 20 { 3.0 } else { 0.0 };
            let snap = env
                .step(InvertedPendulumAction::new(force))
                .expect("step must succeed while the episode is running");
            if snap.status.is_done() {
                assert!(
                    snap.status.is_terminated(),
                    "this fixture must end by termination, not truncation"
                );
                return snap;
            }
        }
        panic!("a kicked pole must leave the healthy band within {FALL_STEP_CAP} steps");
    }

    #[test]
    /// `InvertedPendulum` satisfies the shared post-terminal conformance check:
    /// once the pole has fallen (`Terminated`), a further step with a *legal*
    /// action fails with `StepAfterEpisodeEnd` carrying that same status. The
    /// replayed action is `0.0` — squarely inside the valid range — so the
    /// rejection can only be on call-sequence grounds, never on the action's own
    /// validity.
    fn test_inverted_pendulum_rejects_post_terminal_step() {
        let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
        assert_rejects_post_terminal_step(
            &mut env,
            drive_to_pole_fall,
            InvertedPendulumAction::new(0.0),
        );
    }

    #[test]
    /// A rejected post-terminal step must mutate nothing observable. The
    /// healthiness test is a live read of the current pole angle, not a latch,
    /// so before the guard a further step integrated another frame, ticked the
    /// step counter and could hand back a fresh `+1` alive bonus on a `Running`
    /// snapshot as the toppled pole swung back through the band.
    fn test_inverted_pendulum_post_terminal_step_does_not_mutate_state() {
        let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
        let terminal = drive_to_pole_fall(&mut env);
        let ended = terminal.status;

        let obs_at_end = terminal.observation.0;
        let steps_at_end = env.steps;

        let err = env
            .step(InvertedPendulumAction::new(0.0))
            .expect_err("a step after the pole fell must return Err, not another snapshot");
        match err {
            EnvironmentError::StepAfterEpisodeEnd { status } => assert_eq!(
                status, ended,
                "the error must carry the status that ended the episode"
            ),
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }

        assert_eq!(
            env.steps, steps_at_end,
            "a rejected step must not tick the step counter"
        );
        // Recomputed from the *live* physics world, so equality here proves the
        // rejected call never ran `step_actuated`.
        assert_eq!(
            env.extract_observation().0,
            obs_at_end,
            "a rejected step must leave the observation byte-identical"
        );
        assert_eq!(
            env.guard.status(),
            ended,
            "a rejected step must not reopen the episode"
        );
    }

    #[test]
    /// The guard outranks the action check. Replaying a *malformed* action past
    /// the terminal must still report `StepAfterEpisodeEnd`, not
    /// `InvalidAction`: the episode being over is a fact about the call
    /// sequence, and the finished episode is the diagnosis the caller needs.
    fn test_inverted_pendulum_post_terminal_step_outranks_the_action_check() {
        let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
        drive_to_pole_fall(&mut env);

        let err = env
            .step(InvertedPendulumAction::new(f32::NAN))
            .expect_err("a NaN action after termination must still be an error");
        assert!(
            matches!(err, EnvironmentError::StepAfterEpisodeEnd { .. }),
            "the finished episode must be reported before the action's validity, got {err:?}"
        );
    }

    #[test]
    /// A rejected step must not draw from the persistent RNG either (ADR 0029):
    /// the episode that follows the next `reset()` must be the one the caller
    /// would have got had the mis-sequenced call never happened.
    fn test_inverted_pendulum_post_terminal_step_does_not_advance_rng() {
        let with_replay = {
            let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
            drive_to_pole_fall(&mut env);
            env.step(InvertedPendulumAction::new(0.0))
                .expect_err("the post-terminal step must be rejected");
            env.reset().unwrap().observation.0
        };
        let without_replay = {
            let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
            drive_to_pole_fall(&mut env);
            env.reset().unwrap().observation.0
        };
        assert_eq!(
            with_replay, without_replay,
            "a rejected step must leave the RNG stream untouched"
        );
    }

    #[test]
    /// `reset()` re-opens a finished episode, so a latched guard cannot strand
    /// the environment for the rest of the run.
    fn test_inverted_pendulum_reset_reopens_terminated_episode() {
        let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
        drive_to_pole_fall(&mut env);
        assert!(
            env.step(InvertedPendulumAction::new(0.0)).is_err(),
            "the episode has ended; a step must be rejected before reset()"
        );

        let first = env.reset().expect("reset must succeed after termination");
        assert!(
            !first.status.is_done(),
            "a fresh episode must not start done"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "reset() must return the guard to Running"
        );
        let snap = env
            .step(InvertedPendulumAction::new(0.0))
            .expect("reset() must re-open the environment for a new episode");
        assert!(
            !snap.status.is_done(),
            "the first step of a fresh episode must not be done"
        );
    }

    #[test]
    /// The truncation limb of the guard: `reset_with_seed` delegates to
    /// `reset`, so it must clear the guard on the same terms — and a step past
    /// a `Truncated` snapshot must report `Truncated`, not `Terminated`.
    fn test_inverted_pendulum_rejects_post_truncation_step_and_reset_with_seed_reopens() {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            max_steps: 5,
            termination: TerminationMode::Never,
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().unwrap();
        let mut last = None;
        for _ in 0..5 {
            last = Some(env.step(InvertedPendulumAction::new(0.0)).unwrap());
        }
        assert_eq!(
            last.expect("five steps were taken").status,
            EpisodeStatus::Truncated
        );

        let err = env
            .step(InvertedPendulumAction::new(0.0))
            .expect_err("a step after truncation must be rejected");
        assert!(
            matches!(
                err,
                EnvironmentError::StepAfterEpisodeEnd {
                    status: EpisodeStatus::Truncated
                }
            ),
            "the error must distinguish truncation from termination, got {err:?}"
        );

        env.reset_with_seed(42)
            .expect("reset_with_seed must succeed after truncation");
        assert!(
            env.step(InvertedPendulumAction::new(0.0)).is_ok(),
            "reset_with_seed must re-open the environment for a new episode"
        );
    }

    // ── a diverged step ends the episode (ADR 0106) ──────────────────────────

    /// The step after a diverged one is refused as a step after a
    /// `Terminated` episode, so the guard recorded the divergence.
    fn assert_refused_as_terminated<O: std::fmt::Debug>(
        next: Result<Snapshot<O>, EnvironmentError>,
    ) {
        match next {
            Err(EnvironmentError::StepAfterEpisodeEnd { status }) => {
                assert_eq!(status, EpisodeStatus::Terminated);
            }
            other => panic!("expected StepAfterEpisodeEnd, got {other:?}"),
        }
    }

    fn judged_env(termination: TerminationMode) -> InvertedPendulum {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            termination,
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .unwrap();
        env.reset().unwrap();
        env
    }

    /// A non-finite cart position, cart velocity or pole angular velocity
    /// beside a **finite, upright** pole angle ends the episode with no alive
    /// bonus, in both termination modes. `HealthyCheck` alone sees only the
    /// angle here, so this is the read it would call healthy.
    #[test]
    fn test_judge_terminates_on_a_non_finite_component_beside_a_finite_angle() {
        for termination in [TerminationMode::OnUnhealthy, TerminationMode::Never] {
            let env = judged_env(termination);
            for slot in [0, 2, 3] {
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut obs = InvertedPendulumObservation([0.0; 4]);
                    obs.0[slot] = bad;
                    assert_eq!(
                        env.judge(&obs),
                        (0.0, EpisodeStatus::Terminated),
                        "{termination:?}, slot {slot} = {bad}"
                    );
                }
            }
        }
    }

    /// The finite reads are judged as before: upright earns the bonus and
    /// runs on; a fallen pole ends the episode only under `OnUnhealthy`.
    #[test]
    fn test_judge_leaves_finite_reads_alone() {
        let upright = InvertedPendulumObservation([5.0, 0.1, -3.0, 2.0]);
        let fallen = InvertedPendulumObservation([5.0, 0.5, -3.0, 2.0]);

        let env = judged_env(TerminationMode::OnUnhealthy);
        assert_eq!(env.judge(&upright), (1.0, EpisodeStatus::Running));
        assert_eq!(env.judge(&fallen), (0.0, EpisodeStatus::Terminated));

        let env = judged_env(TerminationMode::Never);
        assert_eq!(env.judge(&upright), (1.0, EpisodeStatus::Running));
        assert_eq!(env.judge(&fallen), (0.0, EpisodeStatus::Running));
    }

    /// Through `step`, when Rapier 0.36 quarantines a non-finite body: the
    /// episode ends `Terminated` with reward `0.0` in both modes, and under
    /// `Never` too, where the pole falling ends nothing.
    #[test]
    fn test_diverged_step_terminates_in_either_termination_mode() {
        for termination in [TerminationMode::OnUnhealthy, TerminationMode::Never] {
            let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
                termination,
                reset_noise_scale: 0.0,
                ..Default::default()
            })
            .unwrap();
            env.reset().unwrap();
            let cart = env.state.cart;
            env.world
                .body_mut(cart)
                .set_linvel(Vector::new(f32::NAN, 0.0, 0.0), true);

            let snap = env.step(InvertedPendulumAction([3.0])).unwrap();
            assert!(
                !env.world.motion_is_finite(),
                "{termination:?}: a quarantined body must mark the world diverged"
            );
            assert_eq!(snap.status, EpisodeStatus::Terminated, "{termination:?}");
            assert_eq!(snap.reward.0, 0.0, "{termination:?}");
            assert_eq!(
                snap.metadata.as_ref().unwrap().components[METADATA_KEY_ALIVE],
                0.0
            );
            assert_refused_as_terminated(env.step(InvertedPendulumAction([0.0])));
        }
    }

    // ── a handle that names nothing (ADR 0109) ───────────────────────────────

    /// With any one body handle naming nothing, `step` panics and names the
    /// invariant. It once read a body at the origin, at rest, and went on.
    #[test]
    fn test_step_panics_on_a_body_handle_that_names_nothing() {
        use rapier3d::prelude::RigidBodyHandle;
        let cases = [
            ("cart", {
                let mut env = InvertedPendulum::default();
                env.reset().expect("reset");
                env.state.cart = RigidBodyHandle::invalid();
                env
            }),
            ("pole", {
                let mut env = InvertedPendulum::default();
                env.reset().expect("reset");
                env.state.pole = RigidBodyHandle::invalid();
                env
            }),
        ];
        for (handle, mut env) in cases {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = env.step(InvertedPendulumAction::new(0.1));
            }));
            let payload = outcome.expect_err(&format!("step must panic with `{handle}` stale"));
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            assert!(
                message.contains("a body handle names a body in the world"),
                "`{handle}` stale: the panic must name the invariant, got {message:?}"
            );
        }
    }

    // ── PhysicsSnapshot checkpoint / rewind (ADR 0090 Decision 6) ─────────────

    #[test]
    fn test_inverted_pendulum_checkpoint_rewind_is_bit_identical_after_branching() {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            seed: 42,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().expect("reset");
        for &a in &[0.4, -0.2, 0.1, 0.3, -0.5] {
            env.step(InvertedPendulumAction::new(a)).expect("step");
        }
        let cp = env.checkpoint();
        assert!(
            format!("{cp:?}").contains("PhysicsSnapshot"),
            "PhysicsSnapshot Debug formatting must succeed"
        );

        let branch_a_actions = [1.2, -0.8, 0.5, 0.9, -1.1, 0.2, -0.4, 0.7];
        let mut branch_a = Vec::with_capacity(branch_a_actions.len());
        for &a in &branch_a_actions {
            let snap = env.step(InvertedPendulumAction::new(a)).expect("branch A");
            branch_a.push((snap.observation, snap.reward, snap.status));
        }

        // Rewind and explore a diverging branch B.
        env.rewind(&cp);
        let mut last_b = None;
        for &a in &[-2.5, -2.5, -2.5, 2.5, 2.5] {
            let snap = env.step(InvertedPendulumAction::new(a)).expect("branch B");
            last_b = Some(snap.observation);
        }
        assert_ne!(
            last_b.unwrap(),
            branch_a[4].0,
            "divergent action sequence must diverge from branch A"
        );

        // Rewind again and replay branch A: every observation, reward, and status must match bit-for-bit.
        env.rewind(&cp);
        for (i, (&a, expected)) in branch_a_actions.iter().zip(branch_a.iter()).enumerate() {
            let snap = env.step(InvertedPendulumAction::new(a)).expect("replay A");
            assert_eq!(
                (snap.observation, snap.reward, snap.status),
                *expected,
                "step {i} after rewind must match original branch A bit-for-bit"
            );
        }
    }

    #[test]
    fn test_inverted_pendulum_rewind_after_terminated_and_truncated_reopens_guard() {
        // Terminated case.
        let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
        env.reset().expect("reset");
        let cp_running = env.checkpoint();
        let steps_before = env.steps;
        let obs_before = env.state.last_obs;

        let terminal = drive_to_pole_fall(&mut env);
        assert!(terminal.status.is_terminated());
        assert!(env.step(InvertedPendulumAction::new(0.0)).is_err());

        env.rewind(&cp_running);
        assert_eq!(env.steps, steps_before, "rewind must restore steps");
        assert_eq!(
            env.state.last_obs, obs_before,
            "rewind must restore last_obs"
        );
        assert_eq!(
            env.guard.status(),
            EpisodeStatus::Running,
            "rewind to Running snapshot must reopen EpisodeGuard after Terminated"
        );
        let resumed = env
            .step(InvertedPendulumAction::new(0.0))
            .expect("rewound env must accept step again");
        assert_eq!(resumed.status, EpisodeStatus::Running);

        // Truncated case.
        let mut trunc_env = InvertedPendulum::with_config(InvertedPendulumConfig {
            max_steps: 4,
            termination: TerminationMode::Never,
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .expect("valid config");
        trunc_env.reset().expect("reset");
        trunc_env
            .step(InvertedPendulumAction::new(0.1))
            .expect("step 1");
        let cp_mid = trunc_env.checkpoint();
        for _ in 0..3 {
            let _ = trunc_env
                .step(InvertedPendulumAction::new(0.1))
                .expect("step");
        }
        assert_eq!(trunc_env.guard.status(), EpisodeStatus::Truncated);
        assert!(trunc_env.step(InvertedPendulumAction::new(0.0)).is_err());

        trunc_env.rewind(&cp_mid);
        assert_eq!(
            trunc_env.steps, 1,
            "rewind must restore pre-truncation step count"
        );
        assert_eq!(
            trunc_env.guard.status(),
            EpisodeStatus::Running,
            "rewind to Running snapshot must reopen EpisodeGuard after Truncated"
        );
        let step2 = trunc_env
            .step(InvertedPendulumAction::new(0.1))
            .expect("rewound env must step past prior truncation");
        assert_eq!(step2.status, EpisodeStatus::Running);
    }

    #[test]
    fn test_inverted_pendulum_rewind_to_done_snapshot_recloses_guard() {
        // Terminated snapshot re-closes a Running (post-reset) environment.
        let mut env = InvertedPendulum::with_config(terminating_cfg()).expect("valid config");
        let term_snap = drive_to_pole_fall(&mut env);
        assert_eq!(term_snap.status, EpisodeStatus::Terminated);
        let cp_terminated = env.checkpoint();

        env.reset().expect("reset reopens guard");
        assert_eq!(env.guard.status(), EpisodeStatus::Running);

        env.rewind(&cp_terminated);
        let err = env
            .step(InvertedPendulumAction::new(0.0))
            .expect_err("rewinding to a Terminated snapshot must re-close EpisodeGuard");
        assert!(
            matches!(
                err,
                EnvironmentError::StepAfterEpisodeEnd {
                    status: EpisodeStatus::Terminated
                }
            ),
            "expected StepAfterEpisodeEnd(Terminated), got {err:?}"
        );

        // Truncated snapshot re-closes a Running (post-reset) environment.
        let mut trunc_env = InvertedPendulum::with_config(InvertedPendulumConfig {
            max_steps: 3,
            termination: TerminationMode::Never,
            reset_noise_scale: 0.0,
            ..Default::default()
        })
        .expect("valid config");
        trunc_env.reset().expect("reset");
        let mut last_status = EpisodeStatus::Running;
        for _ in 0..3 {
            last_status = trunc_env
                .step(InvertedPendulumAction::new(0.0))
                .expect("step")
                .status;
        }
        assert_eq!(last_status, EpisodeStatus::Truncated);
        let cp_truncated = trunc_env.checkpoint();

        trunc_env.reset().expect("reset reopens guard");
        assert_eq!(trunc_env.guard.status(), EpisodeStatus::Running);

        trunc_env.rewind(&cp_truncated);
        let err = trunc_env
            .step(InvertedPendulumAction::new(0.0))
            .expect_err("rewinding to a Truncated snapshot must re-close EpisodeGuard");
        assert!(
            matches!(
                err,
                EnvironmentError::StepAfterEpisodeEnd {
                    status: EpisodeStatus::Truncated
                }
            ),
            "expected StepAfterEpisodeEnd(Truncated), got {err:?}"
        );
    }

    #[test]
    fn test_inverted_pendulum_rewind_restores_rng_and_handles_across_reset() {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            seed: 77,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().expect("reset 1");
        env.step(InvertedPendulumAction::new(0.6)).expect("step 1");
        let cp = env.checkpoint();

        // Capture reference continuation and reference next reset.
        let ref_step = env
            .step(InvertedPendulumAction::new(-0.4))
            .expect("ref step");
        let ref_reset_obs = env.reset().expect("ref reset").observation;

        // Mutate RNG and rebuild the world several times via resets.
        for _ in 0..3 {
            env.reset().expect("extra reset");
        }

        // Rewind across those resets: body/joint handles and RNG must both match bit-for-bit.
        env.rewind(&cp);
        let replayed_step = env
            .step(InvertedPendulumAction::new(-0.4))
            .expect("step after rewind across reset");
        assert_eq!(
            replayed_step.observation, ref_step.observation,
            "checkpoint -> reset -> rewind must reproduce trajectory bit-for-bit"
        );
        let replayed_reset_obs = env.reset().expect("replayed reset").observation;
        assert_eq!(
            replayed_reset_obs, ref_reset_obs,
            "rewind must restore the persistent RNG stream so next reset matches bit-for-bit"
        );
    }

    #[test]
    fn test_inverted_pendulum_cross_instance_and_cross_config_rewind_coherence() {
        use rlevo_core::render::SceneSource;

        let cfg_a = InvertedPendulumConfig {
            seed: 11,
            gear: Gear::new([120.0]),
            pole_length: 0.8,
            max_steps: 50,
            ..Default::default()
        };
        let cfg_b = InvertedPendulumConfig {
            seed: 99,
            gear: Gear::new([40.0]),
            pole_length: 0.4,
            max_steps: 10,
            ..Default::default()
        };

        let mut live = InvertedPendulum::with_config(cfg_a.clone()).expect("valid cfg_a");
        live.reset().expect("reset live");
        for &a in &[0.3, -0.5, 0.2] {
            live.step(InvertedPendulumAction::new(a))
                .expect("step live");
        }
        let cp = live.checkpoint();

        // Matching-config scratch instance.
        let mut scratch_same = InvertedPendulum::with_config(cfg_a).expect("valid cfg_a");
        scratch_same.rewind(&cp);

        // Distinct-config scratch instance: rewind must restore cfg_a coherently too.
        let mut scratch_diff = InvertedPendulum::with_config(cfg_b).expect("valid cfg_b");
        scratch_diff.rewind(&cp);

        assert_eq!(
            scratch_diff.config.max_steps, 50,
            "cross-config rewind must restore snapshot config"
        );
        assert_eq!(
            format!("{:?}", scratch_diff.scene()),
            format!("{:?}", live.scene()),
            "cross-config rewind must produce identical Scene geometry"
        );

        for &a in &[1.1, -0.7, 0.4, -0.9, 0.2] {
            let live_snap = live
                .step(InvertedPendulumAction::new(a))
                .expect("live step");
            let same_snap = scratch_same
                .step(InvertedPendulumAction::new(a))
                .expect("scratch_same step");
            let diff_snap = scratch_diff
                .step(InvertedPendulumAction::new(a))
                .expect("scratch_diff step");
            assert_eq!(same_snap.observation, live_snap.observation);
            assert_eq!(diff_snap.observation, live_snap.observation);
            assert_eq!(diff_snap.reward, live_snap.reward);
            assert_eq!(diff_snap.status, live_snap.status);
        }

        // Subsequent reset() on scratch_diff must also draw identically to live under cfg_a.
        let live_next = live.reset().expect("live reset");
        let diff_next = scratch_diff.reset().expect("scratch_diff reset");
        assert_eq!(
            diff_next.observation, live_next.observation,
            "post-rewind reset on cross-config instance must match live instance bit-for-bit"
        );
    }

    /// Regression test for Rapier 0.36's shortened auto-sleep timer (`0.5 s`):
    /// an unactuated inverted pendulum starting near vertical must fall under
    /// gravity rather than going to sleep upright for all `max_steps`.
    #[test]
    fn zero_action_never_sleeps_upright_across_seeds() {
        let seeds = [
            14_671_514_644_920_108_195_u64,
            12_837_810_606_046_708_234,
            5_562_072_687_316_261_732,
            2_425_907_684_317_822_586,
            18_058_549_785_897_366_441,
        ];
        for seed in seeds {
            let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
                seed,
                ..Default::default()
            })
            .expect("valid config");
            env.reset().expect("reset");
            let mut steps = 0usize;
            let mut ended = EpisodeStatus::Running;
            while steps < env.config.max_steps {
                let snap = env.step(InvertedPendulumAction::new(0.0)).expect("step");
                steps += 1;
                if snap.status.is_done() {
                    ended = snap.status;
                    break;
                }
            }
            assert_eq!(
                ended,
                EpisodeStatus::Terminated,
                "seed {seed} stayed upright for {steps} steps with zero action (auto-sleep regression)"
            );
            assert!(
                steps < 300,
                "seed {seed} took {steps} steps to fall under zero action"
            );
        }
    }

    /// Regression test for over-constrained revolute impulse joints: keeping
    /// the pole's inverse inertia full-rank prevents the locked angular rows'
    /// effective mass from degenerating to floating-point noise (`~1e-20`) and
    /// injecting `1e5`-scale phantom impulses that lock the free hinge axis.
    #[test]
    fn revolute_joint_stays_unlocked_and_well_conditioned() {
        let mut env = InvertedPendulum::with_config(InvertedPendulumConfig {
            seed: 5_562_072_687_316_261_732,
            termination: TerminationMode::Never,
            ..Default::default()
        })
        .expect("valid config");
        env.reset().expect("reset");

        for step in 0..250 {
            let u = if step % 2 == 0 { 1.5 } else { -1.5 };
            let snap = env.step(InvertedPendulumAction::new(u)).expect("step");
            assert!(snap.observation.is_finite());

            let joint = env
                .world
                .impulse_joints
                .get(env.state.joint)
                .expect("revolute joint exists");
            for (dof, &imp) in joint.impulses.iter().enumerate() {
                assert!(
                    imp.is_finite() && imp.abs() < 100.0,
                    "step {step} dof {dof} impulse blew up to {imp}"
                );
            }
            let pole_rot = env.world.body(env.state.pole).rotation();
            assert!(
                pole_rot.x.abs() < 1e-4 && pole_rot.z.abs() < 1e-4,
                "step {step}: pole rotated out of xz-plane: {pole_rot:?}"
            );
        }

        // Hinge must still respond dynamically to a cart impulse after 250 steps.
        let before = env.observe().pole_angular_velocity();
        let after = env
            .step(InvertedPendulumAction::new(3.0))
            .expect("step")
            .observation
            .pole_angular_velocity();
        assert!(
            (after - before).abs() > 0.05,
            "hinge stopped responding to cart acceleration: before={before}, after={after}"
        );
    }

    /// Rewinding to a healthy `PhysicsSnapshot` after a candidate rollout
    /// triggers Rapier 0.36 quarantine must clear the quarantine latch and
    /// reproduce an un-diverged continuation bit-for-bit.
    #[test]
    fn checkpoint_rewind_recovers_from_quarantined_diverged_rollout() {
        let cfg = InvertedPendulumConfig {
            seed: 42,
            ..Default::default()
        };
        let mut env = InvertedPendulum::with_config(cfg.clone()).expect("valid config");
        let mut reference = InvertedPendulum::with_config(cfg).expect("valid config");
        env.reset().expect("reset");
        reference.reset().expect("reset");

        let checkpoint = env.checkpoint();

        // Corrupt the live world and step into Rapier 0.36 quarantine.
        let cart = env.state.cart;
        env.world
            .body_mut(cart)
            .set_linvel(Vector::new(f32::NAN, 0.0, 0.0), true);
        let diverged = env.step(InvertedPendulumAction::new(0.5)).expect("step");
        assert!(!env.world.motion_is_finite());
        assert_eq!(diverged.status, EpisodeStatus::Terminated);
        assert_eq!(diverged.reward.0, 0.0);

        // Rewind to the healthy checkpoint and verify exact parity with `reference`.
        env.rewind(&checkpoint);
        assert!(env.world.motion_is_finite());
        for a in [0.5, -0.3, 0.2, -0.1, 0.4] {
            let s_env = env.step(InvertedPendulumAction::new(a)).expect("step");
            let s_ref = reference
                .step(InvertedPendulumAction::new(a))
                .expect("step");
            assert_eq!(s_env.observation, s_ref.observation);
            assert_eq!(s_env.reward, s_ref.reward);
            assert_eq!(s_env.status, s_ref.status);
        }
    }
}

#[cfg(test)]
mod scene_tests {
    use rlevo_core::environment::Environment;
    use rlevo_core::render::{Point3, Primitive, SceneSource, Shape3D};

    use super::{InvertedPendulum, InvertedPendulumConfig};

    /// The cart is drawn as a 3-D box, the pole as a Z-aligned 3-D capsule
    /// standing above the cart top face in `+z`, with `x_position` and camera
    /// tracking on `cart`.
    #[test]
    fn inverted_pendulum_draws_3d_cart_pole_x_position_and_camera_target() {
        let config = InvertedPendulumConfig::default();
        let mut env = InvertedPendulum::with_config(config.clone()).expect("valid config");
        env.reset().expect("reset");
        let scene = env.scene();
        assert_eq!(scene.camera_target(), Some("cart"));

        let part = |name: &str| scene.parts().find(|(n, _)| *n == name).map(|(_, p)| p);
        let Some(Primitive::Body3D {
            shape: cart_shape,
            pose: cart_pose,
            ..
        }) = part("cart")
        else {
            panic!("expected Body3D for cart");
        };
        assert_eq!(cart_shape, &Shape3D::cuboid(config.cart_half_extents));

        let Some(Primitive::Body3D {
            shape: pole_shape,
            pose: pole_pose,
            ..
        }) = part("pole")
        else {
            panic!("expected Body3D for pole");
        };
        let half_len = config.pole_length * 0.5;
        assert_eq!(
            pole_shape,
            &Shape3D::capsule(
                Point3::new(0.0, 0.0, -half_len),
                Point3::new(0.0, 0.0, half_len),
                config.pole_radius,
            )
        );
        let cart_top_z = cart_pose.position.z + config.cart_half_extents[2];
        assert!(
            pole_pose.position.z > cart_top_z,
            "pole centre ({}) must stand above cart top face ({cart_top_z})",
            pole_pose.position.z
        );

        let Some(Primitive::Scalar { values, names, .. }) = part("x_position") else {
            panic!("expected Scalar for x_position");
        };
        assert_eq!(names.as_slice(), &[] as &[String]);
        assert_eq!(values.len(), 1);
        assert!((values[0] - f64::from(cart_pose.position.x)).abs() < 1e-6);
    }
}
