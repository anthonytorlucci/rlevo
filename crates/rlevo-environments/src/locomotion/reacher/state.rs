//! Physics state for the [`super::Reacher`] environment.
//!
//! [`ReacherState`] holds the `Rapier3D` handles needed to read and drive the
//! simulation, plus a small amount of data that the environment caches between
//! steps for observation extraction. The `Rapier3DWorld` itself lives on the
//! [`super::Reacher`] struct because it is not `Clone`.

use rapier3d::prelude::{MultibodyJointHandle, RigidBodyHandle};

use super::observation::ReacherObservation;

/// Physics state for [`super::Reacher`] — body + joint handles plus the cached
/// target position and last observation. The non-`Clone` world lives on the
/// env struct directly.
///
/// Both revolute-z joints live in Rapier's `MultibodyJointSet` (reduced
/// coordinates, matching `Swimmer` and `MuJoCo`'s generalised coordinates)
/// rather than `ImpulseJointSet`, keeping the 2-link arm algebraically in the
/// xy-plane without over-constraining body rotational DOFs.
#[derive(Debug, Clone)]
pub struct ReacherState {
    /// Handle to the link 1 (upper-arm) rigid body. Its orientation encodes the shoulder angle
    /// `$\theta_1$`; its angular velocity gives `$\dot{\theta}_1$`.
    pub link1: RigidBodyHandle,
    /// Handle to the link 2 (forearm) rigid body. Its orientation encodes the world-frame angle
    /// `$\theta_{\text{world2}}$`; the relative elbow angle is
    /// `$\theta_2 = \theta_{\text{world2}} - \theta_1$`. The fingertip lies at body-local
    /// `(+link2_length/2, 0, 0)`.
    pub link2: RigidBodyHandle,
    /// Handle to the fixed target body. Its world-frame translation is
    /// `[target_xy[0], target_xy[1], 0.0]`.
    pub target: RigidBodyHandle,
    /// Multibody-joint handle for the shoulder revolute joint (root → link1,
    /// axis = world-z). Torque `$\tau[0]$` is applied here.
    pub shoulder: MultibodyJointHandle,
    /// Multibody-joint handle for the elbow revolute joint (link1 → link2,
    /// axis = world-z). Torque `$\tau[1]$` is applied here.
    pub elbow: MultibodyJointHandle,
    /// Cached target position `[x, y]` in metres, sampled at reset. Kept
    /// here to avoid querying the physics world on every observation
    /// extraction — the target body is fixed and never moves within an
    /// episode.
    pub target_xy: [f32; 2],
    /// Most recent observation extracted after the last `step` (or `reset`);
    /// the observation itself is produced by the environment's emission model
    /// (ADR 0047). Set to `ReacherObservation::default()` (all zeros) before
    /// the first observation is extracted.
    pub last_obs: ReacherObservation,
}
