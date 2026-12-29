//! Single-crate integration tests for [`FrameStack`] composition over real
//! environments ([`MemoryEnv`], [`CartPole`]) and [`TimeLimit`] in both nesting
//! orders.
//!
//! Placement (`docs/rules.md` §5): exercises `wrappers::frame_stack` with
//! `wrappers::time_limit`, `grids::memory`, and `classic::cartpole` strictly
//! through `rlevo-environments`'s public API.

use rlevo_core::base::{HostRow, Observation};
use rlevo_core::environment::{Environment, EnvironmentError, EpisodeStatus};
use rlevo_core::render::SceneSource;
use rlevo_environments::classic::cartpole::{CartPole, CartPoleAction, CartPoleConfig};
use rlevo_environments::grids::core::action::GridAction;
use rlevo_environments::grids::core::observation::{GridObservation, OBS_CHANNELS, VIEW_SIZE};
use rlevo_environments::grids::memory::{MemoryConfig, MemoryEnv};
use rlevo_environments::wrappers::{FrameStack, FrameStackObservation, TimeLimit};

fn host_row(obs: &impl HostRow) -> Vec<f32> {
    let mut row = Vec::new();
    obs.write_host_row(&mut row);
    row
}

#[test]
fn test_frame_stack_memory_env_shape_host_row_oracle_and_scene() {
    let inner = MemoryEnv::with_config(MemoryConfig::new(11, 605, 42), false)
        .expect("size-11 MemoryConfig must validate");
    let mut env = FrameStack::<MemoryEnv, 4>::new(inner);

    assert_eq!(
        FrameStackObservation::<GridObservation, 4>::SHAPE,
        &[4, VIEW_SIZE, VIEW_SIZE, OBS_CHANNELS],
        "FrameStack<MemoryEnv, 4> must expose leading-axis shape [4, 7, 7, 3]"
    );

    let snap0 = env.reset().expect("reset must succeed");
    assert_eq!(snap0.status, EpisodeStatus::Running);

    // HostRow fast path must not write to scratch, and write_host_row must
    // append 4 * 7 * 7 * 3 = 588 finite values without clearing prefix bytes.
    let mut scratch = Vec::new();
    assert!(
        snap0.observation.row_is_finite(&mut scratch),
        "GridObservation stack must be finite"
    );
    assert!(
        scratch.is_empty(),
        "FrameStackObservation::row_is_finite must preserve GridObservation's zero-write fast path"
    );

    let mut row = vec![-1.0_f32];
    snap0.observation.write_host_row(&mut row);
    assert_eq!(
        row.len(),
        1 + 4 * VIEW_SIZE * VIEW_SIZE * OBS_CHANNELS,
        "write_host_row must append 588 floats without clearing existing prefix"
    );
    assert!(
        row[1..].iter().all(|v| v.is_finite()),
        "every stacked grid host-row value must be finite"
    );

    // Forwarded SceneSource matches inner MemoryEnv.
    let scene0 = env.scene();
    assert!(!scene0.is_empty(), "MemoryEnv scene must be non-empty");
    assert_eq!(
        scene0,
        env.inner().scene(),
        "FrameStack::scene must forward MemoryEnv::scene verbatim"
    );

    // Drive the deterministic MemoryEnv oracle to termination:
    // Forward * (size - 3), turn toward match_pos, Forward, Done.
    let size = env.inner().size();
    let mid = i32::try_from(size / 2).expect("small grid size fits in i32");
    let mut emitted = vec![host_row(snap0.observation.latest())];
    for _ in 0..(size - 3) {
        let s = env.step(GridAction::Forward).expect("corridor step");
        assert_eq!(s.status, EpisodeStatus::Running);
        emitted.push(host_row(s.observation.latest()));
    }
    let turn = if env.inner().match_pos().1 < mid {
        GridAction::TurnLeft
    } else {
        GridAction::TurnRight
    };
    let turned = env.step(turn).expect("turn step");
    assert_eq!(turned.status, EpisodeStatus::Running);
    emitted.push(host_row(turned.observation.latest()));
    let decision = env.step(GridAction::Forward).expect("decision-cell step");
    assert_eq!(decision.status, EpisodeStatus::Running);
    emitted.push(host_row(decision.observation.latest()));

    // The stacked row is the last four emitted grid rows, oldest first.
    let window = &emitted[emitted.len() - 4..];
    assert_ne!(
        window[0], window[3],
        "the window must hold differing frames, or the order check is vacuous"
    );
    assert_eq!(
        host_row(&decision.observation),
        window.concat(),
        "stacked host row must concatenate the last four grid rows oldest-first"
    );

    let done = env.step(GridAction::Done).expect("answer step");
    assert_eq!(
        done.status,
        EpisodeStatus::Terminated,
        "oracle Done facing matching fork object must terminate"
    );
    assert!(
        f32::from(done.reward) > 0.0,
        "oracle must earn positive success reward, got {:?}",
        done.reward
    );
    assert_eq!(
        env.scene(),
        env.inner().scene(),
        "FrameStack::scene must match inner MemoryEnv at termination"
    );

    // Post-terminal contract holds through the wrapper.
    let err = env
        .step(GridAction::Forward)
        .expect_err("step after termination must fail");
    assert!(
        matches!(
            err,
            EnvironmentError::StepAfterEpisodeEnd {
                status: EpisodeStatus::Terminated
            }
        ),
        "expected StepAfterEpisodeEnd(Terminated), got {err:?}"
    );
}

#[test]
fn test_time_limit_wrapping_frame_stack_composition() {
    let cartpole = CartPole::with_config(CartPoleConfig::default()).expect("valid CartPole config");
    let mut env: TimeLimit<FrameStack<CartPole, 4>> =
        TimeLimit::new(FrameStack::<CartPole, 4>::new(cartpole), 3);

    let s0 = env.reset().expect("reset must succeed");
    assert_eq!(s0.observation.frames().len(), 4);
    assert_eq!(
        env.scene(),
        env.inner().inner().scene(),
        "SceneSource must forward through TimeLimit<FrameStack<CartPole, 4>>"
    );

    assert_eq!(
        env.step(CartPoleAction::Right).expect("step 1").status,
        EpisodeStatus::Running
    );
    assert_eq!(
        env.step(CartPoleAction::Left).expect("step 2").status,
        EpisodeStatus::Running
    );
    let s3 = env.step(CartPoleAction::Right).expect("step 3");
    assert_eq!(
        s3.status,
        EpisodeStatus::Truncated,
        "outer TimeLimit must truncate at step cap"
    );

    // Rejected post-truncation step preserves TimeLimit::steps() and inner CartPole scene.
    let steps_before = env.steps();
    let scene_before = env.inner().inner().scene();
    let err = env
        .step(CartPoleAction::Left)
        .expect_err("step after truncation must be rejected");
    assert!(
        matches!(
            err,
            EnvironmentError::StepAfterEpisodeEnd {
                status: EpisodeStatus::Truncated
            }
        ),
        "expected StepAfterEpisodeEnd(Truncated), got {err:?}"
    );
    assert_eq!(
        env.steps(),
        steps_before,
        "rejected post-truncation step must not advance TimeLimit::steps()"
    );
    assert_eq!(
        env.inner().inner().scene(),
        scene_before,
        "rejected post-truncation step must leave inner CartPole state untouched"
    );

    // Reset re-opens both wrappers cleanly.
    env.reset().expect("reset must reopen composed pair");
    assert_eq!(env.steps(), 0);
    assert_eq!(
        env.step(CartPoleAction::Right)
            .expect("fresh episode step 1")
            .status,
        EpisodeStatus::Running
    );
}

#[test]
fn test_frame_stack_wrapping_time_limit_composition() {
    let cartpole = CartPole::with_config(CartPoleConfig::default()).expect("valid CartPole config");
    let mut env: FrameStack<TimeLimit<CartPole>, 4> =
        FrameStack::<TimeLimit<CartPole>, 4>::new(TimeLimit::new(cartpole, 3));

    let s0 = env.reset().expect("reset must succeed");
    assert_eq!(s0.observation.frames().len(), 4);
    assert_eq!(
        env.scene(),
        env.inner().inner().scene(),
        "SceneSource must forward through FrameStack<TimeLimit<CartPole>, 4>"
    );

    assert_eq!(
        env.step(CartPoleAction::Right).expect("step 1").status,
        EpisodeStatus::Running
    );
    assert_eq!(
        env.step(CartPoleAction::Left).expect("step 2").status,
        EpisodeStatus::Running
    );
    let s3 = env.step(CartPoleAction::Right).expect("step 3");
    assert_eq!(
        s3.status,
        EpisodeStatus::Truncated,
        "outer FrameStack must pass inner TimeLimit's Truncated status through unchanged"
    );

    // Rejected post-truncation step preserves inner TimeLimit::steps() and CartPole state.
    let steps_before = env.inner().steps();
    let scene_before = env.inner().inner().scene();
    let err = env
        .step(CartPoleAction::Left)
        .expect_err("step after truncation must be rejected");
    assert!(
        matches!(
            err,
            EnvironmentError::StepAfterEpisodeEnd {
                status: EpisodeStatus::Truncated
            }
        ),
        "expected StepAfterEpisodeEnd(Truncated), got {err:?}"
    );
    assert_eq!(
        env.inner().steps(),
        steps_before,
        "rejected post-truncation step must not advance inner TimeLimit::steps()"
    );
    assert_eq!(
        env.inner().inner().scene(),
        scene_before,
        "rejected post-truncation step must leave inner CartPole state untouched"
    );

    // Reset re-opens both wrappers cleanly.
    env.reset().expect("reset must reopen composed pair");
    assert_eq!(env.inner().steps(), 0);
    assert_eq!(
        env.step(CartPoleAction::Right)
            .expect("fresh episode step 1")
            .status,
        EpisodeStatus::Running
    );
}
