//! Scripted rollout of [`PixelGridEnv`] showing the modality change.
//!
//! The environment's true latent is a compact rank-1 pair of cell indices `(agent, goal)`, but the
//! observation the agent receives is a rank-3 `$20 \times 20 \times 3$` RGB image rendered by
//! `PixelGridState::project`. This example walks the optimal 8-step path to the goal and, at each step,
//! prints:
//!
//! - the latent `(agent, goal)` cell indices and `(row, col)` coordinates (the rank-1 state),
//! - the projected image's rank, shape, and pixel count (the rank-3 observation), and
//! - the termination reward once the agent reaches the goal.
//!
//! Run with:
//!
//! ```bash
//! cargo run -p rlevo --example pixel_grid
//! ```

use rlevo_core::base::Observation;
use rlevo_core::environment::Environment;
use rlevo_environments::pixel_grid::{
    GRID_SIDE, PixelGridAction, PixelGridConfig, PixelGridEnv, PixelObservation,
};

/// Optimal path for the default fixed layout: agent at cell 0 (top-left),
/// goal at cell 24 (bottom-right) — four Downs then four Rights.
const SCRIPT: [PixelGridAction; 8] = [
    PixelGridAction::Down,
    PixelGridAction::Down,
    PixelGridAction::Down,
    PixelGridAction::Down,
    PixelGridAction::Right,
    PixelGridAction::Right,
    PixelGridAction::Right,
    PixelGridAction::Right,
];

const fn coords(cell: u32) -> (usize, usize) {
    let idx = cell as usize;
    (idx / GRID_SIDE, idx % GRID_SIDE)
}

fn main() {
    let shape = <PixelObservation as Observation>::SHAPE;
    println!(
        "PixelGridEnv scripted rollout — observation is rank {} {:?} over a rank-1 [2] state",
        shape.len(),
        shape,
    );

    let mut env = PixelGridEnv::with_config(PixelGridConfig::new(100, 0, false), false)
        .expect("valid config");
    let snap = env.reset().expect("reset");

    let agent = env.state().agent();
    let goal = env.state().goal();
    println!(
        "\ninitial state — latent (agent={agent} {:?}, goal={goal} {:?})",
        coords(agent),
        coords(goal),
    );
    println!(
        "projected image: {} pixels (= {:?})",
        snap.observation.pixels().len(),
        shape
    );

    for (i, action) in SCRIPT.iter().enumerate() {
        let snap = env.step(*action).expect("step");
        let agent = env.state().agent();
        let goal = env.state().goal();
        println!(
            "step {:>2} action={action:?} — latent (agent={agent} {:?}, goal={goal} {:?}), image {} pixels (= {:?})",
            i + 1,
            coords(agent),
            coords(goal),
            snap.observation.pixels().len(),
            shape,
        );
        if snap.status.is_done() {
            let reward = f32::from(snap.reward);
            println!("terminated after {} steps with reward = {reward:.4}", i + 1);
            return;
        }
    }

    println!("script exhausted without terminating (this should not happen).");
}
