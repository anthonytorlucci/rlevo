# rlevo task runner — canonical commands so example names never get mistyped.
# Install `just` (https://github.com/casey/just), then run `just` to list recipes.
#
# Every example below uses the correct `-p <package>` for the crate that OWNS it
# (examples are auto-discovered per package — see rules.md §11 / ADR 0012).

# List all recipes (default).
default:
    @just --list

# ── Discover examples ────────────────────────────────────────────────────────

# Print the exact, spellable example target names for every package.
list-examples:
    @echo "rlevo:"           && cargo run -q -p rlevo           --example 2>&1 | grep '^ ' || true
    @echo "rlevo-examples:"  && cargo run -q -p rlevo-examples  --example 2>&1 | grep '^ ' || true
    @echo "---"
    @echo "run examples using cargo run -p {WORKSPACE} --example {EXAMPLE_NAME}"

# ── rlevo-examples (heavy: Rerun and physics features) ───────────────────────
# Not in default-members; each recipe supplies the required feature flags.

# competitive co-evolution predator–prey arms race on a separable quadratic.
coevo-competitive:
    cargo run --release -p rlevo-examples --example competitive_predator_prey

# cooperative CCGA on 6-D Rastrigin split across two 3-D sub-populations.
coevo-cooperative:
    cargo run --release -p rlevo-examples --example cooperative_ccga_rastrigin

# EDAs: UMDA vs MIMIC on Rosenbrock (dependency capture) + PBIL vs cGA on OneMax
# (probability-vector convergence). Prints model internals each generation.
eda-showcase:
    cargo run --release -p rlevo-examples --example eda_showcase

# PPO training on CartPole streamed to Rerun (.rrd + .rbl blueprint).
rerun-ppo-cartpole:
    cargo run -p rlevo-examples --features rerun --example rerun_ppo_cartpole --release

# Evolutionary optimization on 2-D Sphere streamed to Rerun (.rrd + .rbl blueprint).
rerun-sphere:
    cargo run -p rlevo-examples --features rerun --example rerun_sphere_landscape --release

# ── viz-examples CI targets ─────────────────────────────────────────────────

build-vis-examples:
    cargo build -p rlevo-examples --examples \
        --features rerun,box2d,locomotion

clippy-vis-examples:
    cargo clippy -p rlevo-examples --examples \
        --features rerun,box2d,locomotion \
        -- -D warnings

# ── Common checks ────────────────────────────────────────────────────────────
lint:
    cargo clippy --all-targets --all-features
