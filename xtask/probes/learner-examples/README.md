# learner-examples

An outside-in probe: a learner copying `rlevo`'s release-gating example
chapters under `docs/examples/` into standalone crates outside the workspace,
building them in `--release` against the packaged crates, and verifying their
reproducible `RESULT` sentinels.

Every test and example run inside the workspace resolves siblings by path and
inherits workspace `[dev-dependencies]`. Research software documentation and
example code routinely drift out of sync with library code (Tan et al., 2024),
and deep reinforcement learning evaluations are notoriously sensitive to
configuration and implementation regressions (Henderson et al., 2018; Pineau et
al., 2021; Patterson et al., 2024). This probe enforces both documentation
accuracy and outside-in end-to-end execution on every pull request.

```bash
cargo xtask probe learner-examples
```

## What it checks

Before anything is packaged or stepped, `listing::check_versions` verifies that
every `rlevo` dependency line in `README.md`, `crates/rlevo/src/lib.rs`,
`docs/examples/*.md`, and `templates/rlevo-algo/*/Cargo.toml.liquid` (plus
`--tag` in `templates/rlevo-algo/README.md`) matches the release this checkout
builds; a mismatch aborts the run immediately.

1. **Step 1 (`chapters`, fail-fast pre-stage):** Every chapter under
   `docs/examples/*.md` (excluding any directory `README.md`) is registered,
   opens with the five required level-two headings in order (`What it is`,
   `How it was built`, `Why rlevo`, `Reproduce`, `Next`; optional trailing
   `References`) with non-empty bodies, links its real `.rs` files, declares an
   exact fail-closed `[dependencies]` block in `## Reproduce`, gives a
   per-example `cargo run` line carrying every required feature, and records
   each example's machine and backend in its results table.
2. **Step 2 (`manifests`, fail-fast pre-stage):** Every example target name is
   `snake_case` and `<= 24` chars (`docs/rules.md` §2), matches
   `crates/rlevo/Cargo.toml` on canonical path and `required-features`, and
   contains no `mod common`, workspace-internal crate imports, direct member
   crate paths, or unnamed default Burn devices.
3. **Step 3 (`models`, fail-fast pre-stage):** Enforces ADR 0094's
   hand-rolled-model rule: no local `impl` of `DqnModel`, `PpoValue`,
   `DeterministicPolicy`, or `ContinuousQ` unless opted out via leading
   frontmatter `purpose: byoa` or explained in `## How it was built`.
4. **Steps 4–15 (`<name>:deps`, `<name>:build`, `<name>:run`):** Packages the
   workspace once, shares **one `CARGO_TARGET_DIR`** across all four scratch
   crates (`frozen_lake_planner`, `inverted_pendulum_mpc`, `erl_pendulum`,
   `memetic_grad_rosenbrock`), resolves each against the stage with zero
   forbidden direct dependencies (`burn`, `rand`, `serde`, `rayon`,
   `parking_lot`), compiles each `.rs` file byte-for-byte unedited as
   `src/main.rs` in `--release`, runs the binary, and validates its
   `RESULT <name> ...` sentinel line.

## Files

| File | What it is |
|------|------------|
| `Cargo.toml.template` | package table stamped per example with `{{example_name}}` and `[workspace]`; `xtask` appends `[dependencies]` |

The implementation lives in `xtask/src/commands/probe/examples.rs`.

## References

1. Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D. (2018). *Deep Reinforcement Learning that Matters.* AAAI 2018. https://arxiv.org/abs/1709.06560
2. Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A., d'Alché-Buc, F., Fox, E., & Larochelle, H. (2021). *Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program).* Journal of Machine Learning Research, 22(164), 1–20. https://jmlr.org/papers/v22/20-303.html
3. Patterson, A., Neumann, S., White, M., & White, A. (2024). *Empirical Design in Reinforcement Learning.* Journal of Machine Learning Research, 25(318), 1–63. https://arxiv.org/abs/2304.01315
4. Tan, W. S., Wagner, M., & Treude, C. (2024). *Detecting Outdated Code Element References in Software Repository Documentation.* Empirical Software Engineering. https://arxiv.org/abs/2212.01479
