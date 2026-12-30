# Outside-In Probes (`xtask/probes/`)

Every probe builds one or more small crates **outside the workspace** against
the crates produced by `cargo package --workspace --no-verify`, proving that
consumers who run `cargo add rlevo` (and `rlevo-rerun` when recording) see a
working public API with zero workspace-internal leaks.

`PROBES` in `xtask/src/commands/probe/mod.rs` is the single source of truth;
`assert_probes_are_registered` enforces that every subdirectory here (and every
seam under `templates/rlevo-algo/`) has a matching row in `PROBES`, and
`.github/workflows/crate-tests.yml` generates its parallel PR matrix from
`cargo xtask probe --list`.

## Probe Taxonomy

| Family | Directories / Location | Audience & Purpose |
|--------|------------------------|--------------------|
| **Author contract walks (`byoe-*`, `byoa-*`)** | `byoe-1-thermostat/`, `byoe-1-tank-farm/`, `byoe-2/`, `byoa-1a/`, `byoa-1b/` | Step-by-step contract walks for outside authors implementing `Environment`, `Landscape`, `Agent`, or `Strategy`, including JSON export, `RerunSink` streaming (`rlevo` + `rlevo-rerun`), and `.rrd` read-back verification (`tests/verify.rs`). |
| **Starter templates (`rlevo-algo-*`)** | `templates/rlevo-algo/{agent,environment,strategy}/` | The friction-free `cargo generate` starter crates, rendered by `xtask`, built, `clippy -D warnings` linted, tested, and run. |
| **Learner walks (`learner-*`)** | `learner-1/`, `learner-examples/` | Copy-as-written verification of public documentation: `README.md` Quick Start (`learner-1`) and `docs/examples/*.md` release-gating chapters (`learner-examples`, shared-`target_dir` `--release` builds & sentinel checks). |
| **Dependency measurements (`consumer-*`)** | `consumer-core/`, `consumer-ppo/`, `consumer-umbrella/` | Tracks unique package count, Burn package count, and cold build time for key consumer dependency sets. |

Run any probe locally with:

```bash
cargo xtask probe --list
cargo xtask probe <name>
```
