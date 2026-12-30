//! Consumer-copyable example verification (`learner-examples`).
//!
//! Verifies every release-gating example chapter under `docs/examples/` and
//! its corresponding `crates/rlevo/examples/<family>/<name>.rs` programs from
//! outside the workspace against packaged crates:
//!
//! 1. **Step 1 (`chapters`):** `docs/examples/*.md` matches [`CHAPTERS`]
//!    exhaustively, keeps the five required `##` headings in order (with an
//!    optional trailing `## References`), links each `.rs` file, declares an
//!    exact fail-closed `[dependencies]` block in `## Reproduce`, gives a
//!    per-example `cargo run` line carrying every required feature, and records
//!    each example's machine and backend in its results table.
//! 2. **Step 2 (`manifests`):** Every target name is `snake_case` and
//!    `<= 24` chars, matches `crates/rlevo/Cargo.toml` on canonical path and
//!    `required-features`, and contains no workspace-internal imports, sibling
//!    modules, or unnamed default burn devices.
//! 3. **Step 3 (`models`):** Enforces ADR 0094's hand-rolled-model rule on
//!    stripped Rust tokens (no local `impl` of `DqnModel`, `PpoValue`,
//!    `DeterministicPolicy`, or `ContinuousQ` unless opted out via leading
//!    frontmatter `purpose: byoa` or explained in `## How it was built`).
//! 4. **Steps 4–15 (`<name>:deps`, `<name>:build`, `<name>:run`):** Packages
//!    the workspace once, shares one `CARGO_TARGET_DIR` across all four
//!    consumer scratch crates, resolves each against the stage with zero
//!    forbidden direct dependencies, compiles each unedited `.rs` file as
//!    `src/main.rs` in `--release`, runs the binary, and validates its
//!    `RESULT <name> ...` sentinel fields.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::{Context as _, Result};
use tracel_xtask::prelude::*;

use super::stage::{self, ProbeEnv, Stage, Workspace};
use super::walk::{self, Outcome};
use super::{Report, Verdict, listing};

/// Maximum example target name length (`docs/rules.md` §2).
const MAX_EXAMPLE_NAME_LEN: usize = 24;

/// Crates an example must never ask a consumer to add by hand.
const FORBIDDEN_DEPS: &[&str] = &["burn", "rand", "serde", "rayon", "parking_lot"];

/// Required level-two chapter headings, in order.
const REQUIRED_HEADINGS: [&str; 5] = [
    "## What it is",
    "## How it was built",
    "## Why rlevo",
    "## Reproduce",
    "## Next",
];

/// Optional trailing level-two heading permitted after `## Next`.
const OPTIONAL_TRAILING_HEADING: &str = "## References";

/// ADR 0094 default-network traits governed by the hand-rolled-model rule.
const DEFAULT_MODEL_TRAITS: [&str; 4] =
    ["DqnModel", "PpoValue", "DeterministicPolicy", "ContinuousQ"];

/// Workspace-internal crate prefixes forbidden inside consumer-copyable examples.
const FORBIDDEN_MEMBER_PREFIXES: &[&str] = &[
    "rlevo_core::",
    "rlevo_environments::",
    "rlevo_evolution::",
    "rlevo_hybrid::",
    "rlevo_harness::",
    "rlevo_reinforcement_learning::",
];

/// Prefix for every step line emitted by `learner-examples`.
const STEP_PREFIX: &str = "EXAMPLE-STEP";

/// Registered chapters under `docs/examples/`.
const CHAPTERS: &[&str] = &[
    "docs/examples/planning_and_mpc.md",
    "docs/examples/erl_and_memetic_gradients.md",
];

/// Sentinel validation rule for one release-gating example.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SentinelRule {
    FrozenLakePlanner,
    InvertedPendulumMpc,
    ErlPendulum,
    MemeticGradRosenbrock,
}

/// One consumer-copyable example verified by `learner-examples`.
struct ExampleSpec {
    name: &'static str,
    source: &'static str,
    chapter: &'static str,
    required_features: &'static [&'static str],
    extra_deps: &'static [(&'static str, &'static str)],
    sentinel: SentinelRule,
}

/// Release-gating examples walked by `learner-examples`.
const EXAMPLES: &[ExampleSpec] = &[
    ExampleSpec {
        name: "frozen_lake_planner",
        source: "crates/rlevo/examples/planning/frozen_lake_planner.rs",
        chapter: "docs/examples/planning_and_mpc.md",
        required_features: &[],
        extra_deps: &[],
        sentinel: SentinelRule::FrozenLakePlanner,
    },
    ExampleSpec {
        name: "inverted_pendulum_mpc",
        source: "crates/rlevo/examples/planning/inverted_pendulum_mpc.rs",
        chapter: "docs/examples/planning_and_mpc.md",
        required_features: &["locomotion"],
        extra_deps: &[],
        sentinel: SentinelRule::InvertedPendulumMpc,
    },
    ExampleSpec {
        name: "erl_pendulum",
        source: "crates/rlevo/examples/hybrid/erl_pendulum.rs",
        chapter: "docs/examples/erl_and_memetic_gradients.md",
        required_features: &[],
        extra_deps: &[],
        sentinel: SentinelRule::ErlPendulum,
    },
    ExampleSpec {
        name: "memetic_grad_rosenbrock",
        source: "crates/rlevo/examples/hybrid/memetic_grad_rosenbrock.rs",
        chapter: "docs/examples/erl_and_memetic_gradients.md",
        required_features: &[],
        extra_deps: &[],
        sentinel: SentinelRule::MemeticGradRosenbrock,
    },
];

/// Fixed total step count: 3 pre-stage checks + 3 steps per example.
const TOTAL_STEPS: usize = 3 + 3 * EXAMPLES.len();

/// Run the full `learner-examples` probe.
///
/// Pre-stage checks (Steps 1–3) fail fast before paying workspace packaging
/// and release compilation costs. Once staged, all four examples share one
/// `CARGO_TARGET_DIR` and run independently so one CI run reports every broken
/// example.
pub(super) fn run(workspace: &Workspace, template_dir: &Path, run_dir: &Path) -> Result<Report> {
    let mut lines = Vec::with_capacity(TOTAL_STEPS);
    let mut first_failed: Option<usize> = None;

    // Pre-stage Steps 1–3: fail fast before packaging or compiling.
    let step1 = check_all_chapters(&workspace.root)?;
    record_step(&mut lines, &mut first_failed, 1, "chapters", &step1);
    if first_failed.is_some() {
        return Ok(early_report(lines, first_failed));
    }

    let step2 = check_all_manifests(workspace)?;
    record_step(&mut lines, &mut first_failed, 2, "manifests", &step2);
    if first_failed.is_some() {
        return Ok(early_report(lines, first_failed));
    }

    let step3 = check_all_models(&workspace.root)?;
    record_step(&mut lines, &mut first_failed, 3, "models", &step3);
    if first_failed.is_some() {
        return Ok(early_report(lines, first_failed));
    }

    // Stage workspace once and share one target directory across all examples.
    let decoy_head = stage::init_decoy_repo(run_dir)?;
    let stage = stage::stage(workspace, run_dir)?;
    let probe_env = ProbeEnv {
        decoy_head,
        packaged_vcs: stage::packaged_harness_vcs(&stage)?,
    };
    let target_dir = run_dir.join("target");
    let manifest_template = fs::read_to_string(template_dir.join("Cargo.toml.template"))
        .with_context(|| {
            format!(
                "no manifest template at {}",
                template_dir.join("Cargo.toml.template").display()
            )
        })?;

    let mut staged_crates: Vec<String> = stage
        .crates
        .iter()
        .map(|(name, version)| format!("{name} {version}"))
        .collect();
    staged_crates.sort();
    let facts = vec![
        ("staged rlevo crates", staged_crates.join(", ")),
        ("decoy HEAD", probe_env.decoy_head.clone()),
        ("packaged harness VCS", probe_env.packaged_vcs_fact()),
        ("toolchain", stage::toolchain(run_dir)),
    ];

    for (index, example) in EXAMPLES.iter().enumerate() {
        run_single_example(
            workspace,
            example,
            &manifest_template,
            &stage,
            &probe_env,
            run_dir,
            &target_dir,
            4 + 3 * index,
            &mut lines,
            &mut first_failed,
        )?;
    }

    let verdict = first_failed.map_or(Verdict::Passes, |step| Verdict::FailsAt {
        step,
        of: TOTAL_STEPS,
    });
    Ok(Report {
        lines,
        facts,
        verdict,
    })
}

/// Run the 3 steps (`deps`, `build`, `run`) for one example, emitting fixed
/// step numbers and skipping downstream sub-steps on failure.
// Single internal orchestration helper passing the shared staging handles.
#[allow(clippy::too_many_arguments)]
fn run_single_example(
    workspace: &Workspace,
    example: &ExampleSpec,
    manifest_template: &str,
    stage: &Stage,
    probe_env: &ProbeEnv,
    run_dir: &Path,
    target_dir: &Path,
    base_step: usize,
    lines: &mut Vec<String>,
    first_failed: &mut Option<usize>,
) -> Result<()> {
    let deps_label = format!("{}:deps", example.name);
    let build_label = format!("{}:build", example.name);
    let run_label = format!("{}:run", example.name);
    let probe_dir = run_dir.join("examples").join(example.name);

    let deps_outcome = match scaffold_and_resolve(
        workspace,
        example,
        manifest_template,
        stage,
        &probe_dir,
        target_dir,
    ) {
        Ok(outcome) => outcome,
        Err(error) => Outcome::Fail(format!("{error:#}")),
    };
    record_step(lines, first_failed, base_step, &deps_label, &deps_outcome);
    if matches!(deps_outcome, Outcome::Fail(_)) {
        record_step(
            lines,
            first_failed,
            base_step + 1,
            &build_label,
            &Outcome::Fail("skipped (deps failed)".to_string()),
        );
        record_step(
            lines,
            first_failed,
            base_step + 2,
            &run_label,
            &Outcome::Fail("skipped (deps failed)".to_string()),
        );
        return Ok(());
    }

    let build_outcome = build_release(&probe_dir, target_dir)?;
    record_step(
        lines,
        first_failed,
        base_step + 1,
        &build_label,
        &build_outcome,
    );
    if matches!(build_outcome, Outcome::Fail(_)) {
        record_step(
            lines,
            first_failed,
            base_step + 2,
            &run_label,
            &Outcome::Fail("skipped (build failed)".to_string()),
        );
        return Ok(());
    }

    let run_outcome = run_example(example, &probe_dir, target_dir, probe_env)?;
    record_step(lines, first_failed, base_step + 2, &run_label, &run_outcome);
    Ok(())
}

fn early_report(lines: Vec<String>, first_failed: Option<usize>) -> Report {
    let step = first_failed.unwrap_or(1);
    Report {
        lines,
        facts: Vec::new(),
        verdict: Verdict::FailsAt {
            step,
            of: TOTAL_STEPS,
        },
    }
}

fn record_step(
    lines: &mut Vec<String>,
    first_failed: &mut Option<usize>,
    step_num: usize,
    label: &str,
    outcome: &Outcome,
) {
    match outcome {
        Outcome::Pass(detail) => {
            lines.push(format!("{STEP_PREFIX} {step_num} PASS {label} :: {detail}"));
        }
        Outcome::Fail(detail) => {
            lines.push(format!("{STEP_PREFIX} {step_num} FAIL {label} :: {detail}"));
            first_failed.get_or_insert(step_num);
        }
    }
}

// ---------------------------------------------------------------------------
// Step 1: Chapters
// ---------------------------------------------------------------------------

fn check_all_chapters(root: &Path) -> Result<Outcome> {
    let on_disk: BTreeSet<String> = listing::example_chapters(root)?.into_iter().collect();
    let registered: BTreeSet<String> = CHAPTERS.iter().map(|c| (*c).to_string()).collect();

    let mut errors = Vec::new();
    for orphan in on_disk.difference(&registered) {
        errors.push(format!(
            "unregistered example chapter `{orphan}` (add it to CHAPTERS/EXAMPLES in examples.rs)"
        ));
    }
    for missing in registered.difference(&on_disk) {
        errors.push(format!("registered chapter `{missing}` not found on disk"));
    }
    if !errors.is_empty() {
        return Ok(Outcome::Fail(errors.join("; ")));
    }

    for &chapter in CHAPTERS {
        let text = fs::read_to_string(root.join(chapter))
            .with_context(|| format!("could not read {chapter}"))?;
        let examples: Vec<&ExampleSpec> =
            EXAMPLES.iter().filter(|ex| ex.chapter == chapter).collect();
        if let Err(reason) = validate_chapter(chapter, &text, &examples) {
            errors.push(reason);
        }
    }

    if errors.is_empty() {
        Ok(Outcome::Pass(format!(
            "{} chapters verified (5 headings, source links, exact dependencies, cargo run, machine/backend)",
            CHAPTERS.len()
        )))
    } else {
        Ok(Outcome::Fail(errors.join("; ")))
    }
}

fn validate_chapter(
    chapter: &str,
    text: &str,
    examples: &[&ExampleSpec],
) -> std::result::Result<(), String> {
    let body = strip_leading_frontmatter(text);
    let sections = parse_h2_sections(body);
    let headings: Vec<&str> = sections.iter().map(|(h, _)| h.as_str()).collect();

    let valid_headings = headings == REQUIRED_HEADINGS
        || (headings.len() == REQUIRED_HEADINGS.len() + 1
            && headings[..REQUIRED_HEADINGS.len()] == REQUIRED_HEADINGS
            && headings[REQUIRED_HEADINGS.len()] == OPTIONAL_TRAILING_HEADING);
    if !valid_headings {
        return Err(format!(
            "{chapter}: expected level-two headings {REQUIRED_HEADINGS:?} (with optional trailing `{OPTIONAL_TRAILING_HEADING}`), found {headings:?}"
        ));
    }
    for (heading, section_body) in &sections {
        if section_body.trim().is_empty() {
            return Err(format!("{chapter}: section `{heading}` has an empty body"));
        }
    }

    for ex in examples {
        if !body.contains(ex.source) {
            return Err(format!(
                "{chapter}: does not link example source `{}`",
                ex.source
            ));
        }
    }

    let reproduce_body = sections
        .iter()
        .find(|(h, _)| h == "## Reproduce")
        .map(|(_, b)| b.as_str())
        .ok_or_else(|| format!("{chapter}: missing `## Reproduce` section"))?;

    validate_reproduce_toml(chapter, reproduce_body, examples)?;
    validate_reproduce_cargo_run(chapter, reproduce_body, examples)?;
    validate_reproduce_table(chapter, reproduce_body, examples)?;
    Ok(())
}

/// Skip a leading YAML frontmatter block (`---\n...\n---` starting at byte 0).
fn strip_leading_frontmatter(text: &str) -> &str {
    let rest = if let Some(after) = text.strip_prefix("---\n") {
        after
    } else if let Some(after) = text.strip_prefix("---\r\n") {
        after
    } else {
        return text;
    };
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        offset += line.len();
        if line.trim_end_matches(['\r', '\n']) == "---" {
            return &rest[offset..];
        }
    }
    text
}

/// Return the leading YAML frontmatter block (`---\n...\n---` at byte 0), if any.
fn leading_frontmatter(text: &str) -> Option<&str> {
    let rest = text
        .strip_prefix("---\n")
        .or_else(|| text.strip_prefix("---\r\n"))?;
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        if line.trim_end_matches(['\r', '\n']) == "---" {
            return Some(&rest[..offset]);
        }
        offset += line.len();
    }
    None
}

/// Parse `## ` sections outside fenced code blocks as `(heading, body)`.
fn parse_h2_sections(text: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut in_fence = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            if let Some((_, body)) = sections.last_mut() {
                body.push_str(line);
                body.push('\n');
            }
            continue;
        }
        if !in_fence && line.starts_with("## ") {
            sections.push((line.trim_end().to_string(), String::new()));
            continue;
        }
        if let Some((_, body)) = sections.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    sections
}

/// Extract fenced code blocks from a section body as `(language, content)`.
fn fenced_blocks(section: &str) -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    let mut open: Option<(String, String)> = None;
    for line in section.lines() {
        if let Some((lang, mut body)) = open.take() {
            if line.trim_start().starts_with("```") {
                blocks.push((lang, body));
            } else {
                body.push_str(line);
                body.push('\n');
                open = Some((lang, body));
            }
        } else if let Some(info) = line.trim_start().strip_prefix("```") {
            open = Some((info.trim().to_string(), String::new()));
        }
    }
    blocks
}

/// Parsed fail-closed `[dependencies]` block from `## Reproduce`.
#[derive(Debug, PartialEq, Eq)]
struct ParsedDeps {
    keys: BTreeSet<String>,
    rlevo_features: BTreeSet<String>,
}

fn validate_reproduce_toml(
    chapter: &str,
    reproduce: &str,
    examples: &[&ExampleSpec],
) -> std::result::Result<(), String> {
    let blocks = fenced_blocks(reproduce);
    let toml_blocks: Vec<&str> = blocks
        .iter()
        .filter(|(lang, _)| lang.eq_ignore_ascii_case("toml"))
        .map(|(_, body)| body.as_str())
        .collect();
    if toml_blocks.len() != 1 {
        return Err(format!(
            "{chapter}: `## Reproduce` must contain exactly one ```toml block, found {}",
            toml_blocks.len()
        ));
    }
    let toml_block = toml_blocks[0];

    let parsed = parse_reproduce_toml_deps(toml_block)
        .map_err(|err| format!("{chapter}: invalid `## Reproduce` toml block: {err}"))?;

    let mut expected_keys = BTreeSet::from(["rlevo".to_string()]);
    let mut expected_features = BTreeSet::new();
    for ex in examples {
        for &(dep, _) in ex.extra_deps {
            expected_keys.insert(dep.to_string());
        }
        for &feat in ex.required_features {
            expected_features.insert(feat.to_string());
        }
    }

    for key in &parsed.keys {
        if FORBIDDEN_DEPS.contains(&key.as_str()) {
            return Err(format!(
                "{chapter}: `## Reproduce` toml block declares forbidden dependency `{key}`"
            ));
        }
    }
    if parsed.keys != expected_keys {
        return Err(format!(
            "{chapter}: `## Reproduce` toml [dependencies] keys {:?} != expected {:?}",
            parsed.keys, expected_keys
        ));
    }
    if parsed.rlevo_features != expected_features {
        return Err(format!(
            "{chapter}: `## Reproduce` rlevo features {:?} != expected {:?}",
            parsed.rlevo_features, expected_features
        ));
    }
    Ok(())
}

/// Fail-closed parser for a consumer `[dependencies]` TOML snippet.
///
/// Accepts only a `[dependencies]` table header and single-line `crate = "..."`
/// or `crate = { ... }` entries. Rejects subtables (`[dependencies.foo]`),
/// other tables (`[dev-dependencies]`), dotted keys, multi-line inline tables,
/// and any unparsed non-blank line.
fn parse_reproduce_toml_deps(toml: &str) -> std::result::Result<ParsedDeps, String> {
    let mut in_dependencies = false;
    let mut keys = BTreeSet::new();
    let mut rlevo_features = BTreeSet::new();

    for (line_idx, raw_line) in toml.lines().enumerate() {
        let line_no = line_idx + 1;
        let stripped = strip_toml_comment(raw_line)?;
        let line = stripped.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            if line == "[dependencies]" {
                if in_dependencies {
                    return Err(format!("line {line_no}: duplicate `[dependencies]` header"));
                }
                in_dependencies = true;
                continue;
            }
            return Err(format!(
                "line {line_no}: unexpected table header `{line}` (only `[dependencies]` is allowed)"
            ));
        }
        if !in_dependencies {
            return Err(format!(
                "line {line_no}: entry `{line}` appears outside `[dependencies]`"
            ));
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            return Err(format!("line {line_no}: unparsed line `{line}`"));
        };
        let key = raw_key.trim();
        if key.is_empty()
            || key.contains('.')
            || !key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(format!("line {line_no}: invalid dependency key `{key}`"));
        }
        if !keys.insert(key.to_string()) {
            return Err(format!("line {line_no}: duplicate dependency `{key}`"));
        }
        let val = raw_val.trim();
        let features = parse_toml_dep_value(val, line_no)?;
        if key == "rlevo" {
            rlevo_features = features;
        }
    }

    if !in_dependencies {
        return Err("missing `[dependencies]` table header".to_string());
    }
    Ok(ParsedDeps {
        keys,
        rlevo_features,
    })
}

fn strip_toml_comment(line: &str) -> std::result::Result<String, String> {
    let mut out = String::with_capacity(line.len());
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for ch in line.chars() {
        if in_double {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            out.push(ch);
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '#' => break,
                '"' => {
                    in_double = true;
                    out.push(ch);
                }
                '\'' => {
                    in_single = true;
                    out.push(ch);
                }
                _ => out.push(ch),
            }
        }
    }
    if in_double || in_single {
        return Err("unterminated string literal".to_string());
    }
    Ok(out)
}

fn parse_toml_dep_value(
    val: &str,
    line_no: usize,
) -> std::result::Result<BTreeSet<String>, String> {
    if is_single_toml_string(val) {
        return Ok(BTreeSet::new());
    }
    let Some(inner) = val.strip_prefix('{').and_then(|s| s.strip_suffix('}')) else {
        return Err(format!(
            "line {line_no}: expected version string or single-line inline table, found `{val}`"
        ));
    };
    let entries = split_top_level(inner, ',')
        .map_err(|err| format!("line {line_no}: invalid inline table: {err}"))?;
    if entries.is_empty() {
        return Err(format!("line {line_no}: empty inline table"));
    }
    let mut seen_fields = BTreeSet::new();
    let mut features = BTreeSet::new();
    for entry in entries {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let Some((field, field_val)) = entry.split_once('=') else {
            return Err(format!(
                "line {line_no}: unparsed inline-table entry `{entry}`"
            ));
        };
        let field = field.trim();
        let field_val = field_val.trim();
        if field.is_empty()
            || field.contains('.')
            || !field
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(format!(
                "line {line_no}: invalid inline-table key `{field}`"
            ));
        }
        if field_val.is_empty() {
            return Err(format!(
                "line {line_no}: missing value for inline-table key `{field}`"
            ));
        }
        if !seen_fields.insert(field.to_string()) {
            return Err(format!(
                "line {line_no}: duplicate inline-table key `{field}`"
            ));
        }
        if field == "features" {
            let Some(list) = field_val
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
            else {
                return Err(format!(
                    "line {line_no}: expected features array, found `{field_val}`"
                ));
            };
            for item in split_top_level(list, ',')
                .map_err(|err| format!("line {line_no}: invalid features array: {err}"))?
            {
                let item = item.trim();
                if item.is_empty() {
                    continue;
                }
                let unquoted = unquote_toml_string(item).ok_or_else(|| {
                    format!("line {line_no}: expected quoted feature string, found `{item}`")
                })?;
                features.insert(unquoted.to_string());
            }
        }
    }
    if seen_fields.is_empty() {
        return Err(format!("line {line_no}: empty inline table"));
    }
    Ok(features)
}

fn is_single_toml_string(s: &str) -> bool {
    unquote_toml_string(s).is_some()
}

fn unquote_toml_string(s: &str) -> Option<&str> {
    if let Some(inner) = s.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        let mut escaped = false;
        for ch in inner.chars() {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                return None;
            }
        }
        if !escaped {
            return Some(inner);
        }
    } else if let Some(inner) = s.strip_prefix('\'').and_then(|s| s.strip_suffix('\''))
        && !inner.contains('\'')
    {
        return Some(inner);
    }
    None
}

fn split_top_level(input: &str, sep: char) -> std::result::Result<Vec<String>, String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut depth = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;

    for ch in input.chars() {
        if in_double {
            current.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            current.push(ch);
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => {
                    in_double = true;
                    current.push(ch);
                }
                '\'' => {
                    in_single = true;
                    current.push(ch);
                }
                '[' | '{' => {
                    depth += 1;
                    current.push(ch);
                }
                ']' | '}' => {
                    depth = depth
                        .checked_sub(1)
                        .ok_or_else(|| "unbalanced closing delimiter".to_string())?;
                    current.push(ch);
                }
                c if c == sep && depth == 0 => {
                    parts.push(std::mem::take(&mut current));
                }
                _ => current.push(ch),
            }
        }
    }
    if in_double || in_single || depth != 0 {
        return Err("unclosed string or delimiter".to_string());
    }
    if !current.trim().is_empty() {
        parts.push(current);
    }
    Ok(parts)
}

#[derive(Debug, PartialEq, Eq)]
struct CargoRunCmd {
    example: Option<String>,
    features: BTreeSet<String>,
}

fn validate_reproduce_cargo_run(
    chapter: &str,
    reproduce: &str,
    examples: &[&ExampleSpec],
) -> std::result::Result<(), String> {
    let mut cmds = Vec::new();
    for (lang, body) in fenced_blocks(reproduce) {
        if !matches!(
            lang.to_ascii_lowercase().as_str(),
            "bash" | "sh" | "shell" | "console" | ""
        ) {
            continue;
        }
        for line in body.lines() {
            if let Some(cmd) = parse_cargo_run_line(line) {
                cmds.push(cmd);
            }
        }
    }

    for ex in examples {
        let matched = cmds.iter().any(|cmd| {
            cmd.example.as_deref() == Some(ex.name)
                && ex
                    .required_features
                    .iter()
                    .all(|feat| cmd.features.contains(*feat))
        });
        if !matched {
            return Err(format!(
                "{chapter}: `## Reproduce` has no `cargo run` line for `--example {}` with required features {:?}",
                ex.name, ex.required_features
            ));
        }
    }
    Ok(())
}

/// Quote-aware tokenizer for a single shell command line, skipping `#` comments.
fn tokenize_shell_line(line: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;

    for ch in line.chars() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            continue;
        }
        if in_double {
            if escaped {
                current.push(ch);
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            } else {
                current.push(ch);
            }
            continue;
        }
        if escaped {
            current.push(ch);
            in_token = true;
            escaped = false;
            continue;
        }
        match ch {
            '#' if !in_token => break,
            '\\' => {
                escaped = true;
                in_token = true;
            }
            '\'' => {
                in_single = true;
                in_token = true;
            }
            '"' => {
                in_double = true;
                in_token = true;
            }
            c if c.is_whitespace() => {
                if in_token {
                    tokens.push(std::mem::take(&mut current));
                    in_token = false;
                }
            }
            _ => {
                current.push(ch);
                in_token = true;
            }
        }
    }
    if in_single || in_double {
        return None;
    }
    if in_token {
        tokens.push(current);
    }
    Some(tokens)
}

fn parse_cargo_run_line(line: &str) -> Option<CargoRunCmd> {
    let tokens = tokenize_shell_line(line)?;
    if tokens.len() < 2 || tokens[0] != "cargo" || tokens[1] != "run" {
        return None;
    }
    let mut example = None;
    let mut features = BTreeSet::new();
    let mut i = 2usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok == "--" {
            break;
        }
        if tok == "--example" {
            if let Some(val) = tokens.get(i + 1) {
                example = Some(val.clone());
                i += 2;
                continue;
            }
        } else if let Some(val) = tok.strip_prefix("--example=") {
            example = Some(val.to_string());
        } else if tok == "--features" || tok == "-F" {
            if let Some(val) = tokens.get(i + 1) {
                for feat in val.split(|c: char| c == ',' || c.is_whitespace()) {
                    if !feat.is_empty() {
                        features.insert(feat.to_string());
                    }
                }
                i += 2;
                continue;
            }
        } else if let Some(val) = tok
            .strip_prefix("--features=")
            .or_else(|| tok.strip_prefix("-F="))
        {
            for feat in val.split(|c: char| c == ',' || c.is_whitespace()) {
                if !feat.is_empty() {
                    features.insert(feat.to_string());
                }
            }
        }
        i += 1;
    }
    Some(CargoRunCmd { example, features })
}

fn validate_reproduce_table(
    chapter: &str,
    reproduce: &str,
    examples: &[&ExampleSpec],
) -> std::result::Result<(), String> {
    let mut in_fence = false;
    let lines: Vec<&str> = reproduce.lines().collect();
    let mut rows: BTreeMap<String, String> = BTreeMap::new();

    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            i += 1;
            continue;
        }
        if in_fence || !trimmed.starts_with('|') {
            i += 1;
            continue;
        }

        let headers = split_markdown_row(trimmed);
        let first_is_example = headers
            .first()
            .is_some_and(|h| h.eq_ignore_ascii_case("example"));
        let machine_backend_col = headers.iter().position(|h| {
            let lower = h.to_ascii_lowercase();
            lower.contains("machine") && lower.contains("backend")
        });
        let Some(mb_col) = machine_backend_col else {
            i += 1;
            continue;
        };
        if !first_is_example {
            i += 1;
            continue;
        }

        // Advance past separator row if present.
        i += 1;
        if i < lines.len() && lines[i].trim().starts_with('|') && is_table_separator(lines[i]) {
            i += 1;
        }
        while i < lines.len() {
            let row_line = lines[i].trim();
            if !row_line.starts_with('|') {
                break;
            }
            let cells = split_markdown_row(row_line);
            if let (Some(ex_cell), Some(mb_cell)) = (cells.first(), cells.get(mb_col)) {
                let ex_name = ex_cell.trim().trim_matches('`').trim().to_string();
                rows.insert(ex_name, mb_cell.clone());
            }
            i += 1;
        }
    }

    for ex in examples {
        let Some(mb_cell) = rows.get(ex.name) else {
            return Err(format!(
                "{chapter}: `## Reproduce` table has no row for `{}` with `Example` and `Machine / Backend` columns",
                ex.name
            ));
        };
        if !has_machine_and_backend(mb_cell) {
            return Err(format!(
                "{chapter}: `## Reproduce` row for `{}` has incomplete Machine / Backend cell `{mb_cell}` (needs both machine info and Flex/wgpu backend)",
                ex.name
            ));
        }
    }
    Ok(())
}

fn split_markdown_row(line: &str) -> Vec<String> {
    let trimmed = line.trim();
    let without_prefix = trimmed.strip_prefix('|').unwrap_or(trimmed);
    let inner = without_prefix.strip_suffix('|').unwrap_or(without_prefix);
    inner
        .split('|')
        .map(|cell| cell.trim().to_string())
        .collect()
}

fn is_table_separator(line: &str) -> bool {
    let cells = split_markdown_row(line);
    !cells.is_empty()
        && cells
            .iter()
            .all(|cell| !cell.is_empty() && cell.chars().all(|c| matches!(c, '-' | ':' | ' ')))
}

fn has_machine_and_backend(cell: &str) -> bool {
    let words: Vec<String> = cell
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    let has_backend = words.iter().any(|w| w == "flex" || w == "wgpu");
    let has_machine = words
        .iter()
        .any(|w| !matches!(w.as_str(), "flex" | "wgpu" | "cpu" | "gpu"));
    has_backend && has_machine
}

// ---------------------------------------------------------------------------
// Step 2: Manifests & Source Hygiene
// ---------------------------------------------------------------------------

fn check_all_manifests(workspace: &Workspace) -> Result<Outcome> {
    let mut errors = Vec::new();
    for ex in EXAMPLES {
        if ex.name.len() > MAX_EXAMPLE_NAME_LEN {
            errors.push(format!(
                "`{}` is {} chars (max {MAX_EXAMPLE_NAME_LEN})",
                ex.name,
                ex.name.len()
            ));
        }
        if !is_snake_case(ex.name) {
            errors.push(format!("`{}` is not snake_case", ex.name));
        }
        for &(dep, _) in ex.extra_deps {
            if FORBIDDEN_DEPS.contains(&dep) {
                errors.push(format!(
                    "`{}` declares forbidden extra_dep `{dep}`",
                    ex.name
                ));
            }
        }

        let Some(target) = workspace.rlevo_examples.iter().find(|t| t.name == ex.name) else {
            errors.push(format!(
                "`{}` is not declared as an [[example]] in crates/rlevo/Cargo.toml",
                ex.name
            ));
            continue;
        };

        let expected_path = workspace.root.join(ex.source);
        let paths_match = match (
            fs::canonicalize(&target.src_path),
            fs::canonicalize(&expected_path),
        ) {
            (Ok(a), Ok(b)) => a == b,
            _ => target.src_path == expected_path,
        };
        if !paths_match {
            errors.push(format!(
                "`{}` path mismatch: Cargo.toml has {}, expected {}",
                ex.name,
                target.src_path.display(),
                expected_path.display()
            ));
        }

        let mut expected_features: Vec<String> = ex
            .required_features
            .iter()
            .map(|f| (*f).to_string())
            .collect();
        expected_features.sort();
        if target.required_features != expected_features {
            errors.push(format!(
                "`{}` required-features mismatch: Cargo.toml has {:?}, expected {:?}",
                ex.name, target.required_features, expected_features
            ));
        }

        let source = fs::read_to_string(&expected_path)
            .with_context(|| format!("could not read {}", expected_path.display()))?;
        let violations = check_source_hygiene(&source);
        for v in violations {
            errors.push(format!("`{}`: {v}", ex.name));
        }
    }

    if errors.is_empty() {
        Ok(Outcome::Pass(format!(
            "{} examples match Cargo.toml (names <= {MAX_EXAMPLE_NAME_LEN} chars, required-features, clean consumer sources)",
            EXAMPLES.len()
        )))
    } else {
        Ok(Outcome::Fail(errors.join("; ")))
    }
}

fn is_snake_case(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        && !name.starts_with('_')
        && !name.ends_with('_')
        && !name.contains("__")
}

/// Scan stripped Rust source for patterns forbidden in consumer-copyable examples.
fn check_source_hygiene(source: &str) -> Vec<String> {
    let stripped = strip_rust_lexical(source);
    let tokens = tokenize_rust(&stripped);
    let mut violations = Vec::new();

    for window in tokens.windows(2) {
        if matches!(
            (&window[0], &window[1]),
            (Tok::Ident(a), Tok::Ident(b)) if a == "mod" && b == "common"
        ) {
            violations.push("includes sibling module `mod common`".to_string());
            break;
        }
    }

    for ident in ["rlevo_test_support", "rlevo_examples"] {
        if tokens
            .iter()
            .any(|tok| matches!(tok, Tok::Ident(name) if name == ident))
        {
            violations.push(format!("references workspace-internal crate `{ident}`"));
        }
    }

    for prefix in FORBIDDEN_MEMBER_PREFIXES {
        let crate_ident = prefix.trim_end_matches("::");
        let hits = tokens.windows(2).any(|w| {
            matches!(
                (&w[0], &w[1]),
                (Tok::Ident(name), Tok::ColonColon) if name == crate_ident
            )
        });
        if hits {
            violations.push(format!(
                "imports member crate `{prefix}` directly instead of `rlevo::*`"
            ));
        }
    }

    let calls_default_device = tokens.windows(5).any(|w| {
        matches!(
            (&w[0], &w[1], &w[2], &w[3], &w[4]),
            (
                Tok::Ident(ty),
                Tok::ColonColon,
                Tok::Ident(method),
                Tok::Punct('('),
                Tok::Punct(')')
            ) if ty == "Device" && method == "default"
        )
    });
    if calls_default_device {
        violations.push(
            "calls the Burn default device constructor instead of naming Device::flex()"
                .to_string(),
        );
    }

    violations
}

// ---------------------------------------------------------------------------
// Step 3: ADR 0094 Hand-Rolled Model Rule + Rust Lexical Stripper
// ---------------------------------------------------------------------------

fn check_all_models(root: &Path) -> Result<Outcome> {
    let mut errors = Vec::new();
    for ex in EXAMPLES {
        let source = fs::read_to_string(root.join(ex.source))
            .with_context(|| format!("could not read {}", ex.source))?;
        let chapter_text = fs::read_to_string(root.join(ex.chapter))
            .with_context(|| format!("could not read {}", ex.chapter))?;
        for violation in check_model_rule(ex.name, &source, &chapter_text) {
            errors.push(violation);
        }
    }

    if errors.is_empty() {
        Ok(Outcome::Pass(format!(
            "{} examples satisfy the ADR 0094 default-model rule",
            EXAMPLES.len()
        )))
    } else {
        Ok(Outcome::Fail(errors.join("; ")))
    }
}

fn check_model_rule(example_name: &str, source: &str, chapter_text: &str) -> Vec<String> {
    let stripped = strip_rust_lexical(source);
    let traits = find_hand_rolled_model_traits(&stripped);
    if traits.is_empty() {
        return Vec::new();
    }
    if has_byoa_frontmatter(chapter_text) {
        return Vec::new();
    }
    let how_body = parse_h2_sections(strip_leading_frontmatter(chapter_text))
        .into_iter()
        .find(|(h, _)| h == "## How it was built")
        .map(|(_, b)| b)
        .unwrap_or_default();

    let mut errors = Vec::new();
    for tr in traits {
        if !contains_word(&how_body, tr) {
            errors.push(format!(
                "`{example_name}` implements `{tr}` locally; use ADR 0094's default network, add `purpose: byoa` in leading chapter frontmatter, or explain why the default did not fit in `## How it was built` naming `{tr}`"
            ));
        }
    }
    errors
}

fn has_byoa_frontmatter(chapter_text: &str) -> bool {
    let Some(fm) = leading_frontmatter(chapter_text) else {
        return false;
    };
    for line in fm.lines() {
        let code = line.split('#').next().unwrap_or_default().trim();
        if let Some(val) = code.strip_prefix("purpose:") {
            let clean = val.trim().trim_matches(['"', '\'']).trim();
            if clean == "byoa" {
                return true;
            }
        }
    }
    false
}

fn contains_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|token| token == word)
}

/// Strip Rust comments (`//`, nested `/* ... */`), string/byte/C/raw literals,
/// and char/byte-char literals while preserving lifetimes, raw identifiers
/// (`r#type`, `r#for`, `r#impl`), and newlines.
///
/// Every stripped span is replaced with `' '` (and `\n` for embedded newlines)
/// so adjacent tokens are never glued together.
fn strip_rust_lexical(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(source.len());
    let mut i = 0usize;

    while i < n {
        let c = chars[i];
        let prev_is_ident = i > 0 && is_ident_continue(chars[i - 1]);

        // Line comment: // ... \n
        if c == '/' && i + 1 < n && chars[i + 1] == '/' {
            out.push(' ');
            i += 2;
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }

        // Nested block comment: /* ... */
        if c == '/' && i + 1 < n && chars[i + 1] == '*' {
            out.push(' ');
            i += 2;
            let mut depth = 1usize;
            while i < n && depth > 0 {
                if chars[i] == '/' && i + 1 < n && chars[i + 1] == '*' {
                    depth += 1;
                    i += 2;
                } else if chars[i] == '*' && i + 1 < n && chars[i + 1] == '/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if chars[i] == '\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            continue;
        }

        // Raw string literals: r#*"..."#*, br#*"..."#*, cr#*"..."#*
        // Must NOT match raw identifiers like `r#type`, `r#for`, `r#impl`.
        if !prev_is_ident && let Some(end) = match_raw_string(&chars, i) {
            out.push(' ');
            for &ch in &chars[i..end] {
                if ch == '\n' {
                    out.push('\n');
                }
            }
            i = end;
            continue;
        }

        // Byte or C string literals: b"...", c"..."
        if !prev_is_ident && (c == 'b' || c == 'c') && i + 1 < n && chars[i + 1] == '"' {
            let end = consume_quoted_string(&chars, i + 1);
            out.push(' ');
            for &ch in &chars[i..end] {
                if ch == '\n' {
                    out.push('\n');
                }
            }
            i = end;
            continue;
        }

        // Standard string literal: "..."
        if c == '"' {
            let end = consume_quoted_string(&chars, i);
            out.push(' ');
            for &ch in &chars[i..end] {
                if ch == '\n' {
                    out.push('\n');
                }
            }
            i = end;
            continue;
        }

        // Byte-char literal: b'x' / b'\...'
        if !prev_is_ident
            && c == 'b'
            && i + 1 < n
            && chars[i + 1] == '\''
            && let Some(end) = match_char_literal(&chars, i + 1)
        {
            out.push(' ');
            i = end;
            continue;
        }

        // Char literal: 'x' / '\...' (distinct from lifetimes `'a`, `'static`).
        if c == '\''
            && let Some(end) = match_char_literal(&chars, i)
        {
            out.push(' ');
            i = end;
            continue;
        }

        out.push(c);
        i += 1;
    }

    out
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn match_raw_string(chars: &[char], start: usize) -> Option<usize> {
    let n = chars.len();
    let r_pos = match chars[start] {
        'r' => start,
        'b' | 'c' if start + 1 < n && chars[start + 1] == 'r' => start + 1,
        _ => return None,
    };
    let mut j = r_pos + 1;
    let mut hashes = 0usize;
    while j < n && chars[j] == '#' {
        hashes += 1;
        j += 1;
    }
    // Immediate `"` required; otherwise this is an identifier or raw identifier (`r#type`).
    if j >= n || chars[j] != '"' {
        return None;
    }
    j += 1;
    while j < n {
        if chars[j] == '"' {
            let mut close = 0usize;
            while close < hashes && j + 1 + close < n && chars[j + 1 + close] == '#' {
                close += 1;
            }
            if close == hashes {
                return Some(j + 1 + hashes);
            }
        }
        j += 1;
    }
    Some(n)
}

fn consume_quoted_string(chars: &[char], quote_pos: usize) -> usize {
    let n = chars.len();
    let mut j = quote_pos + 1;
    let mut escaped = false;
    while j < n {
        let ch = chars[j];
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return j + 1;
        }
        j += 1;
    }
    n
}

fn match_char_literal(chars: &[char], quote_pos: usize) -> Option<usize> {
    let n = chars.len();
    let first = *chars.get(quote_pos + 1)?;
    if first == '\n' || first == '\r' || first == '\'' {
        return None;
    }
    if first == '\\' {
        // Escape sequence: \n, \', \", \\, \xHH, \u{...}
        let esc = *chars.get(quote_pos + 2)?;
        let mut j = quote_pos + 3;
        match esc {
            'x' => {
                if j + 2 < n
                    && chars[j].is_ascii_hexdigit()
                    && chars[j + 1].is_ascii_hexdigit()
                    && chars[j + 2] == '\''
                {
                    return Some(j + 3);
                }
                return None;
            }
            'u' if j < n && chars[j] == '{' => {
                j += 1;
                while j < n && (chars[j].is_ascii_hexdigit() || chars[j] == '_') {
                    j += 1;
                }
                if j + 1 < n && chars[j] == '}' && chars[j + 1] == '\'' {
                    return Some(j + 2);
                }
                return None;
            }
            _ => {
                if j < n && chars[j] == '\'' {
                    return Some(j + 1);
                }
                return None;
            }
        }
    }
    if quote_pos + 2 < n && chars[quote_pos + 2] == '\'' {
        return Some(quote_pos + 3);
    }
    None
}

#[derive(Debug, PartialEq, Eq)]
enum Tok {
    Ident(String),
    ColonColon,
    Arrow,
    FatArrow,
    Ge,
    Punct(char),
}

fn tokenize_rust(stripped: &str) -> Vec<Tok> {
    let chars: Vec<char> = stripped.chars().collect();
    let n = chars.len();
    let mut tokens = Vec::new();
    let mut i = 0usize;

    while i < n {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        // Raw identifier: r#ident
        if c == 'r' && i + 2 < n && chars[i + 1] == '#' && is_ident_start(chars[i + 2]) {
            let start = i;
            i += 3;
            while i < n && is_ident_continue(chars[i]) {
                i += 1;
            }
            tokens.push(Tok::Ident(chars[start..i].iter().collect()));
            continue;
        }
        if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < n && is_ident_continue(chars[i]) {
                i += 1;
            }
            tokens.push(Tok::Ident(chars[start..i].iter().collect()));
            continue;
        }
        if c == ':' && i + 1 < n && chars[i + 1] == ':' {
            tokens.push(Tok::ColonColon);
            i += 2;
            continue;
        }
        if c == '-' && i + 1 < n && chars[i + 1] == '>' {
            tokens.push(Tok::Arrow);
            i += 2;
            continue;
        }
        if c == '=' && i + 1 < n && chars[i + 1] == '>' {
            tokens.push(Tok::FatArrow);
            i += 2;
            continue;
        }
        if c == '>' && i + 1 < n && chars[i + 1] == '=' {
            tokens.push(Tok::Ge);
            i += 2;
            continue;
        }
        tokens.push(Tok::Punct(c));
        i += 1;
    }

    tokens
}

/// Extract implemented ADR 0094 default-network trait names from stripped Rust source.
///
/// Only inspects the implemented trait path in `impl [generics] <TraitPath> for <Type>`
/// headers, ignoring type-position `impl Trait`, generic bounds, `where` clauses,
/// and target types.
fn find_hand_rolled_model_traits(stripped: &str) -> Vec<&'static str> {
    let tokens = tokenize_rust(stripped);
    let mut found = Vec::new();

    for i in 0..tokens.len() {
        if !matches!(&tokens[i], Tok::Ident(word) if word == "impl") {
            continue;
        }
        // Ignore type-position `impl Trait` (return position, parameter, bound, etc.).
        if i > 0
            && matches!(
                &tokens[i - 1],
                Tok::Arrow | Tok::Punct(':' | '+' | '(' | ',' | '<' | '=' | '&')
            )
        {
            continue;
        }

        let mut j = i + 1;
        // Skip optional `impl<...>` generic parameter list.
        if matches!(tokens.get(j), Some(Tok::Punct('<'))) {
            j = skip_balanced_angles(&tokens, j);
        }
        // Skip optional `!` in negative trait impls (`impl !Send for ...`).
        if matches!(tokens.get(j), Some(Tok::Punct('!'))) {
            j += 1;
        }

        // Scan the implemented trait path up to top-level `for` (excluding HRTB `for<...>`).
        // Track `<...>`, `(...)`, `[...]` depth so commas/parens inside trait generics
        // like `impl DqnModel<2, 3> for MyNet` never prematurely terminate the header.
        let mut depth = 0usize;
        let mut saw_trait_generics = false;
        let mut last_trait_segment: Option<&str> = None;

        while j < tokens.len() {
            match &tokens[j] {
                Tok::Punct('<' | '(' | '[') => {
                    if depth == 0 && matches!(tokens[j], Tok::Punct('<')) {
                        saw_trait_generics = true;
                    }
                    depth += 1;
                    j += 1;
                }
                Tok::Punct('>' | ')' | ']') => {
                    if depth == 0 {
                        // Unmatched closing delimiter at top level terminates header.
                        break;
                    }
                    depth -= 1;
                    j += 1;
                }
                Tok::Ident(word) if depth == 0 && word == "for" => {
                    // Exclude HRTB `for<'a>` preceding a trait path.
                    if matches!(tokens.get(j + 1), Some(Tok::Punct('<'))) {
                        j = skip_balanced_angles(&tokens, j + 1);
                        continue;
                    }
                    if let Some(seg) = last_trait_segment
                        && let Some(&matched) = DEFAULT_MODEL_TRAITS.iter().find(|&&t| t == seg)
                        && !found.contains(&matched)
                    {
                        found.push(matched);
                    }
                    break;
                }
                Tok::Ident(word) if depth == 0 && word == "where" => break,
                Tok::Punct('{' | ';' | ',') if depth == 0 => break,
                Tok::Ident(word) if depth == 0 && !saw_trait_generics => {
                    last_trait_segment = Some(word.as_str());
                    j += 1;
                }
                _ => {
                    j += 1;
                }
            }
        }
    }

    found
}

/// Advance past a balanced `<...>` token sequence starting at `open_idx`.
///
/// `->`, `=>`, and `>=` are distinct tokens (`Arrow`/`FatArrow`/`Ge`), so they
/// never decrement angle depth inside closure bounds like `Fn(Tensor<1>) -> Tensor<1>`.
fn skip_balanced_angles(tokens: &[Tok], open_idx: usize) -> usize {
    let mut depth = 0usize;
    let mut j = open_idx;
    while j < tokens.len() {
        match tokens[j] {
            Tok::Punct('<') => depth += 1,
            Tok::Punct('>') => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return j + 1;
                }
            }
            _ => {}
        }
        j += 1;
    }
    j
}

// ---------------------------------------------------------------------------
// Steps 4–15: Per-Example Scaffold, Resolve, Release Build & Sentinel Run
// ---------------------------------------------------------------------------

fn scaffold_and_resolve(
    workspace: &Workspace,
    example: &ExampleSpec,
    manifest_template: &str,
    stage: &Stage,
    probe_dir: &Path,
    target_dir: &Path,
) -> Result<Outcome> {
    fs::create_dir_all(probe_dir.join(".cargo"))?;
    fs::create_dir_all(probe_dir.join("src"))?;

    let mut manifest = manifest_template.replace("{{example_name}}", example.name);
    if manifest.contains("{{") {
        anyhow::bail!("unrendered placeholder left in learner-examples Cargo.toml.template");
    }
    manifest.push_str("\n[dependencies]\n");
    if example.required_features.is_empty() {
        let _ = writeln!(manifest, "rlevo = \"{}\"", workspace.version);
    } else {
        let features = example
            .required_features
            .iter()
            .map(|f| format!("\"{f}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            manifest,
            "rlevo = {{ version = \"{}\", features = [{features}] }}",
            workspace.version
        );
    }
    for &(dep, ver) in example.extra_deps {
        let _ = writeln!(manifest, "{dep} = \"{ver}\"");
    }

    fs::write(probe_dir.join("Cargo.toml"), manifest)?;
    fs::write(
        probe_dir.join(".cargo").join("config.toml"),
        stage::patch_table(stage),
    )?;
    fs::copy(
        workspace.root.join(example.source),
        probe_dir.join("src").join("main.rs"),
    )
    .with_context(|| format!("could not copy {}", example.source))?;

    let resolved = stage::resolve(probe_dir, target_dir, stage)?;
    for forbidden in FORBIDDEN_DEPS {
        if resolved.direct.contains(*forbidden) {
            return Ok(Outcome::Fail(format!(
                "direct dependencies include forbidden crate `{forbidden}`"
            )));
        }
    }
    let mut allowed: Vec<&str> = Vec::with_capacity(1 + example.extra_deps.len());
    allowed.push("rlevo");
    for &(dep, _) in example.extra_deps {
        allowed.push(dep);
    }
    Ok(walk::hand_added(&resolved, &allowed))
}

fn build_release(probe_dir: &Path, target_dir: &Path) -> Result<Outcome> {
    let mut cargo = stage::probe_cargo(probe_dir, target_dir);
    cargo.args(["build", "--release", "--message-format=json"]);
    let built = stage::run(&mut cargo)?;
    if built.ok {
        return Ok(Outcome::Pass(
            "compiled unedited as src/main.rs (--release)".to_string(),
        ));
    }
    let detail = walk::first_error(&built.stdout).unwrap_or_else(|| {
        walk::first_error_line(&built.stderr, "release build failed with no error message")
    });
    Ok(Outcome::Fail(format!("does not compile: {detail}")))
}

fn run_example(
    example: &ExampleSpec,
    probe_dir: &Path,
    target_dir: &Path,
    env: &ProbeEnv,
) -> Result<Outcome> {
    let executable = target_dir.join("release").join(format!(
        "{}{}",
        example.name,
        std::env::consts::EXE_SUFFIX
    ));
    let (ended, _) = walk::run_process(&executable, &[], probe_dir, env, &[], "probe")?;
    let status = walk::describe(ended);
    let stdout = fs::read_to_string(probe_dir.join("probe-stdout.log"))?;
    let stderr = fs::read_to_string(probe_dir.join("probe-stderr.log"))?;

    if !ended.is_some_and(|s| s.success()) {
        let detail = match stderr.lines().rev().find(|l| !l.trim().is_empty()) {
            Some(last) => format!("{status}: {last}"),
            None => status,
        };
        return Ok(Outcome::Fail(detail));
    }

    let prefix = format!("RESULT {} ", example.name);
    let Some(sentinel_line) = stdout.lines().find(|line| line.starts_with(&prefix)) else {
        return Ok(Outcome::Fail(format!(
            "exited zero and printed no line starting `{prefix}`"
        )));
    };

    match validate_sentinel(example.sentinel, sentinel_line) {
        Ok(()) => Ok(Outcome::Pass(format!(
            "exited zero and matched `{sentinel_line}`"
        ))),
        Err(reason) => Ok(Outcome::Fail(format!(
            "sentinel check failed ({reason}) on `{sentinel_line}`"
        ))),
    }
}

fn parse_sentinel_kv(line: &str) -> BTreeMap<&str, &str> {
    line.split_whitespace()
        .skip(2)
        .filter_map(|tok| tok.split_once('='))
        .collect()
}

fn parse_finite_f64(kv: &BTreeMap<&str, &str>, key: &str) -> std::result::Result<f64, String> {
    let raw = kv
        .get(key)
        .copied()
        .ok_or_else(|| format!("missing `{key}`"))?;
    let val: f64 = raw
        .parse()
        .map_err(|_| format!("invalid float `{key}={raw}`"))?;
    if !val.is_finite() {
        return Err(format!("non-finite `{key}={raw}`"));
    }
    Ok(val)
}

fn parse_usize(kv: &BTreeMap<&str, &str>, key: &str) -> std::result::Result<usize, String> {
    let raw = kv
        .get(key)
        .copied()
        .ok_or_else(|| format!("missing `{key}`"))?;
    raw.parse()
        .map_err(|_| format!("invalid usize `{key}={raw}`"))
}

fn parse_fraction(
    kv: &BTreeMap<&str, &str>,
    key: &str,
) -> std::result::Result<(usize, usize), String> {
    let raw = kv
        .get(key)
        .copied()
        .ok_or_else(|| format!("missing `{key}`"))?;
    let (num, den) = raw
        .split_once('/')
        .ok_or_else(|| format!("expected fraction `{key}=num/den`, got `{raw}`"))?;
    let num: usize = num
        .parse()
        .map_err(|_| format!("invalid fraction numerator `{key}={raw}`"))?;
    let den: usize = den
        .parse()
        .map_err(|_| format!("invalid fraction denominator `{key}={raw}`"))?;
    if den == 0 || num > den {
        return Err(format!("out-of-range fraction `{key}={raw}`"));
    }
    Ok((num, den))
}

fn validate_sentinel(rule: SentinelRule, line: &str) -> std::result::Result<(), String> {
    let kv = parse_sentinel_kv(line);
    match rule {
        SentinelRule::FrozenLakePlanner => {
            let mean = parse_finite_f64(&kv, "mean_return")?;
            let min = parse_finite_f64(&kv, "min_return")?;
            let episodes = parse_usize(&kv, "episodes")?;
            if (mean - 1.0).abs() > 1e-6 {
                return Err(format!("expected mean_return=1.000, got {mean}"));
            }
            if (min - 1.0).abs() > 1e-6 {
                return Err(format!("expected min_return=1.000, got {min}"));
            }
            if episodes != 10 {
                return Err(format!("expected episodes=10, got {episodes}"));
            }
        }
        SentinelRule::InvertedPendulumMpc => {
            let mean = parse_finite_f64(&kv, "mean_return")?;
            let (solved, total) = parse_fraction(&kv, "solved")?;
            let max_steps = parse_usize(&kv, "max_steps")?;
            if total != 5 || solved != 5 {
                return Err(format!("expected solved=5/5, got {solved}/{total}"));
            }
            if mean < 999.0 {
                return Err(format!("expected mean_return >= 999.0, got {mean}"));
            }
            if max_steps != 1000 {
                return Err(format!("expected max_steps=1000, got {max_steps}"));
            }
        }
        SentinelRule::ErlPendulum => validate_erl_pendulum_sentinel(&kv)?,
        SentinelRule::MemeticGradRosenbrock => {
            let dim = parse_usize(&kv, "dim")?;
            let seeds = parse_usize(&kv, "seeds")?;
            let (wins, total) = parse_fraction(&kv, "memetic_wins")?;
            let reduction = parse_finite_f64(&kv, "mean_reduction_pct")?;
            let target = parse_finite_f64(&kv, "target")?;
            if dim != 10 {
                return Err(format!("expected dim=10, got {dim}"));
            }
            if seeds != 5 {
                return Err(format!("expected seeds=5, got {seeds}"));
            }
            if total != 5 || wins != 5 {
                return Err(format!("expected memetic_wins=5/5, got {wins}/{total}"));
            }
            if reduction < 30.0 {
                return Err(format!(
                    "expected mean_reduction_pct >= 30.0, got {reduction}"
                ));
            }
            if (target - 5.0).abs() > 1e-6 {
                return Err(format!("expected target=5, got {target}"));
            }
        }
    }
    Ok(())
}

fn validate_erl_pendulum_sentinel(kv: &BTreeMap<&str, &str>) -> std::result::Result<(), String> {
    let seeds = parse_usize(kv, "seeds")?;
    let (erl_solved, erl_solv_den) = parse_fraction(kv, "erl_solved")?;
    let (td3_solved, td3_solv_den) = parse_fraction(kv, "td3_solved")?;
    let (td3_wins, td3_den) = parse_fraction(kv, "erl_beats_td3")?;
    let (ea_wins, ea_den) = parse_fraction(kv, "erl_beats_ea")?;
    let median = parse_usize(kv, "erl_median_steps")?;
    let threshold = parse_finite_f64(kv, "threshold")?;
    if seeds != 9 {
        return Err(format!("expected seeds=9, got {seeds}"));
    }
    if erl_solv_den != 9 || erl_solved < 6 {
        return Err(format!(
            "expected erl_solved >= 6/9, got {erl_solved}/{erl_solv_den}"
        ));
    }
    if td3_solv_den != 9 || erl_solved < td3_solved {
        return Err(format!(
            "expected erl_solved ({erl_solved}/9) >= td3_solved ({td3_solved}/{td3_solv_den})"
        ));
    }
    if td3_den != 9 || td3_wins < 3 {
        return Err(format!(
            "expected erl_beats_td3 >= 3/9, got {td3_wins}/{td3_den}"
        ));
    }
    if ea_den != 9 || ea_wins < 6 {
        return Err(format!(
            "expected erl_beats_ea >= 6/9, got {ea_wins}/{ea_den}"
        ));
    }
    if median == 0 || median > 18_000 {
        return Err(format!(
            "expected 1 <= erl_median_steps <= 18000, got {median}"
        ));
    }
    if let Some(&raw_td3_med) = kv.get("td3_median_steps")
        && raw_td3_med != "unsolved"
    {
        let td3_med: usize = raw_td3_med
            .parse()
            .map_err(|_| format!("invalid td3_median_steps={raw_td3_med}"))?;
        if median > td3_med {
            return Err(format!(
                "expected erl_median_steps ({median}) <= td3_median_steps ({td3_med})"
            ));
        }
    }
    if (threshold - (-250.0)).abs() > 1e-6 {
        return Err(format!("expected threshold=-250, got {threshold}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_EX: ExampleSpec = ExampleSpec {
        name: "sample_ex",
        source: "crates/rlevo/examples/planning/sample_ex.rs",
        chapter: "docs/examples/sample.md",
        required_features: &["locomotion"],
        extra_deps: &[],
        sentinel: SentinelRule::FrozenLakePlanner,
    };

    fn valid_chapter() -> String {
        "\
---
project: rlevo
# ## Not a heading inside frontmatter
---

# Sample Chapter

See [`sample_ex.rs`](../../crates/rlevo/examples/planning/sample_ex.rs).

## What it is

Problem overview.

## How it was built

Architecture notes.

## Why rlevo

Composable seams.

## Reproduce

```toml
[dependencies]
rlevo = { version = \"0.6\", features = [\"locomotion\"] }
```

```bash
# ## Not a heading inside a code fence
cargo run --release -p rlevo --features locomotion --example sample_ex
```

| Example | Settings | Observed result | Machine / Backend |
|---|---|---|---|
| `sample_ex` | defaults | ok | Apple M2 Pro, Flex CPU |

## Next

Future directions.

## References

1. Reference entry.
"
        .to_string()
    }

    #[test]
    fn test_registry_invariants() {
        let mut names = BTreeSet::new();
        for ex in EXAMPLES {
            assert!(
                ex.name.len() <= MAX_EXAMPLE_NAME_LEN,
                "{} exceeds {MAX_EXAMPLE_NAME_LEN} chars",
                ex.name
            );
            assert!(is_snake_case(ex.name), "{} is not snake_case", ex.name);
            assert!(names.insert(ex.name), "duplicate example {}", ex.name);
            assert!(
                CHAPTERS.contains(&ex.chapter),
                "{} points to unregistered chapter {}",
                ex.name,
                ex.chapter
            );
            for &(dep, _) in ex.extra_deps {
                assert!(
                    !FORBIDDEN_DEPS.contains(&dep),
                    "{} lists forbidden dep {dep}",
                    ex.name
                );
            }
        }
        for &chapter in CHAPTERS {
            assert!(
                EXAMPLES.iter().any(|ex| ex.chapter == chapter),
                "registered chapter `{chapter}` has no examples in EXAMPLES"
            );
        }
    }

    #[test]
    fn test_chapter_validation_accepts_valid_with_frontmatter_and_references() {
        validate_chapter("docs/examples/sample.md", &valid_chapter(), &[&SAMPLE_EX])
            .expect("valid chapter passes");
    }

    #[test]
    fn test_chapter_validation_rejects_missing_reordered_or_empty_headings() {
        let missing_next = valid_chapter().replace("## Next\n\nFuture directions.\n", "");
        assert!(
            validate_chapter("sample.md", &missing_next, &[&SAMPLE_EX]).is_err(),
            "missing ## Next must fail"
        );

        let reordered = valid_chapter().replace(
            "## How it was built\n\nArchitecture notes.\n\n## Why rlevo\n\nComposable seams.",
            "## Why rlevo\n\nComposable seams.\n\n## How it was built\n\nArchitecture notes.",
        );
        assert!(
            validate_chapter("sample.md", &reordered, &[&SAMPLE_EX]).is_err(),
            "reordered headings must fail"
        );

        let empty_why = valid_chapter().replace("Composable seams.", "   ");
        assert!(
            validate_chapter("sample.md", &empty_why, &[&SAMPLE_EX]).is_err(),
            "empty section body must fail"
        );

        let extra_before_next = valid_chapter().replace("## Next", "## Extra\n\nStray.\n\n## Next");
        assert!(
            validate_chapter("sample.md", &extra_before_next, &[&SAMPLE_EX]).is_err(),
            "stray heading before ## Next must fail"
        );

        let missing_link = valid_chapter().replace(
            "crates/rlevo/examples/planning/sample_ex.rs",
            "crates/rlevo/examples/planning/other.rs",
        );
        assert!(
            validate_chapter("sample.md", &missing_link, &[&SAMPLE_EX]).is_err(),
            "missing source link must fail"
        );
    }

    #[test]
    fn test_reproduce_toml_fail_closed_and_exact_set_equality() {
        // Reject forbidden crate
        let with_burn = valid_chapter().replace(
            "rlevo = { version = \"0.6\", features = [\"locomotion\"] }",
            "rlevo = { version = \"0.6\", features = [\"locomotion\"] }\nburn = \"0.22\"",
        );
        assert!(validate_chapter("sample.md", &with_burn, &[&SAMPLE_EX]).is_err());

        // Reject second toml block in ## Reproduce
        let extra_toml_block = valid_chapter().replace(
            "```bash",
            "```toml\n[dependencies]\nburn = \"0.22\"\n```\n\n```bash",
        );
        assert!(validate_chapter("sample.md", &extra_toml_block, &[&SAMPLE_EX]).is_err());

        // Reject undeclared extra crate outside FORBIDDEN_DEPS
        for extra in ["rlevo-core = \"0.6\"", "anyhow = \"1\""] {
            let doc = valid_chapter().replace(
                "rlevo = { version = \"0.6\", features = [\"locomotion\"] }",
                &format!("rlevo = {{ version = \"0.6\", features = [\"locomotion\"] }}\n{extra}"),
            );
            assert!(
                validate_chapter("sample.md", &doc, &[&SAMPLE_EX]).is_err(),
                "undeclared `{extra}` must fail"
            );
        }

        // Reject extraneous feature
        let extra_feat = valid_chapter().replace(
            "features = [\"locomotion\"]",
            "features = [\"locomotion\", \"box2d\"]",
        );
        assert!(validate_chapter("sample.md", &extra_feat, &[&SAMPLE_EX]).is_err());

        // Reject subtables, other tables, duplicate headers/keys, empty/missing values,
        // dotted keys, and unparsed lines
        for bad_toml in [
            "[dependencies]\nrlevo = { version = \"0.6\", features = [\"locomotion\"] }\n[dependencies.burn]\nversion = \"0.22\"\n",
            "[dependencies]\nrlevo = { version = \"0.6\", features = [\"locomotion\"] }\n[dev-dependencies]\nrand = \"0.10\"\n",
            "[dependencies]\nrlevo = \"0.6\"\n[dependencies]\nother = \"1\"\n",
            "[dependencies]\nrlevo = { , }\n",
            "[dependencies]\nrlevo = { version = }\n",
            "[dependencies]\nrlevo = { version = \"0.6\", features = [\"a\"], features = [\"b\"] }\n",
            "[dependencies]\nrlevo.version = \"0.6\"\nrlevo.features = [\"locomotion\"]\n",
            "[dependencies]\nrlevo = {\n  version = \"0.6\",\n  features = [\"locomotion\"]\n}\n",
        ] {
            assert!(
                parse_reproduce_toml_deps(bad_toml).is_err(),
                "must reject `{bad_toml}`"
            );
        }
    }

    #[test]
    fn test_reproduce_cargo_run_quote_aware_and_post_separator_guards() {
        // Accept quoted space-separated features, comma-separated, -F, and --example=
        for cmd in [
            "cargo run --release --features \"box2d locomotion\" --example sample_ex",
            "cargo run --release --features=box2d,locomotion --example=sample_ex",
            "cargo run -F locomotion --example sample_ex # trailing comment",
        ] {
            let parsed = parse_cargo_run_line(cmd).expect("valid cargo run");
            assert_eq!(parsed.example.as_deref(), Some("sample_ex"));
            assert!(parsed.features.contains("locomotion"));
        }

        // Reject commented-out command
        assert!(
            parse_cargo_run_line("# cargo run --features locomotion --example sample_ex").is_none()
        );

        // Ignore flags passed after `--` to the binary
        let post_sep =
            parse_cargo_run_line("cargo run --example sample_ex -- --features locomotion")
                .expect("parsed command");
        assert!(!post_sep.features.contains("locomotion"));
    }

    #[test]
    fn test_reproduce_table_requires_example_column_and_machine_plus_backend() {
        // Valid GFM table row omitting the optional trailing pipe must still parse
        let no_trailing_pipe = valid_chapter().replace(
            "| `sample_ex` | defaults | ok | Apple M2 Pro, Flex CPU |",
            "| `sample_ex` | defaults | ok | Apple M2 Pro, Flex CPU",
        );
        validate_chapter("sample.md", &no_trailing_pipe, &[&SAMPLE_EX])
            .expect("row without trailing pipe passes");

        // Backend-only cell must fail
        let backend_only = valid_chapter().replace("Apple M2 Pro, Flex CPU", "Flex CPU");
        assert!(validate_chapter("sample.md", &backend_only, &[&SAMPLE_EX]).is_err());

        // Example mentioned only in Settings column of another row must fail
        let wrong_col = valid_chapter().replace(
            "| `sample_ex` | defaults | ok | Apple M2 Pro, Flex CPU |",
            "| `other_ex` | sample_ex | ok | Apple M2 Pro, Flex CPU |",
        );
        assert!(validate_chapter("sample.md", &wrong_col, &[&SAMPLE_EX]).is_err());
    }

    #[test]
    fn test_source_hygiene_catches_forbidden_patterns_and_prevents_token_gluing() {
        let none: Vec<String> = Vec::new();
        let default_dev = concat!("Device::", "default()");
        let default_dev_call = format!("fn main() {{ let _d = {default_dev}; }}");
        assert_ne!(check_source_hygiene(&default_dev_call), none);
        let default_dev_comment = format!(
            "fn main() {{ let _d = {}::/*c*/{}(); }}",
            "Device", "default"
        );
        assert_ne!(check_source_hygiene(&default_dev_comment), none);

        // Anti-gluing: comment between `mod` and `common` must still be caught.
        assert_ne!(check_source_hygiene("mod/*c*/common;\nfn main() {}"), none);
        assert_ne!(check_source_hygiene("use rlevo_test_support::foo;"), none);
        assert_ne!(
            check_source_hygiene("use rlevo_core::base::Observation;"),
            none
        );

        // Comments and string literals must not trigger false positives.
        let clean = format!(
            "// mod common; use rlevo_core::x; {default_dev}\n\
             fn main() {{ let _s = \"rlevo_test_support\"; }}\n"
        );
        assert_eq!(check_source_hygiene(&clean), none);
    }

    #[test]
    fn test_lexical_stripper_handles_lifetimes_chars_raw_strings_raw_idents_and_nested_comments() {
        let src = r##"
struct Holder<'a> {
    x: &'a mut i32,
}
fn chars() {
    let _a = 'H';
    let _q = '"';
    let _e = '\'';
    let _bq = b'"';
    let _s = "impl DqnModel for Fake";
    let _bs = b"impl PpoValue for Fake";
    let _cs = c"impl ContinuousQ for Fake";
    let _rs = r#"impl DeterministicPolicy for Fake"#;
    let _brs = br#"impl DqnModel for Fake"#;
    let _crs = cr#"impl DqnModel for Fake"#;
    let r#type = 1;
    let r#for = 2;
    let r#impl = 3;
    /* outer /* nested */ still comment: impl DqnModel for Fake */
}
impl/*c*/DqnModel/*c*/for/*c*/RealNet {}
"##;
        let stripped = strip_rust_lexical(src);
        assert!(stripped.contains("r#type"));
        assert!(stripped.contains("r#for"));
        assert!(stripped.contains("r#impl"));
        assert!(stripped.contains("&'a mut i32"));
        assert_eq!(find_hand_rolled_model_traits(&stripped), vec!["DqnModel"]);
    }

    #[test]
    fn test_model_rule_trait_path_extractor_positive_and_negative_cases() {
        // Multi-argument trait impl (`DqnModel<2, 3>`)
        assert_eq!(
            find_hand_rolled_model_traits(&strip_rust_lexical(
                "impl DqnModel<2, 3> for MyDistributionalNet {}"
            )),
            vec!["DqnModel"]
        );
        assert_eq!(
            find_hand_rolled_model_traits(&strip_rust_lexical(
                "impl<T> DqnModel<2, 3> for MyNet<T> {}"
            )),
            vec!["DqnModel"]
        );

        // Multi-line, qualified path, unsafe impl, closure generic bound
        assert_eq!(
            find_hand_rolled_model_traits(&strip_rust_lexical(
                "unsafe impl<F: Fn(Tensor<1>) -> Tensor<1>>\n\
                 rlevo::rl::algorithms::ddpg::DeterministicPolicy<2>\n\
                 for MyPolicy<F> {}"
            )),
            vec!["DeterministicPolicy"]
        );

        // Negative cases: closure return in generic bound, generic bound, where clause,
        // target type, return-position `-> impl ContinuousQ<2> { for ... }`.
        let negatives = "\
            impl<F: Fn() -> DeterministicPolicy> MyTrait for Wrapper<F> {}\n\
            impl<M: DeterministicPolicy> StatefulPolicy for Wrapper<M> {}\n\
            impl<M> StatefulPolicy for Wrapper<M> where M: PpoValue {}\n\
            impl Foo for Bar<Box<dyn ContinuousQ>> {}\n\
            fn make() -> impl ContinuousQ<2> { for _i in 0..5 {} todo!() }\n\
            fn eval(_a: impl DeterministicPolicy<2>) { for _i in 0..5 {} }\n\
        ";
        assert!(
            find_hand_rolled_model_traits(&strip_rust_lexical(negatives)).is_empty(),
            "negative cases must not trigger hand-rolled model rule"
        );
    }

    #[test]
    fn test_model_rule_opt_outs_frontmatter_and_how_it_was_built() {
        let none: Vec<String> = Vec::new();
        let src = "impl DqnModel<2> for CustomNet {}";
        // Prose `purpose: byoa` in body (not leading frontmatter) must NOT opt out.
        let prose_only = valid_chapter().replace("Problem overview.", "purpose: byoa");
        assert_ne!(check_model_rule("ex", src, &prose_only), none);

        // Leading frontmatter `purpose: byoa` opts out.
        let fm_byoa = valid_chapter().replace("project: rlevo", "project: rlevo\npurpose: byoa");
        assert_eq!(check_model_rule("ex", src, &fm_byoa), none);

        // Explaining `DqnModel` in `## How it was built` opts out.
        let explained = valid_chapter().replace(
            "Architecture notes.",
            "Custom `DqnModel` was needed because the default MLP did not fit.",
        );
        assert_eq!(check_model_rule("ex", src, &explained), none);
    }

    #[test]
    fn test_sentinel_rules_positive_and_boundary_cases() {
        // FrozenLakePlanner
        assert!(
            validate_sentinel(
                SentinelRule::FrozenLakePlanner,
                "RESULT frozen_lake_planner mean_return=1.000 min_return=1.000 episodes=10"
            )
            .is_ok()
        );
        assert!(
            validate_sentinel(
                SentinelRule::FrozenLakePlanner,
                "RESULT frozen_lake_planner mean_return=1.000 min_return=0.000 episodes=10"
            )
            .is_err()
        );

        // InvertedPendulumMpc
        assert!(
            validate_sentinel(
                SentinelRule::InvertedPendulumMpc,
                "RESULT inverted_pendulum_mpc mean_return=1000.0 min_return=1000.0 solved=5/5 max_steps=1000"
            )
            .is_ok()
        );
        assert!(
            validate_sentinel(
                SentinelRule::InvertedPendulumMpc,
                "RESULT inverted_pendulum_mpc mean_return=1000.0 min_return=1000.0 solved=4/5 max_steps=1000"
            )
            .is_err()
        );
        assert!(
            validate_sentinel(
                SentinelRule::InvertedPendulumMpc,
                "RESULT inverted_pendulum_mpc mean_return=inf min_return=1000.0 solved=5/5 max_steps=1000"
            )
            .is_err()
        );

        // ErlPendulum
        assert!(
            validate_sentinel(
                SentinelRule::ErlPendulum,
                "RESULT erl_pendulum seeds=9 erl_solved=8/9 td3_solved=5/9 ea_solved=0/9 erl_beats_td3=5/9 erl_beats_ea=8/9 erl_median_steps=13200 td3_median_steps=16800 ea_median_steps=unsolved threshold=-250"
            )
            .is_ok()
        );
        for bad in [
            "RESULT erl_pendulum seeds=9 erl_solved=8/9 td3_solved=5/9 erl_beats_td3=5/10 erl_beats_ea=8/9 erl_median_steps=13200 td3_median_steps=16800 threshold=-250",
            "RESULT erl_pendulum seeds=9 erl_solved=10/9 td3_solved=5/9 erl_beats_td3=5/9 erl_beats_ea=8/9 erl_median_steps=13200 td3_median_steps=16800 threshold=-250",
            "RESULT erl_pendulum seeds=9 erl_solved=8/9 td3_solved=5/9 erl_beats_td3=5/9 erl_beats_ea=8/9 erl_median_steps=unsolved td3_median_steps=16800 threshold=-250",
            "RESULT erl_pendulum seeds=9 erl_solved=8/9 td3_solved=5/9 erl_beats_td3=5/9 erl_beats_ea=8/9 erl_median_steps=0 td3_median_steps=16800 threshold=-250",
            "RESULT erl_pendulum seeds=9 erl_solved=8/9 td3_solved=5/9 erl_beats_td3=2/9 erl_beats_ea=8/9 erl_median_steps=13200 td3_median_steps=16800 threshold=-250",
            "RESULT erl_pendulum seeds=9 erl_solved=6/9 td3_solved=7/9 erl_beats_td3=3/9 erl_beats_ea=6/9 erl_median_steps=13200 td3_median_steps=16800 threshold=-250",
            "RESULT erl_pendulum seeds=9 erl_solved=7/9 td3_solved=6/9 erl_beats_td3=4/9 erl_beats_ea=7/9 erl_median_steps=15600 td3_median_steps=13200 threshold=-250",
        ] {
            assert!(
                validate_sentinel(SentinelRule::ErlPendulum, bad).is_err(),
                "must reject `{bad}`"
            );
        }

        // MemeticGradRosenbrock
        for ok in [
            "RESULT memetic_grad_rosenbrock dim=10 seeds=5 memetic_wins=5/5 mean_reduction_pct=69.9 target=5",
            "RESULT memetic_grad_rosenbrock dim=10 seeds=5 memetic_wins=5/5 mean_reduction_pct=30.0 target=5.0",
        ] {
            assert!(
                validate_sentinel(SentinelRule::MemeticGradRosenbrock, ok).is_ok(),
                "must accept `{ok}`"
            );
        }
        for bad in [
            "RESULT memetic_grad_rosenbrock dim=10 seeds=5 memetic_wins=5/5 mean_reduction_pct=29.9 target=5",
            "RESULT memetic_grad_rosenbrock dim=10 seeds=5 memetic_wins=5/5 mean_reduction_pct=inf target=5",
            "RESULT memetic_grad_rosenbrock dim=10 seeds=5 memetic_wins=5/5 mean_reduction_pct=NaN target=5",
            "RESULT memetic_grad_rosenbrock dim=10 seeds=5 memetic_wins=4/5 mean_reduction_pct=69.9 target=5",
        ] {
            assert!(
                validate_sentinel(SentinelRule::MemeticGradRosenbrock, bad).is_err(),
                "must reject `{bad}`"
            );
        }
    }
}
