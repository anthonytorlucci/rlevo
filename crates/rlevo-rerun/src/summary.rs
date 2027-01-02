//! Static Markdown run summary written at the suite's end as a Rerun
//! `TextDocument` at `/summary/<label>`.
//!
//! Formatting ([`render_markdown`]) is kept apart from writing ([`write()`]), so
//! the document's content is unit-tested without disk I/O.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use rlevo_harness::metrics::{EPISODE_LENGTH_MEAN, RETURN_MEAN};
use rlevo_harness::summary::{Phase, Provenance, SuiteSummary, TrialSummary};

use crate::trial::{TrialKind, env_name, open_recording_stream, summary_origin};

/// Headline generation scalar metrics surfaced in the summary when present.
const GENERATION_HEADLINES: [&str; 5] = [
    "ea/best_fitness_ever",
    "ea/best_fitness",
    "coea/binding_fitness",
    "coea/best_fitness_a",
    "coea/best_fitness_b",
];

/// Everything needed to render and write the run's static Markdown summary.
#[derive(Debug)]
pub(crate) struct SummaryInput<'a> {
    pub(crate) kind: TrialKind,
    pub(crate) app_id: &'a str,
    pub(crate) run_id: &'a str,
    pub(crate) label: &'a str,
    pub(crate) sdk_version: &'a str,
    pub(crate) env_ids: &'a [String],
    pub(crate) report: &'a SuiteSummary,
}

/// Overflow-safe mean and population standard deviation over finite values,
/// returning `None` when empty or when rescaling would produce a non-finite
/// result.
#[allow(clippy::cast_precision_loss, reason = "trial count is far below 2^53")]
fn mean_sd(finite: &[f64]) -> Option<(f64, f64)> {
    if finite.is_empty() {
        return None;
    }
    let scale = finite.iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Some((0.0, 0.0));
    }
    let n = finite.len() as f64;
    let u_mean = finite.iter().map(|&v| v / scale).sum::<f64>() / n;
    let u_var = finite
        .iter()
        .map(|&v| (v / scale - u_mean).powi(2))
        .sum::<f64>()
        / n;
    let mean = u_mean * scale;
    let sd = u_var.sqrt() * scale;
    (mean.is_finite() && sd.is_finite()).then_some((mean, sd))
}

/// Evaluation mean return for one non-errored episodic trial, reading the
/// harness aggregate scalar when present and falling back to raw
/// `Phase::Evaluation` episodes otherwise.
///
/// Returns `None` when the trial played zero evaluation episodes (avoiding
/// fabricated `0.0` headlines from `core_metrics(&[], &[], ...)` on
/// training-only runs). Non-finite returns are preserved as `Some(NaN/Inf)`
/// so cross-seed aggregation surfaces poisoned seeds instead of silently
/// dropping them.
#[allow(
    clippy::cast_precision_loss,
    reason = "episode count is far below 2^53"
)]
fn eval_return(trial: &TrialSummary) -> Option<f64> {
    if !trial
        .episodes
        .iter()
        .any(|ep| ep.phase == Phase::Evaluation)
    {
        return None;
    }
    if let Some(&v) = trial.scalars.get(RETURN_MEAN) {
        return Some(v);
    }
    let mut sum = 0.0;
    let mut count = 0_usize;
    for ep in trial
        .episodes
        .iter()
        .filter(|ep| ep.phase == Phase::Evaluation)
    {
        sum += ep.return_value;
        count += 1;
    }
    if count > 0 {
        Some(sum / count as f64)
    } else {
        None
    }
}

/// Evaluation mean episode length for one non-errored episodic trial.
///
/// Returns `None` when the trial played zero evaluation episodes; preserves
/// non-finite values so cross-seed reporting never drops them silently.
#[allow(
    clippy::cast_precision_loss,
    reason = "episode counts and lengths are far below 2^53"
)]
fn eval_length(trial: &TrialSummary) -> Option<f64> {
    if !trial
        .episodes
        .iter()
        .any(|ep| ep.phase == Phase::Evaluation)
    {
        return None;
    }
    if let Some(&v) = trial.scalars.get(EPISODE_LENGTH_MEAN) {
        return Some(v);
    }
    let mut sum = 0.0;
    let mut count = 0_usize;
    for ep in trial
        .episodes
        .iter()
        .filter(|ep| ep.phase == Phase::Evaluation)
    {
        sum += ep.length as f64;
        count += 1;
    }
    if count > 0 {
        Some(sum / count as f64)
    } else {
        None
    }
}

fn format_stat(stat: (f64, f64)) -> String {
    format!("{:.4} ± {:.4}", stat.0, stat.1)
}

/// Formats one cross-seed headline series, annotating the finite fraction
/// whenever any reporting seed produced a non-finite value.
fn format_series_stat(label: &str, values: &[f64]) -> Option<String> {
    if values.is_empty() {
        return None;
    }
    let total = values.len();
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() == total {
        mean_sd(&finite).map(|stat| format!("{label} {}", format_stat(stat)))
    } else if finite.is_empty() {
        Some(format!("{label} non-finite (0/{total} finite)"))
    } else {
        mean_sd(&finite).map(|stat| {
            format!(
                "{label} {} ({}/{total} finite)",
                format_stat(stat),
                finite.len()
            )
        })
    }
}

fn headline_stats(kind: TrialKind, ok_trials: &[&TrialSummary]) -> String {
    if ok_trials.is_empty() {
        return "—".to_string();
    }
    let mut parts = Vec::new();
    match kind {
        TrialKind::Episodic => {
            let returns: Vec<f64> = ok_trials.iter().filter_map(|t| eval_return(t)).collect();
            if let Some(part) = format_series_stat("eval return", &returns) {
                parts.push(part);
            }
            let lengths: Vec<f64> = ok_trials.iter().filter_map(|t| eval_length(t)).collect();
            if let Some(part) = format_series_stat("eval length", &lengths) {
                parts.push(part);
            }
        }
        TrialKind::Generation => {
            for key in GENERATION_HEADLINES {
                let vals: Vec<f64> = ok_trials
                    .iter()
                    .filter_map(|t| t.scalars.get(key).copied())
                    .collect();
                if let Some(part) = format_series_stat(&format!("`{key}`"), &vals) {
                    parts.push(part);
                }
            }
        }
    }
    if parts.is_empty() {
        "—".to_string()
    } else {
        parts.join("; ")
    }
}

/// Collapses CR/LF line breaks into single spaces so free text stays on one
/// Markdown line (table rows, headings, bullet items).
fn single_line(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.chars() {
        if matches!(ch, '\r' | '\n') {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out.trim().to_string()
}

/// Escapes pipe characters and collapses line breaks so a Markdown table cell
/// stays well-formed while keeping intentional inline formatting (e.g.
/// backticked metric names in headline stats).
fn cell(text: &str) -> String {
    single_line(text).replace('|', "\\|")
}

/// Sanitizes free text for placement inside a single-backtick inline code span
/// (and optionally a Markdown table cell): collapses line breaks, escapes `|`,
/// and replaces `` ` `` so user-supplied names cannot break the code span.
fn code_cell(text: &str) -> String {
    cell(text).replace('`', "'")
}

fn write_provenance(md: &mut String, input: &SummaryInput<'_>) {
    let _ = writeln!(md, "## Provenance\n");
    let provenance: Option<&Provenance> = input.report.provenance.as_ref().or_else(|| {
        input
            .report
            .trials
            .iter()
            .find_map(|t| t.provenance.as_ref())
    });
    if let Some(build) = provenance {
        let _ = writeln!(md, "- **rlevo version:** `{}`", build.rlevo_version);
        let _ = writeln!(md, "- **Platform:** `{}`", build.platform);
        if let Some(commit) = &build.git_commit {
            let dirty = match build.git_dirty {
                Some(true) => " (dirty)",
                Some(false) => " (clean)",
                None => "",
            };
            let _ = writeln!(md, "- **Git commit:** `{commit}`{dirty}");
        }
        if let Some(rustc) = &build.rustc_version {
            let _ = writeln!(md, "- **rustc:** `{rustc}`");
        }
    }
    let _ = writeln!(md, "- **Rerun SDK:** `{}`\n", input.sdk_version);
}

/// Renders the run summary as GitHub-flavored Markdown.
pub(crate) fn render_markdown(input: &SummaryInput<'_>) -> String {
    let mut md = String::new();
    let kind_str = match input.kind {
        TrialKind::Episodic => "episodic",
        TrialKind::Generation => "generation",
    };
    let label_display = if input.label.is_empty() {
        "(empty)"
    } else {
        input.label
    };

    let suite_heading = single_line(&input.report.suite_name);
    let label_heading = single_line(label_display);
    let _ = writeln!(md, "# {suite_heading} — {label_heading}\n");
    let _ = writeln!(md, "- **Suite:** `{}`", code_cell(&input.report.suite_name));
    let _ = writeln!(md, "- **Run label:** `{}`", code_cell(label_display));
    let _ = writeln!(md, "- **Run ID:** `{}`", code_cell(input.run_id));
    let _ = writeln!(md, "- **Base seed:** `{}`", input.report.base_seed);
    let _ = writeln!(md, "- **Kind:** `{kind_str}`");
    let _ = writeln!(md, "- **Application ID:** `{}`\n", code_cell(input.app_id));

    write_provenance(&mut md, input);

    // Group trials by `env_idx` (never raw `env_id`) so repeated environment
    // IDs stay separate with their own task hashes and statistics.
    let mut by_env: BTreeMap<usize, Vec<&TrialSummary>> = BTreeMap::new();
    for env_idx in 0..input.env_ids.len() {
        by_env.entry(env_idx).or_default();
    }
    for trial in &input.report.trials {
        by_env.entry(trial.key.env_idx).or_default().push(trial);
    }

    let _ = writeln!(md, "## Environments\n");
    let _ = writeln!(
        md,
        "| Environment | Task hash | Seeds (ok / total) | Errored | Headline stats |"
    );
    let _ = writeln!(md, "| --- | --- | --- | --- | --- |");
    for (env_idx, trials) in &by_env {
        let name = env_name(input.env_ids, *env_idx).unwrap_or_else(|| {
            trials
                .first()
                .map_or_else(|| format!("env-{env_idx}"), |t| t.env_id.clone())
        });
        let task_hash = input
            .report
            .tasks
            .get(*env_idx)
            .and_then(Option::as_ref)
            .map(|fp| fp.hash.as_str())
            .or_else(|| trials.iter().find_map(|t| t.task_hash.as_deref()))
            .unwrap_or("—");
        let total = trials.len();
        let ok_trials: Vec<&TrialSummary> = trials.iter().copied().filter(|t| !t.errored).collect();
        let ok = ok_trials.len();
        let errored = total - ok;
        let stats = headline_stats(input.kind, &ok_trials);
        let _ = writeln!(
            md,
            "| `{}` | `{}` | {ok} / {total} | {errored} | {} |",
            code_cell(&name),
            code_cell(task_hash),
            cell(&stats),
        );
    }

    let _ = writeln!(md, "\n## Trial Errors\n");
    let errors: Vec<&TrialSummary> = input.report.trials.iter().filter(|t| t.errored).collect();
    if errors.is_empty() {
        let _ = writeln!(md, "No trial errors.");
    } else {
        for trial in errors {
            let name =
                env_name(input.env_ids, trial.key.env_idx).unwrap_or_else(|| trial.env_id.clone());
            let message = single_line(trial.error_message.as_deref().unwrap_or("unknown error"));
            let _ = writeln!(
                md,
                "- **`{}`**, trial {} (seed `{}`): {message}",
                code_cell(&name),
                trial.key.trial_idx,
                trial.trial_seed
            );
        }
    }

    md
}

/// Writes the static Markdown run summary to `path` under the run's
/// application ID and recording ID, returning the number of refused log or
/// flush calls (`0` on clean success).
///
/// # Errors
///
/// When the file cannot be opened.
pub(crate) fn write(
    path: &Path,
    input: &SummaryInput<'_>,
    #[cfg(feature = "live")] live: Option<&crate::live::SharedLiveSink>,
) -> Result<u64, rerun::RecordingStreamError> {
    let stream = open_recording_stream(
        input.app_id,
        input.run_id,
        path,
        #[cfg(feature = "live")]
        live,
    )?;
    // The wall clock would make two runs of one seed differ.
    stream.set_log_time_enabled(false);
    let md = render_markdown(input);
    let mut refused = 0_u64;
    if stream
        .log_static(
            summary_origin(input.label),
            &rerun::TextDocument::from_markdown(md),
        )
        .is_err()
    {
        refused += 1;
    }
    if stream.flush_blocking().is_err() {
        refused += 1;
    }
    Ok(refused)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlevo_core::environment::EpisodeStatus;
    use rlevo_harness::suite::TrialKey;
    use rlevo_harness::summary::EpisodeSummary;

    #[test]
    fn renders_empty_report_without_nan_or_panic() {
        let report = SuiteSummary::new("empty-suite".to_string(), 42);
        let env_ids = vec!["cartpole".to_string()];
        let md = render_markdown(&SummaryInput {
            kind: TrialKind::Episodic,
            app_id: "rlevo-episodic:cartpole",
            run_id: "00000000000000aa",
            label: "ppo",
            sdk_version: "0.43.2",
            env_ids: &env_ids,
            report: &report,
        });
        assert!(md.contains("00000000000000aa"), "{md}");
        assert!(md.contains("empty-suite"), "{md}");
        assert!(md.contains("No trial errors."), "{md}");
        assert!(!md.contains("NaN"), "{md}");
    }

    #[test]
    fn groups_repeated_env_ids_by_index_and_lists_errors() {
        let mut report = SuiteSummary::new("multi".to_string(), 7);
        let mut t0 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "cartpole".to_string(),
            100,
        );
        t0.task_hash = Some("hash-zero".to_string());
        t0.episodes.push(EpisodeSummary::new(
            Phase::Evaluation,
            0,
            10.0,
            5,
            EpisodeStatus::Terminated,
        ));

        let mut t1 = TrialSummary::new(
            TrialKey {
                env_idx: 1,
                trial_idx: 0,
            },
            "cartpole".to_string(),
            200,
        );
        t1.task_hash = Some("hash-one".to_string());
        t1.errored = true;
        t1.error_message = Some("boom".to_string());

        report.trials = vec![t0, t1];
        let env_ids = vec!["cartpole".to_string(), "cartpole".to_string()];
        let md = render_markdown(&SummaryInput {
            kind: TrialKind::Episodic,
            app_id: "rlevo-episodic:0-cartpole:1-cartpole",
            run_id: "00000000000000bb",
            label: "ppo",
            sdk_version: "0.43.2",
            env_ids: &env_ids,
            report: &report,
        });
        assert!(
            md.contains("`0-cartpole` | `hash-zero` | 1 / 1 | 0"),
            "{md}"
        );
        assert!(md.contains("`1-cartpole` | `hash-one` | 0 / 1 | 1"), "{md}");
        assert!(md.contains("eval return 10.0000 ± 0.0000"), "{md}");
        assert!(
            md.contains("`1-cartpole`**, trial 0 (seed `200`): boom"),
            "{md}"
        );
    }

    #[test]
    fn training_only_run_with_core_metrics_reports_dash_not_zero() {
        let mut report = SuiteSummary::new("train-only".to_string(), 1);
        let mut t0 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "cartpole".to_string(),
            10,
        );
        t0.episodes.push(EpisodeSummary::new(
            Phase::Training,
            0,
            25.0,
            12,
            EpisodeStatus::Terminated,
        ));
        // Mirrors `Evaluator`'s `core_metrics(&[], &[], ...)` when `num_episodes == 0`.
        t0.absorb_harness_metrics(rlevo_harness::metrics::core_metrics(&[], &[], 0.1, None));
        report.trials.push(t0);

        let env_ids = vec!["cartpole".to_string()];
        let md = render_markdown(&SummaryInput {
            kind: TrialKind::Episodic,
            app_id: "rlevo-episodic:cartpole",
            run_id: "00000000000000cc",
            label: "ppo",
            sdk_version: "0.43.2",
            env_ids: &env_ids,
            report: &report,
        });
        assert!(md.contains("| `cartpole` | `—` | 1 / 1 | 0 | — |"), "{md}");
        assert!(!md.contains("eval return"), "{md}");
        assert!(!md.contains("eval length"), "{md}");
    }

    #[test]
    fn non_finite_eval_episode_is_not_dropped_to_fabricate_clean_return() {
        let mut report = SuiteSummary::new("poisoned".to_string(), 2);
        let mut t0 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "cartpole".to_string(),
            10,
        );
        t0.episodes.push(EpisodeSummary::new(
            Phase::Evaluation,
            0,
            100.0,
            10,
            EpisodeStatus::Terminated,
        ));
        t0.episodes.push(EpisodeSummary::new(
            Phase::Evaluation,
            1,
            f64::NAN,
            10,
            EpisodeStatus::Terminated,
        ));
        // With `core_metrics` absorbed (`RETURN_MEAN = NaN`)...
        let mut with_scalar = t0.clone();
        with_scalar.absorb_harness_metrics(rlevo_harness::metrics::core_metrics(
            &[100.0, f64::NAN],
            &[10, 10],
            0.1,
            None,
        ));
        assert!(eval_return(&with_scalar).is_some_and(|v| !v.is_finite()));
        // ...and without `RETURN_MEAN` scalar (raw fallback).
        assert!(eval_return(&t0).is_some_and(|v| !v.is_finite()));

        report.trials.push(with_scalar);
        let env_ids = vec!["cartpole".to_string()];
        let md = render_markdown(&SummaryInput {
            kind: TrialKind::Episodic,
            app_id: "rlevo-episodic:cartpole",
            run_id: "00000000000000dd",
            label: "ppo",
            sdk_version: "0.43.2",
            env_ids: &env_ids,
            report: &report,
        });
        assert!(md.contains("eval return non-finite (0/1 finite)"), "{md}");
        assert!(!md.contains("100.0000"), "{md}");
        assert!(md.contains("eval length 10.0000 ± 0.0000"), "{md}");
    }

    #[test]
    fn mixed_finite_and_non_finite_seeds_annotate_finite_count() {
        // Episodic: seed 0 clean (100.0), seed 1 poisoned (NaN).
        let mut ep_report = SuiteSummary::new("mixed-ep".to_string(), 1);
        let mut e0 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "cartpole".to_string(),
            1,
        );
        e0.episodes.push(EpisodeSummary::new(
            Phase::Evaluation,
            0,
            100.0,
            10,
            EpisodeStatus::Terminated,
        ));
        e0.absorb_harness_metrics(rlevo_harness::metrics::core_metrics(
            &[100.0],
            &[10],
            0.1,
            None,
        ));
        let mut e1 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 1,
            },
            "cartpole".to_string(),
            2,
        );
        e1.episodes.push(EpisodeSummary::new(
            Phase::Evaluation,
            0,
            f64::NAN,
            10,
            EpisodeStatus::Terminated,
        ));
        e1.absorb_harness_metrics(rlevo_harness::metrics::core_metrics(
            &[f64::NAN],
            &[10],
            0.1,
            None,
        ));
        ep_report.trials = vec![e0, e1];
        let env_ids = vec!["cartpole".to_string()];
        let ep_md = render_markdown(&SummaryInput {
            kind: TrialKind::Episodic,
            app_id: "rlevo-episodic:cartpole",
            run_id: "00000000000000ef",
            label: "ppo",
            sdk_version: "0.43.2",
            env_ids: &env_ids,
            report: &ep_report,
        });
        assert!(
            ep_md.contains("eval return 100.0000 ± 0.0000 (1/2 finite)"),
            "{ep_md}"
        );

        // Generation: seed 0 finite (1.0), seed 1 NaN.
        let mut gen_report = SuiteSummary::new("mixed-gen".to_string(), 1);
        let mut g0 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "sphere".to_string(),
            1,
        );
        g0.scalars.insert("ea/best_fitness_ever".to_string(), 1.0);
        let mut g1 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 1,
            },
            "sphere".to_string(),
            2,
        );
        g1.scalars
            .insert("ea/best_fitness_ever".to_string(), f64::NAN);
        gen_report.trials = vec![g0, g1];
        let gen_envs = vec!["sphere".to_string()];
        let gen_md = render_markdown(&SummaryInput {
            kind: TrialKind::Generation,
            app_id: "rlevo-generation:sphere",
            run_id: "00000000000000f0",
            label: "cmaes",
            sdk_version: "0.43.2",
            env_ids: &gen_envs,
            report: &gen_report,
        });
        assert!(
            gen_md.contains("`ea/best_fitness_ever` 1.0000 ± 0.0000 (1/2 finite)"),
            "{gen_md}"
        );
    }

    #[test]
    fn mean_sd_handles_extreme_finite_magnitudes_without_overflow() {
        let (m1, s1) = mean_sd(&[1e308, 1e308]).expect("finite mean/sd");
        assert!(m1.is_finite() && s1.is_finite());
        assert!((m1 - 1e308).abs() <= 1e294);
        assert!(s1.abs() <= 1e294);

        let (m2, s2) = mean_sd(&[-1e200, 1e200]).expect("finite mean/sd");
        assert!(m2.is_finite() && s2.is_finite());
        assert!(m2.abs() <= 1e186);
        assert!((s2 - 1e200).abs() <= 1e186);
    }

    #[test]
    fn sanitizes_newlines_pipes_and_backticks_in_names_and_errors() {
        let mut report = SuiteSummary::new("suite\nname".to_string(), 3);
        let mut t0 = TrialSummary::new(
            TrialKey {
                env_idx: 0,
                trial_idx: 0,
            },
            "env|with`tick\nline".to_string(),
            5,
        );
        t0.errored = true;
        t0.error_message = Some("assertion failed:\n  left: 1\n right: 2".to_string());
        report.trials.push(t0);

        let env_ids = vec!["env|with`tick\nline".to_string()];
        let md = render_markdown(&SummaryInput {
            kind: TrialKind::Episodic,
            app_id: "rlevo-episodic:env",
            run_id: "00000000000000ee",
            label: "run`a\nb",
            sdk_version: "0.43.2",
            env_ids: &env_ids,
            report: &report,
        });
        assert!(
            md.contains("| `env\\|with'tick line` | `—` | 0 / 1 | 1 | — |"),
            "{md}"
        );
        assert!(
            md.contains("`env\\|with'tick line`**, trial 0 (seed `5`): assertion failed:   left: 1  right: 2"),
            "{md}"
        );
    }
}
