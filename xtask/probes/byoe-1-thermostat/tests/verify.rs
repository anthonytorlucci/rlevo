//! Outside-in verification of `byoe-1-thermostat` steps 7–9 using probe
//! `[dev-dependencies]` (`rerun` SDK + `serde_json`) so consumer
//! `[dependencies]` stay pure.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

use rerun::external::re_log_types::{EntityPath, TimelineName};
use rerun::{ChunkStore, ChunkStoreConfig, StoreKind};
use serde_json::Value;

const ENV_ID: &str = "thermostat";
const SUITE_NAME: &str = "byoe-1";
const LABEL: &str = "bang-bang";
const TRIALS: usize = 2;
const EPISODES: usize = 3;
const HORIZON: usize = 24;

#[test]
fn verify() {
    #[cfg(feature = "json")]
    emit("export-json", verify_json());
    #[cfg(feature = "rerun")]
    {
        emit("stream-rerun", verify_rerun());
        emit("rrd-contents", verify_rrd_contents());
    }
}

fn emit(label: &str, outcome: Result<String, String>) {
    match outcome {
        Ok(detail) => eprintln!("PROBE-STEP {label} PASS :: {detail}"),
        Err(detail) => eprintln!("PROBE-STEP {label} FAIL :: {detail}"),
    }
}

struct Recorded {
    application_id: String,
    recording_id: String,
    store: ChunkStore,
}

fn read_rrd(path: &Path) -> Result<Recorded, String> {
    let mut file =
        File::open(path).map_err(|e| format!("could not open {}: {e}", path.display()))?;
    let stores = ChunkStore::from_rrd_reader(&ChunkStoreConfig::DEFAULT, &mut file)
        .map_err(|e| format!("could not decode {}: {e}", path.display()))?;
    let (id, store) = stores
        .into_iter()
        .find(|(id, _)| id.kind() == StoreKind::Recording)
        .ok_or_else(|| format!("{} holds no Recording store", path.display()))?;
    Ok(Recorded {
        application_id: id.application_id().to_string(),
        recording_id: id.recording_id().to_string(),
        store,
    })
}

impl Recorded {
    fn entities(&self) -> BTreeSet<String> {
        self.store
            .all_entities_sorted()
            .iter()
            .map(ToString::to_string)
            .collect()
    }

    fn text(&self, entity: &EntityPath, component: &'static str) -> Option<String> {
        self.store
            .iter_physical_chunks()
            .filter(|chunk| chunk.entity_path() == entity)
            .flat_map(|chunk| {
                chunk
                    .iter_slices::<String>(component.into())
                    .flatten()
                    .map(|text| text.to_string())
                    .collect::<Vec<_>>()
            })
            .next()
    }

    fn series(&self, entity: &EntityPath, timeline: &str) -> Vec<(i64, f64)> {
        let timeline = TimelineName::try_new(timeline).expect("valid timeline name");
        let component = rerun::Scalars::descriptor_scalars().component;
        let mut rows = Vec::new();
        for chunk in self.store.iter_physical_chunks() {
            if chunk.entity_path() != entity {
                continue;
            }
            let Some(column) = chunk.timelines().get(&timeline) else {
                continue;
            };
            for (time, values) in column
                .times_raw()
                .iter()
                .zip(chunk.iter_slices::<f64>(component))
            {
                rows.extend(values.iter().map(|v| (*time, *v)));
            }
        }
        rows.sort_by_key(|row| row.0);
        rows
    }

    fn has_component(&self, entity: &EntityPath, component: rerun::ComponentIdentifier) -> bool {
        self.store
            .iter_physical_chunks()
            .filter(|chunk| chunk.entity_path() == entity)
            .any(|chunk| chunk.components().contains_key(&component))
    }
}

fn read_json(path: &str) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("could not read {path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid JSON in {path}: {e}"))
}

fn check_provenance(where_: &str, prov: &Value) -> Result<(), String> {
    let decoy = std::env::var("RLEVO_PROBE_DECOY_HEAD")
        .map_err(|_| "RLEVO_PROBE_DECOY_HEAD not set by xtask".to_string())?;
    let packaged_commit = std::env::var("RLEVO_PROBE_PACKAGED_COMMIT")
        .ok()
        .filter(|s| !s.is_empty());
    let packaged_dirty = std::env::var("RLEVO_PROBE_PACKAGED_DIRTY")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s == "true");

    let commit = prov["git_commit"].as_str();
    let dirty = prov["git_dirty"].as_bool();

    if commit == Some(decoy.as_str()) {
        return Err(format!(
            "{where_}: git_commit recorded the decoy repository's HEAD ({decoy})"
        ));
    }
    match (packaged_commit.as_deref(), packaged_dirty) {
        (Some(expected_sha), Some(expected_dirty)) => {
            if commit != Some(expected_sha) {
                return Err(format!(
                    "{where_}: git_commit is {commit:?}, expected packaged {expected_sha:?}"
                ));
            }
            if dirty != Some(expected_dirty) {
                return Err(format!(
                    "{where_}: git_dirty is {dirty:?}, expected packaged {expected_dirty:?}"
                ));
            }
        }
        _ => {
            if commit.is_some() || dirty.is_some() {
                return Err(format!(
                    "{where_}: expected absent git_commit/git_dirty without .cargo_vcs_info.json, \
                     got commit={commit:?} dirty={dirty:?}"
                ));
            }
        }
    }
    Ok(())
}

/// Step 7 (`export-json`): verify the JSON written by `JsonSink` alone.
fn verify_json() -> Result<String, String> {
    let doc = read_json("json-out/report.json")?;
    let report_prov = doc
        .get("provenance")
        .filter(|v| v.is_object())
        .ok_or("report JSON missing top-level provenance")?;
    check_provenance("report.provenance", report_prov)?;

    let trials = doc["trials"]
        .as_array()
        .ok_or("report JSON missing trials array")?;
    if trials.len() != TRIALS {
        return Err(format!("expected {TRIALS} trials, got {}", trials.len()));
    }
    for (idx, trial) in trials.iter().enumerate() {
        let env_id = trial
            .get("env_id")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("trial {idx} missing top-level string env_id"))?;
        if env_id != ENV_ID {
            return Err(format!(
                "trial {idx} env_id is `{env_id}`, expected `{ENV_ID}` (not `{SUITE_NAME}`)"
            ));
        }
        let trial_prov = trial
            .get("provenance")
            .filter(|v| v.is_object())
            .ok_or_else(|| format!("trial {idx} missing provenance"))?;
        check_provenance(&format!("trials[{idx}].provenance"), trial_prov)?;

        let episodes = trial["episodes"]
            .as_array()
            .ok_or_else(|| format!("trial {idx} missing episodes"))?;
        if episodes.len() != EPISODES {
            return Err(format!(
                "trial {idx}: expected {EPISODES} episodes, got {}",
                episodes.len()
            ));
        }
        for (ep_idx, ep) in episodes.iter().enumerate() {
            let phase = ep["phase"].as_str().unwrap_or("");
            let status = ep["status"].as_str().unwrap_or("");
            let length = ep["length"].as_u64().unwrap_or(0) as usize;
            if phase != "Evaluation" || status != "Terminated" || length != HORIZON {
                return Err(format!(
                    "trial {idx} episode {ep_idx}: got phase={phase:?} status={status:?} \
                     length={length}; expected Evaluation/Terminated/{HORIZON}"
                ));
            }
        }
    }
    Ok(format!(
        "{TRIALS} trials in JSON, env_id=`{ENV_ID}`, provenance matches packaged VCS (not decoy), \
         all {EPISODES} eval episodes Terminated at {HORIZON} steps"
    ))
}

/// Step 8 (`stream-rerun`): verify JSON + per-trial `.rrd` files,
/// application/recording IDs, metrics, and trial 0's `SceneSource` frames.
fn verify_rerun() -> Result<String, String> {
    let doc = read_json("rerun-out/report.json")?;
    let run_id = doc["run_id"]
        .as_str()
        .ok_or("rerun-out/report.json missing run_id")?;
    if run_id.len() != 16 || !run_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("run_id `{run_id}` is not 16 hex digits"));
    }
    let trials = doc["trials"]
        .as_array()
        .ok_or("rerun-out/report.json missing trials")?;
    if trials.len() != TRIALS {
        return Err(format!("expected {TRIALS} trials, got {}", trials.len()));
    }

    let expected_app_id = format!("rlevo-episodic:{ENV_ID}");
    for trial in trials {
        let trial_idx = trial["key"]["trial_idx"]
            .as_u64()
            .ok_or("trial missing key.trial_idx")? as usize;
        let episodes = trial["episodes"]
            .as_array()
            .ok_or("trial missing episodes")?;
        if episodes.len() != EPISODES {
            return Err(format!(
                "trial {trial_idx}: expected {EPISODES} episodes, got {}",
                episodes.len()
            ));
        }
        let json_returns: Vec<f64> = episodes
            .iter()
            .map(|e| e["return_value"].as_f64().unwrap_or(f64::NAN))
            .collect();
        let json_lengths: Vec<f64> = episodes
            .iter()
            .map(|e| e["length"].as_u64().unwrap_or(0) as f64)
            .collect();

        let path = Path::new("rerun-out")
            .join(run_id)
            .join(format!("{LABEL}.0-{ENV_ID}.{trial_idx}.rrd"));
        let rec = read_rrd(&path)?;
        if rec.application_id != expected_app_id {
            return Err(format!(
                "trial {trial_idx}: application_id is `{}`, expected `{expected_app_id}`",
                rec.application_id
            ));
        }
        if rec.recording_id != run_id {
            return Err(format!(
                "trial {trial_idx}: recording_id is `{}`, expected `{run_id}`",
                rec.recording_id
            ));
        }

        let props = EntityPath::from(format!("/__properties/trial/{ENV_ID}/{LABEL}/{trial_idx}"));
        let prop_env = rec.text(&props, "env_id");
        if prop_env.as_deref() != Some(ENV_ID) {
            return Err(format!(
                "trial {trial_idx}: env_id property is {prop_env:?}, expected Some(`{ENV_ID}`)"
            ));
        }

        // No entity may name the suite or another environment.
        for entity in rec.entities() {
            if entity.contains(&format!("/{SUITE_NAME}/")) {
                return Err(format!(
                    "trial {trial_idx}: entity `{entity}` names suite `{SUITE_NAME}`"
                ));
            }
        }

        // Per-episode return & length on `eval_episode` and `step`.
        let ret_path = EntityPath::from(format!(
            "/metrics/episode_return/eval/{ENV_ID}/{LABEL}/{trial_idx}"
        ));
        let len_path = EntityPath::from(format!(
            "/metrics/episode_length/eval/{ENV_ID}/{LABEL}/{trial_idx}"
        ));
        for (metric_name, entity_path, expected_vals) in [
            ("episode_return", &ret_path, &json_returns),
            ("episode_length", &len_path, &json_lengths),
        ] {
            for timeline in ["eval_episode", "step"] {
                let rows = rec.series(entity_path, timeline);
                if rows.len() != EPISODES {
                    return Err(format!(
                        "trial {trial_idx} {metric_name} on {timeline}: expected {EPISODES} rows, \
                         got {}",
                        rows.len()
                    ));
                }
                for (i, ((_, actual), &expected)) in
                    rows.iter().zip(expected_vals.iter()).enumerate()
                {
                    if (actual - expected).abs() > 1e-9 {
                        return Err(format!(
                            "trial {trial_idx} {metric_name}[{i}] on {timeline}: {actual} != {expected}"
                        ));
                    }
                }
            }
        }

        let frame_prefix = format!("/env/{ENV_ID}/{LABEL}/{trial_idx}/");
        let has_frames = rec.entities().iter().any(|e| e.starts_with(&frame_prefix));
        if trial_idx == 0 {
            if !has_frames {
                return Err(format!("trial 0 missing parts under `{frame_prefix}`"));
            }
            let reward_path = EntityPath::from(format!("/metrics/env/reward/{ENV_ID}/{LABEL}/0"));
            let reward_rows = rec.series(&reward_path, "step");
            let expected_steps = EPISODES * HORIZON;
            if reward_rows.len() != expected_steps {
                return Err(format!(
                    "trial 0 /metrics/env/reward on step: expected {expected_steps} rows, got {}",
                    reward_rows.len()
                ));
            }
            let scalar_path = EntityPath::from(format!("/metrics/env/indoor_c/{ENV_ID}/{LABEL}/0"));
            let scalar_rows = rec.series(&scalar_path, "frame");
            let expected_frames = EPISODES * (HORIZON + 1);
            if scalar_rows.len() != expected_frames {
                return Err(format!(
                    "trial 0 /metrics/env/indoor_c on frame: expected {expected_frames} rows, got {}",
                    scalar_rows.len()
                ));
            }
        } else if has_frames {
            return Err(format!("trial {trial_idx} unexpectedly logged frame parts"));
        }
    }

    Ok(format!(
        "run_id={run_id}, {TRIALS} .rrd files at `{expected_app_id}`, eval metrics match JSON, \
         trial 0 logged {} reward steps and SceneSource parts",
        EPISODES * HORIZON
    ))
}

/// Step 9 (`rrd-contents`): verify `.rrd` provenance matches JSON, part archetypes
/// match `frame.rs`, no stray entities exist, and check optional viewer status.
fn verify_rrd_contents() -> Result<String, String> {
    let doc = read_json("rerun-out/report.json")?;
    let run_id = doc["run_id"]
        .as_str()
        .ok_or("rerun-out/report.json missing run_id")?;
    let trials = doc["trials"]
        .as_array()
        .ok_or("rerun-out/report.json missing trials")?;

    let mut sdk_version = None;
    for trial in trials {
        let trial_idx = trial["key"]["trial_idx"]
            .as_u64()
            .ok_or("trial missing key.trial_idx")? as usize;
        let path = Path::new("rerun-out")
            .join(run_id)
            .join(format!("{LABEL}.0-{ENV_ID}.{trial_idx}.rrd"));
        let rec = read_rrd(&path)?;
        let props = EntityPath::from(format!("/__properties/trial/{ENV_ID}/{LABEL}/{trial_idx}"));
        if sdk_version.is_none() {
            sdk_version = rec.text(&props, "rerun_version");
        }

        // Provenance match: JSON vs `.rrd` properties.
        let prov = &trial["provenance"];
        let expected_fields: [(&'static str, Option<String>); 5] = [
            (
                "rlevo_version",
                prov["rlevo_version"].as_str().map(str::to_string),
            ),
            ("platform", prov["platform"].as_str().map(str::to_string)),
            (
                "git_commit",
                prov["git_commit"].as_str().map(str::to_string),
            ),
            (
                "git_dirty",
                prov["git_dirty"].as_bool().map(|b| b.to_string()),
            ),
            (
                "rustc_version",
                prov["rustc_version"].as_str().map(str::to_string),
            ),
        ];
        for (key, expected) in expected_fields {
            let actual = rec.text(&props, key);
            if actual != expected {
                return Err(format!(
                    "trial {trial_idx} property `{key}` ({actual:?}) != JSON provenance ({expected:?})"
                ));
            }
        }

        // Exact allowed entity set — no entity at a path the run does not name.
        let mut allowed: BTreeSet<String> = BTreeSet::from([
            "/__properties".to_string(),
            format!("/__properties/trial/{ENV_ID}/{LABEL}/{trial_idx}"),
            format!("/metrics/episode_return/eval/{ENV_ID}/{LABEL}/{trial_idx}"),
            format!("/metrics/episode_length/eval/{ENV_ID}/{LABEL}/{trial_idx}"),
        ]);
        if trial_idx == 0 {
            allowed.extend([
                format!("/metrics/env/reward/{ENV_ID}/{LABEL}/0"),
                format!("/metrics/env/indoor_c/{ENV_ID}/{LABEL}/0"),
                format!("/env/{ENV_ID}/{LABEL}/0/room/target"),
                format!("/env/{ENV_ID}/{LABEL}/0/room/indoor"),
                format!("/env/{ENV_ID}/{LABEL}/0/room/outdoor"),
            ]);

            // Archetypes per `crates/rlevo-rerun/src/frame.rs`.
            let target = EntityPath::from(format!("/env/{ENV_ID}/{LABEL}/0/room/target"));
            let indoor = EntityPath::from(format!("/env/{ENV_ID}/{LABEL}/0/room/indoor"));
            let outdoor = EntityPath::from(format!("/env/{ENV_ID}/{LABEL}/0/room/outdoor"));
            let scalar = EntityPath::from(format!("/metrics/env/indoor_c/{ENV_ID}/{LABEL}/0"));

            if !rec.has_component(&target, rerun::LineStrips2D::descriptor_strips().component) {
                return Err("room/target is not logged as LineStrips2D".to_string());
            }
            for (name, entity) in [("room/indoor", &indoor), ("room/outdoor", &outdoor)] {
                if !rec.has_component(entity, rerun::Boxes2D::descriptor_centers().component)
                    || !rec.has_component(entity, rerun::Boxes2D::descriptor_half_sizes().component)
                {
                    return Err(format!("{name} is not logged as Boxes2D"));
                }
            }
            if !rec.has_component(&scalar, rerun::Scalars::descriptor_scalars().component) {
                return Err("indoor_c is not logged as Scalars".to_string());
            }
        }

        let actual_entities = rec.entities();
        let unexpected: Vec<&String> = actual_entities.difference(&allowed).collect();
        if !unexpected.is_empty() {
            return Err(format!(
                "trial {trial_idx} has unexpected entities: {unexpected:?}"
            ));
        }
    }

    let viewer_note = viewer_status(sdk_version.as_deref());
    Ok(format!(
        "provenance matches JSON across {TRIALS} trials; 4 part archetypes verified \
         (LineStrips2D, 2×Boxes2D, Scalars); no stray entities; {viewer_note}"
    ))
}

/// Optional viewer check: report whether a version-compatible `rerun` CLI is
/// installed on `PATH`, skipping cleanly in CI where no viewer is installed.
fn viewer_status(sdk_version: Option<&str>) -> String {
    let Some(sdk) = sdk_version else {
        return "viewer skipped (no rerun_version property)".to_string();
    };
    let sdk_minor = minor_of(sdk);
    let Ok(out) = Command::new("rerun").arg("--version").output() else {
        return "viewer skipped (rerun CLI not installed)".to_string();
    };
    if !out.status.success() {
        return "viewer skipped (rerun --version failed)".to_string();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let cli_ver = text.split_whitespace().nth(1).unwrap_or("").trim();
    if minor_of(cli_ver) != sdk_minor {
        return format!("viewer skipped (rerun CLI {cli_ver} != SDK {sdk})");
    }
    format!("compatible rerun CLI {cli_ver} detected")
}

fn minor_of(version: &str) -> &str {
    let mut parts = version.split('.');
    match (parts.next(), parts.next()) {
        (Some(major), Some(minor)) => &version[..major.len() + 1 + minor.len()],
        _ => version,
    }
}
