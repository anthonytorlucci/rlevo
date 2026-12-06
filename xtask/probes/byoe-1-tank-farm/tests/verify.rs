//! Outside-in verification of `byoe-1-tank-farm` steps 7–9 using probe
//! `[dev-dependencies]` (`rerun` SDK + `serde_json`) so consumer
//! `[dependencies]` stay pure.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

use rerun::external::re_log_types::{EntityPath, TimelineName};
use rerun::{ChunkStore, ChunkStoreConfig, StoreKind};
use rlevo::core::agent::Agent;
use rlevo::core::environment::Environment;
use rlevo::core::util::seed::SeedStream;
use rlevo::envs::wrappers::TimeLimit;
use serde_json::Value;

#[path = "../src/policy.rs"]
mod policy;
#[path = "../src/tank_farm.rs"]
mod tank_farm;

const ENV_ID: &str = "tank-farm";
const SUITE_NAME: &str = "byoe-1";
const LABEL: &str = "proportional";
const BASE_SEED: u64 = 2026;
const TRIALS: usize = 2;
const EPISODES: usize = 3;
const TIME_LIMIT: usize = 60;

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

    fn positions(
        &self,
        entity: &EntityPath,
        component: rerun::ComponentIdentifier,
    ) -> Vec<(i64, Vec<[f32; 2]>)> {
        let frame = TimelineName::try_new("frame").expect("valid timeline name");
        let mut rows = Vec::new();
        for chunk in self.store.iter_physical_chunks() {
            if chunk.entity_path() != entity {
                continue;
            }
            let Some(column) = chunk.timelines().get(&frame) else {
                continue;
            };
            for (time, values) in column
                .times_raw()
                .iter()
                .zip(chunk.iter_slices::<[f32; 2]>(component))
            {
                rows.push((*time, values.to_vec()));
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

/// Replay trial 0 deterministically (independently of `Suite::with_scene`) to
/// obtain the true `[h1, h2]` tank levels at every evaluation frame
/// (`3 * (1 + 60) = 183` frames) so stale or initial-only scenes are caught.
fn expected_trial0_levels(trial0_seed: u64) -> Result<Vec<[f32; 2]>, String> {
    let seeds = SeedStream::new(BASE_SEED);
    let env_seed = seeds.env_seed(trial0_seed);
    let mut env = TimeLimit::new(tank_farm::TankFarm::with_seed(env_seed), TIME_LIMIT);
    let mut agent = policy::Proportional;
    // `Proportional::act` ignores the RNG; any seeded `StdRng` satisfies `&mut dyn Rng`.
    use rlevo::core::rand::SeedableRng;
    let mut rng = rlevo::core::rand::rngs::StdRng::seed_from_u64(0);

    let mut levels = Vec::with_capacity(EPISODES * (TIME_LIMIT + 1));
    for _ in 0..EPISODES {
        let mut snap = env
            .reset()
            .map_err(|e| format!("replay reset failed: {e}"))?;
        levels.push(env.inner().state().levels);
        while !snap.status.is_done() {
            let action = agent.act(&snap.observation, &mut rng);
            snap = env
                .step(action)
                .map_err(|e| format!("replay step failed: {e}"))?;
            levels.push(env.inner().state().levels);
        }
    }
    Ok(levels)
}

/// Verify that at every frame `f`, the latest `Boxes2D` row for `tank1/fluid`
/// and `tank2/fluid` yields a top edge matching that frame's true level within
/// `1e-6` once `rlevo-rerun`'s y-negation is undone.
fn check_fluid_top_edges(rec: &Recorded, trial0_seed: u64) -> Result<usize, String> {
    let expected = expected_trial0_levels(trial0_seed)?;
    let tank1 = EntityPath::from(format!("/env/{ENV_ID}/{LABEL}/0/tank1/fluid"));
    let tank2 = EntityPath::from(format!("/env/{ENV_ID}/{LABEL}/0/tank2/fluid"));

    for (tank_idx, name, entity) in [(0, "tank1/fluid", &tank1), (1, "tank2/fluid", &tank2)] {
        let centers = rec.positions(entity, rerun::Boxes2D::descriptor_centers().component);
        let halves = rec.positions(entity, rerun::Boxes2D::descriptor_half_sizes().component);
        if centers.is_empty() || centers.len() != halves.len() {
            return Err(format!(
                "{name}: expected matching non-empty centers ({}) and half_sizes ({})",
                centers.len(),
                halves.len()
            ));
        }
        for (frame_idx, levels) in expected.iter().enumerate() {
            let t = i64::try_from(frame_idx).unwrap();
            let (_, c_row) = centers
                .iter()
                .rev()
                .find(|(time, _)| *time <= t)
                .ok_or_else(|| format!("{name}: no centers row at or before frame {t}"))?;
            let (_, h_row) = halves
                .iter()
                .rev()
                .find(|(time, _)| *time <= t)
                .ok_or_else(|| format!("{name}: no half_sizes row at or before frame {t}"))?;
            if c_row.len() != 1 || h_row.len() != 1 {
                return Err(format!(
                    "{name} frame {t}: expected 1 box, got {} centers / {} half_sizes",
                    c_row.len(),
                    h_row.len()
                ));
            }
            // `frame.rs` stores `centre_y = -0.5 * (min_y + max_y)` and
            // `half_y = 0.5 * (max_y - min_y)`. Undoing y-negation gives:
            // `top_edge = -centre_y + half_y`.
            let top_edge = -c_row[0][1] + h_row[0][1];
            let true_level = levels[tank_idx];
            if (top_edge - true_level).abs() > 1e-6 {
                return Err(format!(
                    "{name} frame {t}: top edge {top_edge:.7} != true level {true_level:.7}"
                ));
            }
        }
    }
    Ok(expected.len())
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
            if phase != "Evaluation" || status != "Truncated" || length != TIME_LIMIT {
                return Err(format!(
                    "trial {idx} episode {ep_idx}: got phase={phase:?} status={status:?} \
                     length={length}; expected Evaluation/Truncated/{TIME_LIMIT}"
                ));
            }
        }
    }
    Ok(format!(
        "{TRIALS} trials in JSON, env_id=`{ENV_ID}` behind TimeLimit, provenance matches packaged \
         VCS (not decoy), all {EPISODES} eval episodes Truncated at {TIME_LIMIT} steps"
    ))
}

/// Step 8 (`stream-rerun`): verify JSON + per-trial `.rrd` files,
/// application/recording IDs, metrics, trial 0's `Suite::with_scene` frames,
/// and that both fluid boxes' top edges equal true tank levels at every frame.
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
    let mut checked_frames = 0;
    for trial in trials {
        let trial_idx = trial["key"]["trial_idx"]
            .as_u64()
            .ok_or("trial missing key.trial_idx")? as usize;
        let trial_seed = trial["trial_seed"]
            .as_u64()
            .ok_or("trial missing trial_seed")?;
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

        for entity in rec.entities() {
            if entity.contains(&format!("/{SUITE_NAME}/")) {
                return Err(format!(
                    "trial {trial_idx}: entity `{entity}` names suite `{SUITE_NAME}`"
                ));
            }
        }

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
            let expected_steps = EPISODES * TIME_LIMIT;
            if reward_rows.len() != expected_steps {
                return Err(format!(
                    "trial 0 /metrics/env/reward on step: expected {expected_steps} rows, got {}",
                    reward_rows.len()
                ));
            }
            checked_frames = check_fluid_top_edges(&rec, trial_seed)?;
        } else if has_frames {
            return Err(format!("trial {trial_idx} unexpectedly logged frame parts"));
        }
    }

    Ok(format!(
        "run_id={run_id}, {TRIALS} .rrd files at `{expected_app_id}`, eval metrics match JSON, \
         trial 0 logged {} reward steps and fluid top edges match across all {checked_frames} frames",
        EPISODES * TIME_LIMIT
    ))
}

/// Step 9 (`rrd-contents`): verify `.rrd` provenance matches JSON, part archetypes
/// match `frame.rs`, no stray entities exist, and report optional viewer status.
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

        let mut allowed: BTreeSet<String> = BTreeSet::from([
            "/__properties".to_string(),
            format!("/__properties/trial/{ENV_ID}/{LABEL}/{trial_idx}"),
            format!("/metrics/episode_return/eval/{ENV_ID}/{LABEL}/{trial_idx}"),
            format!("/metrics/episode_length/eval/{ENV_ID}/{LABEL}/{trial_idx}"),
        ]);
        if trial_idx == 0 {
            allowed.extend([
                format!("/metrics/env/reward/{ENV_ID}/{LABEL}/0"),
                format!("/env/{ENV_ID}/{LABEL}/0/tank1/outline"),
                format!("/env/{ENV_ID}/{LABEL}/0/tank1/fluid"),
                format!("/env/{ENV_ID}/{LABEL}/0/tank2/outline"),
                format!("/env/{ENV_ID}/{LABEL}/0/tank2/fluid"),
            ]);

            for part in [
                "tank1/outline",
                "tank1/fluid",
                "tank2/outline",
                "tank2/fluid",
            ] {
                let entity = EntityPath::from(format!("/env/{ENV_ID}/{LABEL}/0/{part}"));
                if !rec.has_component(&entity, rerun::Boxes2D::descriptor_centers().component)
                    || !rec
                        .has_component(&entity, rerun::Boxes2D::descriptor_half_sizes().component)
                {
                    return Err(format!("{part} is not logged as Boxes2D"));
                }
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
         (4×Boxes2D); no stray entities; {viewer_note}"
    ))
}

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
