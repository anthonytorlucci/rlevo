//! Outside-in verification of `byoa-1a` steps 7–9 (`stream-rerun`,
//! `custom-metrics`, and `same-task-proof`) using probe `[dev-dependencies]`
//! (`rerun` SDK + `serde_json`) so consumer `[dependencies]` stay pure.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

use rerun::external::re_log_types::{EntityPath, EntityPathPart, TimelineName};
use rerun::{ChunkStore, ChunkStoreConfig, StoreKind};
use serde_json::Value;

const ENV_ID: &str = "frozen-lake";
const LABEL: &str = "q-learner";
const EVAL_EPISODES: usize = 20;

const UPDATES: &str = "agent.qlearn_updates";
const MEAN_ABS_TD: &str = "agent.qlearn_mean_abs_td";

/// Golden `fnv1a64-canon-v1` fingerprint of the 4×4 non-slippery preset
/// `FrozenLakeConfig`. Changing the canonical serializer or FNV-1a hash
/// breaks this check intentionally so version bumps are explicit.
const GOLDEN_ALGORITHM: &str = "fnv1a64-canon-v1";
const GOLDEN_HASH: &str = "125ebf04191a8a83";

#[test]
fn verify() {
    #[cfg(feature = "rerun")]
    emit("stream-rerun", verify_rerun());
    #[cfg(feature = "metrics")]
    emit("custom-metrics", verify_custom_metrics());
    #[cfg(feature = "fingerprint")]
    emit("same-task-proof", verify_same_task_proof());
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
    fn entities(&self) -> BTreeSet<EntityPath> {
        self.store.all_entities_sorted().into_iter().collect()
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
}

fn metric_entity(metric: &str, phase: Option<&str>, trial_idx: usize) -> EntityPath {
    let mut parts = vec![EntityPathPart::new("metrics")];
    for seg in metric.split('/').filter(|s| !s.is_empty()) {
        parts.push(EntityPathPart::new(seg));
    }
    if let Some(phase) = phase {
        parts.push(EntityPathPart::new(phase));
    }
    parts.push(EntityPathPart::new(ENV_ID));
    parts.push(EntityPathPart::new(LABEL));
    parts.push(EntityPathPart::new(trial_idx.to_string()));
    EntityPath::new(parts)
}

fn read_json(path: &str) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("could not read {path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid JSON in {path}: {e}"))
}

fn read_train_episodes() -> Result<Vec<(i64, f64, usize)>, String> {
    let text = fs::read_to_string("rerun-out/train-episodes.txt")
        .map_err(|e| format!("could not read rerun-out/train-episodes.txt: {e}"))?;
    let mut rows = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 3 {
            return Err(format!("malformed train-episodes line: {line}"));
        }
        let idx: i64 = cols[0].parse().map_err(|e| format!("bad idx: {e}"))?;
        let ret: f64 = cols[1].parse().map_err(|e| format!("bad return: {e}"))?;
        let len: usize = cols[2].parse().map_err(|e| format!("bad length: {e}"))?;
        rows.push((idx, ret, len));
    }
    Ok(rows)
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

/// Step 7 (`stream-rerun`): verify JSON report, provenance, 20 evaluation
/// episodes, and that `.rrd` `episode_return/train` on `episode` equals the
/// exact training episodes observed by the collector.
fn verify_rerun() -> Result<String, String> {
    let doc = read_json("rerun-out/report.json")?;
    check_provenance("report.provenance", &doc["provenance"])?;
    let run_id = doc["run_id"]
        .as_str()
        .ok_or("rerun-out/report.json missing run_id")?;
    if run_id.len() != 16 || !run_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("run_id `{run_id}` is not 16 hex digits"));
    }

    let trials = doc["trials"]
        .as_array()
        .ok_or("rerun-out/report.json missing trials")?;
    if trials.len() != 1 {
        return Err(format!("expected 1 trial, got {}", trials.len()));
    }
    let trial = &trials[0];
    if trial["env_id"].as_str() != Some(ENV_ID) {
        return Err(format!(
            "trial env_id is {:?}, expected `{ENV_ID}`",
            trial["env_id"]
        ));
    }
    check_provenance("trials[0].provenance", &trial["provenance"])?;

    let eval_eps = trial["episodes"]
        .as_array()
        .ok_or("trial missing episodes")?;
    if eval_eps.len() != EVAL_EPISODES {
        return Err(format!(
            "expected {EVAL_EPISODES} evaluation episodes, got {}",
            eval_eps.len()
        ));
    }

    let rrd_path = Path::new("rerun-out")
        .join(run_id)
        .join(format!("{LABEL}.0-{ENV_ID}.0.rrd"));
    let rec = read_rrd(&rrd_path)?;
    let expected_app_id = format!("rlevo-episodic:{ENV_ID}");
    if rec.application_id != expected_app_id {
        return Err(format!(
            "application_id is `{}`, expected `{expected_app_id}`",
            rec.application_id
        ));
    }
    if rec.recording_id != run_id {
        return Err(format!(
            "recording_id is `{}`, expected `{run_id}`",
            rec.recording_id
        ));
    }
    let props = EntityPath::from(format!("/__properties/trial/{ENV_ID}/{LABEL}/0"));
    if rec.text(&props, "env_id").as_deref() != Some(ENV_ID) {
        return Err(format!(
            "env_id property is {:?}, expected Some(`{ENV_ID}`)",
            rec.text(&props, "env_id")
        ));
    }

    let expected_train = read_train_episodes()?;
    if expected_train.is_empty() {
        return Err("collector recorded 0 training episodes".to_string());
    }
    let train_ret_path = metric_entity("episode_return", Some("train"), 0);
    let actual_train = rec.series(&train_ret_path, "episode");
    if actual_train.len() != expected_train.len() {
        return Err(format!(
            "episode_return/train on episode has {} rows, collector observed {}",
            actual_train.len(),
            expected_train.len()
        ));
    }
    for ((actual_idx, actual_ret), (exp_idx, exp_ret, _)) in
        actual_train.iter().zip(expected_train.iter())
    {
        if actual_idx != exp_idx || (actual_ret - exp_ret).abs() > 1e-12 {
            return Err(format!(
                "train episode mismatch: rrd=({actual_idx}, {actual_ret}) != \
                 observed=({exp_idx}, {exp_ret})"
            ));
        }
    }

    let eval_ret_path = metric_entity("episode_return", Some("eval"), 0);
    let actual_eval = rec.series(&eval_ret_path, "eval_episode");
    if actual_eval.len() != EVAL_EPISODES {
        return Err(format!(
            "episode_return/eval has {} rows, expected {EVAL_EPISODES}",
            actual_eval.len()
        ));
    }

    Ok(format!(
        "run_id={run_id}, `{expected_app_id}`, provenance verified, {} training episodes match \
         collector verbatim, {EVAL_EPISODES} eval episodes match JSON",
        expected_train.len()
    ))
}

/// Step 8 (`custom-metrics`): verify harness metrics `(h)`, learner custom
/// metrics `(a)` read at every training and evaluation episode, and exact
/// metric closure in the `.rrd` file.
fn verify_custom_metrics() -> Result<String, String> {
    let doc = read_json("rerun-out/report.json")?;
    let run_id = doc["run_id"]
        .as_str()
        .ok_or("rerun-out/report.json missing run_id")?;
    let rrd_path = Path::new("rerun-out")
        .join(run_id)
        .join(format!("{LABEL}.0-{ENV_ID}.0.rrd"));
    let rec = read_rrd(&rrd_path)?;
    let train_count = read_train_episodes()?.len();

    let expected_metrics: BTreeSet<EntityPath> = BTreeSet::from([
        metric_entity("episode_return", Some("train"), 0),
        metric_entity("episode_return", Some("eval"), 0),
        metric_entity("episode_length", Some("train"), 0),
        metric_entity("episode_length", Some("eval"), 0),
        metric_entity(UPDATES, None, 0),
        metric_entity(MEAN_ABS_TD, None, 0),
    ]);

    let actual_metrics: BTreeSet<EntityPath> = rec
        .entities()
        .into_iter()
        .filter(|e| e.to_string().starts_with("/metrics/"))
        .collect();

    if actual_metrics != expected_metrics {
        let missing: Vec<_> = expected_metrics.difference(&actual_metrics).collect();
        let extra: Vec<_> = actual_metrics.difference(&expected_metrics).collect();
        return Err(format!(
            "metric entity closure mismatch: missing={missing:?}, extra={extra:?}"
        ));
    }

    for custom in [UPDATES, MEAN_ABS_TD] {
        let entity = metric_entity(custom, None, 0);
        let train_rows = rec.series(&entity, "episode");
        if train_rows.len() != train_count {
            return Err(format!(
                "`{custom}` on `episode`: got {} rows, expected {train_count}",
                train_rows.len()
            ));
        }
        let eval_rows = rec.series(&entity, "eval_episode");
        if eval_rows.len() != EVAL_EPISODES {
            return Err(format!(
                "`{custom}` on `eval_episode`: got {} rows, expected {EVAL_EPISODES}",
                eval_rows.len()
            ));
        }
    }

    Ok(format!(
        "exact metric closure (4 harness + 2 learner custom metrics: `{UPDATES}`, \
         `{MEAN_ABS_TD}`), read at all {train_count} training and {EVAL_EPISODES} eval episodes"
    ))
}

/// Step 9 (`same-task-proof`): verify `TaskFingerprint` in JSON and `.rrd`
/// across (s) two seeds, (d) four config mutations, (r) direct helper call,
/// (p) two separate process launches, and (g) checked-in golden hash.
#[cfg(feature = "fingerprint")]
fn verify_same_task_proof() -> Result<String, String> {
    use rlevo::envs::toy_text::frozen_lake::{
        FrozenLakeConfig, FrozenMapSpec, FrozenPreset, RewardSchedule,
    };
    use rlevo::harness::task::{TASK_FINGERPRINT_ALGORITHM, task_fingerprint};

    let check_run = |dir: &str| -> Result<(String, String, String), String> {
        let doc = read_json(&format!("{dir}/report.json"))?;
        let run_id = doc["run_id"]
            .as_str()
            .ok_or_else(|| format!("{dir}/report.json missing run_id"))?
            .to_string();
        let tasks = doc["tasks"]
            .as_array()
            .ok_or_else(|| format!("{dir}/report.json missing tasks array"))?;
        let task = tasks
            .first()
            .filter(|v| v.is_object())
            .ok_or_else(|| format!("{dir}/report.json tasks[0] is missing"))?;
        let algorithm = task["algorithm"]
            .as_str()
            .ok_or("tasks[0] missing algorithm")?
            .to_string();
        let hash = task["hash"]
            .as_str()
            .ok_or("tasks[0] missing hash")?
            .to_string();
        let config_text = task["config"]
            .as_str()
            .ok_or("tasks[0] missing config")?
            .to_string();
        if algorithm != TASK_FINGERPRINT_ALGORITHM {
            return Err(format!(
                "algorithm is `{algorithm}`, expected `{TASK_FINGERPRINT_ALGORITHM}`"
            ));
        }
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("task hash `{hash}` is not 16 hex digits"));
        }
        let trial_hash = doc["trials"][0]["task_hash"]
            .as_str()
            .ok_or("trials[0] missing task_hash")?;
        if trial_hash != hash {
            return Err(format!(
                "trials[0].task_hash `{trial_hash}` != tasks[0].hash `{hash}`"
            ));
        }
        let rrd_path = Path::new(dir)
            .join(&run_id)
            .join(format!("{LABEL}.0-{ENV_ID}.0.rrd"));
        let rec = read_rrd(&rrd_path)?;
        let props = EntityPath::from(format!("/__properties/trial/{ENV_ID}/{LABEL}/0"));
        let rrd_hash = rec.text(&props, "task_hash");
        if rrd_hash.as_deref() != Some(hash.as_str()) {
            return Err(format!(
                "rrd task_hash property ({rrd_hash:?}) != JSON task_hash (`{hash}`)"
            ));
        }
        Ok((algorithm, hash, config_text))
    };

    // (s) Two base_seeds -> one hash.
    let (alg_a, hash_a, _cfg_a) = check_run("fingerprint-out/seed-a")?;
    let (_alg_b, hash_b, _cfg_b) = check_run("fingerprint-out/seed-b")?;
    if hash_a != hash_b {
        return Err(format!(
            "(s) different base_seeds produced different hashes: `{hash_a}` vs `{hash_b}`"
        ));
    }

    // (r) Direct `task_fingerprint(&config)` matches JSON.
    let base_cfg = FrozenLakeConfig {
        map: FrozenMapSpec::Preset(FrozenPreset::Four4x4),
        is_slippery: false,
        seed: 0,
        ..FrozenLakeConfig::default()
    };
    let direct =
        task_fingerprint(&base_cfg).map_err(|e| format!("task_fingerprint failed: {e}"))?;
    if direct.hash != hash_a {
        return Err(format!(
            "(r) direct task_fingerprint `{}` != JSON `{hash_a}`",
            direct.hash
        ));
    }

    // Changing only `seed` must not change the fingerprint.
    let other_seed = FrozenLakeConfig {
        seed: 99_999,
        ..base_cfg.clone()
    };
    let other_seed_fp = task_fingerprint(&other_seed)
        .map_err(|e| format!("task_fingerprint(other_seed) failed: {e}"))?;
    if other_seed_fp.hash != hash_a {
        return Err(format!(
            "changing seed changed hash: `{}` != `{hash_a}`",
            other_seed_fp.hash
        ));
    }

    // (d) Mutating each non-seed field changes the fingerprint.
    let mutations: [(&str, FrozenLakeConfig); 4] = [
        (
            "is_slippery",
            FrozenLakeConfig {
                is_slippery: true,
                ..base_cfg.clone()
            },
        ),
        (
            "map",
            FrozenLakeConfig {
                map: FrozenMapSpec::Preset(FrozenPreset::Eight8x8),
                ..base_cfg.clone()
            },
        ),
        (
            "success_rate",
            FrozenLakeConfig {
                success_rate: 0.5,
                ..base_cfg.clone()
            },
        ),
        (
            "reward_schedule",
            FrozenLakeConfig {
                reward_schedule: RewardSchedule {
                    goal: 2.0,
                    ..RewardSchedule::default()
                },
                ..base_cfg.clone()
            },
        ),
    ];
    for (field, mutated) in mutations {
        let fp = task_fingerprint(&mutated)
            .map_err(|e| format!("task_fingerprint({field}) failed: {e}"))?;
        if fp.hash == hash_a {
            return Err(format!(
                "(d) mutating `{field}` did not change hash: both `{hash_a}`"
            ));
        }
    }

    // (p) Two separate process launches produce the same hash.
    let bin = std::env::var("RLEVO_PROBE_BIN")
        .map_err(|_| "RLEVO_PROBE_BIN not set by xtask".to_string())?;
    for (dir, seed) in [
        ("fingerprint-out/proc-1", "2026"),
        ("fingerprint-out/proc-2", "9001"),
    ] {
        let status = Command::new(&bin)
            .args(["--fingerprint-run", dir, seed])
            .status()
            .map_err(|e| format!("could not spawn probe binary `{bin}`: {e}"))?;
        if !status.success() {
            return Err(format!(
                "(p) child process `{bin} --fingerprint-run {dir} {seed}` exited with {status}"
            ));
        }
    }
    let (_, hash_p1, _) = check_run("fingerprint-out/proc-1")?;
    let (_, hash_p2, _) = check_run("fingerprint-out/proc-2")?;
    if hash_p1 != hash_p2 || hash_p1 != hash_a {
        return Err(format!(
            "(p) cross-process hashes disagree: proc-1=`{hash_p1}`, proc-2=`{hash_p2}`, base=`{hash_a}`"
        ));
    }

    // (g) Checked-in golden hash under the algorithm tag.
    if alg_a != GOLDEN_ALGORITHM || hash_a != GOLDEN_HASH {
        return Err(format!(
            "(g) golden mismatch: got `{alg_a}:{hash_a}`, expected `{GOLDEN_ALGORITHM}:{GOLDEN_HASH}`"
        ));
    }

    Ok(format!(
        "{alg_a}:{hash_a} matches across JSON, .rrd, seeds (s), 4 config mutations (d), \
         direct helper (r), 2 process launches (p), and golden (g)"
    ))
}
