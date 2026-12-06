//! Outside-in verification of `byoa-1b` steps 8–9 (`stream-rerun` and
//! `same-task-proof`) using probe `[dev-dependencies]` (`rerun` SDK +
//! `serde_json`) so consumer `[dependencies]` stay pure.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::Path;
use std::process::Command;

use rerun::external::re_log_types::{EntityPath, EntityPathPart, TimelineName};
use rerun::{ChunkStore, ChunkStoreConfig, StoreKind};
use serde_json::Value;

const UNIT_ID: &str = "sphere-d4";
const TRIALS: usize = 2;
const BUDGET: usize = 60;

const FAN_MEMBERS: [&str; 5] = [
    "ea/fitness/whisker_lo",
    "ea/fitness/q25",
    "ea/fitness/median",
    "ea/fitness/q75",
    "ea/fitness/whisker_hi",
];

/// Golden `fnv1a64-canon-v1` fingerprint of `Sphere::new(4)`.
const GOLDEN_ALGORITHM: &str = "fnv1a64-canon-v1";
const GOLDEN_HASH: &str = "62f2e242cf5145ea";

#[test]
fn verify() {
    #[cfg(feature = "rerun")]
    emit("stream-rerun", verify_rerun());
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

fn read_blueprint_store(path: &Path) -> Result<ChunkStore, String> {
    use rerun::external::re_log_encoding::Decoder;
    use rerun::external::re_log_msg::LogMsg;

    let open = || File::open(path).map_err(|e| format!("could not open {}: {e}", path.display()));
    let commands: Vec<_> = Decoder::decode_eager(std::io::BufReader::new(open()?))
        .map_err(|e| format!("could not decode {}: {e}", path.display()))?
        .filter_map(|msg| match msg {
            Ok(LogMsg::BlueprintActivationCommand(cmd)) => Some(Ok(cmd)),
            Ok(_) => None,
            Err(e) => Some(Err(format!("bad log msg in {}: {e}", path.display()))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if commands.len() != 1 {
        return Err(format!(
            "{}: expected 1 BlueprintActivationCommand, got {}",
            path.display(),
            commands.len()
        ));
    }
    let blueprint_id = &commands[0].blueprint_id;

    let stores = ChunkStore::from_rrd_reader(&ChunkStoreConfig::DEFAULT, &mut open()?)
        .map_err(|e| format!("could not decode {}: {e}", path.display()))?;
    stores
        .into_iter()
        .find(|(id, _)| id == blueprint_id && id.kind() == StoreKind::Blueprint)
        .map(|(_, store)| store)
        .ok_or_else(|| {
            format!(
                "{} holds no Blueprint store matching activation command",
                path.display()
            )
        })
}

fn strings_in(store: &ChunkStore, entity: &EntityPath, component: &'static str) -> Vec<String> {
    store
        .iter_physical_chunks()
        .filter(|chunk| chunk.entity_path() == entity)
        .flat_map(|chunk| {
            chunk
                .iter_slices::<String>(component.into())
                .flatten()
                .map(|text| text.to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

impl Recorded {
    fn text(&self, entity: &EntityPath, component: &'static str) -> Option<String> {
        strings_in(&self.store, entity, component)
            .into_iter()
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

fn metric_entity(metric: &str, label: &str, trial_idx: usize) -> EntityPath {
    let mut parts = vec![EntityPathPart::new("metrics")];
    for seg in metric.split('/').filter(|s| !s.is_empty()) {
        parts.push(EntityPathPart::new(seg));
    }
    parts.push(EntityPathPart::new(UNIT_ID));
    parts.push(EntityPathPart::new(label));
    parts.push(EntityPathPart::new(trial_idx.to_string()));
    EntityPath::new(parts)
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

/// Step 8 (`stream-rerun`): verify both strategies (`hill-climber` and `null`)
/// record `ea/best_fitness_ever`, `ea/best_fitness`, the five `ea/fitness/*`
/// fan members per generation, and a blueprint fan view per trial.
fn verify_rerun() -> Result<String, String> {
    let expected_app_id = format!("rlevo-generation:{UNIT_ID}");
    let expected_gens: Vec<i64> = (1..=i64::try_from(BUDGET).unwrap()).collect();

    for (dir, label) in [
        ("rerun-out/hill-climber", "hill-climber"),
        ("rerun-out/null", "null"),
    ] {
        let doc = read_json(&format!("{dir}/report.json"))?;
        check_provenance(&format!("{label}.report.provenance"), &doc["provenance"])?;
        let run_id = doc["run_id"]
            .as_str()
            .ok_or_else(|| format!("{dir}/report.json missing run_id"))?;
        if run_id.len() != 16 || !run_id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("{label}: run_id `{run_id}` is not 16 hex digits"));
        }
        let trials = doc["trials"]
            .as_array()
            .ok_or_else(|| format!("{dir}/report.json missing trials"))?;
        if trials.len() != TRIALS {
            return Err(format!(
                "{label}: expected {TRIALS} trials, got {}",
                trials.len()
            ));
        }

        for trial in trials {
            let trial_idx = trial["key"]["trial_idx"]
                .as_u64()
                .ok_or("trial missing key.trial_idx")? as usize;
            if trial["env_id"].as_str() != Some(UNIT_ID) {
                return Err(format!(
                    "{label} trial {trial_idx}: env_id is {:?}, expected `{UNIT_ID}`",
                    trial["env_id"]
                ));
            }
            if !trial["episodes"].as_array().is_some_and(Vec::is_empty) {
                return Err(format!(
                    "{label} trial {trial_idx}: generation trial reported episodes"
                ));
            }
            check_provenance(
                &format!("{label}.trials[{trial_idx}].provenance"),
                &trial["provenance"],
            )?;

            let rrd_path = Path::new(dir)
                .join(run_id)
                .join(format!("{label}.0-{UNIT_ID}.{trial_idx}.rrd"));
            let rec = read_rrd(&rrd_path)?;
            if rec.application_id != expected_app_id {
                return Err(format!(
                    "{label} trial {trial_idx}: application_id is `{}`, expected `{expected_app_id}`",
                    rec.application_id
                ));
            }
            if rec.recording_id != run_id {
                return Err(format!(
                    "{label} trial {trial_idx}: recording_id is `{}`, expected `{run_id}`",
                    rec.recording_id
                ));
            }
            let props =
                EntityPath::from(format!("/__properties/trial/{UNIT_ID}/{label}/{trial_idx}"));
            if rec.text(&props, "env_id").as_deref() != Some(UNIT_ID) {
                return Err(format!(
                    "{label} trial {trial_idx}: env_id property mismatch"
                ));
            }

            for metric in ["ea/best_fitness_ever", "ea/best_fitness"]
                .into_iter()
                .chain(FAN_MEMBERS)
            {
                let entity = metric_entity(metric, label, trial_idx);
                let rows = rec.series(&entity, "generation");
                let gens: Vec<i64> = rows.iter().map(|(g, _)| *g).collect();
                if gens != expected_gens {
                    return Err(format!(
                        "{label} trial {trial_idx} `{metric}`: expected {BUDGET} generations \
                         1..={BUDGET}, got {} rows",
                        gens.len()
                    ));
                }
            }
        }

        // Verify the generated blueprint lists a fan TimeSeries view per trial.
        let rbl_path = Path::new(dir).join(run_id).join(format!("{label}.rbl"));
        let bp = read_blueprint_store(&rbl_path)?;
        let view_entities: Vec<EntityPath> = bp
            .all_entities_sorted()
            .into_iter()
            .filter(|e| e.len() == 2 && e.to_string().starts_with("/view/"))
            .collect();
        for trial_idx in 0..TRIALS {
            let expected_queries: BTreeSet<String> = FAN_MEMBERS
                .iter()
                .map(|member| format!("+ {}", metric_entity(member, label, trial_idx)))
                .collect();
            let has_fan_view = view_entities.iter().any(|view| {
                let class = strings_in(&bp, view, "ViewBlueprint:class_identifier");
                let queries: BTreeSet<String> = strings_in(
                    &bp,
                    &view.join(&EntityPath::from("ViewContents")),
                    "ViewContents:query",
                )
                .into_iter()
                .collect();
                class == ["TimeSeries"] && expected_queries.is_subset(&queries)
            });
            if !has_fan_view {
                return Err(format!(
                    "{label}: blueprint `{}` has no fan TimeSeries view for trial {trial_idx}",
                    rbl_path.display()
                ));
            }
        }
    }

    Ok(format!(
        "both strategies (`hill-climber`, `null`) streamed {TRIALS} trials × {BUDGET} generations \
         at `{expected_app_id}` with ea/best_fitness_ever, ea/best_fitness, 5-member fans, and \
         per-trial blueprint fan views"
    ))
}

/// Step 9 (`same-task-proof`): verify `TrialUnit::with_task` over `Sphere`
/// across (s) seeds, (d) dimension and landscape mutations, (r) direct helper,
/// (p) two process launches, and (g) checked-in golden hash.
#[cfg(feature = "fingerprint")]
fn verify_same_task_proof() -> Result<String, String> {
    use rlevo::envs::landscapes::rastrigin::Rastrigin;
    use rlevo::envs::landscapes::sphere::Sphere;
    use rlevo::harness::task::{TASK_FINGERPRINT_ALGORITHM, task_fingerprint};

    const LABEL: &str = "hill-climber";

    let check_run = |dir: &str| -> Result<(String, String), String> {
        let doc = read_json(&format!("{dir}/report.json"))?;
        let run_id = doc["run_id"]
            .as_str()
            .ok_or_else(|| format!("{dir}/report.json missing run_id"))?
            .to_string();
        let task = doc["tasks"]
            .as_array()
            .and_then(|arr| arr.first())
            .filter(|v| v.is_object())
            .ok_or_else(|| format!("{dir}/report.json missing tasks[0]"))?;
        let algorithm = task["algorithm"]
            .as_str()
            .ok_or("tasks[0] missing algorithm")?
            .to_string();
        let hash = task["hash"]
            .as_str()
            .ok_or("tasks[0] missing hash")?
            .to_string();
        if algorithm != TASK_FINGERPRINT_ALGORITHM {
            return Err(format!(
                "algorithm is `{algorithm}`, expected `{TASK_FINGERPRINT_ALGORITHM}`"
            ));
        }
        if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("task hash `{hash}` is not 16 hex digits"));
        }
        let trials = doc["trials"]
            .as_array()
            .ok_or_else(|| format!("{dir}/report.json missing trials"))?;
        for trial in trials {
            let trial_idx = trial["key"]["trial_idx"]
                .as_u64()
                .ok_or("trial missing key.trial_idx")? as usize;
            let trial_hash = trial["task_hash"]
                .as_str()
                .ok_or_else(|| format!("trial {trial_idx} missing task_hash"))?;
            if trial_hash != hash {
                return Err(format!(
                    "trial {trial_idx} task_hash `{trial_hash}` != tasks[0].hash `{hash}`"
                ));
            }
            let rrd_path = Path::new(dir)
                .join(&run_id)
                .join(format!("{LABEL}.0-{UNIT_ID}.{trial_idx}.rrd"));
            let rec = read_rrd(&rrd_path)?;
            let props =
                EntityPath::from(format!("/__properties/trial/{UNIT_ID}/{LABEL}/{trial_idx}"));
            let rrd_hash = rec.text(&props, "task_hash");
            if rrd_hash.as_deref() != Some(hash.as_str()) {
                return Err(format!(
                    "trial {trial_idx} rrd task_hash ({rrd_hash:?}) != JSON `{hash}`"
                ));
            }
        }
        Ok((algorithm, hash))
    };

    // (s) Two base_seeds -> one hash.
    let (alg_a, hash_a) = check_run("fingerprint-out/seed-a")?;
    let (_, hash_b) = check_run("fingerprint-out/seed-b")?;
    if hash_a != hash_b {
        return Err(format!(
            "(s) different base_seeds produced different hashes: `{hash_a}` vs `{hash_b}`"
        ));
    }

    // (r) Direct helper matches JSON.
    let sphere_d4 = Sphere::new(4).expect("positive dim");
    let direct = task_fingerprint(&sphere_d4)
        .map_err(|e| format!("task_fingerprint(Sphere(4)) failed: {e}"))?;
    if direct.hash != hash_a {
        return Err(format!(
            "(r) direct task_fingerprint `{}` != JSON `{hash_a}`",
            direct.hash
        ));
    }

    // (d) Changing dimension or landscape type changes the fingerprint.
    let sphere_d8 = Sphere::new(8).expect("positive dim");
    let fp_d8 = task_fingerprint(&sphere_d8)
        .map_err(|e| format!("task_fingerprint(Sphere(8)) failed: {e}"))?;
    if fp_d8.hash == hash_a {
        return Err(format!(
            "(d) changing Sphere dim 4 -> 8 did not change hash: both `{hash_a}`"
        ));
    }
    let rastrigin_d4 = Rastrigin::new(4).expect("positive dim");
    let fp_rastrigin = task_fingerprint(&rastrigin_d4)
        .map_err(|e| format!("task_fingerprint(Rastrigin(4)) failed: {e}"))?;
    if fp_rastrigin.hash == hash_a {
        return Err(format!(
            "(d) changing landscape Sphere -> Rastrigin did not change hash: both `{hash_a}`"
        ));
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
    let (_, hash_p1) = check_run("fingerprint-out/proc-1")?;
    let (_, hash_p2) = check_run("fingerprint-out/proc-2")?;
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
        "{alg_a}:{hash_a} matches across JSON, .rrd, seeds (s), dim & landscape mutations (d), \
         direct helper (r), 2 process launches (p), and golden (g)"
    ))
}
