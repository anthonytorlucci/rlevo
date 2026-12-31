//! Outside-in verification of `byoe-2` steps 7 (`stream-rerun`) and 8
//! (`landscape-scene`) using probe `[dev-dependencies]` (`rerun` SDK +
//! `serde_json`) so consumer `[dependencies]` stay pure.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::path::Path;

use rerun::external::re_log_types::{EntityPath, TimelineName};
use rerun::{ChunkStore, ChunkStoreConfig, StoreKind};
use serde_json::Value;

const UNIT_ID: &str = "well-siting";
const LABEL: &str = "cma-es";
const TRIALS: usize = 2;
const BUDGET: usize = 30;

const FAN_MEMBERS: [&str; 5] = [
    "ea/fitness/whisker_lo",
    "ea/fitness/q25",
    "ea/fitness/median",
    "ea/fitness/q75",
    "ea/fitness/whisker_hi",
];

#[test]
fn verify() {
    #[cfg(feature = "rerun")]
    {
        emit("stream-rerun", verify_rerun());
        emit("landscape-scene", verify_landscape_scene());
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

/// Step 7 (`stream-rerun`): verify JSON report, provenance, generation
/// application ID (`rlevo-generation:<unit>`), `ea/best_fitness`, and the five
/// `ea/fitness/*` fan members on `generation`.
fn verify_rerun() -> Result<String, String> {
    let text = fs::read_to_string("rerun-out/report.json")
        .map_err(|e| format!("could not read rerun-out/report.json: {e}"))?;
    let doc: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON in rerun-out/report.json: {e}"))?;

    let report_prov = doc
        .get("provenance")
        .filter(|v| v.is_object())
        .ok_or("report JSON missing provenance")?;
    check_provenance("report.provenance", report_prov)?;

    let run_id = doc["run_id"].as_str().ok_or("report JSON missing run_id")?;
    if run_id.len() != 16 || !run_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("run_id `{run_id}` is not 16 hex digits"));
    }

    let trials = doc["trials"]
        .as_array()
        .ok_or("report JSON missing trials")?;
    if trials.len() != TRIALS {
        return Err(format!("expected {TRIALS} trials, got {}", trials.len()));
    }

    let expected_app_id = format!("rlevo-generation:{UNIT_ID}");
    let expected_gens: Vec<i64> = (1..=i64::try_from(BUDGET).unwrap()).collect();

    for trial in trials {
        let trial_idx = trial["key"]["trial_idx"]
            .as_u64()
            .ok_or("trial missing key.trial_idx")? as usize;
        let env_id = trial["env_id"]
            .as_str()
            .ok_or_else(|| format!("trial {trial_idx} missing env_id"))?;
        if env_id != UNIT_ID {
            return Err(format!(
                "trial {trial_idx} env_id is `{env_id}`, expected `{UNIT_ID}`"
            ));
        }
        let episodes = trial["episodes"]
            .as_array()
            .ok_or_else(|| format!("trial {trial_idx} missing episodes"))?;
        if !episodes.is_empty() {
            return Err(format!(
                "trial {trial_idx}: generation trial reported {} episodes (expected 0)",
                episodes.len()
            ));
        }
        let trial_prov = trial
            .get("provenance")
            .filter(|v| v.is_object())
            .ok_or_else(|| format!("trial {trial_idx} missing provenance"))?;
        check_provenance(&format!("trials[{trial_idx}].provenance"), trial_prov)?;

        let path = Path::new("rerun-out")
            .join(run_id)
            .join(format!("{LABEL}.0-{UNIT_ID}.{trial_idx}.rrd"));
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

        let props = EntityPath::from(format!("/__properties/trial/{UNIT_ID}/{LABEL}/{trial_idx}"));
        if rec.text(&props, "env_id").as_deref() != Some(UNIT_ID) {
            return Err(format!(
                "trial {trial_idx}: env_id property is {:?}, expected Some(`{UNIT_ID}`)",
                rec.text(&props, "env_id")
            ));
        }

        for entity in rec.entities() {
            if entity.starts_with("/metrics/episode_return/")
                || entity.starts_with("/metrics/episode_length/")
            {
                return Err(format!(
                    "trial {trial_idx}: generation trial logged episode entity `{entity}`"
                ));
            }
        }

        let best_path = EntityPath::from(format!(
            "/metrics/ea/best_fitness/{UNIT_ID}/{LABEL}/{trial_idx}"
        ));
        let best_rows = rec.series(&best_path, "generation");
        let best_gens: Vec<i64> = best_rows.iter().map(|(g, _)| *g).collect();
        if best_gens != expected_gens {
            return Err(format!(
                "trial {trial_idx} ea/best_fitness: expected {BUDGET} generations 1..={BUDGET}, \
                 got {} rows",
                best_gens.len()
            ));
        }

        let mut fan_series: Vec<Vec<(i64, f64)>> = Vec::with_capacity(FAN_MEMBERS.len());
        for member in FAN_MEMBERS {
            let member_path =
                EntityPath::from(format!("/metrics/{member}/{UNIT_ID}/{LABEL}/{trial_idx}"));
            let rows = rec.series(&member_path, "generation");
            let gens: Vec<i64> = rows.iter().map(|(g, _)| *g).collect();
            if gens != expected_gens {
                return Err(format!(
                    "trial {trial_idx} {member}: expected {BUDGET} generations 1..={BUDGET}, \
                     got {} rows",
                    gens.len()
                ));
            }
            fan_series.push(rows);
        }
        for gen_idx in 0..BUDGET {
            let vals: [f64; 5] = [
                fan_series[0][gen_idx].1,
                fan_series[1][gen_idx].1,
                fan_series[2][gen_idx].1,
                fan_series[3][gen_idx].1,
                fan_series[4][gen_idx].1,
            ];
            if !vals.iter().all(|v| v.is_finite())
                || !(vals[0] <= vals[1]
                    && vals[1] <= vals[2]
                    && vals[2] <= vals[3]
                    && vals[3] <= vals[4])
            {
                return Err(format!(
                    "trial {trial_idx} gen {}: fan quartiles out of order: {vals:?}",
                    gen_idx + 1
                ));
            }
        }
    }

    Ok(format!(
        "run_id={run_id}, {TRIALS} .rrd files at `{expected_app_id}`, env_id=`{UNIT_ID}`, \
         provenance verified, 0 episodes, {BUDGET} generations of ea/best_fitness and 5-member fan"
    ))
}

/// Step 8 (`landscape-scene`): verify trial 0's `.rrd` carries static
/// `ViewCoordinates::RIGHT_HAND_Z_UP`, a static Viridis `Mesh3D` heightfield at
/// `/env/well-siting/cma-es/0/landscape`, and `BUDGET` temporal `Points3D` rows
/// on `"generation"` at `/env/well-siting/cma-es/0/population`, and that the
/// `.rbl` blueprint lays it out in a `"3D"` view with `VisibleTimeRanges` on
/// `"generation"`.
fn verify_landscape_scene() -> Result<String, String> {
    use rerun::external::re_log_encoding::Decoder;
    use rerun::external::re_log_msg::LogMsg;

    let text = fs::read_to_string("rerun-out/report.json")
        .map_err(|e| format!("could not read rerun-out/report.json: {e}"))?;
    let doc: Value = serde_json::from_str(&text)
        .map_err(|e| format!("invalid JSON in rerun-out/report.json: {e}"))?;
    let run_id = doc["run_id"].as_str().ok_or("report JSON missing run_id")?;

    let rrd_path = Path::new("rerun-out")
        .join(run_id)
        .join(format!("{LABEL}.0-{UNIT_ID}.0.rrd"));
    let rec = read_rrd(&rrd_path)?;

    let root = EntityPath::from(format!("/env/{UNIT_ID}/{LABEL}/0"));
    let mesh_entity = EntityPath::from(format!("/env/{UNIT_ID}/{LABEL}/0/landscape"));
    let pts_entity = EntityPath::from(format!("/env/{UNIT_ID}/{LABEL}/0/population"));

    // 1. Static ViewCoordinates::RIGHT_HAND_Z_UP (RFU) at the trial's frame root.
    let coords_comp = rerun::ViewCoordinates::descriptor_xyz().component;
    let has_rfu = rec.store.iter_physical_chunks().any(|chunk| {
        chunk.is_static()
            && *chunk.entity_path() == root
            && chunk
                .iter_component::<rerun::components::ViewCoordinates>(coords_comp)
                .any(|vals| vals.as_slice() == [rerun::components::ViewCoordinates::RFU])
    });
    if !has_rfu {
        return Err(format!("missing static ViewCoordinates::RFU at {root}"));
    }

    // 2. Static Mesh3D written once on the wire with vertices, triangles, normals, and colors.
    let vert_comp = rerun::Mesh3D::descriptor_vertex_positions().component;
    let tri_comp = rerun::Mesh3D::descriptor_triangle_indices().component;
    let col_comp = rerun::Mesh3D::descriptor_vertex_colors().component;
    let mut wire_mesh_rows = 0usize;
    let wire_file =
        File::open(&rrd_path).map_err(|e| format!("could not open {}: {e}", rrd_path.display()))?;
    for msg in Decoder::decode_eager(std::io::BufReader::new(wire_file))
        .map_err(|e| format!("could not decode {}: {e}", rrd_path.display()))?
    {
        if let LogMsg::ArrowMsg(_, arrow_msg) =
            msg.map_err(|e| format!("wire decode error: {e}"))?
        {
            let chunk = rerun::log::Chunk::from_arrow_msg(&arrow_msg)
                .map_err(|e| format!("chunk decode error: {e}"))?;
            if chunk.is_static() && *chunk.entity_path() == mesh_entity {
                wire_mesh_rows += chunk
                    .iter_component::<rerun::components::Position3D>(vert_comp)
                    .count();
            }
        }
    }
    if wire_mesh_rows != 1 {
        return Err(format!(
            "expected 1 static Mesh3D wire row at {mesh_entity}, got {wire_mesh_rows}"
        ));
    }
    let mesh_verts: usize = rec
        .store
        .iter_physical_chunks()
        .filter(|c| c.is_static() && *c.entity_path() == mesh_entity)
        .flat_map(|c| {
            c.iter_component::<rerun::components::Position3D>(vert_comp)
                .map(|v| v.len())
                .collect::<Vec<_>>()
        })
        .sum();
    let mesh_tris: usize = rec
        .store
        .iter_physical_chunks()
        .filter(|c| c.is_static() && *c.entity_path() == mesh_entity)
        .flat_map(|c| {
            c.iter_component::<rerun::components::TriangleIndices>(tri_comp)
                .map(|v| v.len())
                .collect::<Vec<_>>()
        })
        .sum();
    let mesh_cols: usize = rec
        .store
        .iter_physical_chunks()
        .filter(|c| c.is_static() && *c.entity_path() == mesh_entity)
        .flat_map(|c| {
            c.iter_component::<rerun::components::Color>(col_comp)
                .map(|v| v.len())
                .collect::<Vec<_>>()
        })
        .sum();
    if mesh_verts == 0 || mesh_tris == 0 || mesh_cols != mesh_verts {
        return Err(format!(
            "Mesh3D at {mesh_entity} incomplete: verts={mesh_verts}, tris={mesh_tris}, colors={mesh_cols}"
        ));
    }

    // 3. Temporal Points3D rows on `"generation"` covering 1..=BUDGET.
    let gen_tl = TimelineName::try_new("generation").expect("valid timeline");
    let pos_comp = rerun::Points3D::descriptor_positions().component;
    let mut pt_gens = Vec::new();
    for chunk in rec.store.iter_physical_chunks() {
        if *chunk.entity_path() != pts_entity || chunk.is_static() {
            continue;
        }
        for ((time, _), vals) in chunk
            .iter_component_indices(gen_tl, pos_comp)
            .zip(chunk.iter_component::<rerun::components::Position3D>(pos_comp))
        {
            if vals.is_empty() {
                return Err(format!(
                    "empty Points3D row at {pts_entity} generation {}",
                    time.as_i64()
                ));
            }
            pt_gens.push(time.as_i64());
        }
    }
    pt_gens.sort_unstable();
    let expected_gens: Vec<i64> = (1..=i64::try_from(BUDGET).unwrap()).collect();
    if pt_gens != expected_gens {
        return Err(format!(
            "Points3D at {pts_entity}: expected generations 1..={BUDGET}, got {} rows",
            pt_gens.len()
        ));
    }

    // 4. Blueprint `.rbl` carries a `"3D"` view rooted at `/env/well-siting/cma-es/0`
    //    with `VisibleTimeRanges` on `"generation"`.
    let rbl_path = Path::new("rerun-out")
        .join(run_id)
        .join(format!("{LABEL}.rbl"));
    let rbl_cmd_file =
        File::open(&rbl_path).map_err(|e| format!("could not open {}: {e}", rbl_path.display()))?;
    let commands: Vec<_> = Decoder::decode_eager(std::io::BufReader::new(rbl_cmd_file))
        .map_err(|e| format!("could not decode {}: {e}", rbl_path.display()))?
        .filter_map(|msg| match msg {
            Ok(LogMsg::BlueprintActivationCommand(cmd)) => Some(Ok(cmd)),
            Ok(_) => None,
            Err(e) => Some(Err(format!("blueprint decode error: {e}"))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let command = commands
        .first()
        .ok_or_else(|| format!("{} holds no BlueprintActivationCommand", rbl_path.display()))?;
    let mut rbl_file =
        File::open(&rbl_path).map_err(|e| format!("could not open {}: {e}", rbl_path.display()))?;
    let bp_stores = ChunkStore::from_rrd_reader(&ChunkStoreConfig::DEFAULT, &mut rbl_file)
        .map_err(|e| format!("could not decode {}: {e}", rbl_path.display()))?;
    let (_, bp_store) = bp_stores
        .into_iter()
        .find(|(id, _)| *id == command.blueprint_id && id.kind() == StoreKind::Blueprint)
        .ok_or_else(|| format!("{} holds no active Blueprint store", rbl_path.display()))?;

    let expected_origin = root.to_string();
    let mut found_3d_view = None;
    for entity in bp_store.all_entities_sorted() {
        let s = entity.to_string();
        if !(entity.len() == 2 && s.starts_with("/view/")) {
            continue;
        }
        let class: Option<String> = bp_store
            .iter_physical_chunks()
            .filter(|c| *c.entity_path() == entity)
            .flat_map(|c| {
                c.iter_slices::<String>("ViewBlueprint:class_identifier".into())
                    .flatten()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
            })
            .next();
        let origin: Option<String> = bp_store
            .iter_physical_chunks()
            .filter(|c| *c.entity_path() == entity)
            .flat_map(|c| {
                c.iter_slices::<String>("ViewBlueprint:space_origin".into())
                    .flatten()
                    .map(|t| t.to_string())
                    .collect::<Vec<_>>()
            })
            .next();
        if class.as_deref() == Some("3D") && origin.as_deref() == Some(expected_origin.as_str()) {
            found_3d_view = Some(entity);
            break;
        }
    }
    let view_entity = found_3d_view.ok_or_else(|| {
        format!(
            "blueprint {} has no 3D view rooted at {expected_origin}",
            rbl_path.display()
        )
    })?;
    let vtr_entity = view_entity.join(&EntityPath::from("VisibleTimeRanges"));
    let has_gen_trail = bp_store
        .iter_physical_chunks()
        .filter(|c| *c.entity_path() == vtr_entity)
        .flat_map(|c| {
            c.iter_component::<rerun::blueprint::components::VisibleTimeRange>(
                "VisibleTimeRanges:ranges".into(),
            )
            .flat_map(|r| r.to_vec())
            .collect::<Vec<_>>()
        })
        .any(|r| r.0.timeline.as_str() == "generation");
    if !has_gen_trail {
        return Err(format!(
            "3D view {view_entity} missing VisibleTimeRanges on `generation`"
        ));
    }

    Ok(format!(
        "static Mesh3D ({mesh_verts} verts, {mesh_tris} tris, 1 wire row) + {BUDGET} Points3D \
         generations + 3D blueprint view with `generation` VisibleTimeRanges"
    ))
}
