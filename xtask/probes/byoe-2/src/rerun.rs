//! Steps 7 & 8 (`stream-rerun`, `landscape-scene`): run the well-siting
//! landscape through `Evaluator::run_trials` and `GenerationTrial` with
//! `MultiSink` (`JsonSink` + `RerunSink`), recording `ea/best_fitness`, the
//! five-member population fitness fan emitted by `StrategyMetrics`, and trial
//! 0's 3-D heightfield landscape (`Mesh3D`) + population (`Points3D`) `Scene`
//! on `generation` using `rlevo::core::render::Scene` directly.

use std::sync::Arc;

use rlevo::core::bounds::Bounds;
use rlevo::core::fitness::Landscape;
use rlevo::core::render::{Point3, Scene};
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo::harness::sink::MultiSink;
use rlevo::harness::sink::json::JsonSink;
use rlevo_rerun::{RerunConfig, RerunSink};

use crate::strategy::{WellLoop, evo_loop};
use crate::well_siting::WellSiting;

const TRIALS: usize = 2;
const BUDGET: usize = 30;
const BASE_SEED: u64 = 2026;
const MESH_RESOLUTION: usize = 48;

/// Output directory holding the JSON report, `.rrd` files, and `.rbl` blueprint.
pub const OUT_DIR: &str = "rerun-out";
/// Path to the written `SuiteSummary` JSON document.
pub const JSON_PATH: &str = "rerun-out/report.json";
/// Unit identifier registered for the well-siting landscape.
pub const UNIT_ID: &str = "well-siting";
/// Run label attached to the `RerunSink` recording.
pub const LABEL: &str = "cma-es";

struct WellSitingSurface {
    vertices: Vec<(Point3, f32)>,
    triangles: Vec<[u32; 3]>,
    z_min: f64,
    z_span: f64,
    z_height: f64,
    point_z_offset: f64,
}

impl WellSitingSurface {
    fn new(bounds: Bounds, res: usize) -> Self {
        let lo = f64::from(bounds.lo());
        let hi = f64::from(bounds.hi());
        let xy_span = hi - lo;
        let z_height = 0.5 * xy_span;
        let point_z_offset = 0.015 * z_height;
        let denom = (res - 1) as f64;
        let coords: Vec<f64> = (0..res)
            .map(|k| lo + (k as f64 / denom) * xy_span)
            .collect();
        let mut raw_z = Vec::with_capacity(res * res);
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for &y in &coords {
            for &x in &coords {
                let z = WellSiting.evaluate(&[x, y]);
                raw_z.push(z);
                z_min = z_min.min(z);
                z_max = z_max.max(z);
            }
        }
        let z_span = (z_max - z_min).max(f64::EPSILON);

        let mut vertices = Vec::with_capacity(res * res);
        for (j, &y) in coords.iter().enumerate() {
            for (i, &x) in coords.iter().enumerate() {
                let t = ((raw_z[j * res + i] - z_min) / z_span).clamp(0.0, 1.0);
                vertices.push((
                    Point3::new(x as f32, y as f32, (t * z_height) as f32),
                    t as f32,
                ));
            }
        }
        let res_u32 = u32::try_from(res).expect("grid resolution fits in u32");
        let mut triangles = Vec::with_capacity(2 * (res - 1) * (res - 1));
        for j in 0..(res_u32 - 1) {
            for i in 0..(res_u32 - 1) {
                let v00 = j * res_u32 + i;
                let v10 = v00 + 1;
                let v01 = (j + 1) * res_u32 + i;
                let v11 = v01 + 1;
                triangles.push([v00, v10, v11]);
                triangles.push([v00, v11, v01]);
            }
        }
        Self {
            vertices,
            triangles,
            z_min,
            z_span,
            z_height,
            point_z_offset,
        }
    }

    /// Builds a generation [`Scene`], including the static `"landscape"`
    /// `Mesh3D` only when `include_mesh` is `true`.
    ///
    /// `RerunSink` stores `Mesh3D` in Rerun's static store and does not clear
    /// it when omitted on later scenes, so emitting the mesh once avoids
    /// copying the `$O(\text{res}^2)$` vertex/triangle buffers every
    /// generation. Note that this relies on stateful static-part retention:
    /// a stateless snapshot sink that renders each [`Scene`] in isolation
    /// would only see `"landscape"` on generation 1 and would need
    /// `include_mesh = true` on every boundary.
    fn build_scene(&self, evo: &WellLoop, include_mesh: bool) -> Scene {
        let scene = if include_mesh {
            Scene::new().with_valued_mesh3d(
                "landscape",
                self.vertices.iter().copied(),
                self.triangles.iter().copied(),
            )
        } else {
            Scene::new()
        };
        let (Some(pop), Some(fit)) = (evo.latest_population(), evo.latest_fitness()) else {
            return scene;
        };
        let pop_vals = pop
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("population tensor is f32");
        let fit_vals = fit
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("fitness tensor is f32");
        let points = pop_vals
            .as_chunks::<2>()
            .0
            .iter()
            .zip(&fit_vals)
            .filter(|&(&[x, y], _)| x.is_finite() && y.is_finite())
            .map(|(&[x, y], &f)| {
                let t = (f64::from(f) - self.z_min) / self.z_span;
                let z = (t * self.z_height).clamp(-0.25 * self.z_height, 1.5 * self.z_height)
                    + self.point_z_offset;
                (Point3::new(x, y, z as f32), f)
            });
        scene.with_valued_points3d("population", points)
    }
}

/// Runs the well-siting generation suite with `JsonSink` and `RerunSink`,
/// writing artefacts into [`OUT_DIR`] for `tests/verify.rs` to verify.
///
/// # Errors
///
/// Returns an error if [`OUT_DIR`] cannot be created or [`RerunSink::new`]
/// fails.
pub fn run() -> Result<(), String> {
    std::fs::create_dir_all(OUT_DIR).map_err(|e| format!("could not create {OUT_DIR}: {e}"))?;
    let surface = Arc::new(WellSitingSurface::new(
        Bounds::new(-5.12, 5.12),
        MESH_RESOLUTION,
    ));
    let config = EvaluatorConfig {
        num_trials_per_env: TRIALS,
        max_generations: BUDGET,
        base_seed: BASE_SEED,
        num_threads: Some(2),
        ..EvaluatorConfig::default()
    };
    let json = JsonSink::new(JSON_PATH);
    let rerun = RerunSink::new(RerunConfig::new(OUT_DIR, LABEL))
        .map_err(|e| format!("RerunSink::new failed: {e}"))?;
    let mut sink = MultiSink::new(vec![Box::new(json), Box::new(rerun)]);
    let _summary = Evaluator::new(config).run_trials(
        "byoe-2",
        &[UNIT_ID.into()],
        |key, seed, _agent_seed| {
            let trial =
                GenerationTrial::new(evo_loop(seed, BUDGET).expect("checked at build-loop"));
            if key.trial_idx == 0 {
                let s = Arc::clone(&surface);
                let mut sent_mesh = false;
                trial.with_scene(
                    move |l| {
                        let include_mesh = !std::mem::replace(&mut sent_mesh, true);
                        s.build_scene(l, include_mesh)
                    },
                    1,
                )
            } else {
                trial
            }
        },
        &mut sink,
    );
    Ok(())
}
