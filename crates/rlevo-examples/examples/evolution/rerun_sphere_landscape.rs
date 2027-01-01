//! Evolutionary optimisation on the 2-D [`Sphere`] landscape recorded to a
//! Rerun `.rrd` archive through [`RerunSink`].
//!
//! Runs [`NUM_TRIALS`] seeded trials of [`GeneticAlgorithm`] inside an
//! [`EvolutionaryLoop`] via [`Evaluator::run_trials`]. Each trial records
//! `ea/best_fitness`, `ea/best_fitness_ever`, and the five-member
//! `ea/fitness/*` population fan (`whisker_lo`, `q25`, `median`, `q75`,
//! `whisker_hi`) on the `generation` timeline, alongside cross-seed bands and
//! trial 0's 3-D Sphere heightfield (`Mesh3D`) + population cloud (`Points3D`)
//! built directly with [`Scene::with_valued_mesh3d`] and
//! [`Scene::with_valued_points3d`], paired with a 10-generation
//! `VisibleTimeRanges` trail in the generated `.rbl` blueprint.
//!
//! # Run with
//!
//! ```bash
//! cargo run -p rlevo-examples --example rerun_sphere_landscape \
//!     --features rerun --release
//! ```

use std::path::PathBuf;
use std::sync::Arc;

use burn::tensor::Device;

use rlevo_core::bounds::Bounds;
use rlevo_core::fitness::Landscape;
use rlevo_core::rate::NonNegativeRate;
use rlevo_core::render::{Point3, Scene};
use rlevo_environments::landscapes::sphere::Sphere;
use rlevo_evolution::algorithms::ga::{
    GaConfig, GaCrossover, GaReplacement, GaSelection, GeneticAlgorithm,
};
use rlevo_evolution::fitness::FromLandscape;
use rlevo_evolution::strategy::EvolutionaryLoop;
use rlevo_harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo_harness::suite::TrialUnit;
use rlevo_rerun::{RerunConfig, RerunSink};

const SEED: u64 = 2026;
const NUM_TRIALS: usize = 3;
const GENERATIONS: usize = 60;
const DIM: usize = 2;
const MESH_RESOLUTION: usize = 48;

fn runs_dir() -> PathBuf {
    std::env::var_os("RLEVO_RUNS_DIR").map_or_else(|| PathBuf::from("runs"), PathBuf::from)
}

/// Precomputed aspect-normalized 2-D heightfield (`Mesh3D`) over explicit
/// domain bounds, shared across generations so `RerunSink` logs the surface
/// statically once while overlaying each generation's population as `Points3D`.
struct SphereHeightfield {
    vertices: Vec<(Point3, f32)>,
    triangles: Vec<[u32; 3]>,
    z_min: f64,
    z_span: f64,
    z_height: f64,
    point_z_offset: f64,
}

impl SphereHeightfield {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "heightfield coordinates and normalized scalar values narrow to f32 for Scene"
    )]
    fn new(landscape: &impl Landscape, bounds: Bounds, res: usize) -> Self {
        let lo = f64::from(bounds.lo());
        let hi = f64::from(bounds.hi());
        let xy_span = hi - lo;
        let z_height = 0.5 * xy_span;
        let point_z_offset = 0.015 * z_height;
        let res_u32 = u32::try_from(res).expect("grid resolution fits in u32");
        let denom = f64::from(res_u32 - 1);

        let coords: Vec<f64> = (0..res_u32)
            .map(|k| lo + (f64::from(k) / denom) * xy_span)
            .collect();
        let mut raw_z = Vec::with_capacity(res * res);
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for &y in &coords {
            for &x in &coords {
                let z = landscape.evaluate(&[x, y]);
                raw_z.push(z);
                if z.is_finite() {
                    z_min = z_min.min(z);
                    z_max = z_max.max(z);
                }
            }
        }
        let z_span = (z_max - z_min).max(f64::EPSILON);

        let mut vertices = Vec::with_capacity(res * res);
        for (j, &y) in coords.iter().enumerate() {
            for (i, &x) in coords.iter().enumerate() {
                let t = ((raw_z[j * res + i] - z_min) / z_span).clamp(0.0, 1.0);
                let z = (t * z_height) as f32;
                vertices.push((Point3::new(x as f32, y as f32, z), t as f32));
            }
        }

        let mut triangles = Vec::with_capacity(2 * (res - 1) * (res - 1));
        for j in 0..(res_u32 - 1) {
            for i in 0..(res_u32 - 1) {
                let v00 = j * res_u32 + i;
                let v10 = v00 + 1;
                let v01 = (j + 1) * res_u32 + i;
                let v11 = v01 + 1;
                // CCW winding produces outward `+z` normals under right-handed `+z` up.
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
    #[allow(
        clippy::cast_possible_truncation,
        reason = "normalized z height narrows to f32 for Point3"
    )]
    fn build_scene(
        &self,
        evo_loop: &EvolutionaryLoop<GeneticAlgorithm, FromLandscape<Sphere>>,
        include_mesh: bool,
    ) -> Scene {
        let scene = if include_mesh {
            Scene::new().with_valued_mesh3d(
                "landscape",
                self.vertices.iter().copied(),
                self.triangles.iter().copied(),
            )
        } else {
            Scene::new()
        };
        let (Some(pop), Some(fit)) = (evo_loop.latest_population(), evo_loop.latest_fitness())
        else {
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
                let z = if f.is_finite() {
                    let t = (f64::from(f) - self.z_min) / self.z_span;
                    ((t * self.z_height).clamp(-0.25 * self.z_height, 1.5 * self.z_height)
                        + self.point_z_offset) as f32
                } else {
                    self.point_z_offset as f32
                };
                (Point3::new(x, y, z), f)
            });

        scene.with_valued_points3d("population", points)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sphere = Sphere::new(DIM).expect("dim >= 1");
    let bounds = Bounds::new(-5.0, 5.0);
    let heightfield = Arc::new(SphereHeightfield::new(&sphere, bounds, MESH_RESOLUTION));
    let unit = TrialUnit::with_task("sphere-d2", &sphere)?;

    let cfg = EvaluatorConfig {
        num_trials_per_env: NUM_TRIALS,
        max_generations: GENERATIONS,
        base_seed: SEED,
        ..EvaluatorConfig::default()
    };

    let mut sink = RerunSink::new(RerunConfig::new(runs_dir(), "ga"))?;
    let report = Evaluator::new(cfg).run_trials(
        "sphere-landscape",
        &[unit],
        |key, seed, _agent| {
            let evo_loop = EvolutionaryLoop::new(
                GeneticAlgorithm::new(),
                GaConfig {
                    pop_size: 24,
                    genome_dim: DIM,
                    bounds,
                    mutation_sigma: NonNegativeRate::new(0.3),
                    selection: GaSelection::Tournament { size: 2 },
                    crossover: GaCrossover::BlxAlpha {
                        alpha: NonNegativeRate::new(0.5),
                    },
                    replacement: GaReplacement::Elitist { elitism_k: 1 },
                },
                FromLandscape::new(Sphere::new(DIM).expect("dim >= 1")),
                seed,
                Device::flex(),
                GENERATIONS,
            )
            .expect("valid GA parameters");
            let trial = GenerationTrial::new(evo_loop);
            if key.trial_idx == 0 {
                let surface = Arc::clone(&heightfield);
                let mut sent_mesh = false;
                trial.with_scene(
                    move |l| {
                        let include_mesh = !std::mem::replace(&mut sent_mesh, true);
                        surface.build_scene(l, include_mesh)
                    },
                    1,
                )
            } else {
                trial
            }
        },
        &mut sink,
    );

    println!(
        "completed {} trial(s); {} file(s) written",
        report.trials.len(),
        sink.files().len(),
    );
    if let Some(instructions) = sink.viewer_instructions() {
        println!("{instructions}");
    }
    Ok(())
}
