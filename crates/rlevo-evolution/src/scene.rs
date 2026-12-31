//! 3-D [`Scene`] builders for evolutionary populations and 2-D benchmark
//! landscapes (ADR 0125).
//!
//! This module stays completely free of visualization crates (ADR 0105): it
//! builds pure-data [`Scene`] values (`Primitive::Mesh3D` and
//! `Primitive::Points3D`, right-handed `+z` up) that a caller attaches to a
//! `GenerationTrial::with_scene` closure and any [`RunSink`] adapter (such as
//! `rlevo-rerun`) can record.
//!
//! - [`LandscapeScene`] renders a 2-D (`$D = 2$`) [`Landscape`] over explicit
//!   caller-supplied [`Bounds`] as a static aspect-normalized 3-D heightfield
//!   (`"landscape"`, `Mesh3D`) overlaid with the latest generation's population
//!   (`"population"`, `Points3D`). Because `Landscape` carries no bounds in its
//!   trait contract (ADR 0045), shipped and outside-author landscapes work
//!   identically.
//! - [`GenomeCloudScene`] renders any tensor-genome population (`Tensor<2>`)
//!   as a 3-D point cloud (`"population"`, `Points3D`): raw coordinates
//!   (zero-padded to 3-D) for `$D \le 3$`, or a fixed seeded Gaussian random
//!   projection (`$\mathbb{R}^D \to \mathbb{R}^3$`, scaled by `$1 / \sqrt{D}$`)
//!   for `$D > 3$` so axes stay stationary while scrubbing generations.
//!
//! [`RunSink`]: https://docs.rs/rlevo-harness

use burn::tensor::Tensor;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;

use rlevo_core::bounds::Bounds;
use rlevo_core::config::{self, ConfigError};
use rlevo_core::fitness::Landscape;
use rlevo_core::render::{Point3, Scene};

use crate::fitness::BatchFitnessFn;
use crate::strategy::{EvolutionaryLoop, Strategy};

/// Canonical scene part name for the 2-D heightfield surface mesh.
const LANDSCAPE_PART: &str = "landscape";
/// Canonical scene part name for the generation population point cloud.
const POPULATION_PART: &str = "population";

/// Aspect-normalized 3-D heightfield and population overlay builder for a 2-D
/// (`$D = 2$`) [`Landscape`] (ADR 0125).
///
/// Precomputes the static `resolution × resolution` heightfield mesh once at
/// construction so per-generation calls only read the current population and
/// fitness tensors. Cloneable (`#[derive(Clone)]`) and `Send + Sync`, so a
/// single prebuilt value can be shared across parallel trials in
/// `Evaluator::run_trials`.
#[derive(Debug, Clone)]
pub struct LandscapeScene {
    vertices: Vec<Point3>,
    triangles: Vec<[u32; 3]>,
    values: Vec<f32>,
    z_min: f64,
    half_span: f64,
    has_finite_range: bool,
    z_height: f64,
    point_z_offset: f64,
    resolution: usize,
}

impl LandscapeScene {
    /// Default grid samples per axis (`48 × 48` = 2,304 vertices, 4,418 triangles).
    pub const DEFAULT_RESOLUTION: usize = 48;

    /// Maximum supported grid samples per axis, guaranteeing
    /// `resolution × resolution <= u32::MAX` for 32-bit triangle indices.
    pub const MAX_RESOLUTION: usize = 1024;

    /// Precomputes a 3-D heightfield for `landscape` over explicit `x_bounds`
    /// and `y_bounds` at [`DEFAULT_RESOLUTION`](Self::DEFAULT_RESOLUTION).
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if either `Bounds` is infinite or degenerate
    /// (`lo == hi`).
    pub fn new(
        landscape: &impl Landscape,
        x_bounds: Bounds,
        y_bounds: Bounds,
    ) -> Result<Self, ConfigError> {
        Self::with_resolution(landscape, x_bounds, y_bounds, Self::DEFAULT_RESOLUTION)
    }

    /// Precomputes a 3-D heightfield for `landscape` over explicit `x_bounds`
    /// and `y_bounds` with `resolution` grid samples per axis.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if either `Bounds` is infinite or degenerate
    /// (`lo == hi`), or if `resolution` is outside
    /// `[2, MAX_RESOLUTION]`.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "resolution <= 1024 fits exactly in f64; coordinates are bounded to finite f32"
    )]
    pub fn with_resolution(
        landscape: &impl Landscape,
        x_bounds: Bounds,
        y_bounds: Bounds,
        resolution: usize,
    ) -> Result<Self, ConfigError> {
        const C: &str = "LandscapeScene";
        config::nondegenerate_bounds(C, "x_bounds", x_bounds)?;
        config::nondegenerate_bounds(C, "y_bounds", y_bounds)?;
        config::at_least(C, "resolution", resolution, 2)?;
        config::at_most(C, "resolution", resolution, Self::MAX_RESOLUTION)?;

        let x_lo = f64::from(x_bounds.lo());
        let x_hi = f64::from(x_bounds.hi());
        let y_lo = f64::from(y_bounds.lo());
        let y_hi = f64::from(y_bounds.hi());
        let xy_span = (x_hi - x_lo).max(y_hi - y_lo);
        // Cap `z_height` so `1.5 * z_height + point_z_offset <= f32::MAX` even
        // when callers pass `Bounds::new(f32::MIN, f32::MAX)`.
        let z_height = (0.5 * xy_span).min(f64::from(f32::MAX) * 0.5);
        let point_z_offset = 0.015 * z_height;

        let total_verts = resolution * resolution;
        let denom = (resolution - 1) as f64;
        let mut raw_z = Vec::with_capacity(total_verts);
        let mut xs = Vec::with_capacity(resolution);
        let mut ys = Vec::with_capacity(resolution);
        for i in 0..resolution {
            let frac = i as f64 / denom;
            xs.push(x_lo * (1.0 - frac) + x_hi * frac);
            ys.push(y_lo * (1.0 - frac) + y_hi * frac);
        }

        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for &y in &ys {
            for &x in &xs {
                let z = landscape.evaluate(&[x, y]);
                if z.is_finite() {
                    if z < z_min {
                        z_min = z;
                    }
                    if z > z_max {
                        z_max = z;
                    }
                }
                raw_z.push(z);
            }
        }

        // Half-scaled span avoids `z_max - z_min` overflow for extreme finite
        // landscape outputs up to `±1e308`.
        let half_span = if z_min.is_finite() && z_max.is_finite() {
            0.5 * z_max - 0.5 * z_min
        } else {
            0.0
        };
        let has_finite_range = half_span > 0.0 && half_span.is_finite();

        let mut vertices = Vec::with_capacity(total_verts);
        let mut values = Vec::with_capacity(total_verts);
        for (j, &y) in ys.iter().enumerate() {
            for (i, &x) in xs.iter().enumerate() {
                let val = raw_z[j * resolution + i];
                let (z_f32, scalar_f32) = if !val.is_finite() {
                    (0.0_f32, f32::NAN)
                } else if has_finite_range {
                    let t = ((0.5 * val - 0.5 * z_min) / half_span).clamp(0.0, 1.0);
                    ((t * z_height) as f32, t as f32)
                } else {
                    (0.0_f32, 0.5_f32)
                };
                vertices.push(Point3::new(x as f32, y as f32, z_f32));
                values.push(scalar_f32);
            }
        }

        let Ok(res_u32) = u32::try_from(resolution) else {
            return Err(ConfigError {
                config: C,
                field: "resolution",
                kind: rlevo_core::config::ConstraintKind::TooLarge {
                    max: Self::MAX_RESOLUTION as u64,
                    got: u64::MAX,
                },
            });
        };
        let mut triangles = Vec::with_capacity(2 * (resolution - 1) * (resolution - 1));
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

        Ok(Self {
            vertices,
            triangles,
            values,
            z_min,
            half_span,
            has_finite_range,
            z_height,
            point_z_offset,
            resolution,
        })
    }

    /// Number of grid samples per axis.
    #[must_use]
    pub const fn resolution(&self) -> usize {
        self.resolution
    }

    /// Builds a [`Scene`] containing the static `"landscape"` heightfield
    /// (`Mesh3D`), plus `"population"` (`Points3D`) when `evo_loop` has
    /// completed at least one generation.
    ///
    /// Before the first generation (or immediately after `reset()`), returns
    /// the `"landscape"` heightfield alone.
    ///
    /// # Panics
    ///
    /// Inherits [`scene_from_population`](Self::scene_from_population)'s panic
    /// if the loop's population does not have 2 columns (`D != 2`) or its
    /// fitness length disagrees with the population size.
    #[must_use]
    pub fn scene<S, F>(&self, evo_loop: &EvolutionaryLoop<S, F>) -> Scene
    where
        S: Strategy<Genome = Tensor<2>>,
        F: BatchFitnessFn<Tensor<2>>,
    {
        match (evo_loop.latest_population(), evo_loop.latest_fitness()) {
            (Some(population), Some(fitness)) => self.scene_from_population(population, fitness),
            _ => self.landscape_only_scene(),
        }
    }

    /// Builds a [`Scene`] containing the static `"landscape"` heightfield
    /// (`Mesh3D`) overlaid with `population` (`[N, 2]`) and its natural-sense
    /// `fitness` (`[N]`) as `"population"` (`Points3D`).
    ///
    /// Members with non-finite `(x, y)` coordinates are skipped. Members with
    /// finite `(x, y)` and non-finite `fitness[i]` are placed at finite
    /// fallback height `point_z_offset` with scalar value `f32::NAN` (drawn in
    /// neutral grey by `rlevo-rerun`) so broken candidates remain inspectable
    /// without injecting `NaN` coordinates.
    ///
    /// # Panics
    ///
    /// Panics if `population.dims()[1] != 2` or
    /// `fitness.dims()[0] != population.dims()[0]`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "normalized height is bounded within [-0.25*z_height, 1.5*z_height] + offset <= f32::MAX"
    )]
    pub fn scene_from_population(&self, population: &Tensor<2>, fitness: &Tensor<1>) -> Scene {
        let [pop_size, dim] = population.dims();
        let [fit_len] = fitness.dims();
        assert_eq!(
            dim, 2,
            "LandscapeScene requires 2-D genomes (got genome_dim={dim}); use GenomeCloudScene for D != 2"
        );
        assert_eq!(
            fit_len, pop_size,
            "LandscapeScene fitness length ({fit_len}) must match population size ({pop_size})"
        );

        let pop_vals = population
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("population tensor is f32");
        let fit_vals = fitness
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("fitness tensor is f32");

        let mut points = Vec::with_capacity(pop_size);
        for (&[x, y], &fit) in pop_vals.as_chunks::<2>().0.iter().zip(&fit_vals) {
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            let (z, scalar) = if fit.is_finite() {
                let z_norm = if self.has_finite_range {
                    let t = (0.5 * f64::from(fit) - 0.5 * self.z_min) / self.half_span;
                    (t * self.z_height).clamp(-0.25 * self.z_height, 1.5 * self.z_height)
                } else {
                    0.0
                };
                ((z_norm + self.point_z_offset) as f32, fit)
            } else {
                (self.point_z_offset as f32, f32::NAN)
            };
            points.push((Point3::new(x, y, z), scalar));
        }

        self.landscape_only_scene()
            .with_valued_points3d(POPULATION_PART, points)
    }

    fn landscape_only_scene(&self) -> Scene {
        Scene::new().with_valued_mesh3d(
            LANDSCAPE_PART,
            self.vertices
                .iter()
                .copied()
                .zip(self.values.iter().copied()),
            self.triangles.iter().copied(),
        )
    }
}

/// 3-D point-cloud [`Scene`] builder for arbitrary-dimension (`$D \ge 1$`)
/// tensor genomes (ADR 0125).
///
/// - For `$D \le 3$`, uses the raw genome coordinates (zero-padded to 3-D).
/// - For `$D > 3$`, projects rows through a fixed seeded random Gaussian matrix
///   (`$P \in \mathbb{R}^{D \times 3}$`, entries `$\mathcal{N}(0, 1) / \sqrt{D}$`)
///   computed once at construction so axes stay stationary across generations.
#[derive(Debug, Clone)]
pub struct GenomeCloudScene {
    dim: usize,
    /// Fixed `$D \times 3$` Gaussian projection matrix (`Some` iff `dim > 3`),
    /// stored in `f64` to prevent intermediate accumulation overflow.
    projection: Option<Vec<[f64; 3]>>,
}

impl GenomeCloudScene {
    /// Builds a genome-cloud scene projector for genomes of width `dim`,
    /// seeding the fixed Gaussian projection matrix with `seed` when `dim > 3`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `dim == 0`.
    #[allow(clippy::cast_precision_loss, reason = "genome_dim is far below 2^52")]
    pub fn new(dim: usize, seed: u64) -> Result<Self, ConfigError> {
        config::nonzero("GenomeCloudScene", "dim", dim)?;
        let projection = if dim > 3 {
            let mut rng = StdRng::seed_from_u64(seed);
            let scale = 1.0 / (dim as f64).sqrt();
            let mut rows = Vec::with_capacity(dim);
            for _ in 0..dim {
                let x = rng.sample::<f64, _>(StandardNormal) * scale;
                let y = rng.sample::<f64, _>(StandardNormal) * scale;
                let z = rng.sample::<f64, _>(StandardNormal) * scale;
                rows.push([x, y, z]);
            }
            Some(rows)
        } else {
            None
        };
        Ok(Self { dim, projection })
    }

    /// Genome dimension `$D$` this builder expects.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Builds a [`Scene`] containing `"population"` (`Points3D`) from
    /// `evo_loop`'s latest generation, or an empty [`Scene`] before the first
    /// generation (or immediately after `reset()`).
    ///
    /// # Panics
    ///
    /// Inherits [`scene_from_population`](Self::scene_from_population)'s panic
    /// if the loop's population width disagrees with [`dim`](Self::dim) or its
    /// fitness length disagrees with the population size.
    #[must_use]
    pub fn scene<S, F>(&self, evo_loop: &EvolutionaryLoop<S, F>) -> Scene
    where
        S: Strategy<Genome = Tensor<2>>,
        F: BatchFitnessFn<Tensor<2>>,
    {
        match (evo_loop.latest_population(), evo_loop.latest_fitness()) {
            (Some(population), Some(fitness)) => self.scene_from_population(population, fitness),
            _ => Scene::new(),
        }
    }

    /// Builds a [`Scene`] containing `"population"` (`Points3D`) from raw
    /// `population` (`[N, D]`) and natural-sense `fitness` (`[N]`).
    ///
    /// Rows whose projected 3-D `f32` coordinates are non-finite (either from
    /// non-finite genes or projection overflow) are skipped cleanly.
    ///
    /// # Panics
    ///
    /// Panics if `population.dims()[1] != self.dim()` or
    /// `fitness.dims()[0] != population.dims()[0]`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "finiteness is verified immediately after narrowing f64 -> f32"
    )]
    pub fn scene_from_population(&self, population: &Tensor<2>, fitness: &Tensor<1>) -> Scene {
        let [pop_size, dim] = population.dims();
        let [fit_len] = fitness.dims();
        assert_eq!(
            dim, self.dim,
            "GenomeCloudScene expected genome_dim={} but got {dim}",
            self.dim
        );
        assert_eq!(
            fit_len, pop_size,
            "GenomeCloudScene fitness length ({fit_len}) must match population size ({pop_size})"
        );

        let pop_vals = population
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("population tensor is f32");
        let fit_vals = fitness
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("fitness tensor is f32");

        let mut points = Vec::with_capacity(pop_size);
        for (row, &fit) in pop_vals.chunks_exact(self.dim).zip(&fit_vals) {
            let [px, py, pz] = if let Some(proj) = &self.projection {
                let mut acc = [0.0_f64; 3];
                for (&gene, basis) in row.iter().zip(proj) {
                    let g = f64::from(gene);
                    acc[0] += g * basis[0];
                    acc[1] += g * basis[1];
                    acc[2] += g * basis[2];
                }
                [acc[0] as f32, acc[1] as f32, acc[2] as f32]
            } else {
                [
                    row[0],
                    row.get(1).copied().unwrap_or(0.0),
                    row.get(2).copied().unwrap_or(0.0),
                ]
            };
            if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
                continue;
            }
            points.push((Point3::new(px, py, pz), fit));
        }

        Scene::new().with_valued_points3d(POPULATION_PART, points)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Device, TensorData};
    use rlevo_core::config::ConstraintKind;
    use rlevo_core::render::Primitive;

    use super::*;
    use crate::algorithms::ga::{GaConfig, GeneticAlgorithm};
    use crate::fitness::FromLandscape;

    struct Sphere2D;
    impl Landscape for Sphere2D {
        fn evaluate(&self, x: &[f64]) -> f64 {
            x.iter().map(|v| v * v).sum()
        }
    }

    struct ExtremeLandscape;
    impl Landscape for ExtremeLandscape {
        fn evaluate(&self, x: &[f64]) -> f64 {
            if x[0] < 0.0 { -1.0e308 } else { 1.0e308 }
        }
    }

    struct PartialNanLandscape;
    impl Landscape for PartialNanLandscape {
        fn evaluate(&self, x: &[f64]) -> f64 {
            if x[0] < 0.0 && x[1] < 0.0 {
                f64::NAN
            } else {
                x[0] * x[0] + x[1] * x[1]
            }
        }
    }

    struct AllNanLandscape;
    impl Landscape for AllNanLandscape {
        fn evaluate(&self, _x: &[f64]) -> f64 {
            f64::NAN
        }
    }

    #[test]
    fn landscape_scene_validates_bounds_and_resolution_limits() {
        let valid = Bounds::new(-2.0, 2.0);
        assert!(matches!(
            LandscapeScene::with_resolution(&Sphere2D, valid, valid, 1)
                .unwrap_err()
                .kind,
            ConstraintKind::TooSmall { .. }
        ));
        assert!(matches!(
            LandscapeScene::with_resolution(
                &Sphere2D,
                valid,
                valid,
                LandscapeScene::MAX_RESOLUTION + 1
            )
            .unwrap_err()
            .kind,
            ConstraintKind::TooLarge { .. }
        ));
        assert!(matches!(
            LandscapeScene::new(&Sphere2D, Bounds::new(1.0, 1.0), valid)
                .unwrap_err()
                .kind,
            ConstraintKind::DegenerateInterval { .. }
        ));
        assert!(matches!(
            LandscapeScene::new(&Sphere2D, Bounds::new(f32::NEG_INFINITY, 1.0), valid)
                .unwrap_err()
                .kind,
            ConstraintKind::NotFinite { .. }
        ));
        assert!(matches!(
            GenomeCloudScene::new(0, 0).unwrap_err().kind,
            ConstraintKind::Zero
        ));
    }

    #[test]
    fn landscape_scene_geometry_normals_and_population_overlay() {
        let b = Bounds::new(-2.0, 2.0);
        let builder = LandscapeScene::with_resolution(&Sphere2D, b, b, 5).expect("valid");
        assert_eq!(builder.resolution(), 5);

        // Pre-step loop emits `"landscape"` only.
        let device = Device::flex();
        let params = GaConfig::default_for(4, 2);
        let mut evo_loop = EvolutionaryLoop::new(
            GeneticAlgorithm::new(),
            params,
            FromLandscape::new(Sphere2D),
            7,
            device.clone(),
            2,
        )
        .expect("valid loop");
        evo_loop.reset();
        let pre = builder.scene(&evo_loop);
        let pre_parts: Vec<_> = pre.parts().collect();
        assert_eq!(pre_parts.len(), 1);
        assert_eq!(pre_parts[0].0, "landscape");
        let Primitive::Mesh3D {
            vertices,
            triangles,
            values,
            ..
        } = pre_parts[0].1
        else {
            panic!("expected Mesh3D");
        };
        assert_eq!(vertices.len(), 25);
        assert_eq!(triangles.len(), 32);
        assert_eq!(values.len(), 25);

        // Grid corners match explicit bounds and every triangle winds CCW (+z normal).
        assert!((vertices[0].x + 2.0).abs() < 1e-6);
        assert!((vertices[0].y + 2.0).abs() < 1e-6);
        assert!((vertices[24].x - 2.0).abs() < 1e-6);
        assert!((vertices[24].y - 2.0).abs() < 1e-6);
        for &[i0, i1, i2] in triangles {
            let (a, b, c) = (
                vertices[i0 as usize],
                vertices[i1 as usize],
                vertices[i2 as usize],
            );
            let nz = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
            assert!(nz > 0.0, "expected CCW +z winding, got nz={nz}");
        }
        assert!(
            values
                .iter()
                .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)),
            "normalized finite mesh values must lie in [0, 1]"
        );

        // Post-step emits both `"landscape"` and `"population"`, with points above surface.
        evo_loop.step();
        let post = builder.scene(&evo_loop);
        let post_parts: Vec<_> = post.parts().collect();
        assert_eq!(post_parts.len(), 2);
        assert_eq!(post_parts[0].0, "landscape");
        assert_eq!(post_parts[1].0, "population");

        // Population with non-finite (x, y) skipped and non-finite fit given finite fallback z.
        let pop = Tensor::<2>::from_data(
            TensorData::new(vec![0.0_f32, 0.0, f32::NAN, 1.0, 1.0, 1.0], [3, 2]),
            &device,
        );
        let fit =
            Tensor::<1>::from_data(TensorData::new(vec![0.0_f32, 1.0, f32::NAN], [3]), &device);
        let s = builder.scene_from_population(&pop, &fit);
        let (
            _,
            Primitive::Points3D {
                positions, values, ..
            },
        ) = s.parts().nth(1).expect("population")
        else {
            panic!("expected Points3D");
        };
        assert_eq!(positions.len(), 2, "non-finite (x, y) row must be skipped");
        assert!(
            positions[0].z > 0.0 && positions[0].z.is_finite(),
            "minimum-cost point sits above z = 0 by point_z_offset"
        );
        assert!(
            positions[1].z.is_finite() && values[1].is_nan(),
            "non-finite fitness gets finite fallback height and NaN scalar value"
        );
    }

    #[test]
    fn landscape_scene_handles_extreme_bounds_extreme_values_and_nans() {
        let device = Device::flex();

        // Extreme finite bounds `Bounds::new(f32::MIN, f32::MAX)` must not overflow Point3.z.
        let extreme_bounds = Bounds::new(f32::MIN, f32::MAX);
        let bounded = LandscapeScene::with_resolution(&Sphere2D, extreme_bounds, extreme_bounds, 3)
            .expect("finite non-degenerate bounds");
        let pop = Tensor::<2>::from_data(
            TensorData::new(vec![0.0_f32, 0.0, 1.0, 1.0], [2, 2]),
            &device,
        );
        let fit = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32, f32::MAX], [2]), &device);
        let scene = bounded.scene_from_population(&pop, &fit);
        for (_, part) in scene.parts() {
            match part {
                Primitive::Mesh3D { vertices, .. } => {
                    assert!(vertices.iter().all(|v| v.z.is_finite()));
                }
                Primitive::Points3D { positions, .. } => {
                    assert!(positions.iter().all(|p| p.z.is_finite()));
                }
                _ => {}
            }
        }

        // `±1e308` landscape outputs keep finite normalized Viridis values in `[0, 1]`.
        let b = Bounds::new(-1.0, 1.0);
        let extreme = LandscapeScene::with_resolution(&ExtremeLandscape, b, b, 3).expect("valid");
        let s = extreme.landscape_only_scene();
        let (
            _,
            Primitive::Mesh3D {
                vertices, values, ..
            },
        ) = s.parts().next().expect("mesh")
        else {
            panic!("expected Mesh3D");
        };
        assert!(vertices.iter().all(|v| v.z.is_finite()));
        assert!(values.iter().any(|&v| v < 1e-6) && values.iter().any(|&v| (v - 1.0).abs() < 1e-6));

        // Partial and all-NaN landscapes stay finite in vertex geometry and flag NaN values.
        let partial =
            LandscapeScene::with_resolution(&PartialNanLandscape, b, b, 3).expect("valid");
        let s = partial.landscape_only_scene();
        let (
            _,
            Primitive::Mesh3D {
                vertices, values, ..
            },
        ) = s.parts().next().expect("mesh")
        else {
            panic!("expected Mesh3D");
        };
        assert!(vertices.iter().all(|v| v.z.is_finite()));
        assert!(values.iter().any(|v| v.is_nan()) && values.iter().any(|v| v.is_finite()));

        let all_nan = LandscapeScene::with_resolution(&AllNanLandscape, b, b, 3).expect("valid");
        let s = all_nan.landscape_only_scene();
        let (
            _,
            Primitive::Mesh3D {
                vertices, values, ..
            },
        ) = s.parts().next().expect("mesh")
        else {
            panic!("expected Mesh3D");
        };
        assert!(vertices.iter().all(|v| v.z == 0.0));
        assert!(values.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn genome_cloud_scene_raw_projected_determinism_overflow_and_clone() {
        let device = Device::flex();

        // D <= 3 uses raw coordinates padded with 0.0.
        let cloud_2d = GenomeCloudScene::new(2, 0).expect("valid");
        let pop = Tensor::<2>::from_data(TensorData::new(vec![1.0_f32, -2.0], [1, 2]), &device);
        let fit = Tensor::<1>::from_data(TensorData::new(vec![3.5_f32], [1]), &device);
        let s = cloud_2d.scene_from_population(&pop, &fit);
        let (
            _,
            Primitive::Points3D {
                positions, values, ..
            },
        ) = s.parts().next().expect("pts")
        else {
            panic!("expected Points3D");
        };
        assert_eq!(positions, &[Point3::new(1.0, -2.0, 0.0)]);
        assert_eq!(values, &[3.5]);

        // D > 3 deterministic seeded projection + Clone inside Fn closure.
        let c1 = GenomeCloudScene::new(10, 42).expect("valid");
        let c2 = GenomeCloudScene::new(10, 42).expect("valid");
        let c3 = GenomeCloudScene::new(10, 99).expect("valid");
        let mut extreme_row: Vec<f32> = c1
            .projection
            .as_ref()
            .expect("10-D projection matrix")
            .iter()
            .map(|col| if col[0] >= 0.0 { f32::MAX } else { f32::MIN })
            .collect();
        let mut pop10_data = vec![1.0_f32, 2.0, -1.0, 0.5, 0.25, -0.75, 3.0, -2.0, 1.5, -0.5];
        pop10_data.append(&mut extreme_row);
        let pop10 = Tensor::<2>::from_data(TensorData::new(pop10_data, [2, 10]), &device);
        let fit10 = Tensor::<1>::from_data(TensorData::new(vec![10.0_f32, 20.0], [2]), &device);
        let factory = move || c1.clone().scene_from_population(&pop10, &fit10);
        let s1 = factory();
        let pop10_b = Tensor::<2>::from_data(
            TensorData::new(
                vec![1.0_f32, 2.0, -1.0, 0.5, 0.25, -0.75, 3.0, -2.0, 1.5, -0.5],
                [1, 10],
            ),
            &device,
        );
        let fit10_b = Tensor::<1>::from_data(TensorData::new(vec![10.0_f32], [1]), &device);
        let s2 = c2.scene_from_population(&pop10_b, &fit10_b);
        let s3 = c3.scene_from_population(&pop10_b, &fit10_b);
        assert_eq!(
            s1, s2,
            "same seed reproduces projection and skips overflow row"
        );
        assert_ne!(s2, s3, "distinct seed produces distinct projection");

        // Pre-step returns empty Scene.
        let mut evo_loop = EvolutionaryLoop::new(
            GeneticAlgorithm::new(),
            GaConfig::default_for(4, 10),
            FromLandscape::new(Sphere2D),
            0,
            device,
            1,
        )
        .expect("valid loop");
        evo_loop.reset();
        assert!(c2.scene(&evo_loop).is_empty());
    }

    #[test]
    #[should_panic(expected = "2-D genomes")]
    fn landscape_scene_panics_on_wrong_genome_dim() {
        let b = Bounds::new(-1.0, 1.0);
        let builder = LandscapeScene::with_resolution(&Sphere2D, b, b, 3).expect("valid");
        let device = Device::flex();
        let pop = Tensor::<2>::from_data(TensorData::new(vec![0.0_f32; 3], [1, 3]), &device);
        let fit = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], [1]), &device);
        let _ = builder.scene_from_population(&pop, &fit);
    }

    #[test]
    #[should_panic(expected = "fitness length")]
    fn landscape_scene_panics_on_mismatched_fitness_length() {
        let b = Bounds::new(-1.0, 1.0);
        let builder = LandscapeScene::with_resolution(&Sphere2D, b, b, 3).expect("valid");
        let device = Device::flex();
        let pop = Tensor::<2>::from_data(TensorData::new(vec![0.0_f32; 4], [2, 2]), &device);
        let fit = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], [1]), &device);
        let _ = builder.scene_from_population(&pop, &fit);
    }

    #[test]
    #[should_panic(expected = "expected genome_dim=4")]
    fn genome_cloud_scene_panics_on_wrong_genome_dim() {
        let cloud = GenomeCloudScene::new(4, 0).expect("valid");
        let device = Device::flex();
        let pop = Tensor::<2>::from_data(TensorData::new(vec![0.0_f32; 3], [1, 3]), &device);
        let fit = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], [1]), &device);
        let _ = cloud.scene_from_population(&pop, &fit);
    }

    #[test]
    #[should_panic(expected = "fitness length")]
    fn genome_cloud_scene_panics_on_mismatched_fitness_length() {
        let cloud = GenomeCloudScene::new(2, 0).expect("valid");
        let device = Device::flex();
        let pop = Tensor::<2>::from_data(TensorData::new(vec![0.0_f32; 4], [2, 2]), &device);
        let fit = Tensor::<1>::from_data(TensorData::new(vec![0.0_f32], [1]), &device);
        let _ = cloud.scene_from_population(&pop, &fit);
    }
}
