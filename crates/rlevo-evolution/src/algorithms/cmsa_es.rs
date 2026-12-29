//! Covariance Matrix Self-Adaptation Evolution Strategy (CMSA-ES).
//!
//! CMSA-ES (Beyer & Sendhoff, 2008) is the path-free cousin of CMA-ES. It
//! drops the evolution paths and Cumulative Step-size Adaptation entirely and
//! instead:
//!
//! - self-adapts the step size **per individual** with the classical
//!   log-normal rule `$\sigma_i = \bar\sigma \cdot \exp(\tau \cdot N(0,1))$`, then recombines the selected
//!   `$\sigma_i$` into the next `$\bar\sigma$` (the same `$\sigma$`-self-adaptation mechanism as
//!   [`crate::algorithms::es_classical`], so the two ES `$\sigma$`-adaptation families
//!   share one mutation rule);
//! - blends the covariance toward the rank-`$\mu$` maximum-likelihood estimate of the
//!   selected mutation steps with time constant
//!   `$\tau_c = 1 + D(D+1)/(2\mu)$`:
//!   `$C \leftarrow (1 - 1/\tau_c) C + (1/\tau_c) \cdot (1/\mu) \sum s_{(i)} s_{(i)}^T$`.
//!
//! Sampling needs only a Cholesky factor of `C` (no eigendecomposition,
//! no `C^{-1/2}`), so each generation is cheaper than CMA-ES.
//!
//! # On the `$\tau$` constant
//!
//! The canonical CMSA-ES learning rate is `$\tau = 1/\sqrt{2D}$` (Beyer & Sendhoff, 2008), used
//! here. Note this differs from [`EsConfig`](crate::algorithms::es_classical::EsConfig)'s
//! `$1/\sqrt{2\sqrt{D}}$`: the two strategies share the log-normal `$\sigma$`-self-adaptation
//! *mechanism* (ADR 0021 §5), but CMSA-ES keeps its own algorithm-faithful constant.
//!
//! # Relationship to the EDA / `ProbabilityModel` family
//!
//! Like [`CmaEs`](crate::algorithms::cma_es), this is a self-contained [`Strategy`]; per ADR 0021
//! it does not instantiate [`ProbabilityModel`](crate::ProbabilityModel). The rank-`$\mu$`
//! covariance blend is closer to an EMNA-style maximum-likelihood update than CMA-ES's path-driven
//! adaptation, but the per-individual `$\sigma$` self-adaptation keeps it on the ES side of the
//! boundary.
//!
//! # References
//!
//! - Beyer, H.-G. & Sendhoff, B. (2008), *Covariance Matrix Adaptation
//!   Revisited — The CMSA Evolution Strategy*, PPSN X, LNCS 5199.

use burn::tensor::{Device, Tensor, TensorData};
use rand::Rng;
use rand::RngExt;

use rlevo_core::bounds::Bounds;
use rlevo_core::config::{self, ConfigError, ConstraintKind, Validate};

use crate::ops::linalg::{cholesky, matvec, symmetrize};
use crate::rng::{SeedPurpose, seed_stream};
use crate::strategy::{Strategy, StrategyMetrics, WarmStartStrategy, shift_mean_zoh};

/// Cholesky factor of `cov`, recovering from a non-positive-definite covariance
/// by adding **trace-proportional** diagonal jitter and retrying with
/// geometrically growing magnitude.
///
/// The jitter base scales with the mean eigenvalue (`trace/D`), so it stays
/// meaningful regardless of the covariance magnitude — a fixed absolute jitter
/// is too small once `C` has grown to `O(1)` entries. Only if every retry fails
/// (a genuinely degenerate `C`) does it fall back to the identity factor, which
/// keeps the sampling distribution valid at the cost of one generation's learned
/// shape.
fn cholesky_with_jitter(cov: &[f32], d: usize) -> Vec<f32> {
    if let Some(l) = cholesky(cov, d) {
        return l;
    }
    let trace: f32 = (0..d).map(|i| cov[i * d + i]).sum();
    #[allow(clippy::cast_precision_loss)]
    let mean_diag: f32 = (trace / d as f32).max(f32::MIN_POSITIVE);
    let mut jitter: f32 = mean_diag * 1e-8;
    for _ in 0..6 {
        let mut jittered: Vec<f32> = cov.to_vec();
        for i in 0..d {
            jittered[i * d + i] += jitter;
        }
        if let Some(l) = cholesky(&jittered, d) {
            return l;
        }
        jitter *= 10.0;
    }
    // Degenerate covariance: fall back to the identity factor.
    let mut id: Vec<f32> = vec![0.0; d * d];
    for i in 0..d {
        id[i * d + i] = 1.0;
    }
    id
}

/// Static configuration for a CMSA-ES run.
#[derive(Debug, Clone)]
pub struct CmsaEsConfig {
    /// Offspring population size `$\lambda$`.
    pub pop_size: usize,
    /// Genome dimensionality `D`.
    pub genome_dim: usize,
    /// Search-space bounds; used only to sample the initial mean `$m^0$`.
    pub bounds: Bounds,
    /// Initial global step size `$\bar\sigma$`.
    pub initial_sigma: f32,
    /// Number of selected parents `$\mu = \lfloor \lambda/2 \rfloor$`.
    pub mu: usize,
    /// Log-normal `$\sigma$`-self-adaptation learning rate `$\tau = 1/\sqrt{2D}$`.
    pub tau: f32,
    /// Covariance time constant `$\tau_c = 1 + D(D+1)/(2\mu)$`.
    pub tau_c: f32,
}

impl CmsaEsConfig {
    /// Default configuration for dimensionality `D`, with the Hansen-style
    /// population `$\lambda = 4 + \lfloor 3\ln D \rfloor$` and `$\mu = \lfloor \lambda/2 \rfloor$`.
    ///
    /// Sets `bounds = (-5.12, 5.12)` and `initial_sigma = 1.0`.
    #[must_use]
    pub fn default_for(genome_dim: usize) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let d = genome_dim as f32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let lambda = 4 + (3.0 * d.ln()).floor() as usize;
        Self::with_pop_size(lambda, genome_dim)
    }

    /// Configuration with an explicit population size `$\lambda$`.
    ///
    /// The `pop_size` `$\geq 2$` invariant is enforced by [`Validate::validate`] at the
    /// loop chokepoint, not by this infallible producer.
    #[must_use]
    pub fn with_pop_size(pop_size: usize, genome_dim: usize) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let d = genome_dim as f32;
        let mu: usize = pop_size / 2;
        #[allow(clippy::cast_precision_loss)]
        let mu_f = mu as f32;
        let tau: f32 = 1.0 / (2.0 * d).sqrt();
        let tau_c: f32 = 1.0 + d * (d + 1.0) / (2.0 * mu_f);
        Self {
            pop_size,
            genome_dim,
            bounds: Bounds::new(-5.12, 5.12),
            initial_sigma: 1.0,
            mu,
            tau,
            tau_c,
        }
    }
}

impl Validate for CmsaEsConfig {
    fn validate(&self) -> Result<(), ConfigError> {
        const C: &str = "CmsaEsConfig";
        config::at_least(C, "pop_size", self.pop_size, 2)?;
        config::nonzero(C, "genome_dim", self.genome_dim)?;
        config::positive(C, "initial_sigma", f64::from(self.initial_sigma))?;
        config::at_least(C, "mu", self.mu, 1)?;
        if self.mu > self.pop_size {
            return Err(ConfigError {
                config: C,
                field: "mu",
                kind: ConstraintKind::Custom("mu must not exceed pop_size"),
            });
        }
        config::positive(C, "tau", f64::from(self.tau))?;
        config::in_range(C, "tau_c", 1.0, f64::INFINITY, f64::from(self.tau_c))?;
        Ok(())
    }
}

/// Generation state for [`CmsaEs`].
///
/// All adaptive quantities live here (not in [`CmsaEsConfig`]) so instances stay
/// lock-free across parallel runs. Linear-algebra state — the mean and
/// covariance — is held host-side as `Vec<f32>`; only the offspring population
/// crosses to the device.
#[derive(Debug, Clone)]
pub struct CmsaEsState {
    /// Distribution mean `m`, length `D`.
    mean: Vec<f32>,
    /// Covariance matrix `C`, row-major `$D \times D$`.
    cov: Vec<f32>,
    /// Global step size `$\bar\sigma$`.
    sigma: f32,
    /// Per-offspring step sizes `$\sigma_i$`, carried `ask → tell` (length `$\lambda$`, empty
    /// before the first `ask`). Mirrors the `$\sigma$`-scratchpad pattern in
    /// [`EsState`](crate::algorithms::es_classical::EsState).
    offspring_sigmas: Vec<f32>,
    /// Completed-generation counter.
    generation: usize,
    /// Best-so-far genome, shape `(1, D)`.
    best_genome: Option<Tensor<2>>,
    /// Best-so-far fitness (canonical maximise convention).
    best_fitness: f32,
}

impl CmsaEsState {
    /// Assembles a CMSA-ES state, checking the distribution parameters are
    /// dimensionally consistent and normalizing `cov` to exact symmetry.
    ///
    /// The supplied `cov` is symmetrized in place via [`crate::ops::linalg::symmetrize`] before
    /// construction. The in-loop covariance blend in [`tell`](CmsaEs::tell) already preserves
    /// bit-exact symmetry — IEEE-754 multiplication is commutative and the two triangle entries
    /// `C[i,j]` / `C[j,i]` accumulate the identical rank-`$\mu$` terms in the identical order — so
    /// caller-supplied construction is the *only* asymmetry entry point. Normalizing it here
    /// mirrors `pycma` practice and the ADR 0034 sanitize-at-chokepoint convention.
    ///
    /// # Errors
    ///
    /// Returns a [`ConfigError`] if `mean` is empty, if `cov` is not `$D \times D$`
    /// row-major (`D = mean.len()`), or if `sigma` is not strictly positive and
    /// finite. No length constraint is imposed on `offspring_sigmas`: it may be
    /// empty (the pre-`ask` state) or any length — [`tell`](CmsaEs::tell) falls
    /// back to `sigma` for any missing entry.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        mean: Vec<f32>,
        mut cov: Vec<f32>,
        sigma: f32,
        offspring_sigmas: Vec<f32>,
        generation: usize,
        best_genome: Option<Tensor<2>>,
        best_fitness: f32,
    ) -> Result<Self, ConfigError> {
        let d = mean.len();
        config::nonzero("CmsaEsState", "mean", d)?;
        if cov.len() != d * d {
            return Err(ConfigError {
                config: "CmsaEsState",
                field: "cov",
                kind: ConstraintKind::Custom("covariance must be a row-major D × D matrix"),
            });
        }
        config::positive("CmsaEsState", "sigma", f64::from(sigma))?;
        symmetrize(&mut cov, d);
        Ok(Self {
            mean,
            cov,
            sigma,
            offspring_sigmas,
            generation,
            best_genome,
            best_fitness,
        })
    }

    /// Distribution mean `m`, length `D`.
    #[must_use]
    pub fn mean(&self) -> &[f32] {
        &self.mean
    }

    /// Covariance matrix `C`, row-major `$D \times D$`.
    #[must_use]
    pub fn cov(&self) -> &[f32] {
        &self.cov
    }

    /// Global step size `$\bar\sigma$`.
    #[must_use]
    pub fn sigma(&self) -> f32 {
        self.sigma
    }

    /// Per-offspring step sizes `$\sigma_i$`, carried `ask → tell` (empty before the
    /// first `ask`).
    #[must_use]
    pub fn offspring_sigmas(&self) -> &[f32] {
        &self.offspring_sigmas
    }

    /// Completed-generation counter.
    #[must_use]
    pub fn generation(&self) -> usize {
        self.generation
    }

    /// Best-so-far genome (shape `(1, D)`), or `None` before the first `tell`.
    #[must_use]
    pub fn best_genome(&self) -> Option<&Tensor<2>> {
        self.best_genome.as_ref()
    }

    /// Best-so-far (canonical, maximise) fitness.
    #[must_use]
    pub fn best_fitness(&self) -> f32 {
        self.best_fitness
    }
}

/// Covariance Matrix Self-Adaptation Evolution Strategy.
///
/// # Example
///
/// ```no_run
/// use rlevo_evolution::algorithms::cmsa_es::{CmsaEsConfig, CmsaEs};
///
/// let strategy = CmsaEs::new();
/// let params = CmsaEsConfig::default_for(10);
/// let _ = (strategy, params);
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct CmsaEs {}

impl CmsaEs {
    /// Builds a new (stateless) strategy object.
    #[must_use]
    pub fn new() -> Self {
        Self {}
    }
}

impl Strategy for CmsaEs {
    type Params = CmsaEsConfig;
    type State = CmsaEsState;
    type Genome = Tensor<2>;

    /// Initializes `$m^0$` uniformly in `params.bounds` (host-RNG convention),
    /// `C = I`, and `$\bar\sigma$` = `initial_sigma`.
    fn init(&self, params: &CmsaEsConfig, rng: &mut dyn Rng, _device: &Device) -> CmsaEsState {
        debug_assert!(
            params.validate().is_ok(),
            "invalid CmsaEsConfig reached init: {params:?}"
        );
        let d = params.genome_dim;
        let (lo, hi): (f32, f32) = params.bounds.into();
        let mut stream = seed_stream(rng.next_u64(), 0, SeedPurpose::Init);
        let mean: Vec<f32> = (0..d)
            .map(|_| lo + (hi - lo) * stream.random::<f32>())
            .collect();
        let mut cov: Vec<f32> = vec![0.0; d * d];
        for i in 0..d {
            cov[i * d + i] = 1.0;
        }
        CmsaEsState {
            mean,
            cov,
            sigma: params.initial_sigma,
            offspring_sigmas: Vec::new(),
            generation: 0,
            best_genome: None,
            best_fitness: f32::NEG_INFINITY,
        }
    }

    /// Samples `$\lambda$` offspring with per-individual log-normal step sizes.
    ///
    /// For each offspring: `$\sigma_i = \bar\sigma \cdot \exp(\tau \cdot N(0,1))$`, `$s_i = A z_i$`
    /// (`A` the Cholesky factor of `C`, `$z_i \sim N(0, I)$`), `$x_i = m + \sigma_i \cdot s_i$`.
    /// All draws come from one deterministic [`SeedPurpose::CmaSampling`]
    /// stream; the `$\sigma_i$` are stashed in state for [`tell`](Self::tell).
    fn ask(
        &self,
        params: &CmsaEsConfig,
        state: &CmsaEsState,
        rng: &mut dyn Rng,
        device: &Device,
    ) -> (Tensor<2>, CmsaEsState) {
        let d = params.genome_dim;
        let lambda = params.pop_size;

        // Cholesky factor A of C, with trace-relative jitter recovery on a PD
        // failure (see `cholesky_with_jitter`).
        let factor: Vec<f32> = cholesky_with_jitter(&state.cov, d);

        let mut stream = seed_stream(
            rng.next_u64(),
            state.generation as u64,
            SeedPurpose::CmaSampling,
        );
        let mut rows: Vec<f32> = Vec::with_capacity(lambda * d);
        let mut sigmas: Vec<f32> = Vec::with_capacity(lambda);
        for _ in 0..lambda {
            // Floor `$\sigma_i$` at the smallest positive f32. `exp` of a large negative draw
            // underflows to exactly `0.0` in f32; `tell` would then compute
            // `$s_i = (x_i - m)/\sigma_i = 0/0 = \text{NaN}$`, which permanently poisons the
            // covariance blend. This floor matches the CSA `$\sigma$` floor in cma_es.rs. A floored
            // `$\sigma_i$` yields a *benign zero step* — the offspring collapses to `$\approx$`m
            // and contributes ~0 to the rank-`$\mu$` blend — not a corrected tiny step.
            let sigma_i: f32 = (state.sigma
                * (params.tau * crate::sampling::standard_normal(&mut stream)).exp())
            .max(f32::MIN_POSITIVE);
            let z: Vec<f32> = (0..d)
                .map(|_| crate::sampling::standard_normal(&mut stream))
                .collect();
            let s: Vec<f32> = matvec(&factor, &z, d);
            for (mean_i, s_i) in state.mean.iter().zip(s.iter()) {
                rows.push(mean_i + sigma_i * s_i);
            }
            sigmas.push(sigma_i);
        }

        let population = Tensor::<2>::from_data(TensorData::new(rows, [lambda, d]), device);
        let mut next: CmsaEsState = state.clone();
        next.offspring_sigmas = sigmas;
        (population, next)
    }

    /// Recombines the `$\mu$` best offspring into the next mean, step size, and rank-`$\mu$`
    /// covariance blend.
    fn tell(
        &self,
        params: &CmsaEsConfig,
        population: Tensor<2>,
        fitness: Tensor<1>,
        mut state: CmsaEsState,
        _rng: &mut dyn Rng,
    ) -> (CmsaEsState, StrategyMetrics) {
        let d = params.genome_dim;
        let lambda = params.pop_size;
        let mu = params.mu;

        let fitness_host: Vec<f32> = fitness
            .into_data()
            .try_into_vec::<f32>()
            .expect("fitness tensor must be readable as f32");
        let pop_host: Vec<f32> = population
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("population tensor must be readable as f32");

        // Rank descending (canonical maximise); take the `$\mu$` best (highest).
        let mut ranked: Vec<usize> = (0..lambda).collect();
        // Sanitize NaN → `$-\infty$` (worst) so it can never rank as best, then order by
        // `total_cmp` (deterministic; sanitized NaN sorts last).
        let sane: Vec<f32> = fitness_host
            .iter()
            .map(|&f| crate::fitness::sanitize_fitness(f))
            .collect();
        ranked.sort_by(|&a, &b| sane[b].total_cmp(&sane[a]));

        let m_old: Vec<f32> = state.mean.clone();
        #[allow(clippy::cast_precision_loss)]
        let inv_mu: f32 = 1.0 / mu as f32;

        // New mean (equal-weight recombination), new `$\bar{\sigma}$` (mean of selected
        // `$\sigma_i$`), and the mutation steps `$s_{(i)} = (x_{(i)} - m)/\sigma_i$` for
        // rank-`$\mu$`.
        let mut mean_new: Vec<f32> = vec![0.0; d];
        let mut sigma_sum: f32 = 0.0;
        let mut s_sel: Vec<Vec<f32>> = Vec::with_capacity(mu);
        for &idx in ranked.iter().take(mu) {
            let sigma_i = state
                .offspring_sigmas
                .get(idx)
                .copied()
                .unwrap_or(state.sigma);
            sigma_sum += sigma_i;
            let mut si: Vec<f32> = vec![0.0; d];
            for i in 0..d {
                let xi = pop_host[idx * d + i];
                mean_new[i] += inv_mu * xi;
                si[i] = (xi - m_old[i]) / sigma_i;
            }
            s_sel.push(si);
        }
        let sigma_new: f32 = sigma_sum * inv_mu;

        // Rank-`$\mu$` ML covariance blend:
        // `$C \leftarrow (1 - 1/\tau_c) C + (1/\tau_c)(1/\mu) \sum s_{(i)} s_{(i)}^\top$`.
        let blend: f32 = 1.0 / params.tau_c;
        let c_old: Vec<f32> = state.cov.clone();
        let mut cov_new: Vec<f32> = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut rankmu: f32 = 0.0;
                for si in &s_sel {
                    rankmu += si[i] * si[j];
                }
                rankmu *= inv_mu;
                cov_new[i * d + j] = (1.0 - blend) * c_old[i * d + j] + blend * rankmu;
            }
        }
        // Defensive float-drift hygiene (pycma-style): the Beyer & Sendhoff (2008, PPSN X)
        // rank-`$\mu$` blend is symmetric by construction, so this re-symmetrization is a no-op
        // today; it guards the solver's symmetry assumption against a future edit that reorders the
        // accumulation.
        symmetrize(&mut cov_new, d);

        update_best(&mut state, &population, &fitness_host);

        state.generation += 1;
        let metrics =
            StrategyMetrics::from_host_fitness(state.generation, &fitness_host, state.best_fitness);
        state.best_fitness = metrics.best_fitness_ever();

        state.mean = mean_new;
        state.cov = cov_new;
        state.sigma = sigma_new;
        state.offspring_sigmas = Vec::new();

        (state, metrics)
    }

    /// Returns the best-so-far genome and its fitness, or `None` before the
    /// first [`tell`](Self::tell) call.
    fn best(&self, state: &CmsaEsState) -> Option<(Tensor<2>, f32)> {
        state
            .best_genome
            .as_ref()
            .map(|g| (g.clone(), state.best_fitness))
    }
}

impl WarmStartStrategy for CmsaEs {
    /// Shifts `prev.mean()` left by `shift` coordinates using zero-order hold
    /// on the surviving suffix, and resets `cov` to `$I$`, `$\bar\sigma$` to
    /// `params.initial_sigma`, `offspring_sigmas` to empty, `generation` to
    /// `0`, `best_genome` to `None`, and `best_fitness` to `$-\infty$`.
    ///
    /// Falls back to [`Strategy::init`] when `shift >= params.genome_dim` or
    /// any entry of `prev.mean()` is non-finite.
    ///
    /// # Panics
    ///
    /// Panics if `prev.mean().len() != params.genome_dim`.
    fn warm_start(
        &self,
        params: &CmsaEsConfig,
        prev: &CmsaEsState,
        shift: usize,
        rng: &mut dyn Rng,
        device: &Device,
    ) -> CmsaEsState {
        debug_assert!(
            params.validate().is_ok(),
            "invalid CmsaEsConfig reached warm_start: {params:?}"
        );
        let d = params.genome_dim;
        assert_eq!(
            prev.mean().len(),
            d,
            "CmsaEs::warm_start: prev.mean().len() ({}) != params.genome_dim ({d})",
            prev.mean().len()
        );
        let Some(mean) = shift_mean_zoh(prev.mean(), shift) else {
            return self.init(params, rng, device);
        };
        let mut cov: Vec<f32> = vec![0.0; d * d];
        for i in 0..d {
            cov[i * d + i] = 1.0;
        }
        CmsaEsState {
            mean,
            cov,
            sigma: params.initial_sigma,
            offspring_sigmas: Vec::new(),
            generation: 0,
            best_genome: None,
            best_fitness: f32::NEG_INFINITY,
        }
    }
}

/// Updates `state.best_genome` / `state.best_fitness` if this generation
/// improved on the best-so-far.
fn update_best(state: &mut CmsaEsState, pop: &Tensor<2>, fitness: &[f32]) {
    if fitness.is_empty() {
        return;
    }
    let mut best_idx: usize = 0;
    let mut best: f32 = f32::NEG_INFINITY;
    for (i, &f) in fitness.iter().enumerate() {
        if f > best {
            best = f;
            best_idx = i;
        }
    }
    if best > state.best_fitness {
        let device = pop.device();
        #[allow(clippy::cast_possible_wrap)]
        let idx = Tensor::<1, burn::tensor::Int>::from_data(
            TensorData::new(vec![best_idx as i64], [1]),
            &device,
        );
        state.best_genome = Some(pop.clone().select(0, idx));
        state.best_fitness = best;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Named explicitly: `proptest::prelude::*` also exports a `Strategy`, and a
    // trait reached through two globs is ambiguous.
    use crate::strategy::Strategy;
    use proptest::prelude::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Reconstruct `$L \cdot L^T$` for a row-major `$n \times n$` lower-triangular factor.
    fn recon_llt(l: &[f32], n: usize) -> Vec<f32> {
        let mut out: Vec<f32> = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc: f32 = 0.0;
                for k in 0..n {
                    acc += l[i * n + k] * l[j * n + k];
                }
                out[i * n + j] = acc;
            }
        }
        out
    }

    #[test]
    fn cholesky_with_jitter_recovers_from_non_pd_covariance() {
        // Jitter-recovery coverage. Fixture: a diagonal (hence symmetric) NON-positive-definite
        // covariance with eigenvalues `$\{-1\text{e-}5, 1\}$` — for a diagonal matrix the
        // eigenvalues *are* the diagonal entries. The `$-1\text{e-}5$` pivot makes the un-jittered
        // `cholesky` return `None`, forcing the trace-proportional jitter path.
        //
        // `$\text{mean\_diag} = (-1\text{e-}5 + 1)/2 \approx 0.5$`, so jitter starts at
        // `$\approx 5\text{e-}9$` and grows `$\times 10$` per retry. A `$+\text{jitter} \cdot I$`
        // shift moves every eigenvalue by exactly +jitter, so the smallest eigenvalue
        // (`$-1\text{e-}5$` + jitter) first turns positive at jitter = 5e-5 — retry index 4 of 6,
        // two retries to spare. Empirically the JITTER-RECOVERY branch fires here (factor
        // `$\approx$` [6.32e-3, 0, 0, 1.000025]); the identity fallback does NOT.
        let cov: Vec<f32> = vec![-1e-5, 0.0, 0.0, 1.0];
        let factor: Vec<f32> = cholesky_with_jitter(&cov, 2);

        assert!(
            factor.iter().all(|x| x.is_finite()),
            "factor has non-finite entries: {factor:?}"
        );
        // Lower-triangular: the strict-upper entry is exactly zero.
        approx::assert_relative_eq!(factor[1], 0.0, epsilon = 1e-9);
        // Genuine Cholesky factor: strictly positive pivots.
        assert!(
            factor[0] > 0.0 && factor[3] > 0.0,
            "non-positive pivots: {factor:?}"
        );

        // `$L \cdot L^\top$` `$\approx$` the jittered covariance. The (0,0) entry is the recovered
        // `$\approx$`4e-5, NOT 1.0 — the proof the identity fallback did NOT fire (that branch
        // would return L = I, giving `$L \cdot L^\top$` (0,0) = 1.0).
        let recon: Vec<f32> = recon_llt(&factor, 2);
        assert!(
            recon[0] < 0.5,
            "identity fallback fired instead of jitter recovery: recon = {recon:?}"
        );
        // The (1,1) entry stays `$\approx$`1 (jitter is only O(1e-5)).
        approx::assert_relative_eq!(recon[3], 1.0, epsilon = 1e-3);
    }

    #[test]
    fn cholesky_with_jitter_falls_back_to_identity_when_degenerate() {
        // Fallback-branch coverage. Fixture: a symmetric, strongly indefinite covariance [[1, 2],
        // [2, 1]] with eigenvalues `$\{3, -1\}$` (the same indefinite matrix
        // `linalg::cholesky_rejects_non_ positive_definite` uses). The jitter shifts every
        // eigenvalue by +jitter, but jitter tops out at
        // `$\text{mean\_diag}\cdot 1\text{e-}8\cdot 10^5 = 1\cdot 1\text{e-}3$` after the 6 retries
        // — far too small to lift the `$-1$` eigenvalue positive, so every retry's (1,1) pivot
        // stays negative. Empirically all 6 retries fail and the function returns the IDENTITY
        // factor.
        let cov: Vec<f32> = vec![1.0, 2.0, 2.0, 1.0];
        let factor: Vec<f32> = cholesky_with_jitter(&cov, 2);

        assert!(
            factor.iter().all(|x| x.is_finite()),
            "factor has non-finite entries: {factor:?}"
        );
        // Exactly the identity factor: diagonal ones, zero off-diagonal.
        approx::assert_relative_eq!(factor[0], 1.0, epsilon = 1e-9);
        approx::assert_relative_eq!(factor[1], 0.0, epsilon = 1e-9);
        approx::assert_relative_eq!(factor[2], 0.0, epsilon = 1e-9);
        approx::assert_relative_eq!(factor[3], 1.0, epsilon = 1e-9);
    }

    #[test]
    fn ask_tell_round_trip_survives_non_pd_covariance() {
        // Ask/tell round-trip guard on the ill-conditioned-covariance hazard. `try_new` symmetrizes
        // `cov`, so a caller cannot inject asymmetry — but it CAN inject a SYMMETRIC non-PD
        // covariance, which is the reachable path into `cholesky_with_jitter`. We reuse the
        // recovery-branch fixture (diagonal, eigenvalues `$\{-1\text{e-}5, 1\}$`); `ask` must route
        // it through the jitter recovery, sample valid offspring, and the `ask → tell` round-trip
        // must leave cov/mean/`$\bar{\sigma}$` finite (no NaN/inf leaking from the ill-conditioned
        // factor). Mirrors the structure of `sigma_i_underflow_does_not_poison_covariance`.
        let strategy = CmsaEs::new();
        let params = CmsaEsConfig::with_pop_size(8, 2);
        let device = Device::flex();
        let mut rng = StdRng::seed_from_u64(1);

        // Symmetric but non-PD: eigenvalue `$-1\text{e-}5$` survives `symmetrize` (the matrix is
        // already symmetric) and reaches `ask`'s Cholesky.
        let state: CmsaEsState = CmsaEsState::try_new(
            vec![0.0, 0.0],
            vec![-1e-5, 0.0, 0.0, 1.0],
            1.0,
            Vec::new(),
            0,
            None,
            f32::NEG_INFINITY,
        )
        .expect("valid state");

        let (population, asked) = strategy.ask(&params, &state, &mut rng, &device);
        // Any finite fitness — ranking is irrelevant to the non-finite hazard.
        let fitness = Tensor::<1>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [8]),
            &device,
        );
        let (told, _metrics) = strategy.tell(&params, population, fitness, asked, &mut rng);

        assert!(
            told.cov().iter().all(|c| c.is_finite()),
            "covariance has non-finite entries: {:?}",
            told.cov()
        );
        assert!(
            told.mean().iter().all(|m| m.is_finite()),
            "mean has non-finite entries: {:?}",
            told.mean()
        );
        assert!(
            told.sigma().is_finite() && told.sigma() > 0.0,
            "sigma is not finite and positive: {}",
            told.sigma()
        );
    }

    #[test]
    fn sigma_i_underflow_does_not_poison_covariance() {
        // Regression for the `$\sigma_i$` underflow. With a minuscule `$\bar{\sigma}$`, a negative
        // log-normal draw makes the raw `$\sigma_i$` = `$\bar{\sigma}\cdot\exp(\tau N)$` underflow
        // to exactly 0.0. Without the `.max(f32::MIN_POSITIVE)` floor in `ask`, `tell` then forms
        // `$s_i = (x_i - m)/\sigma_i = 0/0 = \text{NaN}$` and poisons the rank-`$\mu$` covariance
        // blend — reverting the floor turns this test red (NaN in `cov()`, confirmed manually). The
        // floor clamps those raw zeros up to `f32::MIN_POSITIVE`, a benign zero step (the offspring
        // collapses to `$\approx$`m and contributes ~0 to the blend), so cov/mean/`$\bar{\sigma}$`
        // all stay finite.
        //
        // We seed `$\bar{\sigma}$` at the smallest positive **subnormal** f32 rather than
        // `f32::MIN_POSITIVE` (the smallest *normal*): from the smallest normal, an exact-0.0
        // underflow needs `$N < -33$` (a ~`$33\sigma$` event that never fires), whereas from the
        // smallest subnormal any `$N < \approx -1.4$` flushes to exactly 0.0 — the realistic
        // hazard. Because `$\bar{\sigma}$` is subnormal, *every* raw `$\sigma_i$` sits below
        // `f32::MIN_POSITIVE`, so with the floor active every entry reads back as exactly
        // `f32::MIN_POSITIVE`; the precondition asserts the floor engaged on at least one offspring
        // (it is the observable proxy for "an underflow would have occurred").
        let strategy = CmsaEs::new();
        let params = CmsaEsConfig::with_pop_size(8, 2);
        let device = Device::flex();
        // Seed 1's `SeedPurpose::CmaSampling` stream draws at least one `$N < \approx -1.4$` across
        // the 8 offspring, the draw whose raw `$\sigma_i$` underflows to 0.0.
        let mut rng = StdRng::seed_from_u64(1);

        let state: CmsaEsState = CmsaEsState::try_new(
            vec![0.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0],
            f32::from_bits(1),
            Vec::new(),
            0,
            None,
            f32::NEG_INFINITY,
        )
        .expect("valid state");

        let (population, asked) = strategy.ask(&params, &state, &mut rng, &device);
        assert!(
            asked.offspring_sigmas().contains(&f32::MIN_POSITIVE),
            "test precondition: the σᵢ floor must engage on at least one offspring"
        );
        // Any finite fitness — the ranking is irrelevant to the NaN hazard.
        let fitness = Tensor::<1>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [8]),
            &device,
        );
        let (told, _metrics) = strategy.tell(&params, population, fitness, asked, &mut rng);

        assert!(
            told.cov().iter().all(|c| c.is_finite()),
            "covariance has non-finite entries: {:?}",
            told.cov()
        );
        assert!(
            told.mean().iter().all(|m| m.is_finite()),
            "mean has non-finite entries: {:?}",
            told.mean()
        );
        assert!(
            told.sigma().is_finite() && told.sigma() > 0.0,
            "sigma is not finite and positive: {}",
            told.sigma()
        );
    }

    #[test]
    fn try_new_rejects_empty_mean() {
        let err = CmsaEsState::try_new(Vec::new(), Vec::new(), 0.5, Vec::new(), 0, None, f32::MIN)
            .unwrap_err();
        assert_eq!(err.field, "mean");
    }

    #[test]
    fn try_new_rejects_wrong_cov_length() {
        // D = 2 wants a 4-entry cov; supply 3.
        let err = CmsaEsState::try_new(
            vec![0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            0.5,
            Vec::new(),
            0,
            None,
            f32::MIN,
        )
        .unwrap_err();
        assert_eq!(err.field, "cov");
    }

    #[test]
    fn try_new_rejects_non_positive_sigma() {
        let err = CmsaEsState::try_new(
            vec![0.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0],
            0.0,
            Vec::new(),
            0,
            None,
            f32::MIN,
        )
        .unwrap_err();
        assert_eq!(err.field, "sigma");
    }

    #[test]
    fn try_new_symmetrizes_covariance() {
        // Asymmetric off-diagonals 0.4 / 0.2 average to 0.3 on both sides.
        let state = CmsaEsState::try_new(
            vec![0.0, 0.0],
            vec![1.0, 0.4, 0.2, 1.0],
            0.5,
            Vec::new(),
            0,
            None,
            f32::MIN,
        )
        .expect("valid state");
        approx::assert_relative_eq!(state.cov()[1], 0.3, epsilon = 1e-6);
        approx::assert_relative_eq!(state.cov()[2], 0.3, epsilon = 1e-6);
    }

    #[test]
    fn accessors_round_trip_constructor_values() {
        let genome =
            Tensor::<2>::from_data(TensorData::new(vec![1.0f32, 2.0], [1, 2]), &Device::flex());
        let state = CmsaEsState::try_new(
            vec![1.0, -2.0],
            vec![2.0, 0.0, 0.0, 3.0],
            0.75,
            vec![0.1, 0.2, 0.3],
            7,
            Some(genome),
            42.0,
        )
        .expect("valid state");
        assert_eq!(state.mean(), &[1.0, -2.0]);
        assert_eq!(state.cov(), &[2.0, 0.0, 0.0, 3.0]);
        approx::assert_relative_eq!(state.sigma(), 0.75, epsilon = 1e-6);
        assert_eq!(state.offspring_sigmas(), &[0.1, 0.2, 0.3]);
        assert_eq!(state.generation(), 7);
        assert!(state.best_genome().is_some());
        approx::assert_relative_eq!(state.best_fitness(), 42.0, epsilon = 1e-6);
    }

    #[test]
    fn default_config_validates() {
        assert!(CmsaEsConfig::default_for(10).validate().is_ok());
    }

    #[test]
    fn rejects_pop_size_below_two() {
        let mut cfg = CmsaEsConfig::default_for(10);
        cfg.pop_size = 1;
        assert_eq!(cfg.validate().unwrap_err().field, "pop_size");
    }

    #[test]
    fn default_for_d10_constants() {
        let cfg = CmsaEsConfig::default_for(10);
        assert_eq!(cfg.pop_size, 10);
        assert_eq!(cfg.mu, 5);
        // `$\tau = 1/\sqrt{20} \approx 0.2236$`.
        approx::assert_relative_eq!(cfg.tau, 1.0 / 20.0_f32.sqrt(), epsilon = 1e-6);
        // `$\tau_c = 1 + 10 \cdot 11/(2 \cdot 5) = 1 + 11 = 12$`.
        approx::assert_relative_eq!(cfg.tau_c, 12.0, epsilon = 1e-5);
    }

    #[test]
    fn tau_differs_from_es_classical() {
        // CMSA-ES uses the canonical `$1/\sqrt{2D}$`; es_classical uses `$1/\sqrt{2\sqrt{D}}$`.
        let cfg = CmsaEsConfig::default_for(10);
        #[allow(clippy::cast_precision_loss)]
        let d = 10.0_f32;
        let es_classical_tau = 1.0 / (2.0 * d.sqrt()).sqrt();
        assert!(
            (cfg.tau - es_classical_tau).abs() > 0.1,
            "canonical CMSA τ must differ from es_classical τ"
        );
    }

    /// Determinism coverage: two runs from the same seed produce bit-identical trajectories.
    /// CMSA-ES host-samples off a `StdRng` threaded through `init`/`ask` (which key their
    /// `seed_stream`s on `rng.next_u64()` and the generation counter), so an identical seed and
    /// identical call sequence must reproduce the mean, covariance, and `$\bar{\sigma}$` exactly.
    #[test]
    fn same_seed_yields_identical_trajectories() {
        fn run() -> (Vec<f32>, Vec<f32>, f32) {
            let strategy = CmsaEs::new();
            let params = CmsaEsConfig::with_pop_size(8, 3);
            let device = Device::flex();
            let mut rng = StdRng::seed_from_u64(0xD37E_2711);
            let mut state = strategy.init(&params, &mut rng, &device);
            for _ in 0..4 {
                let (population, asked) = strategy.ask(&params, &state, &mut rng, &device);
                let fitness = Tensor::<1>::from_data(
                    TensorData::new(vec![8.0f32, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], [8]),
                    &device,
                );
                let (told, _metrics) = strategy.tell(&params, population, fitness, asked, &mut rng);
                state = told;
            }
            (state.mean().to_vec(), state.cov().to_vec(), state.sigma())
        }

        let (mean_a, cov_a, sigma_a): (Vec<f32>, Vec<f32>, f32) = run();
        let (mean_b, cov_b, sigma_b): (Vec<f32>, Vec<f32>, f32) = run();
        assert_eq!(
            mean_a, mean_b,
            "mean trajectory diverged under a fixed seed"
        );
        assert_eq!(
            cov_a, cov_b,
            "covariance trajectory diverged under a fixed seed"
        );
        assert_eq!(
            sigma_a.to_bits(),
            sigma_b.to_bits(),
            "σ̄ trajectory diverged under a fixed seed"
        );
    }

    /// Regression coverage: the rank-`$\mu$` covariance blend must keep `C` bit-exactly symmetric
    /// across several generations. Guards the explicit `symmetrize` at the blend chokepoint
    /// (defensive float-drift hygiene per Beyer & Sendhoff 2008) against a future edit that
    /// reorders the outer- product accumulation and breaks the commutativity assumption.
    #[test]
    fn covariance_stays_symmetric_across_generations() {
        let strategy = CmsaEs::new();
        let params = CmsaEsConfig::with_pop_size(8, 3);
        let d: usize = params.genome_dim;
        let device = Device::flex();
        let mut rng = StdRng::seed_from_u64(0x5A11_9E77);

        let mut state = strategy.init(&params, &mut rng, &device);
        for generation in 0..5 {
            let (population, asked) = strategy.ask(&params, &state, &mut rng, &device);
            let fitness = Tensor::<1>::from_data(
                TensorData::new(vec![8.0f32, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0], [8]),
                &device,
            );
            let (told, _metrics) = strategy.tell(&params, population, fitness, asked, &mut rng);

            let cov: &[f32] = told.cov();
            for i in 0..d {
                for j in 0..d {
                    assert_eq!(
                        cov[i * d + j].to_bits(),
                        cov[j * d + i].to_bits(),
                        "asymmetry at ({i}, {j}) in generation {generation}"
                    );
                }
            }
            state = told;
        }
    }

    proptest! {
        // Stochastic-invariant coverage for the CMSA-ES ask/tell loop. proptest generates ONLY the
        // scalar problem shape `(lambda, d, seed)` (ADR 0029 RNG boundary); the run then seeds a
        // `StdRng` exactly as the hand-written tests do and threads it through `init`/`ask`/`tell`,
        // which key their own `seed_stream`s off `rng.next_u64()` + the generation counter. No
        // `Device::seed` / `Tensor::random`. `lambda >= 4` keeps `mu = lambda/2 >= 2` so the
        // rank-`$\mu$` recombination has at least two parents; `d >= 2` exercises the off-diagonal
        // symmetry invariant. All four assertions are thread-count-invariant (sign / finiteness /
        // bit-exact symmetry).
        #![proptest_config(ProptestConfig {
            cases: 16,
            max_shrink_iters: 256,
            ..ProptestConfig::default()
        })]
        #[test]
        fn ask_tell_preserves_stochastic_invariants(
            lambda in 4usize..=32,
            d in 2usize..=30,
            seed in any::<u64>(),
        ) {
            let strategy = CmsaEs::new();
            let params = CmsaEsConfig::with_pop_size(lambda, d);
            let device = Device::flex();
            let mut rng = StdRng::seed_from_u64(seed);

            // Strictly descending, finite fitness of length `lambda` `$(1.0, 0.0, -1.0, \ldots)$` —
            // no cast, ranking is unambiguous.
            let mut fitness_vals: Vec<f32> = Vec::with_capacity(lambda);
            let mut v: f32 = 1.0;
            for _ in 0..lambda {
                fitness_vals.push(v);
                v -= 1.0;
            }

            let mut state = strategy.init(&params, &mut rng, &device);
            for generation in 0..5 {
                let (population, asked) = strategy.ask(&params, &state, &mut rng, &device);

                // (4) Every floored `$\sigma_i$` is strictly positive and finite: the
                // `.max(f32::MIN_POSITIVE)` floor in `ask` must have clamped out every raw-zero /
                // NaN draw before `tell` forms `$s_i$`.
                for (k, &s) in asked.offspring_sigmas().iter().enumerate() {
                    prop_assert!(
                        s.is_finite() && s > 0.0,
                        "offspring σ[{k}] not finite-positive in generation \
                         {generation}: {s} (lambda={lambda}, d={d}, seed={seed})"
                    );
                }

                let fitness = Tensor::<1>::from_data(
                    TensorData::new(fitness_vals.clone(), [lambda]),
                    &device,
                );
                let (told, _metrics) =
                    strategy.tell(&params, population, fitness, asked, &mut rng);

                // (1) `$\bar{\sigma}$` stays strictly positive and finite.
                prop_assert!(
                    told.sigma().is_finite() && told.sigma() > 0.0,
                    "σ̄ not finite-positive in generation {generation}: {} \
                     (lambda={lambda}, d={d}, seed={seed})",
                    told.sigma()
                );

                // (2) covariance stays bit-exactly symmetric.
                let cov: &[f32] = told.cov();
                for i in 0..d {
                    for j in 0..d {
                        prop_assert_eq!(
                            cov[i * d + j].to_bits(),
                            cov[j * d + i].to_bits(),
                            "cov asymmetry at ({}, {}) in generation {} \
                             (lambda={}, d={}, seed={})",
                            i, j, generation, lambda, d, seed
                        );
                    }
                }

                // (3) covariance and mean stay finite (no NaN / inf).
                for (k, &c) in cov.iter().enumerate() {
                    prop_assert!(
                        c.is_finite(),
                        "cov[{k}] non-finite in generation {generation}: {c} \
                         (lambda={lambda}, d={d}, seed={seed})"
                    );
                }
                for (k, &m) in told.mean().iter().enumerate() {
                    prop_assert!(
                        m.is_finite(),
                        "mean[{k}] non-finite in generation {generation}: {m} \
                         (lambda={lambda}, d={d}, seed={seed})"
                    );
                }

                state = told;
            }
        }
    }

    // ------------------------------------------------------------------
    // WarmStartStrategy for CmsaEs
    // ------------------------------------------------------------------

    fn cmsa_state_with_mean(mean: Vec<f32>, device: &Device) -> CmsaEsState {
        let d = mean.len();
        let mut cov = vec![0.25_f32; d * d];
        for i in 0..d {
            cov[i * d + i] = 2.0;
        }
        let best_genome = Tensor::<2>::from_data(TensorData::new(mean.clone(), [1, d]), device);
        CmsaEsState::try_new(
            mean,
            cov,
            0.05,
            vec![0.1, 0.2, 0.3],
            12,
            Some(best_genome),
            99.0,
        )
        .expect("valid test state")
    }

    fn assert_cmsa_reset_fields(state: &CmsaEsState, params: &CmsaEsConfig) {
        let d = params.genome_dim;
        let mut identity = vec![0.0_f32; d * d];
        for i in 0..d {
            identity[i * d + i] = 1.0;
        }
        assert_eq!(state.cov(), identity.as_slice(), "cov must reset to I");
        assert_eq!(state.sigma().to_bits(), params.initial_sigma.to_bits());
        assert_eq!(state.offspring_sigmas(), [0.0_f32; 0]);
        assert_eq!(state.generation(), 0);
        assert!(state.best_genome().is_none());
        assert_eq!(state.best_fitness().to_bits(), f32::NEG_INFINITY.to_bits());
    }

    #[test]
    fn warm_start_shifts_mean_and_resets_state() {
        let device = Device::flex();
        let strategy = CmsaEs::new();
        let params = CmsaEsConfig::with_pop_size(6, 6);
        let prev = cmsa_state_with_mean(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &device);
        let mut rng = StdRng::seed_from_u64(7);

        let ws0 = strategy.warm_start(&params, &prev, 0, &mut rng, &device);
        assert_eq!(ws0.mean(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_cmsa_reset_fields(&ws0, &params);

        let ws2 = strategy.warm_start(&params, &prev, 2, &mut rng, &device);
        assert_eq!(ws2.mean(), &[3.0, 4.0, 5.0, 6.0, 5.0, 6.0]);
        assert_cmsa_reset_fields(&ws2, &params);

        // shift > D / 2: cycles only the surviving suffix.
        let ws4 = strategy.warm_start(&params, &prev, 4, &mut rng, &device);
        assert_eq!(ws4.mean(), &[5.0, 6.0, 5.0, 6.0, 5.0, 6.0]);
        assert_cmsa_reset_fields(&ws4, &params);

        // Non-fallback path (0 <= shift < D, finite prev.mean()) draws nothing
        // from `rng` and never touches `params.bounds` (safe on unbounded Bounds).
        let mut unbounded_params = CmsaEsConfig::with_pop_size(6, 6);
        unbounded_params.bounds = Bounds::new(f32::NEG_INFINITY, f32::INFINITY);
        let mut rng_used = StdRng::seed_from_u64(0x5678);
        let mut rng_untouched = StdRng::seed_from_u64(0x5678);
        let ws_unbounded = strategy.warm_start(&unbounded_params, &prev, 2, &mut rng_used, &device);
        assert_eq!(ws_unbounded.mean(), &[3.0, 4.0, 5.0, 6.0, 5.0, 6.0]);
        assert!(ws_unbounded.mean().iter().all(|v| v.is_finite()));
        assert_cmsa_reset_fields(&ws_unbounded, &unbounded_params);
        assert_eq!(
            rand::Rng::next_u64(&mut rng_used),
            rand::Rng::next_u64(&mut rng_untouched),
            "non-fallback CmsaEs::warm_start must not consume from rng"
        );
    }

    #[test]
    fn warm_start_falls_back_to_init_on_full_shift_or_non_finite_mean() {
        let device = Device::flex();
        let strategy = CmsaEs::new();
        let params = CmsaEsConfig::with_pop_size(6, 4);
        let prev = cmsa_state_with_mean(vec![1.0, 2.0, 3.0, 4.0], &device);

        let mut rng_ws = StdRng::seed_from_u64(42);
        let mut rng_init = StdRng::seed_from_u64(42);
        let ws = strategy.warm_start(&params, &prev, 4, &mut rng_ws, &device);
        let fresh = strategy.init(&params, &mut rng_init, &device);
        assert_eq!(ws.mean(), fresh.mean());
        assert_cmsa_reset_fields(&ws, &params);

        let prev_nan = cmsa_state_with_mean(vec![1.0, f32::INFINITY, 3.0, 4.0], &device);
        let mut rng_ws = StdRng::seed_from_u64(99);
        let mut rng_init = StdRng::seed_from_u64(99);
        let ws_nan = strategy.warm_start(&params, &prev_nan, 1, &mut rng_ws, &device);
        let fresh = strategy.init(&params, &mut rng_init, &device);
        assert_eq!(ws_nan.mean(), fresh.mean());
        assert!(ws_nan.mean().iter().all(|v| v.is_finite()));
        assert_cmsa_reset_fields(&ws_nan, &params);
    }

    #[test]
    #[should_panic(expected = "CmsaEs::warm_start")]
    fn warm_start_panics_on_dimension_mismatch() {
        let device = Device::flex();
        let strategy = CmsaEs::new();
        let params = CmsaEsConfig::with_pop_size(6, 4);
        let prev = cmsa_state_with_mean(vec![1.0, 2.0], &device);
        let mut rng = StdRng::seed_from_u64(0);
        let _ = strategy.warm_start(&params, &prev, 1, &mut rng, &device);
    }

    #[test]
    fn warm_start_drives_through_evolutionary_loop_and_replays() {
        use crate::fitness::BatchFitnessFn;
        use crate::strategy::EvolutionaryLoop;
        use rlevo_core::objective::ObjectiveSense;

        struct Sphere;
        impl BatchFitnessFn<Tensor<2>> for Sphere {
            fn evaluate_batch(&mut self, population: &Tensor<2>, _device: &Device) -> Tensor<1> {
                population
                    .clone()
                    .powf_scalar(2.0)
                    .sum_dim(1)
                    .squeeze_dim::<1>(1)
            }
            fn sense(&self) -> ObjectiveSense {
                ObjectiveSense::Minimize
            }
        }

        let device = Device::flex();
        let strategy = CmsaEs::new();
        let params = CmsaEsConfig::with_pop_size(8, 4);
        let prev = cmsa_state_with_mean(vec![0.1, 0.2, 0.3, 0.4], &device);
        let mut rng = StdRng::seed_from_u64(19);
        let warm = strategy.warm_start(&params, &prev, 1, &mut rng, &device);

        let mut evo_loop = EvolutionaryLoop::new(strategy, params, Sphere, 55, device, 5)
            .expect("valid params")
            .with_initial_state(warm);

        evo_loop.reset();
        while !evo_loop.is_done() {
            evo_loop.step();
        }
        let first = evo_loop
            .latest_metrics()
            .expect("metrics")
            .best_fitness_ever();

        evo_loop.reset();
        while !evo_loop.is_done() {
            evo_loop.step();
        }
        let second = evo_loop
            .latest_metrics()
            .expect("metrics on replay")
            .best_fitness_ever();
        assert_eq!(first.to_bits(), second.to_bits());
        assert!(first.is_finite());
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 24, max_shrink_iters: 64, ..ProptestConfig::default() })]

        #[test]
        fn prop_cmsa_es_warm_start_preserves_invariants_and_drives_cleanly(
            d in 1usize..=8,
            shift in 0usize..=10,
            seed in any::<u64>(),
        ) {
            let device = Device::flex();
            let strategy = CmsaEs::new();
            let params = CmsaEsConfig::with_pop_size(6, d);
            let mut rng = StdRng::seed_from_u64(seed);
            // Advance `prev` through ask -> tell -> ask so generation, cov,
            // sigma, best tracking, and offspring_sigmas are all non-reset.
            let init_state = strategy.init(&params, &mut rng, &device);
            let (pop0, asked0) = strategy.ask(&params, &init_state, &mut rng, &device);
            let fit0 = Tensor::<1>::from_data(
                TensorData::new(vec![6.0_f32, 5.0, 4.0, 3.0, 2.0, 1.0], [6]),
                &device,
            );
            let (told0, _) = strategy.tell(&params, pop0, fit0, asked0, &mut rng);
            let (_, prev) = strategy.ask(&params, &told0, &mut rng, &device);
            prop_assert_eq!(prev.generation(), 1);
            prop_assert!(prev.best_genome().is_some());
            prop_assert_eq!(prev.offspring_sigmas().len(), 6);

            let warm = strategy.warm_start(&params, &prev, shift, &mut rng, &device);

            prop_assert_eq!(warm.mean().len(), d);
            prop_assert_eq!(warm.cov().len(), d * d);
            prop_assert!(warm.mean().iter().all(|v| v.is_finite()));
            prop_assert_eq!(warm.generation(), 0);
            prop_assert_eq!(warm.offspring_sigmas(), [0.0_f32; 0]);
            prop_assert!(warm.best_genome().is_none());
            prop_assert_eq!(warm.best_fitness().to_bits(), f32::NEG_INFINITY.to_bits());
            prop_assert_eq!(warm.sigma().to_bits(), params.initial_sigma.to_bits());
            if shift < d {
                prop_assert_eq!(&warm.mean()[..d - shift], &prev.mean()[shift..]);
                let tail_block = &prev.mean()[d - shift.min(d - shift)..];
                let expected_tail: Vec<f32> =
                    tail_block.iter().copied().cycle().take(shift).collect();
                prop_assert_eq!(&warm.mean()[d - shift..], expected_tail.as_slice());
            }
            for i in 0..d {
                for j in 0..d {
                    let expected = if i == j { 1.0_f32 } else { 0.0_f32 };
                    prop_assert_eq!(warm.cov()[i * d + j].to_bits(), expected.to_bits());
                }
            }
            prop_assert!(cholesky(warm.cov(), d).is_some());

            let (pop, asked) = strategy.ask(&params, &warm, &mut rng, &device);
            let fitness = Tensor::<1>::from_data(
                TensorData::new(vec![6.0_f32, 5.0, 4.0, 3.0, 2.0, 1.0], [6]),
                &device,
            );
            let (told, metrics) = strategy.tell(&params, pop, fitness, asked, &mut rng);
            prop_assert_eq!(told.generation(), 1);
            prop_assert_eq!(metrics.generation(), 1);
            prop_assert!(told.mean().iter().all(|v| v.is_finite()));
            prop_assert!(told.sigma().is_finite() && told.sigma() > 0.0);
        }
    }
}
