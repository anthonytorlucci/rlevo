//! Gradient-assisted memetic optimization on the 10-dimensional Rosenbrock
//! banana valley: bare `CmaEs` vs `MemeticWrapper<CmaEs, GradientLocalSearch, _>`.
//!
//! Compares evaluations-to-target across five deterministic seeds under an
//! identical `CmaEsConfig` (`CmaEsConfig::default_for(10)`) and identical seeds.
//! Fitness evaluations are counted honestly via one shared `Arc<AtomicUsize>`
//! passed to both `EvolutionaryLoop`'s and `MemeticWrapper`'s
//! `CountingRosenbrock` instances, so every `[1, D]` `BudgetedEval` probe
//! performed by `GradientLocalSearch` is charged to the same budget as full
//! population scorings. Reverse-mode autodiff calls inside `rosenbrock_tensor`
//! are tracked separately (`grad_evals`) and reported alongside
//! `total_oracle_calls = memetic_evals + grad_evals`.
//!
//! # Running
//!
//! ```text
//! cargo run --release -p rlevo --example memetic_grad_rosenbrock
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rlevo::burn::tensor::{Device, Tensor, TensorData};
use rlevo::core::bounds::Bounds;
use rlevo::core::fitness::Landscape;
use rlevo::core::objective::ObjectiveSense;
use rlevo::core::util::seed::SeedStream;
use rlevo::envs::landscapes::rosenbrock::Rosenbrock;
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig};
use rlevo::evo::algorithms::memetic::{
    CoveragePolicy, MemeticParams, MemeticWrapper, WritebackPolicy,
};
use rlevo::evo::fitness::BatchFitnessFn;
use rlevo::evo::strategy::{EvolutionaryLoop, StrategyMetrics};
use rlevo::hybrid::{GradientLocalSearch, GradientLocalSearchParams};

/// Problem dimension (`$D = 10$` Rosenbrock banana valley).
const DIM: usize = 10;
/// Number of independent deterministic seeds compared.
const NUM_SEEDS: usize = 5;
/// Top-level seed fanning out to per-trial seeds.
const BASE_SEED: u64 = 2026;
/// Shared Rosenbrock target cost (global minimum is `0.0` at `(1, ..., 1)`).
const TARGET: f32 = 5.0;
/// Generation budget cap per run.
const MAX_GENS: usize = 2_000;
/// Non-triviality floor on bare CMA-ES evaluations so a trivial regression
/// cannot artificially inflate the reduction ratio.
const BARE_EVAL_FLOOR: usize = 1_000;

/// Initial mean sampling bounds shared by bare CMA-ES and memetic CMA-ES
/// (matching De Jong's classic `[-2, 2]^D` initialization box).
const INIT_BOUNDS: Bounds = Bounds::new(-2.0, 2.0);
/// Wide safety-rail bounds for `GradientLocalSearch` (Rosenbrock's canonical
/// domain `[-30, 30]`), avoiding any tight domain hint unavailable to
/// unbounded `CmaEs::ask`.
const SEARCH_BOUNDS: Bounds = Bounds::new(-30.0, 30.0);

/// Local-search hyperparameters calibrated on Flex CPU.
const LOCAL_MAX_ITERS: usize = 20;
const LOCAL_LR: f32 = 0.005;
const LOCAL_STEP_DECAY: f32 = 0.5;
const LOCAL_GRAD_CLIP: f32 = 100.0;

/// Row-counting Rosenbrock fitness (`ObjectiveSense::Minimize`, never
/// hand-negated). Every `evaluate_batch` increments `evals` by the batch size,
/// capturing both population evaluations and `MemeticWrapper`'s `[1, D]`
/// local-search probes when both instances share one `Arc<AtomicUsize>`.
struct CountingRosenbrock {
    landscape: Rosenbrock,
    evals: Arc<AtomicUsize>,
}

impl CountingRosenbrock {
    fn new(dim: usize, evals: Arc<AtomicUsize>) -> Self {
        Self {
            landscape: Rosenbrock::new(dim).expect("Rosenbrock requires dim >= 2"),
            evals,
        }
    }
}

impl BatchFitnessFn<Tensor<2>> for CountingRosenbrock {
    fn evaluate_batch(&mut self, population: &Tensor<2>, device: &Device) -> Tensor<1> {
        let [pop, dim] = population.dims();
        self.evals.fetch_add(pop, Ordering::Relaxed);
        let flat = population
            .clone()
            .into_data()
            .try_into_vec::<f32>()
            .expect("CMA-ES population tensor must be readable as f32");
        let mut costs = Vec::with_capacity(pop);
        for row_idx in 0..pop {
            let start = row_idx * dim;
            let row: Vec<f64> = flat[start..start + dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            // Rosenbrock f64 evaluation narrows to f32 once per candidate for Burn tensor storage.
            #[allow(clippy::cast_possible_truncation)]
            costs.push(self.landscape.evaluate(&row) as f32);
        }
        Tensor::<1>::from_data(TensorData::new(costs, [pop]), device)
    }

    fn sense(&self) -> ObjectiveSense {
        ObjectiveSense::Minimize
    }
}

/// Differentiable Rosenbrock objective in Burn tensor operations, returning a
/// scalar `Tensor<1>` of shape `[1]` and counting every autodiff pass.
fn make_rosenbrock_tensor(grad_evals: Arc<AtomicUsize>) -> impl Fn(Tensor<1>) -> Tensor<1> {
    move |x: Tensor<1>| {
        grad_evals.fetch_add(1, Ordering::Relaxed);
        let d = x.dims()[0];
        // Burn's `Tensor::<1>::slice` accepts a 1-element array of ranges.
        #[allow(clippy::single_range_in_vec_init)]
        let x0 = x.clone().slice([0..d - 1]);
        // Burn's `Tensor::<1>::slice` accepts a 1-element array of ranges.
        #[allow(clippy::single_range_in_vec_init)]
        let x1 = x.slice([1..d]);
        let diff = x1 - x0.clone().mul(x0.clone());
        let term1 = diff.clone().mul(diff).mul_scalar(100.0);
        let one_minus = x0.neg().add_scalar(1.0);
        let term2 = one_minus.clone().mul(one_minus);
        (term1 + term2).sum()
    }
}

/// Evaluates a reported best genome directly on `Rosenbrock` without
/// incrementing any evaluation counter (anti-sign-flip / Lamarckian check).
fn true_rosenbrock_cost(genome: Tensor<2>) -> Result<f32, String> {
    let values = genome
        .into_data()
        .try_into_vec::<f32>()
        .map_err(|e| format!("failed to read best genome: {e:?}"))?;
    if values.len() != DIM {
        return Err(format!(
            "best genome length mismatch: expected {DIM}, got {}",
            values.len()
        ));
    }
    let row: Vec<f64> = values.into_iter().map(f64::from).collect();
    let landscape = Rosenbrock::new(DIM).map_err(|e| format!("invalid Rosenbrock dim: {e}"))?;
    // Narrowing f64 landscape cost to f32 matches `CountingRosenbrock::evaluate_batch`.
    #[allow(clippy::cast_possible_truncation)]
    Ok(landscape.evaluate(&row) as f32)
}

struct CrossingResult {
    fitness_evals: usize,
    grad_evals: usize,
    reported_cost: f32,
    actual_cost: f32,
}

fn shared_cma_config() -> CmaEsConfig {
    let mut cfg = CmaEsConfig::default_for(DIM);
    cfg.bounds = INIT_BOUNDS;
    cfg.initial_sigma = 1.0;
    cfg
}

fn run_bare_cma_es(seed: u64, device: &Device) -> Result<CrossingResult, String> {
    let evals = Arc::new(AtomicUsize::new(0));
    let fitness = CountingRosenbrock::new(DIM, Arc::clone(&evals));
    let mut evo_loop = EvolutionaryLoop::new(
        CmaEs::new(),
        shared_cma_config(),
        fitness,
        seed,
        device.clone(),
        MAX_GENS,
    )
    .map_err(|e| format!("invalid CMA-ES config: {e}"))?;
    evo_loop.reset();

    while !evo_loop.is_done() {
        evo_loop.step();
        let metrics = evo_loop
            .latest_metrics()
            .ok_or_else(|| "bare CMA-ES produced no metrics after step".to_string())?;
        let best = metrics.best_fitness_ever();
        if best.is_finite() && best < TARGET {
            let fitness_evals = evals.load(Ordering::Relaxed);
            let (genome, reported_cost) = evo_loop
                .best()
                .ok_or_else(|| "bare CMA-ES had no best genome at crossing".to_string())?;
            let actual_cost = true_rosenbrock_cost(genome)?;
            return Ok(CrossingResult {
                fitness_evals,
                grad_evals: 0,
                reported_cost,
                actual_cost,
            });
        }
    }

    let final_best = evo_loop
        .latest_metrics()
        .map_or(f32::NAN, StrategyMetrics::best_fitness_ever);
    Err(format!(
        "bare CMA-ES (seed={seed}) did not reach target {TARGET} in {MAX_GENS} gens \
         (final best={final_best:.4})"
    ))
}

fn run_memetic_cma_es(seed: u64, device: &Device) -> Result<CrossingResult, String> {
    let evals = Arc::new(AtomicUsize::new(0));
    let grad_evals = Arc::new(AtomicUsize::new(0));

    let loop_fitness = CountingRosenbrock::new(DIM, Arc::clone(&evals));
    let wrapper_fitness = CountingRosenbrock::new(DIM, Arc::clone(&evals));

    let local_params = GradientLocalSearchParams::default_for(SEARCH_BOUNDS)
        .with_max_iters(LOCAL_MAX_ITERS)
        .with_learning_rate(LOCAL_LR)
        .with_step_decay(LOCAL_STEP_DECAY)
        .with_grad_clip(Some(LOCAL_GRAD_CLIP));
    let memetic_params = MemeticParams {
        inner: shared_cma_config(),
        local: local_params,
        coverage: CoveragePolicy::TopK { k: 1 },
        writeback: WritebackPolicy::Lamarckian,
    };
    let wrapper = MemeticWrapper::new(
        CmaEs::new(),
        GradientLocalSearch::new(
            make_rosenbrock_tensor(Arc::clone(&grad_evals)),
            ObjectiveSense::Minimize,
            device.clone(),
        ),
        wrapper_fitness,
    );

    let mut evo_loop = EvolutionaryLoop::new(
        wrapper,
        memetic_params,
        loop_fitness,
        seed,
        device.clone(),
        MAX_GENS,
    )
    .map_err(|e| format!("invalid memetic CMA-ES config: {e}"))?;
    evo_loop.reset();

    while !evo_loop.is_done() {
        evo_loop.step();
        let metrics = evo_loop
            .latest_metrics()
            .ok_or_else(|| "memetic CMA-ES produced no metrics after step".to_string())?;
        let best = metrics.best_fitness_ever();
        if best.is_finite() && best < TARGET {
            let fitness_evals = evals.load(Ordering::Relaxed);
            let grads = grad_evals.load(Ordering::Relaxed);
            let (genome, reported_cost) = evo_loop
                .best()
                .ok_or_else(|| "memetic CMA-ES had no best genome at crossing".to_string())?;
            let actual_cost = true_rosenbrock_cost(genome)?;
            return Ok(CrossingResult {
                fitness_evals,
                grad_evals: grads,
                reported_cost,
                actual_cost,
            });
        }
    }

    let final_best = evo_loop
        .latest_metrics()
        .map_or(f32::NAN, StrategyMetrics::best_fitness_ever);
    Err(format!(
        "memetic CMA-ES (seed={seed}) did not reach target {TARGET} in {MAX_GENS} gens \
         (final best={final_best:.4})"
    ))
}

fn verify_crossing(label: &str, seed: u64, res: &CrossingResult) -> Result<(), String> {
    if !res.actual_cost.is_finite() || res.actual_cost >= TARGET {
        return Err(format!(
            "{label} (seed={seed}) reported {:.4} < {TARGET}, but true Rosenbrock cost is {:.4}",
            res.reported_cost, res.actual_cost
        ));
    }
    if !res.reported_cost.is_finite() || (res.actual_cost - res.reported_cost).abs() > 1e-3 {
        return Err(format!(
            "{label} (seed={seed}) true cost {:.4} disagrees with reported {:.4}",
            res.actual_cost, res.reported_cost
        ));
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let device = Device::flex();
    let seeds = SeedStream::new(BASE_SEED);
    let started = Instant::now();

    println!(
        "Rosenbrock-D{DIM} (target < {TARGET}, Writeback=Lamarckian, Coverage=TopK(1)) — \
         bare CMA-ES vs MemeticWrapper<CmaEs, GradientLocalSearch>"
    );
    println!();
    println!(
        "| seed | bare_evals | memetic_evals | grad_evals | total_oracle_calls | reduction_pct |"
    );
    println!("|---:|---:|---:|---:|---:|---:|");

    let mut sum_bare: usize = 0;
    let mut sum_mem: usize = 0;
    let mut sum_oracle: usize = 0;
    let mut min_bare: usize = usize::MAX;
    let mut memetic_wins: usize = 0;
    let mut sum_reduction_pct = 0.0_f64;

    for idx in 0..NUM_SEEDS {
        let seed = seeds.trial_seed(0, idx);
        let bare = run_bare_cma_es(seed, &device)?;
        let mem = run_memetic_cma_es(seed, &device)?;
        verify_crossing("bare CMA-ES", seed, &bare)?;
        verify_crossing("memetic CMA-ES", seed, &mem)?;

        let total_oracle = mem.fitness_evals + mem.grad_evals;
        // Evaluation counts are well within f64 exact integer precision.
        #[allow(clippy::cast_precision_loss)]
        let reduction_pct = 100.0 * (1.0 - mem.fitness_evals as f64 / bare.fitness_evals as f64);

        if mem.fitness_evals * 10 <= bare.fitness_evals * 7 {
            memetic_wins += 1;
        }
        sum_bare += bare.fitness_evals;
        sum_mem += mem.fitness_evals;
        sum_oracle += total_oracle;
        min_bare = min_bare.min(bare.fitness_evals);
        sum_reduction_pct += reduction_pct;

        println!(
            "| {} | {} | {} | {} | {} | {:.1}% |",
            seed,
            bare.fitness_evals,
            mem.fitness_evals,
            mem.grad_evals,
            total_oracle,
            reduction_pct
        );
    }

    // NUM_SEEDS = 5 fits exactly in f64 mantissa.
    #[allow(clippy::cast_precision_loss)]
    let mean_reduction_pct = sum_reduction_pct / NUM_SEEDS as f64;
    let elapsed = started.elapsed().as_secs_f64();

    println!();
    println!(
        "Totals: bare_evals={sum_bare}, memetic_evals={sum_mem}, \
         total_oracle_calls={sum_oracle}, elapsed={elapsed:.2}s on Flex CPU"
    );

    if min_bare < BARE_EVAL_FLOOR {
        return Err(format!(
            "min bare_evals ({min_bare}) fell below non-triviality tripwire ({BARE_EVAL_FLOOR})"
        ));
    }
    if memetic_wins < NUM_SEEDS {
        return Err(format!(
            "expected memetic >=30% reduction on all {NUM_SEEDS} seeds, got {memetic_wins}/{NUM_SEEDS}"
        ));
    }
    if sum_mem * 10 > sum_bare * 7 {
        return Err(format!(
            "5-seed aggregate failed >=30% gate: memetic={sum_mem}, bare={sum_bare}"
        ));
    }
    if sum_oracle >= sum_bare {
        return Err(format!(
            "5-seed total_oracle_calls ({sum_oracle}) did not beat bare_evals ({sum_bare})"
        ));
    }

    println!(
        "RESULT memetic_grad_rosenbrock dim={DIM} seeds={NUM_SEEDS} \
         memetic_wins={memetic_wins}/{NUM_SEEDS} mean_reduction_pct={mean_reduction_pct:.1} \
         target={TARGET}"
    );
    Ok(())
}
