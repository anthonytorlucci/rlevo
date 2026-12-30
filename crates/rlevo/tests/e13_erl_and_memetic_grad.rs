//! Cross-crate integration tests for E13:
//!
//! 1. `MemeticWrapper<CmaEs, GradientLocalSearch<_>, CountingRosenbrock>` vs
//!    bare `CmaEs` on Rosenbrock: verifies shared-counter evaluation reduction
//!    (`$\ge 30\%$` integer gate + total oracle reduction), Lamarckian true-cost
//!    agreement (`Rosenbrock::evaluate < target`), and bit-identical Flex replay.
//! 2. `ErlLoop` (`CmaEs` + `Td3Agent`) and `RolloutFitness` over the consumer
//!    `PendulumPolicy` wrapper (`#[derive(Module)]` + `StatefulPolicy` via
//!    `Module::devices`): verifies lockstep `total_env_steps` accounting,
//!    deterministic held-out evaluation, and bit-identical Flex replay.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

// `#[derive(Module)]` expands to `burn::` paths; mirror the standalone consumer
// pattern so the test also exercises `rlevo::burn` derivation.
#[allow(redundant_imports)]
use rlevo::burn;
use rlevo::burn::module::{Module, ModuleMapper, Param};
use rlevo::burn::tensor::{Device, Tensor, TensorData};
use rlevo::core::bounds::Bounds;
use rlevo::core::fitness::Landscape;
use rlevo::core::objective::ObjectiveSense;
use rlevo::core::rand::rngs::StdRng;
use rlevo::core::rand::{RngExt, SeedableRng};
use rlevo::envs::classic::pendulum::{
    Pendulum, PendulumAction, PendulumConfig, PendulumObservation,
};
use rlevo::envs::landscapes::rosenbrock::Rosenbrock;
use rlevo::envs::wrappers::TimeLimit;
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig};
use rlevo::evo::algorithms::memetic::{
    CoveragePolicy, MemeticParams, MemeticWrapper, WritebackPolicy,
};
use rlevo::evo::fitness::BatchFitnessFn;
use rlevo::evo::param_reshaper::ModuleReshaper;
use rlevo::evo::strategy::EvolutionaryLoop;
use rlevo::hybrid::{
    ErlConfig, ErlLoop, GradientLocalSearch, GradientLocalSearchParams, RolloutFitness,
    StatefulPolicy,
};
use rlevo::prelude::{Environment, HostRow};
use rlevo::rl::algorithms::ddpg::ddpg_model::{
    DeterministicPolicy, MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig,
};
use rlevo::rl::algorithms::td3::td3_agent::Td3Agent;
use rlevo::rl::algorithms::td3::td3_config::Td3TrainingConfig;

// ── Part 1: Memetic CMA-ES + GradientLocalSearch on Rosenbrock ───────────────

const ROSEN_DIM: usize = 10;
const ROSEN_TARGET: f32 = 5.0;
const ROSEN_SEED: u64 = 3_012_804_256_194_664_230;
const ROSEN_MAX_GENS: usize = 500;

struct CountingRosenbrock {
    landscape: Rosenbrock,
    evals: Arc<AtomicUsize>,
}

impl CountingRosenbrock {
    fn new(dim: usize, evals: Arc<AtomicUsize>) -> Self {
        Self {
            landscape: Rosenbrock::new(dim).expect("dim >= 2"),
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
            .expect("population readable as f32");
        let mut costs = Vec::with_capacity(pop);
        for r in 0..pop {
            let row: Vec<f64> = flat[r * dim..(r + 1) * dim]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            // Rosenbrock f64 cost narrows to f32 once per candidate for Burn tensor storage.
            #[allow(clippy::cast_possible_truncation)]
            costs.push(self.landscape.evaluate(&row) as f32);
        }
        Tensor::<1>::from_data(TensorData::new(costs, [pop]), device)
    }

    fn sense(&self) -> ObjectiveSense {
        ObjectiveSense::Minimize
    }
}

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

fn rosen_cma_config() -> CmaEsConfig {
    let mut cfg = CmaEsConfig::default_for(ROSEN_DIM);
    cfg.bounds = Bounds::new(-2.0, 2.0);
    cfg.initial_sigma = 1.0;
    cfg
}

fn run_memetic_once(device: &Device) -> (usize, usize, f32, f32) {
    let evals = Arc::new(AtomicUsize::new(0));
    let grads = Arc::new(AtomicUsize::new(0));

    let local = GradientLocalSearchParams::default_for(Bounds::new(-30.0, 30.0))
        .with_max_iters(20)
        .with_learning_rate(0.005)
        .with_step_decay(0.5)
        .with_grad_clip(Some(100.0));
    let wrapper = MemeticWrapper::new(
        CmaEs::new(),
        GradientLocalSearch::new(
            make_rosenbrock_tensor(Arc::clone(&grads)),
            ObjectiveSense::Minimize,
            device.clone(),
        ),
        CountingRosenbrock::new(ROSEN_DIM, Arc::clone(&evals)),
    );
    let mut evo_loop = EvolutionaryLoop::new(
        wrapper,
        MemeticParams {
            inner: rosen_cma_config(),
            local,
            coverage: CoveragePolicy::TopK { k: 1 },
            writeback: WritebackPolicy::Lamarckian,
        },
        CountingRosenbrock::new(ROSEN_DIM, Arc::clone(&evals)),
        ROSEN_SEED,
        device.clone(),
        ROSEN_MAX_GENS,
    )
    .expect("valid memetic loop");
    evo_loop.reset();

    while !evo_loop.is_done() {
        evo_loop.step();
        let best = evo_loop
            .latest_metrics()
            .expect("metrics")
            .best_fitness_ever();
        if best.is_finite() && best < ROSEN_TARGET {
            let (genome, reported) = evo_loop.best().expect("best genome");
            let vals: Vec<f64> = genome
                .into_data()
                .try_into_vec::<f32>()
                .expect("f32")
                .into_iter()
                .map(f64::from)
                .collect();
            // Narrowing f64 landscape cost matches `CountingRosenbrock::evaluate_batch`.
            #[allow(clippy::cast_possible_truncation)]
            let actual = Rosenbrock::new(ROSEN_DIM).expect("dim").evaluate(&vals) as f32;
            return (
                evals.load(Ordering::Relaxed),
                grads.load(Ordering::Relaxed),
                reported,
                actual,
            );
        }
    }
    panic!("memetic CMA-ES did not cross target {ROSEN_TARGET} in {ROSEN_MAX_GENS} gens");
}

#[test]
fn memetic_grad_rosenbrock_beats_bare_cma_es_and_replays_deterministically() {
    let device = Device::flex();

    // Bare CMA-ES under identical config and seed.
    let bare_evals = Arc::new(AtomicUsize::new(0));
    let mut bare_loop = EvolutionaryLoop::new(
        CmaEs::new(),
        rosen_cma_config(),
        CountingRosenbrock::new(ROSEN_DIM, Arc::clone(&bare_evals)),
        ROSEN_SEED,
        device.clone(),
        ROSEN_MAX_GENS,
    )
    .expect("valid bare loop");
    bare_loop.reset();

    let mut bare_crossing = None;
    while !bare_loop.is_done() {
        bare_loop.step();
        let best = bare_loop
            .latest_metrics()
            .expect("metrics")
            .best_fitness_ever();
        if best.is_finite() && best < ROSEN_TARGET {
            let (genome, reported) = bare_loop.best().expect("best");
            let vals: Vec<f64> = genome
                .into_data()
                .try_into_vec::<f32>()
                .expect("f32")
                .into_iter()
                .map(f64::from)
                .collect();
            // Narrowing f64 landscape cost matches `CountingRosenbrock::evaluate_batch`.
            #[allow(clippy::cast_possible_truncation)]
            let actual = Rosenbrock::new(ROSEN_DIM).expect("dim").evaluate(&vals) as f32;
            bare_crossing = Some((bare_evals.load(Ordering::Relaxed), reported, actual));
            break;
        }
    }
    let (bare_count, bare_reported, bare_actual) =
        bare_crossing.expect("bare CMA-ES must cross target within max_gens");
    assert!(bare_actual < ROSEN_TARGET);
    assert!((bare_actual - bare_reported).abs() <= 1e-3);
    assert!(
        bare_count >= 1_000,
        "bare CMA-ES non-triviality tripwire: got {bare_count}"
    );

    let (mem_count_a, grad_a, mem_reported_a, mem_actual_a) = run_memetic_once(&device);
    let (mem_count_b, grad_b, mem_reported_b, mem_actual_b) = run_memetic_once(&device);

    assert!(mem_actual_a < ROSEN_TARGET);
    assert!(
        (mem_actual_a - mem_reported_a).abs() <= 1e-3,
        "Lamarckian true cost {mem_actual_a} must match reported {mem_reported_a}"
    );
    assert!(
        mem_count_a * 10 <= bare_count * 7,
        "memetic must achieve >=30% fitness-eval reduction: mem={mem_count_a}, bare={bare_count}"
    );
    assert!(
        mem_count_a + grad_a < bare_count,
        "memetic total oracle calls ({}) must beat bare ({bare_count})",
        mem_count_a + grad_a
    );

    // Bit-identical Flex replay.
    assert_eq!(mem_count_a, mem_count_b);
    assert_eq!(grad_a, grad_b);
    assert_eq!(mem_reported_a.to_bits(), mem_reported_b.to_bits());
    assert_eq!(mem_actual_a.to_bits(), mem_actual_b.to_bits());
}

// ── Part 2: ERL (CmaEs + Td3Agent) & PendulumPolicy RolloutFitness replay ────

struct SeededInit(StdRng);

impl ModuleMapper for SeededInit {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let shape = param.dims();
        let count: usize = shape.iter().product();
        let data: Vec<f32> = (0..count)
            .map(|_| self.0.random_range(-0.2_f32..0.2_f32))
            .collect();
        param.map(move |t| Tensor::from_data(TensorData::new(data, shape), &t.device()))
    }
}

#[derive(Module, Debug)]
struct PendulumPolicy {
    actor: MlpActor,
}

impl StatefulPolicy<PendulumObservation, PendulumAction> for PendulumPolicy {
    type Hidden = ();

    fn reset(&self) -> Self::Hidden {}

    fn act(&self, _hidden: &mut Self::Hidden, obs: &PendulumObservation) -> PendulumAction {
        let devices = Module::devices(&self.actor);
        let device = devices.first().expect("MlpActor device");
        let mut row = Vec::with_capacity(3);
        obs.write_host_row(&mut row);
        let x = Tensor::<2>::from_data(TensorData::new(row, [1, 3]), device);
        let raw = self
            .actor
            .forward(x)
            .into_data()
            .try_into_vec::<f32>()
            .expect("f32")[0];
        let clamped = if raw.is_finite() {
            raw.clamp(-2.0, 2.0)
        } else {
            0.0
        };
        PendulumAction::new(clamped).expect("clamped torque in bounds")
    }
}

fn seeded_pendulum(seed: u64) -> Pendulum {
    Pendulum::with_config(PendulumConfig {
        seed,
        ..PendulumConfig::default()
    })
    .expect("valid PendulumConfig")
}

fn make_compact_td3(
    seed: u64,
    device: &Device,
) -> Td3Agent<MlpActor, MlpCritic, PendulumObservation, PendulumAction, 2> {
    let mut init = SeededInit(StdRng::seed_from_u64(seed));
    let actor = MlpActorConfig {
        obs_dim: 3,
        hidden: vec![8],
        action_dim: 1,
        action_scale: 2.0,
    }
    .try_init(device)
    .expect("actor")
    .map(&mut init);
    let critic_1 = MlpCriticConfig {
        obs_dim: 3,
        action_dim: 1,
        hidden: vec![8],
    }
    .try_init(device)
    .expect("critic_1")
    .map(&mut init);
    let critic_2 = MlpCriticConfig {
        obs_dim: 3,
        action_dim: 1,
        hidden: vec![8],
    }
    .try_init(device)
    .expect("critic_2")
    .map(&mut init);
    let cfg = Td3TrainingConfig {
        replay_buffer_capacity: 512,
        batch_size: 8,
        learning_starts: 8,
        policy_frequency: 2,
        ..Td3TrainingConfig::default()
    };
    Td3Agent::new(actor, critic_1, critic_2, cfg, device.clone()).expect("valid td3")
}

fn eval_held_out(actor: &MlpActor) -> f64 {
    let policy = PendulumPolicy {
        actor: actor.clone(),
    };
    let mut env = TimeLimit::new(seeded_pendulum(99), 15);
    let mut snap = env.reset().expect("reset");
    StatefulPolicy::reset(&policy);
    let mut total = 0.0_f64;
    while !snap.status.is_done() {
        let act = StatefulPolicy::act(&policy, &mut (), &snap.observation);
        snap = env.step(act).expect("step");
        total += f64::from(snap.reward.value());
    }
    total
}

fn run_compact_erl_and_ea(seed: u64, device: &Device) -> (f64, u64, u64, f64) {
    let template = MlpActorConfig {
        obs_dim: 3,
        hidden: vec![8],
        action_dim: 1,
        action_scale: 2.0,
    }
    .try_init(device)
    .expect("actor");
    let genome_dim = ModuleReshaper::new(template.clone()).num_params();
    let mut cma_cfg = CmaEsConfig::with_pop_size(3, genome_dim);
    cma_cfg.bounds = Bounds::new(-0.3, 0.3);
    cma_cfg.initial_sigma = 0.2;

    let d_learner = device.clone();
    let mut erl = ErlLoop::new(
        CmaEs::new(),
        cma_cfg.clone(),
        move |s| make_compact_td3(s, &d_learner),
        seeded_pendulum,
        ErlConfig {
            eval_episodes: 1,
            max_steps_per_episode: 15,
            rl_episodes_per_gen: 1,
            rl_updates_per_gen: 4,
            sync_period: 1,
            elite_sync_tau: Some(0.1),
            parallel: true,
        },
        seed,
        device.clone(),
        2,
    )
    .expect("valid ErlLoop");
    erl.reset();
    for g in 1_u64..=2 {
        erl.step();
        let m = erl.latest_metrics().expect("erl metrics");
        // (3 EA + 1 RL + 1 sync) * 15 steps = 75 env steps per generation.
        assert_eq!(m.total_env_steps(), g * 75);
    }
    let m = erl.latest_metrics().expect("erl metrics");
    let erl_ret = eval_held_out(&erl.learner().expect("learner").inference_net());

    let ea_template = PendulumPolicy { actor: template };
    let reshaper = ModuleReshaper::new(ea_template);
    let fitness = RolloutFitness::new(reshaper.clone(), seeded_pendulum, seed, 1, 15);
    let mut ea_loop =
        EvolutionaryLoop::new(CmaEs::new(), cma_cfg, fitness, seed, device.clone(), 2)
            .expect("valid EA loop");
    ea_loop.reset();
    while !ea_loop.is_done() {
        ea_loop.step();
    }
    let (best_genome, _) = ea_loop.best().expect("ea best");
    let ea_policy = reshaper.unflatten(best_genome.reshape([genome_dim]));
    let ea_ret = eval_held_out(&ea_policy.actor);

    (erl_ret, m.total_env_steps(), m.total_rl_updates(), ea_ret)
}

#[test]
fn erl_pendulum_and_ea_policy_wrapper_replay_bit_identically() {
    let device = Device::flex();
    let (erl_a, steps_a, updates_a, ea_a) = run_compact_erl_and_ea(42, &device);
    let (erl_b, steps_b, updates_b, ea_b) = run_compact_erl_and_ea(42, &device);

    assert!(erl_a.is_finite());
    assert!(ea_a.is_finite());
    assert_eq!(steps_a, 150);
    assert_eq!(updates_a, 8);
    assert_eq!(steps_a, steps_b);
    assert_eq!(updates_a, updates_b);
    assert_eq!(
        erl_a.to_bits(),
        erl_b.to_bits(),
        "compact ERL held-out return must replay bit-identically on Flex"
    );
    assert_eq!(
        ea_a.to_bits(),
        ea_b.to_bits(),
        "compact PendulumPolicy RolloutFitness return must replay bit-identically on Flex"
    );
}
