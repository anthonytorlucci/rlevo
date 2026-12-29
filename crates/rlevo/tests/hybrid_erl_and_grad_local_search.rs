//! Cross-crate integration tests for Phase 2.4 hybrid orchestration:
//!
//! 1. [`ErlLoop`] driving `GeneticAlgorithm` + `Td3Agent` on `Pendulum` through
//!    `Evaluator::run_trials` (`GenerationTrial`), checking metric wire format
//!    (`ea/*`, `ea/fitness/*` fan, `erl/*`, `rl/*`) and deterministic replay.
//! 2. [`ErlLoop`] compatibility with `SacAgent` and `DdpgAgent` (including
//!    bidirectional `elite_sync_tau` EA -> RL Polyak sync).
//! 3. `MemeticWrapper<CmaEs, GradientLocalSearch<_>, _>` on Rosenbrock
//!    (`ObjectiveSense::Minimize`) driven through `EvolutionaryLoop` and
//!    `Evaluator::run_trials`.

use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor, TensorData};
use rlevo::core::bounds::Bounds;
use rlevo::core::objective::ObjectiveSense;
use rlevo::core::rand::rngs::StdRng;
use rlevo::core::rand::{RngExt, SeedableRng};
use rlevo::envs::classic::pendulum::{
    Pendulum, PendulumAction, PendulumConfig, PendulumObservation,
};
use rlevo::envs::landscapes::rosenbrock::Rosenbrock;
use rlevo::evo::algorithms::cma_es::{CmaEs, CmaEsConfig};
use rlevo::evo::algorithms::ga::{GaConfig, GeneticAlgorithm};
use rlevo::evo::algorithms::memetic::{
    CoveragePolicy, MemeticParams, MemeticWrapper, WritebackPolicy,
};
use rlevo::evo::fitness::FromLandscape;
use rlevo::evo::param_reshaper::ModuleReshaper;
use rlevo::evo::strategy::{EvolutionaryLoop, StrategyMetrics};
use rlevo::harness::evaluator::{Evaluator, EvaluatorConfig, GenerationTrial};
use rlevo::harness::sink::logging::LoggingSink;
use rlevo::hybrid::{
    ErlConfig, ErlLoop, ErlMetrics, GradientLocalSearch, GradientLocalSearchParams,
};
use rlevo::rl::algorithms::ddpg::ddpg_agent::DdpgAgent;
use rlevo::rl::algorithms::ddpg::ddpg_config::DdpgTrainingConfig;
use rlevo::rl::algorithms::ddpg::ddpg_model::{
    MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig,
};
use rlevo::rl::algorithms::sac::sac_agent::SacAgent;
use rlevo::rl::algorithms::sac::sac_config::SacTrainingConfig;
use rlevo::rl::algorithms::sac::sac_policy::{
    SquashedGaussianPolicyHead, SquashedGaussianPolicyHeadConfig,
};
use rlevo::rl::algorithms::td3::td3_agent::Td3Agent;
use rlevo::rl::algorithms::td3::td3_config::Td3TrainingConfig;

/// Deterministic host-RNG parameter initialiser so parallel test threads
/// never race on Burn Flex's process-wide `Device::seed` mutex.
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

fn seeded_pendulum(seed: u64) -> Pendulum {
    Pendulum::with_config(PendulumConfig {
        seed,
        ..PendulumConfig::default()
    })
    .expect("valid pendulum config")
}

fn mlp_actor_dim(device: &Device) -> usize {
    let actor = MlpActorConfig {
        obs_dim: 3,
        hidden: vec![8],
        action_dim: 1,
        action_scale: 2.0,
    }
    .try_init(device)
    .expect("valid actor config");
    ModuleReshaper::new(actor).num_params()
}

fn make_td3(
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
    .expect("critic 1")
    .map(&mut init);
    let critic_2 = MlpCriticConfig {
        obs_dim: 3,
        action_dim: 1,
        hidden: vec![8],
    }
    .try_init(device)
    .expect("critic 2")
    .map(&mut init);
    let cfg = Td3TrainingConfig {
        replay_buffer_capacity: 1024,
        batch_size: 16,
        learning_starts: 16,
        policy_frequency: 2,
        ..Td3TrainingConfig::default()
    };
    Td3Agent::new(actor, critic_1, critic_2, cfg, device.clone()).expect("valid td3")
}

fn make_ddpg(
    seed: u64,
    device: &Device,
) -> DdpgAgent<MlpActor, MlpCritic, PendulumObservation, PendulumAction, 2> {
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
    let critic = MlpCriticConfig {
        obs_dim: 3,
        action_dim: 1,
        hidden: vec![8],
    }
    .try_init(device)
    .expect("critic")
    .map(&mut init);
    let cfg = DdpgTrainingConfig {
        replay_buffer_capacity: 512,
        batch_size: 8,
        learning_starts: 8,
        policy_frequency: 1,
        ..DdpgTrainingConfig::default()
    };
    DdpgAgent::new(actor, critic, cfg, device.clone()).expect("valid ddpg")
}

fn make_sac(
    seed: u64,
    device: &Device,
) -> SacAgent<SquashedGaussianPolicyHead, MlpCritic, PendulumObservation, PendulumAction, 2> {
    let mut init = SeededInit(StdRng::seed_from_u64(seed));
    let actor = SquashedGaussianPolicyHeadConfig {
        obs_dim: 3,
        hidden: 8,
        action_dim: 1,
        log_std: Bounds::new(-5.0, 2.0),
        action_scale: 2.0,
        action_bias: 0.0,
    }
    .try_init(device)
    .expect("sac actor")
    .map(&mut init);
    let critic_1 = MlpCriticConfig {
        obs_dim: 3,
        action_dim: 1,
        hidden: vec![8],
    }
    .try_init(device)
    .expect("critic 1")
    .map(&mut init);
    let critic_2 = MlpCriticConfig {
        obs_dim: 3,
        action_dim: 1,
        hidden: vec![8],
    }
    .try_init(device)
    .expect("critic 2")
    .map(&mut init);
    let cfg = SacTrainingConfig {
        replay_buffer_capacity: 512,
        batch_size: 8,
        learning_starts: 8,
        policy_frequency: 1,
        autotune: false,
        ..SacTrainingConfig::default()
    };
    SacAgent::new(actor, critic_1, critic_2, cfg, device.clone()).expect("valid sac")
}

#[test]
fn erl_td3_ga_on_pendulum_through_evaluator() {
    let device = Device::flex();
    let genome_dim = mlp_actor_dim(&device);
    let max_gens = 3;

    let run_once = || {
        let cfg = EvaluatorConfig {
            num_episodes: 1,
            train_steps: 0,
            num_trials_per_env: 2,
            max_generations: max_gens,
            base_seed: 29,
            num_threads: Some(1),
            ..EvaluatorConfig::default()
        };
        let evaluator = Evaluator::new(cfg);
        let mut sink = LoggingSink::new();
        evaluator.run_trials(
            "erl_pendulum_td3",
            &["pendulum".into()],
            |_key, env_seed, _agent_seed| {
                let d = Device::flex();
                let d_learner = d.clone();
                let ga_cfg = GaConfig::default_for(4, genome_dim);
                let erl_cfg = ErlConfig {
                    eval_episodes: 1,
                    max_steps_per_episode: 15,
                    rl_episodes_per_gen: 1,
                    rl_updates_per_gen: 4,
                    sync_period: 1,
                    elite_sync_tau: None,
                    parallel: true,
                };
                GenerationTrial {
                    probe: ErlLoop::new(
                        GeneticAlgorithm::new(),
                        ga_cfg,
                        move |s| make_td3(s, &d_learner),
                        seeded_pendulum,
                        erl_cfg,
                        env_seed,
                        d,
                        max_gens,
                    )
                    .expect("valid erl loop"),
                }
            },
            &mut sink,
        )
    };

    let report_a = run_once();
    let report_b = run_once();
    assert_eq!(report_a.trials.len(), 2);
    assert_eq!(report_b.trials.len(), 2);

    for (ta, tb) in report_a.trials.iter().zip(report_b.trials.iter()) {
        let best_a = ta.scalars[StrategyMetrics::BEST_FITNESS_EVER];
        let best_b = tb.scalars[StrategyMetrics::BEST_FITNESS_EVER];
        assert!(best_a.is_finite());
        assert_eq!(
            best_a.to_bits(),
            best_b.to_bits(),
            "two seeded ERL runs must replay bit-identically on Flex"
        );
        // Verify five-number fan + ERL counters are present in the trial summary.
        for fan_key in [
            StrategyMetrics::FITNESS_WHISKER_LO,
            StrategyMetrics::FITNESS_Q25,
            StrategyMetrics::FITNESS_MEDIAN,
            StrategyMetrics::FITNESS_Q75,
            StrategyMetrics::FITNESS_WHISKER_HI,
            ErlMetrics::RL_RETURN,
        ] {
            assert!(
                ta.scalars.contains_key(fan_key),
                "missing scalar {fan_key} in {:?}",
                ta.scalars.keys().collect::<Vec<_>>()
            );
        }
        assert_eq!(ta.counters[ErlMetrics::RL_TO_EA_SYNCS], max_gens as u64);
        assert_eq!(ta.counters[ErlMetrics::EA_TO_RL_SYNCS], 0);
        assert!(ta.counters[ErlMetrics::RL_UPDATES] > 0);
        assert!(ta.counters[ErlMetrics::ENV_STEPS] > 0);
    }
}

#[test]
fn erl_sac_and_ddpg_smoke_with_bidirectional_sync() {
    let device = Device::flex();

    // DDPG with bidirectional Polyak sync (tau = 0.5).
    {
        let dim = mlp_actor_dim(&device);
        let d = device.clone();
        let mut erl = ErlLoop::new(
            GeneticAlgorithm::new(),
            GaConfig::default_for(4, dim),
            move |s| make_ddpg(s, &d),
            seeded_pendulum,
            ErlConfig {
                eval_episodes: 1,
                max_steps_per_episode: 10,
                rl_episodes_per_gen: 1,
                rl_updates_per_gen: 2,
                sync_period: 1,
                elite_sync_tau: Some(0.5),
                parallel: false,
            },
            101,
            device.clone(),
            2,
        )
        .expect("valid ddpg erl");
        erl.reset();
        while !erl.is_done() {
            erl.step();
        }
        let m = erl.latest_metrics().expect("ddpg metrics");
        assert!(m.best_fitness_ever().is_finite());
        assert_eq!(m.rl_to_ea_syncs(), 2);
        assert_eq!(m.ea_to_rl_syncs(), 2);
        assert!(m.total_rl_updates() > 0);
    }

    // SAC with bidirectional Polyak sync (tau = 0.25).
    {
        let sac_actor = SquashedGaussianPolicyHeadConfig {
            obs_dim: 3,
            hidden: 8,
            action_dim: 1,
            log_std: Bounds::new(-5.0, 2.0),
            action_scale: 2.0,
            action_bias: 0.0,
        }
        .try_init(&device)
        .expect("sac actor");
        let sac_dim = ModuleReshaper::new(sac_actor).num_params();
        let d = device.clone();
        let mut erl = ErlLoop::new(
            GeneticAlgorithm::new(),
            GaConfig::default_for(4, sac_dim),
            move |s| make_sac(s, &d),
            seeded_pendulum,
            ErlConfig {
                eval_episodes: 1,
                max_steps_per_episode: 10,
                rl_episodes_per_gen: 1,
                rl_updates_per_gen: 2,
                sync_period: 1,
                elite_sync_tau: Some(0.25),
                parallel: true,
            },
            202,
            device,
            2,
        )
        .expect("valid sac erl");
        erl.reset();
        while !erl.is_done() {
            erl.step();
        }
        let m = erl.latest_metrics().expect("sac metrics");
        assert!(m.best_fitness_ever().is_finite());
        assert_eq!(m.rl_to_ea_syncs(), 2);
        assert_eq!(m.ea_to_rl_syncs(), 2);
        assert!(m.total_rl_updates() > 0);
    }
}

fn rosenbrock_tensor(x: Tensor<1>) -> Tensor<1> {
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

#[test]
fn memetic_cma_es_gradient_local_search_rosenbrock() {
    const DIM: usize = 2;
    const MAX_GENS: usize = 25;

    let bounds = Bounds::new(-3.0, 3.0);
    let evaluator = Evaluator::new(EvaluatorConfig {
        num_episodes: 1,
        train_steps: 0,
        num_trials_per_env: 2,
        max_generations: MAX_GENS,
        base_seed: 41,
        num_threads: Some(1),
        ..EvaluatorConfig::default()
    });
    let mut sink = LoggingSink::new();
    let report = evaluator.run_trials(
        "memetic_grad_rosenbrock",
        &["rosenbrock_d2".into()],
        |_key, env_seed, _agent_seed| {
            let device = Device::flex();
            let mut cma_cfg = CmaEsConfig::default_for(DIM);
            cma_cfg.bounds = bounds;
            cma_cfg.initial_sigma = 0.8;

            let ls_params = GradientLocalSearchParams::default_for(bounds)
                .with_max_iters(20)
                .with_learning_rate(0.02)
                .with_step_decay(0.5)
                .with_grad_clip(Some(10.0));
            let memetic_params = MemeticParams {
                inner: cma_cfg,
                local: ls_params,
                coverage: CoveragePolicy::TopK { k: 1 },
                writeback: WritebackPolicy::Lamarckian,
            };
            let wrapper = MemeticWrapper::new(
                CmaEs::new(),
                GradientLocalSearch::new(
                    rosenbrock_tensor,
                    ObjectiveSense::Minimize,
                    device.clone(),
                ),
                FromLandscape::with_sense(
                    Rosenbrock::new(DIM).expect("dim >= 2"),
                    ObjectiveSense::Minimize,
                ),
            );
            let evo_loop = EvolutionaryLoop::new(
                wrapper,
                memetic_params,
                FromLandscape::with_sense(
                    Rosenbrock::new(DIM).expect("dim >= 2"),
                    ObjectiveSense::Minimize,
                ),
                env_seed,
                device,
                MAX_GENS,
            )
            .expect("valid memetic loop");
            GenerationTrial { probe: evo_loop }
        },
        &mut sink,
    );

    assert_eq!(report.trials.len(), 2);
    for trial in &report.trials {
        let best_cost = trial.scalars[StrategyMetrics::BEST_FITNESS_EVER];
        assert!(best_cost.is_finite());
        assert!(
            best_cost < 0.25,
            "Memetic CMA-ES + GradientLocalSearch should solve 2D Rosenbrock cleanly, got {best_cost}"
        );
    }
}
