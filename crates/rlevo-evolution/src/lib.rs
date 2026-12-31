//! Tensor-native evolutionary algorithms for `rlevo`.
//!
//! This crate ships the classical EA families — Genetic Algorithm (GA),
//! Evolution Strategy (ES, with CMA-ES and CMSA-ES), Evolutionary
//! Programming (EP), Differential Evolution (DE), and Cartesian and Gene
//! Expression Programming (CGP, GEP) — alongside swarm metaheuristics,
//! estimation-of-distribution algorithms (EDAs), memetic algorithms,
//! neuroevolution and co-evolution, on top of the Burn tensor abstraction.
//! Every operator is composed from Burn tensor primitives, so a strategy
//! runs on whichever backend the caller selects.
//!
//! # Surface area
//!
//! - [`strategy`] — the central [`Strategy`] trait, the opt-in
//!   [`WarmStartStrategy`] capability for receding-horizon planning, and
//!   [`EvolutionaryLoop`], which holds a run's state and drives a strategy
//!   with `reset`, `step` and `is_done`.
//! - [`probe`] — how the evaluation harness drives a loop, through
//!   `rlevo-core::evaluation::GenerationProbe`, and how that is built from
//!   the three calls above.
//! - [`scene`] — 3-D [`Scene`](rlevo_core::render::Scene) builders for 2-D
//!   heightfield landscapes ([`LandscapeScene`]) and arbitrary-dimension
//!   tensor genome clouds ([`GenomeCloudScene`]) (ADR 0125).
//! - [`function_set`] — the shared [`FunctionSet`] opcode contract (and the
//!   default [`ArithmeticFunctionSet`]) used by both Cartesian GP and Gene
//!   Expression Programming.
//! - [`fitness`] — [`BatchFitnessFn`](fitness::BatchFitnessFn), and the
//!   [`FromLandscape`](fitness::FromLandscape) adapter for landscapes that
//!   carry their own `evaluate` method.
//! - [`rng`] — deterministic seed streams (splitmix64) for reproducibility.
//! - [`ops`] — selection, crossover, mutation, and replacement operators.
//! - [`local_search`] — host-side, gradient-free refinement
//!   ([`LocalSearch`] and the four reference
//!   searchers) for memetic algorithms.
//! - [`probability_model`] — the [`ProbabilityModel`] trait shared by the
//!   estimation-of-distribution (EDA) strategies.
//! - [`coevolution`] — competitive / cooperative co-evolution
//!   ([`CompetitiveCoEA`], [`CooperativeCoEA`]), the [`CoupledFitness`] trait,
//!   the [`HallOfFameFitness`] cycling mitigation, and
//!   [`CoEvolutionaryLoop`], which drives one as [`EvolutionaryLoop`] drives
//!   a strategy.
//! - [`algorithms`] — concrete strategies.

pub mod algorithms;
pub mod coevolution;
pub mod fitness;
pub mod function_set;
pub mod local_search;
pub mod module_eval_fn;
pub mod neuroevolution;
pub mod ops;
pub mod param_reshaper;
pub mod probability_model;
pub mod probe;
pub mod rng;
pub(crate) mod sampling;
pub mod scene;
pub mod strategy;

pub use algorithms::eda::{
    BayesianNetwork, BayesianNetworkParams, CompactGenetic, CompactGeneticParams, DependencyChain,
    DependencyChainParams, EdaParams, EdaState, EdaStrategy, UnivariateBernoulli,
    UnivariateBernoulliParams, UnivariateGaussian, UnivariateGaussianParams,
};
pub use algorithms::memetic::{CoveragePolicy, MemeticWrapper, WritebackPolicy};
pub use algorithms::neuroevolution::{
    ArchNasBuilder, ArchNasFitnessFn, ArchNasStrategy, BatchGraphFitness, NasBuilderConfig,
    NasGenome, NasParams, NasState, NeatParams, NeatState, NeatStrategy, VariantEvaluator,
};
pub use coevolution::{
    CoEAMetrics, CoEAState, CoEvolutionaryAlgorithm, CoEvolutionaryLoop, CompetitiveCoEA,
    CompetitiveCoEAParams, CooperativeCoEA, CooperativeCoEAParams, CooperativeState,
    CoupledFitness, HallOfFame, HallOfFameFitness, RepresentativePolicy,
};
pub use function_set::{ArithmeticFunctionSet, FunctionSet, Symbol};
pub use local_search::{HillClimbing, LocalSearch, NelderMead, RandomRestart, SimulatedAnnealing};
pub use module_eval_fn::ModuleEvalFn;
pub use neuroevolution::{
    ActivationFn, ConnectionGene, DensePaddedEvaluator, InnovationId, InnovationRegistry,
    InterpretedPhenotype, NodeGene, NodeId, NodeKind, NodeSplit, Species, SpeciesId,
    TopologyGenome, compatibility_distance,
};
pub use param_reshaper::ModuleReshaper;
pub use probability_model::ProbabilityModel;
pub use rlevo_core::evaluation::GenerationProbe;
pub use scene::{GenomeCloudScene, LandscapeScene};
pub use strategy::{EvolutionaryLoop, Strategy, StrategyMetrics, WarmStartStrategy};
