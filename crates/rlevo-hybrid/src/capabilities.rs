//! Off-policy learner and actor-parameter capability traits for hybrid drivers.
//!
//! [`rlevo_core::agent::Agent`] is the one seam every episodic driver steps an
//! agent through (ADR 0095). Hybrid drivers such as
//! [`ErlLoop`](crate::policy_optimization::ErlLoop) need two additional
//! capabilities that do not belong on every `Agent`:
//!
//! - [`OffPolicyLearner`] — pushing externally collected transitions into an
//!   agent's replay buffer without immediately running a gradient step, and
//!   triggering off-policy gradient updates on demand. Implemented for all six
//!   off-policy RL agents (`DdpgAgent`, `Td3Agent`, `SacAgent`, `DqnAgent`,
//!   `C51Agent`, `QrDqnAgent`), preserving each agent's own `LearnOutcome` via
//!   the associated `Outcome` type (ADR 0120).
//! - [`ActorParams`] — snapshotting, evaluating, and replacing a continuous
//!   actor-critic agent's actor network so an evolutionary population and a
//!   gradient learner can exchange flat policy parameters through
//!   [`ModuleReshaper`](rlevo_evolution::param_reshaper::ModuleReshaper).
//!   Implemented for `DdpgAgent`, `Td3Agent`, and `SacAgent`.

use burn::module::Module;

use rlevo_core::action::{BoundedAction, DiscreteAction};
use rlevo_core::agent::Transition;
use rlevo_core::base::HostRow;
use rlevo_core::rand::Rng;
use rlevo_reinforcement_learning::algorithms::c51::c51_agent::{
    C51Agent, LearnOutcome as C51Outcome,
};
use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_agent::{
    DdpgAgent, LearnOutcome as DdpgOutcome,
};
use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_model::{
    ContinuousQ, DeterministicPolicy,
};
use rlevo_reinforcement_learning::algorithms::dqn::dqn_agent::{
    DqnAgent, LearnOutcome as DqnOutcome,
};
use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::DqnModel;
use rlevo_reinforcement_learning::algorithms::qrdqn::qrdqn_agent::{
    LearnOutcome as QrDqnOutcome, QrDqnAgent,
};
use rlevo_reinforcement_learning::algorithms::sac::sac_agent::{
    LearnOutcome as SacOutcome, SacAgent,
};
use rlevo_reinforcement_learning::algorithms::sac::sac_model::SquashedGaussianPolicy;
use rlevo_reinforcement_learning::algorithms::td3::td3_agent::{
    LearnOutcome as Td3Outcome, Td3Agent,
};
use rlevo_reinforcement_learning::target::PolyakError;

/// Capability of an off-policy RL agent whose replay ingestion and gradient
/// updates can be scheduled independently by a hybrid driver.
///
/// Unlike [`Agent::on_transition`](rlevo_core::agent::Agent::on_transition),
/// which couples storing a transition with learning on every step, this trait
/// splits ingestion ([`push_transition`](Self::push_transition)) from learning
/// ([`learn`](Self::learn)). A driver such as
/// [`ErlLoop`](crate::policy_optimization::ErlLoop) harvests transitions from
/// an evolutionary population's rollouts, pushes them into the shared replay
/// buffer, and then schedules a configurable number of gradient updates.
///
/// Each implementor keeps its own typed [`Outcome`](Self::Outcome) (e.g.
/// DDPG/TD3/SAC/DQN/C51/QR-DQN `LearnOutcome`) rather than erasing them behind
/// a lowest-common-denominator struct (ADR 0120).
///
/// # Invariants
///
/// - [`push_transition`](Self::push_transition) ingests the transition without
///   running a gradient update.
/// - Callers driving an implementor that also implements
///   [`Agent`](rlevo_core::agent::Agent) must invoke
///   [`Agent::on_episode_end`](rlevo_core::agent::Agent::on_episode_end) at
///   every episode boundary (especially cap-cut episodes whose final
///   [`Transition`] carries [`EpisodeStatus::Running`](rlevo_core::environment::EpisodeStatus::Running))
///   so `$n$`-step return accumulators flush partial tails instead of stitching
///   unrelated episodes.
/// - [`learn`](Self::learn) draws all stochasticity from the caller-supplied
///   `rng` and returns `Ok(None)` while replay warm-up gates are unmet.
///
/// # Examples
///
/// ```rust,no_run
/// use rlevo_core::agent::Transition;
/// use rlevo_core::rand::Rng;
/// use rlevo_hybrid::OffPolicyLearner;
///
/// fn ingest_and_train<O, A, L: OffPolicyLearner<O, A>>(
///     learner: &mut L,
///     transitions: impl IntoIterator<Item = Transition<O, A>>,
///     updates: usize,
///     rng: &mut dyn Rng,
/// ) {
///     for t in transitions {
///         learner.push_transition(t);
///     }
///     for _ in 0..updates {
///         let _ = learner.learn(rng).expect("matching target topology");
///     }
/// }
/// ```
pub trait OffPolicyLearner<O, A> {
    /// Per-update diagnostic outcome returned when a gradient step runs.
    type Outcome;

    /// Ingests an owned transition into the learner's replay buffer without
    /// triggering a gradient update.
    ///
    /// Taking ownership of `Transition<O, A>` lets hybrid drivers move
    /// transitions harvested during rollouts straight into replay without
    /// cloning observations. Drivers pushing transitions across multiple
    /// episodes must call
    /// [`Agent::on_episode_end`](rlevo_core::agent::Agent::on_episode_end)
    /// between episodes (passing
    /// [`EpisodeStatus::Truncated`](rlevo_core::environment::EpisodeStatus::Truncated)
    /// on cap-cut episodes whose last transition kept
    /// [`EpisodeStatus::Running`](rlevo_core::environment::EpisodeStatus::Running))
    /// so `$n$`-step learners flush their pending tail cleanly.
    fn push_transition(&mut self, transition: Transition<O, A>);

    /// Runs one off-policy gradient update using `rng` for minibatch sampling
    /// and any target-smoothing noise.
    ///
    /// Returns `Ok(None)` when the learner is not yet ready to learn (e.g.
    /// replay warm-up / `learning_starts` not reached), or `Ok(Some(outcome))`
    /// when a step ran.
    ///
    /// # Errors
    ///
    /// Returns [`PolyakError`] if a target network's parameter topology
    /// disagrees with its online network.
    fn learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError>;
}

/// Capability of an actor-critic agent whose actor network can be snapshotted
/// for plain-device inference and replaced with externally optimised weights.
///
/// Paired with
/// [`ModuleReshaper`](rlevo_evolution::param_reshaper::ModuleReshaper), this
/// trait is the bidirectional parameter-exchange bridge between an
/// evolutionary strategy and an off-policy RL agent:
///
/// - **RL -> EA:** [`inference_net`](Self::inference_net) extracts a plain
///   (non-autodiff) actor snapshot that can be flattened into the population.
/// - **Population rollout:** [`act_with`](Self::act_with) evaluates any
///   unflattened `Self::Actor` greedily against the agent's action bounds.
/// - **EA -> RL:** [`set_actor`](Self::set_actor) installs new actor weights
///   onto the agent's autodiff device, refreshes its plain snapshot, and
///   resets the actor optimizer (plus hard-syncing any target actor).
///
/// # Invariants
///
/// - [`inference_net`](Self::inference_net) always returns a plain-device
///   (non-autodiff) module snapshot whose parameters do not require gradients.
/// - [`set_actor`](Self::set_actor) accepts a plain or autodiff `Self::Actor`,
///   moves it onto the agent's training autodiff device (`train().fork(...)`,
///   ADR 0093), refreshes the inference snapshot, and keeps any target actor
///   and optimizer state structurally consistent for subsequent `learn` calls.
/// - [`act_with`](Self::act_with) is `&self` (`Sync`-compatible for parallel
///   evaluation) and emits deterministic, bound-clipped actions.
///
/// # Examples
///
/// ```rust,no_run
/// use burn::tensor::Device;
/// use rlevo_evolution::param_reshaper::ModuleReshaper;
/// use rlevo_hybrid::ActorParams;
///
/// fn round_trip_actor<O, A, L: ActorParams<O, A>>(learner: &mut L, device: &Device) {
///     let snap = learner.inference_net();
///     let reshaper = ModuleReshaper::new(snap.clone());
///     let flat = reshaper.flatten(&snap, device);
///     learner.set_actor(reshaper.unflatten(flat));
/// }
/// ```
pub trait ActorParams<O, A> {
    /// Concrete Burn module type representing the actor network.
    type Actor: Module + Send + Sync;

    /// Returns a plain-device (non-autodiff) snapshot of the current actor.
    ///
    /// # Panics
    ///
    /// Implementors may panic if the internal actor slot was poisoned by an
    /// earlier panic inside an optimizer step.
    #[must_use]
    fn inference_net(&self) -> Self::Actor;

    /// Replaces the live actor with `actor`, refreshing the inference snapshot
    /// and resetting actor-side optimizer / target state as needed.
    ///
    /// # Panics
    ///
    /// Implementors may panic if `actor`'s action dimensionality disagrees with
    /// the agent's action type (for example, `SacAgent::set_actor` asserts
    /// `actor.action_dim() == A::COMPONENTS`).
    fn set_actor(&mut self, actor: Self::Actor);

    /// Selects a deterministic, bound-clipped action using the supplied
    /// plain-device `actor` snapshot.
    ///
    /// # Panics
    ///
    /// Implementors may panic if `actor`'s emitted action width disagrees with
    /// the agent's action type or if the output tensor is not `f32`.
    #[must_use]
    fn act_with(&self, actor: &Self::Actor, obs: &O) -> A;
}

impl<Actor, Critic, O, A, const BOR: usize> OffPolicyLearner<O, A>
    for DdpgAgent<Actor, Critic, O, A, BOR>
where
    Actor: DeterministicPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    type Outcome = DdpgOutcome;

    fn push_transition(&mut self, transition: Transition<O, A>) {
        self.remember(
            transition.obs,
            &transition.action,
            transition.reward,
            transition.next_obs,
            transition.status,
        );
    }

    fn learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError> {
        self.learn_step(rng)
    }
}

impl<Actor, Critic, O, A, const BOR: usize> ActorParams<O, A>
    for DdpgAgent<Actor, Critic, O, A, BOR>
where
    Actor: DeterministicPolicy<BOR> + Send + Sync,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    type Actor = Actor;

    fn inference_net(&self) -> Self::Actor {
        DdpgAgent::inference_net(self)
    }

    fn set_actor(&mut self, actor: Self::Actor) {
        DdpgAgent::set_actor(self, actor);
    }

    fn act_with(&self, actor: &Self::Actor, obs: &O) -> A {
        DdpgAgent::act_with(self, actor, obs)
    }
}

impl<Actor, Critic, O, A, const BOR: usize> OffPolicyLearner<O, A>
    for Td3Agent<Actor, Critic, O, A, BOR>
where
    Actor: DeterministicPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    type Outcome = Td3Outcome;

    fn push_transition(&mut self, transition: Transition<O, A>) {
        self.remember(
            transition.obs,
            &transition.action,
            transition.reward,
            transition.next_obs,
            transition.status,
        );
    }

    fn learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError> {
        self.learn_step(rng)
    }
}

impl<Actor, Critic, O, A, const BOR: usize> ActorParams<O, A> for Td3Agent<Actor, Critic, O, A, BOR>
where
    Actor: DeterministicPolicy<BOR> + Send + Sync,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    type Actor = Actor;

    fn inference_net(&self) -> Self::Actor {
        Td3Agent::inference_net(self)
    }

    fn set_actor(&mut self, actor: Self::Actor) {
        Td3Agent::set_actor(self, actor);
    }

    fn act_with(&self, actor: &Self::Actor, obs: &O) -> A {
        Td3Agent::act_with(self, actor, obs)
    }
}

impl<Actor, Critic, O, A, const BOR: usize> OffPolicyLearner<O, A>
    for SacAgent<Actor, Critic, O, A, BOR>
where
    Actor: SquashedGaussianPolicy<BOR>,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    type Outcome = SacOutcome;

    fn push_transition(&mut self, transition: Transition<O, A>) {
        self.remember(
            transition.obs,
            &transition.action,
            transition.reward,
            transition.next_obs,
            transition.status,
        );
    }

    fn learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError> {
        self.learn_step(rng)
    }
}

impl<Actor, Critic, O, A, const BOR: usize> ActorParams<O, A> for SacAgent<Actor, Critic, O, A, BOR>
where
    Actor: SquashedGaussianPolicy<BOR> + Send + Sync,
    Critic: ContinuousQ<BOR>,
    O: HostRow,
    A: BoundedAction,
{
    type Actor = Actor;

    fn inference_net(&self) -> Self::Actor {
        SacAgent::inference_net(self)
    }

    fn set_actor(&mut self, actor: Self::Actor) {
        SacAgent::set_actor(self, actor);
    }

    fn act_with(&self, actor: &Self::Actor, obs: &O) -> A {
        SacAgent::act_with(self, actor, obs)
    }
}

impl<M, O, A, const BOR: usize> OffPolicyLearner<O, A> for DqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR>,
    O: HostRow,
    A: DiscreteAction,
{
    type Outcome = DqnOutcome;

    fn push_transition(&mut self, transition: Transition<O, A>) {
        self.remember(
            transition.obs,
            &transition.action,
            transition.reward,
            transition.next_obs,
            transition.status,
        );
    }

    fn learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError> {
        self.learn_step(rng)
    }
}

impl<M, O, A, const BOR: usize> OffPolicyLearner<O, A> for C51Agent<M, O, A, BOR>
where
    M: DqnModel<BOR, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    type Outcome = C51Outcome;

    fn push_transition(&mut self, transition: Transition<O, A>) {
        self.remember(
            transition.obs,
            &transition.action,
            transition.reward,
            transition.next_obs,
            transition.status,
        );
    }

    fn learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError> {
        self.learn_step(rng)
    }
}

impl<M, O, A, const BOR: usize> OffPolicyLearner<O, A> for QrDqnAgent<M, O, A, BOR>
where
    M: DqnModel<BOR, 3>,
    O: HostRow,
    A: DiscreteAction,
{
    type Outcome = QrDqnOutcome;

    fn push_transition(&mut self, transition: Transition<O, A>) {
        self.remember(
            transition.obs,
            &transition.action,
            transition.reward,
            transition.next_obs,
            transition.status,
        );
    }

    fn learn(&mut self, rng: &mut dyn Rng) -> Result<Option<Self::Outcome>, PolyakError> {
        self.learn_step(rng)
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::{Device, Tensor};
    use rlevo_core::action::DiscreteAction;
    use rlevo_core::agent::Transition;
    use rlevo_core::bounds::Bounds;
    use rlevo_core::environment::{Environment, EpisodeStatus};
    use rlevo_core::rand::{SeedableRng, rngs::StdRng};
    use rlevo_environments::classic::pendulum::{
        Pendulum, PendulumAction, PendulumConfig, PendulumObservation,
    };
    use rlevo_evolution::param_reshaper::ModuleReshaper;
    use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_agent::DdpgAgent;
    use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_config::DdpgTrainingConfig;
    use rlevo_reinforcement_learning::algorithms::ddpg::ddpg_model::{
        MlpActor, MlpActorConfig, MlpCritic, MlpCriticConfig,
    };
    use rlevo_reinforcement_learning::algorithms::sac::sac_agent::SacAgent;
    use rlevo_reinforcement_learning::algorithms::sac::sac_config::SacTrainingConfig;
    use rlevo_reinforcement_learning::algorithms::sac::sac_policy::{
        SquashedGaussianPolicyHead, SquashedGaussianPolicyHeadConfig,
    };
    use rlevo_reinforcement_learning::algorithms::td3::td3_agent::Td3Agent;
    use rlevo_reinforcement_learning::algorithms::td3::td3_config::Td3TrainingConfig;

    use super::{ActorParams, OffPolicyLearner};

    fn exercise_actor_learner<L>(learner: &mut L, device: &Device)
    where
        L: OffPolicyLearner<PendulumObservation, PendulumAction>
            + ActorParams<PendulumObservation, PendulumAction>,
    {
        let mut env = Pendulum::with_config(PendulumConfig {
            seed: 7,
            ..PendulumConfig::default()
        })
        .expect("valid pendulum config");
        let mut snap = env.reset().expect("reset");
        let mut rng = StdRng::seed_from_u64(42);

        let initial_net = learner.inference_net();
        let reshaper = ModuleReshaper::new(initial_net.clone());

        for _ in 0..8 {
            let obs = snap.observation;
            let action = learner.act_with(&initial_net, &obs);
            let next = env.step(action).expect("step");
            learner.push_transition(Transition {
                obs,
                action,
                reward: next.reward.value(),
                next_obs: next.observation,
                status: next.status,
            });
            snap = next;
            if snap.status.is_done() {
                snap = env.reset().expect("reset");
            }
        }

        // Warm-up complete -> gradient update succeeds.
        assert!(
            learner.learn(&mut rng).expect("polyak ok").is_some(),
            "primed learner must produce an outcome"
        );

        // Round-trip non-zero actor parameters through ModuleReshaper and install via set_actor.
        let flat = Tensor::<1>::full([reshaper.num_params()], 0.25, device);
        let replaced_actor = reshaper.unflatten(flat);
        let expected_act = learner.act_with(&replaced_actor, &snap.observation);
        learner.set_actor(replaced_actor);
        let after_net = learner.inference_net();
        assert_eq!(
            learner.act_with(&after_net, &snap.observation),
            expected_act
        );

        // Subsequent gradient steps update the installed actor's weights.
        let before_flat = reshaper
            .flatten(&after_net, device)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("host read");
        for _ in 0..3 {
            assert!(learner.learn(&mut rng).expect("polyak ok").is_some());
        }
        let updated_flat = reshaper
            .flatten(&learner.inference_net(), device)
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("host read");
        assert_ne!(
            updated_flat, before_flat,
            "gradient steps must update weights of the unflattened actor installed via set_actor"
        );
    }

    #[test]
    fn ddpg_implements_off_policy_learner_and_actor_params() {
        let device = Device::flex();
        let actor = MlpActorConfig {
            obs_dim: 3,
            hidden: vec![8],
            action_dim: 1,
            action_scale: 2.0,
        }
        .try_init(&device)
        .expect("valid actor config");
        let critic = MlpCriticConfig {
            obs_dim: 3,
            action_dim: 1,
            hidden: vec![8],
        }
        .try_init(&device)
        .expect("valid critic config");
        let cfg = DdpgTrainingConfig {
            replay_buffer_capacity: 32,
            batch_size: 4,
            learning_starts: 4,
            policy_frequency: 1,
            ..DdpgTrainingConfig::default()
        };
        let mut agent =
            DdpgAgent::<MlpActor, MlpCritic, PendulumObservation, PendulumAction, 2>::new(
                actor,
                critic,
                cfg,
                device.clone(),
            )
            .expect("valid config");
        exercise_actor_learner(&mut agent, &device);
    }

    #[test]
    fn td3_implements_off_policy_learner_and_actor_params() {
        let device = Device::flex();
        let actor = MlpActorConfig {
            obs_dim: 3,
            hidden: vec![8],
            action_dim: 1,
            action_scale: 2.0,
        }
        .try_init(&device)
        .expect("valid actor config");
        let critic_1 = MlpCriticConfig {
            obs_dim: 3,
            action_dim: 1,
            hidden: vec![8],
        }
        .try_init(&device)
        .expect("valid critic config");
        let critic_2 = MlpCriticConfig {
            obs_dim: 3,
            action_dim: 1,
            hidden: vec![8],
        }
        .try_init(&device)
        .expect("valid critic config");
        let cfg = Td3TrainingConfig {
            replay_buffer_capacity: 32,
            batch_size: 4,
            learning_starts: 4,
            policy_frequency: 1,
            ..Td3TrainingConfig::default()
        };
        let mut agent =
            Td3Agent::<MlpActor, MlpCritic, PendulumObservation, PendulumAction, 2>::new(
                actor,
                critic_1,
                critic_2,
                cfg,
                device.clone(),
            )
            .expect("valid config");
        exercise_actor_learner(&mut agent, &device);
    }

    #[test]
    fn sac_implements_off_policy_learner_and_actor_params() {
        let device = Device::flex();
        let actor = SquashedGaussianPolicyHeadConfig {
            obs_dim: 3,
            hidden: 8,
            action_dim: 1,
            log_std: Bounds::new(-5.0, 2.0),
            action_scale: 2.0,
            action_bias: 0.0,
        }
        .try_init(&device)
        .expect("valid policy config");
        let critic_1 = MlpCriticConfig {
            obs_dim: 3,
            action_dim: 1,
            hidden: vec![8],
        }
        .try_init(&device)
        .expect("valid critic config");
        let critic_2 = MlpCriticConfig {
            obs_dim: 3,
            action_dim: 1,
            hidden: vec![8],
        }
        .try_init(&device)
        .expect("valid critic config");
        let cfg = SacTrainingConfig {
            replay_buffer_capacity: 32,
            batch_size: 4,
            learning_starts: 4,
            policy_frequency: 1,
            autotune: false,
            ..SacTrainingConfig::default()
        };
        let mut agent = SacAgent::<
            SquashedGaussianPolicyHead,
            MlpCritic,
            PendulumObservation,
            PendulumAction,
            2,
        >::new(actor, critic_1, critic_2, cfg, device.clone())
        .expect("valid config");
        exercise_actor_learner(&mut agent, &device);
    }

    #[test]
    fn push_transition_and_on_episode_end_flush_n_step_dqn() {
        use rlevo_core::agent::Agent;
        use rlevo_environments::classic::cartpole::{
            CartPole, CartPoleAction, CartPoleConfig, CartPoleObservation,
        };
        use rlevo_reinforcement_learning::algorithms::dqn::dqn_agent::DqnAgent;
        use rlevo_reinforcement_learning::algorithms::dqn::dqn_config::DqnTrainingConfig;
        use rlevo_reinforcement_learning::algorithms::dqn::dqn_model::{
            MlpQNetwork, MlpQNetworkConfig,
        };

        let device = Device::flex();
        let q_net = MlpQNetworkConfig {
            obs_dim: 4,
            hidden: vec![8],
            num_actions: CartPoleAction::ACTION_COUNT,
        }
        .try_init(&device)
        .expect("valid q-net config");
        let cfg = DqnTrainingConfig {
            replay_buffer_capacity: 32,
            batch_size: 4,
            learning_starts: 4,
            n_step: 3,
            ..DqnTrainingConfig::default()
        };
        let mut agent = DqnAgent::<MlpQNetwork, CartPoleObservation, CartPoleAction, 2>::new(
            q_net, cfg, device,
        )
        .expect("valid config");
        let mut env = CartPole::with_config(CartPoleConfig {
            seed: 5,
            ..CartPoleConfig::default()
        })
        .expect("valid cartpole config");
        let mut snap = env.reset().expect("reset");
        let mut rng = StdRng::seed_from_u64(99);
        for step in 0..5 {
            let obs = snap.observation;
            let action = CartPoleAction::from_index(step % 2);
            let next = env.step(action).expect("step");
            agent.push_transition(Transition {
                obs,
                action,
                reward: next.reward.value(),
                next_obs: next.observation,
                status: next.status,
            });
            snap = next;
            if snap.status.is_done() {
                agent.on_episode_end(snap.status);
                snap = env.reset().expect("reset");
            }
        }
        // Cap-cut episode: final transition kept `Running`, flush via `on_episode_end(Truncated)`.
        if !snap.status.is_done() {
            agent.on_episode_end(EpisodeStatus::Truncated);
        }
        assert_eq!(
            agent.buffer_len(),
            5,
            "flushing n-step tail via on_episode_end(Truncated) must commit all 5 transitions"
        );
        assert!(agent.learn(&mut rng).expect("polyak ok").is_some());
    }
}
