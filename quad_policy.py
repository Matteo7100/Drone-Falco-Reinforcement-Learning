"""One policy definition shared by training, checkpoint loading and evaluation."""
from stable_baselines3.common.distributions import SquashedDiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class SquashedActorCriticPolicy(ActorCriticPolicy):
    """Tanh Gaussian with the Jacobian correction in PPO log probabilities."""
    def _build(self, lr_schedule):
        self.action_dist = SquashedDiagGaussianDistribution(self.action_space.shape[0])
        self._squash_output = True
        super()._build(lr_schedule)
