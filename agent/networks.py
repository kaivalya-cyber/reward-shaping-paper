import torch
import torch.nn as nn

class ActorCriticNet(nn.Module):
    """
    Shared trunk 2-layer MLP (64x64) with Tanh activation.
    Policy head: mean and log_std for continuous action.
    Value head: scalar value.
    """
    def __init__(self, obs_dim=6, action_dim=1):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh()
        )
        self.policy_mean = nn.Linear(64, action_dim)
        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))
        self.value_head = nn.Linear(64, 1)

    def forward(self, x):
        """
        Returns (action_mean, log_std, value)
        """
        features = self.trunk(x)
        mean = self.policy_mean(features)
        value = self.value_head(features).squeeze(-1)
        return mean, self.log_std.expand_as(mean), value
