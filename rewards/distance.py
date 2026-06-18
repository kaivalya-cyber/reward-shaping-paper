import numpy as np
from .base import RewardFn

class DistanceReward(RewardFn):
    """
    Dense negative squared angle sum.
    r = -sum(theta_i^2)
    """
    
    def compute(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray) -> float:
        theta = next_state[:3]
        return float(-np.sum(theta**2))

    @property
    def name(self) -> str:
        return 'distance'

    @property
    def description(self) -> str:
        return 'Dense negative squared angle sum'
