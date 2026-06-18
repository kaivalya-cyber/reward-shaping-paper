import numpy as np
from .base import RewardFn

class SparseReward(RewardFn):
    """
    Binary reward for being near the upright equilibrium.
    r = 1.0 if all |theta_i| < 0.087 rad (5 degrees), else 0.0.
    """
    
    def compute(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray) -> float:
        theta = next_state[:3]
        if np.all(np.abs(theta) < 0.087):
            return 1.0
        return 0.0

    @property
    def name(self) -> str:
        return 'sparse'

    @property
    def description(self) -> str:
        return 'Binary: +1 within 5 degrees, else 0'
