import numpy as np
from .base import RewardFn

class EnergyReward(RewardFn):
    """
    Lyapunov-aligned total mechanical energy.
    KE = 0.5 * sum(m * L^2 * theta_dot_i^2)
    PE = sum(m * g * L * (1 - cos(theta_i)))
    r = -(KE + PE)
    """
    
    def __init__(self):
        self.m = 1.0
        self.L = 0.5
        self.g = 9.81

    def compute(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray) -> float:
        theta = next_state[:3]
        theta_dot = next_state[3:]
        
        KE = 0.5 * self.m * (self.L**2) * np.sum(theta_dot**2)
        PE = self.m * self.g * self.L * np.sum(1 - np.cos(theta))
        
        return float(-(KE + PE))

    @property
    def name(self) -> str:
        return 'energy'

    @property
    def description(self) -> str:
        return 'Lyapunov-aligned total mechanical energy'
