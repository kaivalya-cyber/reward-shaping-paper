import numpy as np
from .base import RewardFn
from .energy import EnergyReward
from .sparse import SparseReward

class ShapedSparseReward(RewardFn):
    """
    Curriculum reward: transitions from dense energy reward to sparse reward.
    """
    
    def __init__(self, total_steps: int = 500000):
        self.energy_fn = EnergyReward()
        self.sparse_fn = SparseReward()
        self.total_steps = total_steps
        self.current_step = 0

    def update_step(self, step: int):
        self.current_step = step

    def compute(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray) -> float:
        alpha = min(1.0, self.current_step / (0.5 * self.total_steps))
        r_energy = self.energy_fn.compute(state, action, next_state)
        r_sparse = self.sparse_fn.compute(state, action, next_state)
        return float(alpha * r_sparse + (1.0 - alpha) * r_energy)

    @property
    def name(self) -> str:
        return 'shaped_sparse'

    @property
    def description(self) -> str:
        return 'Curriculum: energy-dense to sparse annealing'
