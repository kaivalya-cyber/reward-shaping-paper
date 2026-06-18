import abc
import numpy as np

class RewardFn(abc.ABC):
    """Abstract base class for reward functions."""
    
    @abc.abstractmethod
    def compute(self, state: np.ndarray, action: np.ndarray, next_state: np.ndarray) -> float:
        """
        Computes the reward given the transition.
        state, next_state: [t1, t2, t3, t1d, t2d, t3d]
        action: [torque]
        """
        pass

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short name identifier for the reward function."""
        pass

    @property
    @abc.abstractmethod
    def description(self) -> str:
        """Description of the reward formulation."""
        pass

    def update_step(self, step: int):
        """Optional method to update internal step counter for curriculum rewards."""
        pass
