import gymnasium as gym
from gymnasium.spaces import Box
import numpy as np

class TripleInvertedPendulumEnv(gym.Env):
    """
    Triple inverted pendulum physics environment.
    State: [theta1, theta2, theta3, theta1_dot, theta2_dot, theta3_dot]
    """
    def __init__(self, reward_fn, integrator='rk4'):
        super().__init__()
        # State: [t1, t2, t3, t1d, t2d, t3d]
        self.observation_space = Box(-np.inf, np.inf, shape=(6,), dtype=np.float32)
        self.action_space = Box(-2.0, 2.0, shape=(1,), dtype=np.float32)
        self.reward_fn = reward_fn
        self.integrator = integrator
        self.m, self.L, self.g = 1.0, 0.5, 9.81
        self.dt = 0.02
        self.max_steps = 1000
        
        self.underactuation_ratio = int(len(self.observation_space.sample()) / self.action_space.shape[0])
        print(f'Underactuation ratio: {self.underactuation_ratio}:1')
        
        self.state = None
        self.step_count = 0

    def reset(self, seed=None, options=None):
        """Initializes the pendulum near the upright position."""
        super().reset(seed=seed)
        angles = self.np_random.uniform(-0.05, 0.05, 3)
        vels = np.zeros(3)
        self.state = np.concatenate([angles, vels]).astype(np.float32)
        self.step_count = 0
        return self.state.copy(), {}

    def step(self, action):
        """Advances the simulation by one dt."""
        old_state = self.state.copy()
        
        # Clip action to action_space
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        if self.integrator == 'rk4':
            self.state = self._rk4_step(self.state, action)
        else:
            self.state = self._euler_step(self.state, action)
        
        reward = self.reward_fn.compute(old_state, action, self.state)
        self.step_count += 1
        
        # Terminate if any angle exceeds 90 degrees (pi/2)
        terminated = bool(np.any(np.abs(self.state[:3]) > np.pi / 2))
        truncated = self.step_count >= self.max_steps
        
        return self.state.copy(), float(reward), terminated, truncated, {}

    def _derivatives(self, state, action) -> np.ndarray:
        """Returns the state derivative [td, tdd] given state and action."""
        t = state[:3]
        td = state[3:]
        tdd = (action[0] - self.m * self.g * self.L * np.sin(t)) / (self.m * self.L**2)
        return np.concatenate([td, tdd])

    def _euler_step(self, state, action):
        """Euler integration for the triple pendulum equations of motion."""
        d_state = self._derivatives(state, action)
        return state + d_state * self.dt

    def _rk4_step(self, state, action):
        """4th-order Runge-Kutta integration for the triple pendulum."""
        dt = 0.005 # substep
        for _ in range(4): # 4 substeps = 0.02s total
            k1 = self._derivatives(state, action)
            k2 = self._derivatives(state + dt/2 * k1, action)
            k3 = self._derivatives(state + dt/2 * k2, action)
            k4 = self._derivatives(state + dt * k3, action)
            state = state + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
        return state

    def render(self):
        """Stub for rendering."""
        pass
