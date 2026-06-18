import gymnasium as gym
import numpy as np

class PerturbationWrapper(gym.Wrapper):
    """
    Injects a sudden random impulse into the system at a random timestep
    between 200 and 400 steps to test robustness.
    """
    def __init__(self, env):
        super().__init__(env)
        self.perturb_step = None

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.perturb_step = self.env.unwrapped.np_random.integers(200, 401)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        if getattr(self.env.unwrapped, "step_count", -1) == self.perturb_step:
            # Inject impulse to theta1_dot and theta3_dot
            obs[3] += self.env.unwrapped.np_random.uniform(-1.5, 1.5)
            obs[5] += self.env.unwrapped.np_random.uniform(-1.5, 1.5)
            # Write back the perturbed state to the environment
            self.env.unwrapped.state = obs.copy()
            info['perturb_step'] = self.perturb_step
            
        return obs, reward, terminated, truncated, info

class EpisodeLogger(gym.Wrapper):
    """
    Records the full trajectory of the episode for post-hoc analysis.
    """
    def __init__(self, env):
        super().__init__(env)
        self.episode_log = []
        self._current_episode_reward = 0.0
        self._current_episode_trajectory = []
        self._current_episode_length = 0

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._current_episode_reward = 0.0
        self._current_episode_trajectory = [obs.copy()]
        self._current_episode_length = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        self._current_episode_reward += reward
        self._current_episode_trajectory.append(obs.copy())
        self._current_episode_length += 1
        
        if terminated or truncated:
            self.episode_log.append({
                'episode': len(self.episode_log),
                'total_reward': self._current_episode_reward,
                'length': self._current_episode_length,
                'trajectory': list(self._current_episode_trajectory)
            })
            
        return obs, reward, terminated, truncated, info

    def get_episodes(self):
        """Returns the logged episodes."""
        return self.episode_log

class PushTestWrapper(gym.Wrapper):
    """
    Injects a configurable impulse into all three angular velocities.
    Used for the robustness push test.
    """
    def __init__(self, env, perturb_step=500, min_push=0.5, max_push=2.5):
        super().__init__(env)
        self.perturb_step = perturb_step
        self.min_push = min_push
        self.max_push = max_push
        self.push_applied = False

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.push_applied = False
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        if not self.push_applied and getattr(self.env.unwrapped, "step_count", -1) == self.perturb_step:
            # Apply impulse to all three angular velocities
            for i in range(3, 6):
                push_mag = self.env.unwrapped.np_random.uniform(self.min_push, self.max_push)
                sign = self.env.unwrapped.np_random.choice([-1, 1])
                obs[i] += sign * push_mag
                
            self.env.unwrapped.state = obs.copy()
            self.push_applied = True
            info['push_applied'] = True
            
        return obs, reward, terminated, truncated, info
