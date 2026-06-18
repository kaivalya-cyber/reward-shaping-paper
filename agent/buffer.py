import torch
import numpy as np

class RolloutBuffer:
    """
    Stores transitions for PPO training and computes Generalized Advantage Estimation (GAE).
    """
    def __init__(self):
        self.obs = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []
        self.advantages = None
        self.returns = None

    def add(self, obs, action, reward, log_prob, value, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)

    def compute_advantages(self, last_value: float, gamma: float = 0.99, lam: float = 0.95):
        """
        Generalised Advantage Estimation (Schulman et al. 2016)
        last_value: value of the state after the last step in the rollout
        """
        values = self.values + [last_value]
        advantages = []
        gae = 0
        
        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + gamma * values[t+1] * (1 - self.dones[t]) - self.values[t]
            gae = delta + gamma * lam * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)
            
        self.advantages = torch.tensor(advantages, dtype=torch.float32)
        self.returns = self.advantages + torch.tensor(self.values, dtype=torch.float32)
        
        # Convert lists to tensors for batching
        self.obs = torch.tensor(np.array(self.obs), dtype=torch.float32)
        self.actions = torch.tensor(np.array(self.actions), dtype=torch.float32)
        self.log_probs = torch.tensor(self.log_probs, dtype=torch.float32)
        
    def get_batches(self, batch_size: int):
        """
        Yields shuffled mini-batches of data.
        """
        n_steps = len(self.obs)
        indices = np.random.permutation(n_steps)
        
        for start_idx in range(0, n_steps, batch_size):
            idx = indices[start_idx:start_idx + batch_size]
            yield {
                'obs': self.obs[idx],
                'actions': self.actions[idx],
                'log_probs': self.log_probs[idx],
                'advantages': self.advantages[idx],
                'returns': self.returns[idx],
            }

    def clear(self):
        self.obs = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []
        self.advantages = None
        self.returns = None
