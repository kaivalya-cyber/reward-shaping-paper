import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np

from .networks import ActorCriticNet
from .buffer import RolloutBuffer

class PPOAgent:
    """
    PPO implementation wrapping ActorCriticNet.
    """
    def __init__(self, obs_dim=6, action_dim=1, lr=3e-4):
        self.net = ActorCriticNet(obs_dim, action_dim)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

    def select_action(self, obs: np.ndarray, deterministic=False):
        """
        Selects an action given observation. Returns (action, log_prob, value).
        """
        obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mean, log_std, value = self.net(obs_tensor)
            std = log_std.exp()
            dist = Normal(mean, std)
            
            if deterministic:
                action = mean
            else:
                action = dist.sample()
                
            log_prob = dist.log_prob(action).sum(dim=-1)
            
        return action.squeeze(0).numpy(), log_prob.item(), value.item()

    def collect_rollout(self, env, n_steps: int = 2048):
        """
        Collects transitions into a RolloutBuffer.
        """
        buffer = RolloutBuffer()
        obs, _ = env.reset()
        
        for _ in range(n_steps):
            action, log_prob, value = self.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            buffer.add(obs, action, reward, log_prob, value, done)
            
            if done:
                obs, _ = env.reset()
            else:
                obs = next_obs
                
        # Get value for the final state
        _, _, last_value = self.select_action(obs)
        return buffer, last_value

    def update(self, buffer: RolloutBuffer, epochs: int = 10, batch_size: int = 64,
               clip_eps: float = 0.2, vf_coef: float = 0.5, ent_coef: float = 0.01):
        """
        Runs PPO clipped objective update. Returns a dictionary of losses.
        """
        # Normalize advantages
        advantages = buffer.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        buffer.advantages = advantages

        total_loss_avg = 0
        policy_loss_avg = 0
        value_loss_avg = 0
        entropy_avg = 0
        
        for _ in range(epochs):
            for batch in buffer.get_batches(batch_size):
                obs = batch['obs']
                actions = batch['actions']
                old_log_probs = batch['log_probs']
                advs = batch['advantages']
                returns = batch['returns']
                
                mean, log_std, values = self.net(obs)
                std = log_std.exp()
                dist = Normal(mean, std)
                
                new_log_probs = dist.log_prob(actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # Clipped surrogate objective
                surr1 = ratio * advs
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advs
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = nn.functional.mse_loss(values, returns)
                
                # Total loss
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                self.optimizer.step()
                
                total_loss_avg += loss.item()
                policy_loss_avg += policy_loss.item()
                value_loss_avg += value_loss.item()
                entropy_avg += entropy.item()
                
        n_batches = epochs * (len(buffer.obs) // batch_size + int(len(buffer.obs) % batch_size != 0))
        if n_batches == 0: n_batches = 1
        return {
            'loss': total_loss_avg / n_batches,
            'policy_loss': policy_loss_avg / n_batches,
            'value_loss': value_loss_avg / n_batches,
            'entropy': entropy_avg / n_batches
        }
