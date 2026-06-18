"""baselines/sac.py

Soft Actor-Critic (SAC) baseline for the triple inverted pendulum.

Uses the same ActorCriticNet MLP architecture as PPO, with auto-tuned entropy
temperature (alpha).  Trained for 500k steps over all 4 reward types × 5 seeds.

Output format matches PPO CSVs exactly so analyze.py can load without modification.
"""
import argparse
import copy
import csv
import os
import random
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

from envs.pendulum_env import TripleInvertedPendulumEnv
from agent.networks import ActorCriticNet
from rewards.distance import DistanceReward
from rewards.energy import EnergyReward
from rewards.sparse import SparseReward
from rewards.shaped_sparse import ShapedSparseReward
from metrics.stability import compute_oscillation
from metrics.lyapunov import lyapunov_satisfaction_rate


class ReplayBuffer:
    """Fixed-size replay buffer for off-policy SAC training."""

    def __init__(self, capacity: int = 100000, obs_dim: int = 6, action_dim: int = 1):
        self.capacity: int = capacity
        self.ptr: int = 0
        self.size: int = 0

        self.obs_buf: np.ndarray = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs_buf: np.ndarray = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action_buf: np.ndarray = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward_buf: np.ndarray = np.zeros(capacity, dtype=np.float32)
        self.done_buf: np.ndarray = np.zeros(capacity, dtype=np.float32)

    def add(self, obs: np.ndarray, action: np.ndarray, reward: float,
            next_obs: np.ndarray, done: bool) -> None:
        """Store a transition in the buffer."""
        self.obs_buf[self.ptr] = obs
        self.action_buf[self.ptr] = action
        self.reward_buf[self.ptr] = reward
        self.next_obs_buf[self.ptr] = next_obs
        self.done_buf[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample a random minibatch of transitions."""
        idxs: np.ndarray = np.random.choice(self.size, size=batch_size, replace=False)
        return (
            torch.tensor(self.obs_buf[idxs], dtype=torch.float32),
            torch.tensor(self.action_buf[idxs], dtype=torch.float32),
            torch.tensor(self.reward_buf[idxs], dtype=torch.float32).unsqueeze(1),
            torch.tensor(self.next_obs_buf[idxs], dtype=torch.float32),
            torch.tensor(self.done_buf[idxs], dtype=torch.float32).unsqueeze(1),
        )


class SACAgent:
    """Soft Actor-Critic agent with auto-tuned entropy temperature."""

    def __init__(self, obs_dim: int = 6, action_dim: int = 1,
                 lr: float = 3e-4, tau: float = 0.005,
                 gamma: float = 0.99, target_entropy: float = -1.0,
                 device: torch.device = torch.device('cpu')):
        self.obs_dim: int = obs_dim
        self.action_dim: int = action_dim
        self.tau: float = tau
        self.gamma: float = gamma
        self.device: torch.device = device

        # Actor-Critic networks
        self.actor: ActorCriticNet = ActorCriticNet(obs_dim, action_dim).to(device)
        self.critic1: QNetwork = QNetwork(obs_dim, action_dim).to(device)
        self.critic2: QNetwork = QNetwork(obs_dim, action_dim).to(device)

        self.critic1_target: QNetwork = copy.deepcopy(self.critic1)
        self.critic2_target: QNetwork = copy.deepcopy(self.critic2)

        for p in self.critic1_target.parameters():
            p.requires_grad = False
        for p in self.critic2_target.parameters():
            p.requires_grad = False

        # Optimizers
        self.actor_optimizer: optim.Adam = optim.Adam(
            list(self.actor.parameters()), lr=lr
        )
        self.critic_optimizer: optim.Adam = optim.Adam(
            list(self.critic1.parameters()) + list(self.critic2.parameters()), lr=lr
        )

        # Entropy auto-tuning
        self.log_alpha: torch.Tensor = torch.tensor(np.log(0.2), requires_grad=True,
                                                     device=device)
        self.alpha_optimizer: optim.Adam = optim.Adam([self.log_alpha], lr=lr)
        self.target_entropy: float = target_entropy

    def select_action(self, obs: np.ndarray, deterministic: bool = False
                      ) -> Tuple[np.ndarray, float, float]:
        """Sample an action from the current policy."""
        obs_t: torch.Tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(
            self.device)
        with torch.no_grad():
            mean, log_std, _ = self.actor(obs_t)
            std: torch.Tensor = log_std.exp()
            dist: Normal = Normal(mean, std)

            if deterministic:
                action: torch.Tensor = mean
            else:
                action = dist.rsample()

            log_prob: torch.Tensor = dist.log_prob(action).sum(dim=-1)
            action_tanh = torch.tanh(action)

            # Correct log_prob for tanh squashing
            log_prob_corrected = log_prob - torch.log(
                1 - action_tanh.pow(2) + 1e-6).sum(dim=-1)

        action_np: np.ndarray = (action_tanh.squeeze(0).cpu().numpy() * 2.0)
        return action_np, log_prob_corrected.item(), 0.0

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Deterministic action selection for evaluation (delegates to select_action)."""
        action, _, _ = self.select_action(obs, deterministic=True)
        return action

    def update(self, buffer: ReplayBuffer, batch_size: int = 256) -> dict:
        """Perform one SAC gradient update step."""
        if buffer.size < batch_size:
            return {}
        obs, actions, rewards, next_obs, dones = buffer.sample(batch_size)
        obs = obs.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_obs = next_obs.to(self.device)
        dones = dones.to(self.device)

        alpha: torch.Tensor = self.log_alpha.exp()

        # --- Critic update ---
        with torch.no_grad():
            next_mean, next_log_std, _ = self.actor(next_obs)
            next_std = next_log_std.exp()
            next_dist = Normal(next_mean, next_std)
            next_action = next_dist.rsample()
            next_action_tanh = torch.tanh(next_action)
            next_log_prob = next_dist.log_prob(next_action).sum(dim=-1)
            next_log_prob -= torch.log(1 - next_action_tanh.pow(2) + 1e-6).sum(dim=-1)

            _, _, q1_next = self.critic1_target(next_obs, next_action_tanh)
            _, _, q2_next = self.critic2_target(next_obs, next_action_tanh)
            q_next = torch.min(q1_next, q2_next).squeeze(-1)

            q_target = rewards.squeeze(-1) + self.gamma * (1 - dones.squeeze(-1)) * (
                q_next - alpha * next_log_prob)

        # Scale actions from [-2, 2] to [-1, 1] for tanh
        actions_scaled = actions / 2.0

        _, _, q1 = self.critic1(obs, actions_scaled)
        _, _, q2 = self.critic2(obs, actions_scaled)

        critic_loss: torch.Tensor = F.mse_loss(q1.squeeze(-1), q_target) + F.mse_loss(
            q2.squeeze(-1), q_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # --- Actor update ---
        mean, log_std, _ = self.actor(obs)
        std_actor = log_std.exp()
        dist_actor = Normal(mean, std_actor)
        action_sample = dist_actor.rsample()
        action_sample_tanh = torch.tanh(action_sample)
        log_prob_sample = dist_actor.log_prob(action_sample).sum(dim=-1)
        log_prob_sample -= torch.log(1 - action_sample_tanh.pow(2) + 1e-6).sum(dim=-1)

        _, _, q1_actor = self.critic1(obs, action_sample_tanh)
        _, _, q2_actor = self.critic2(obs, action_sample_tanh)
        q_actor = torch.min(q1_actor, q2_actor).squeeze(-1)

        actor_loss: torch.Tensor = (alpha * log_prob_sample - q_actor).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # --- Alpha update ---
        alpha_loss: torch.Tensor = -(self.log_alpha * (
            log_prob_sample.detach() + self.target_entropy)).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # --- Soft target updates ---
        with torch.no_grad():
            for param, target_param in zip(self.critic1.parameters(),
                                           self.critic1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) *
                                        target_param.data)
            for param, target_param in zip(self.critic2.parameters(),
                                           self.critic2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) *
                                        target_param.data)

        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'alpha_loss': alpha_loss.item(),
            'alpha': alpha.item(),
        }


class QNetwork(nn.Module):
    """Q-network: state-action -> Q-value. Uses a shared trunk for both critics."""

    def __init__(self, obs_dim: int = 6, action_dim: int = 1):
        super().__init__()
        self.net: nn.Sequential = nn.Sequential(
            nn.Linear(obs_dim + action_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (dummy_mean, dummy_log_std, q_value) — q_value matches
        ActorCriticNet value head interface for compatibility."""
        x: torch.Tensor = torch.cat([obs, action], dim=-1)
        q_value: torch.Tensor = self.net(x)
        dummy_mean: torch.Tensor = torch.zeros(obs.shape[0], action.shape[-1],
                                               device=obs.device)
        dummy_log_std: torch.Tensor = torch.zeros(obs.shape[0], action.shape[-1],
                                                  device=obs.device)
        return dummy_mean, dummy_log_std, q_value


def set_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_reward_fn(reward_type: str, total_steps: int) -> object:
    """Factory for reward functions."""
    if reward_type == 'distance':
        return DistanceReward()
    elif reward_type == 'energy':
        return EnergyReward()
    elif reward_type == 'sparse':
        return SparseReward()
    elif reward_type == 'shaped_sparse':
        return ShapedSparseReward(total_steps=total_steps)
    else:
        raise ValueError(f"Unknown reward type: {reward_type}")


def train_sac(reward_type: str, seed: int, total_steps: int = 500000) -> None:
    """Train SAC agent and periodically evaluate, logging to CSV."""
    set_seed(seed)
    device: torch.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    reward_fn = get_reward_fn(reward_type, total_steps)
    env = TripleInvertedPendulumEnv(reward_fn=reward_fn)

    agent = SACAgent(obs_dim=6, action_dim=1, lr=3e-4, tau=0.005,
                     target_entropy=-1.0, device=device)

    buffer = ReplayBuffer(capacity=100000, obs_dim=6, action_dim=1)

    fieldnames = ['episode', 'total_reward', 'ep_length', 'angle_variance',
                  'lyapunov_satisfaction_rate']
    os.makedirs('results', exist_ok=True)
    filepath: str = f'results/sac_{reward_type}_seed{seed}.csv'
    csvfile_obj = open(filepath, mode='w', newline='')
    csvfile_obj.write("# underactuation_ratio=6\n")
    writer = csv.DictWriter(csvfile_obj, fieldnames=fieldnames)
    writer.writeheader()

    global_step: int = 0
    episode: int = 0

    while global_step < total_steps:
        if hasattr(reward_fn, 'update_step'):
            reward_fn.update_step(global_step)

        obs, _ = env.reset()
        trajectory: list = [obs.copy()]
        ep_reward: float = 0.0
        ep_len: int = 0

        for _ in range(1000):
            action, _, _ = agent.select_action(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            buffer.add(obs, action, float(reward), next_obs, done)
            obs = next_obs
            trajectory.append(obs.copy())
            ep_reward += float(reward)
            ep_len += 1
            global_step += 1

            # Update after collecting enough transitions
            if global_step >= 1000 and global_step % 1 == 0:
                update_info = agent.update(buffer, batch_size=256)

            if done or global_step >= total_steps:
                break

        # Log episode
        angle_var: float = compute_oscillation([trajectory], last_n=1)
        lyap_sat: float = lyapunov_satisfaction_rate([trajectory])

        writer.writerow({
            'episode': episode,
            'total_reward': ep_reward,
            'ep_length': ep_len,
            'angle_variance': angle_var,
            'lyapunov_satisfaction_rate': lyap_sat,
        })

        if episode % 10 == 0:
            print(f"[sac_{reward_type} | seed {seed}] Episode {episode:05d} | "
                  f"Steps: {global_step:06d} | "
                  f"Reward: {ep_reward:8.2f} | "
                  f"Lyap Sat: {lyap_sat:.3f}")

        episode += 1

    csvfile_obj.close()
    print(f"Saved SAC results to {filepath}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SAC baseline for triple inverted pendulum.")
    parser.add_argument('--reward_type', type=str, required=True,
                        choices=['distance', 'energy', 'sparse', 'shaped_sparse'])
    parser.add_argument('--seed', type=int, required=True, help='Random seed.')
    parser.add_argument('--total_steps', type=int, default=500000,
                        help='Total environment steps.')
    args = parser.parse_args()
    train_sac(reward_type=args.reward_type, seed=args.seed,
              total_steps=args.total_steps)


if __name__ == '__main__':
    main()
