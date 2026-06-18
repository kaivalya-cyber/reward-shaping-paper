import argparse
import yaml
import random
import numpy as np
import torch
import os

from envs.pendulum_env import TripleInvertedPendulumEnv
from envs.wrappers import EpisodeLogger
from rewards.distance import DistanceReward
from rewards.energy import EnergyReward
from rewards.sparse import SparseReward
from rewards.shaped_sparse import ShapedSparseReward
from agent.ppo import PPOAgent
from metrics.logger import ExperimentLogger
from metrics.stability import compute_oscillation
from metrics.lyapunov import lyapunov_satisfaction_rate

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_reward_fn(reward_type, total_steps):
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

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reward_type', type=str, required=True, choices=['distance', 'energy', 'sparse', 'shaped_sparse'])
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--total_steps', type=int, default=500000)
    parser.add_argument('--config', type=str, default='configs/experiment.yaml')
    parser.add_argument('--integrator', type=str, default='rk4', choices=['euler', 'rk4'])
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Override total_steps from config if needed, or prefer CLI
    total_steps = args.total_steps
    
    set_seed(args.seed)

    reward_fn = get_reward_fn(args.reward_type, total_steps)
    env = TripleInvertedPendulumEnv(reward_fn=reward_fn, integrator=args.integrator)
    env = EpisodeLogger(env)
    
    print(f"Starting training with reward: {args.reward_type}, seed: {args.seed}, integrator: {args.integrator}")
    print(f"Underactuation ratio: {env.unwrapped.underactuation_ratio}:1")
    
    agent = PPOAgent(
        obs_dim=6, 
        action_dim=1, 
        lr=config.get('lr', 3e-4)
    )
    
    logger = ExperimentLogger(args.reward_type, args.seed)
    
    n_rollout_steps = config.get('n_rollout_steps', 2048)
    
    global_step = 0
    episodes_logged = 0

    while global_step < total_steps:
        # Update curriculum step
        if hasattr(reward_fn, 'update_step'):
            reward_fn.update_step(global_step)
            
        buffer, last_value = agent.collect_rollout(env, n_steps=n_rollout_steps)
        buffer.compute_advantages(last_value, gamma=config.get('gamma', 0.99), lam=config.get('gae_lambda', 0.95))
        
        agent.update(
            buffer,
            epochs=config.get('ppo_epochs', 10),
            batch_size=config.get('batch_size', 64),
            clip_eps=config.get('clip_eps', 0.2),
            vf_coef=config.get('vf_coef', 0.5),
            ent_coef=config.get('ent_coef', 0.01)
        )
        
        global_step += n_rollout_steps
        
        # Log newly finished episodes
        episodes = env.get_episodes()
        while episodes_logged < len(episodes):
            ep_data = episodes[episodes_logged]
            
            # Compute stats
            traj = [ep_data['trajectory']]
            angle_var = compute_oscillation(traj, last_n=1)
            lyap_sat = lyapunov_satisfaction_rate(traj)
            
            stats_dict = {
                'total_reward': ep_data['total_reward'],
                'ep_length': ep_data['length'],
                'angle_variance': angle_var,
                'lyapunov_satisfaction_rate': lyap_sat
            }
            logger.log_episode(episodes_logged, stats_dict)
            episodes_logged += 1
            
        # Clear buffer memory
        buffer.clear()
        
    # Save results and model
    logger.save()
    
    os.makedirs('checkpoints', exist_ok=True)
    checkpoint_path = f"checkpoints/{args.reward_type}_seed{args.seed}.pt"
    torch.save(agent.net.state_dict(), checkpoint_path)
    print(f"Saved model to {checkpoint_path}")

if __name__ == '__main__':
    train()
