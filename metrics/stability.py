import numpy as np
import csv
import os
import argparse
import torch
from typing import Dict, List, Optional

def compute_convergence_episode(reward_history: list, threshold: float = -0.5, window: int = 20) -> int:
    """
    Returns the episode index where rolling mean reward first exceeds threshold 
    and stays above it for 'window' episodes. Returns -1 if it never converged.
    """
    if len(reward_history) < window:
        return -1
        
    rolling_mean = np.convolve(reward_history, np.ones(window)/window, mode='valid')
    
    for i in range(len(rolling_mean)):
        if np.all(rolling_mean[i:i+window] >= threshold):
            return i + window - 1
    return -1

def compute_oscillation(trajectories: list, last_n: int = 100) -> float:
    """
    Computes the variance of the joint angles over the last `last_n` episodes.
    trajectories: list of lists of states (each state is an array of size 6)
    """
    if len(trajectories) == 0:
        return 0.0
        
    eval_trajs = trajectories[-last_n:] if len(trajectories) >= last_n else trajectories
    
    # Collect all angles (first 3 elements of each state)
    angles = []
    for traj in eval_trajs:
        for state in traj:
            angles.append(state[:3])
            
    if not angles:
        return 0.0
        
    angles = np.array(angles)
    return float(np.var(angles))

def run_push_test(env, agent, n_trials=50, push_magnitudes=[0.5, 1.0, 1.5, 2.0, 2.5]):
    """
    Runs the push test sweeping over magnitudes.
    Returns: dict keyed by push_magnitude -> {'mean_recovery': float, 'survival_rate': float}
    """
    results = {}
    for push_mag in push_magnitudes:
        # Find the PushTestWrapper
        wrapper = env
        while hasattr(wrapper, 'env'):
            if hasattr(wrapper, 'min_push'):
                wrapper.min_push = push_mag
                wrapper.max_push = push_mag
                wrapper.perturb_step = 500
                break
            wrapper = wrapper.env
            
        recovery_times = []
        survivals = 0
        
        for _ in range(n_trials):
            obs, _ = env.reset()
            push_applied = False
            recovery_step = 500
            survived = False
            steps_post_push = 0
            
            # Run up to 1000 steps total (500 pre-push + 500 post-push)
            for step in range(1000):
                if hasattr(agent, 'select_action'):
                    # PPO Agent
                    action, _, _ = agent.select_action(obs, deterministic=True)
                else:
                    # LQR or SAC baselines
                    action = agent.predict(obs, deterministic=True)
                
                obs, _, terminated, truncated, info = env.step(action)
                
                if info.get('push_applied', False):
                    push_applied = True
                    info['push_applied'] = False # consume the flag
                
                if push_applied:
                    steps_post_push += 1
                    if recovery_step == 500 and np.all(np.abs(obs[:3]) < 0.15):
                        recovery_step = steps_post_push
                        
                    if steps_post_push >= 500:
                        survived = True
                        break
                        
                if terminated:
                    # Episode failed (fell over)
                    break
                    
            if survived:
                survivals += 1
            recovery_times.append(recovery_step)
            
        results[push_mag] = {
            'mean_recovery': float(np.mean(recovery_times)),
            'survival_rate': float(survivals / n_trials)
        }
        
    return results


def run_push_test_cli() -> None:
    """CLI entry point for push tests using saved checkpoints."""
    from envs.pendulum_env import TripleInvertedPendulumEnv
    from envs.wrappers import PushTestWrapper
    from agent.ppo import PPOAgent
    from rewards.distance import DistanceReward
    from rewards.energy import EnergyReward
    from rewards.sparse import SparseReward
    from rewards.shaped_sparse import ShapedSparseReward

    parser = argparse.ArgumentParser(description="Run push test using a saved checkpoint.")
    parser.add_argument('--reward_type', type=str, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--n_trials', type=int, default=50)
    args = parser.parse_args()

    # Build reward function
    reward_fn_map = {
        'distance': DistanceReward(),
        'energy': EnergyReward(),
        'sparse': SparseReward(),
        'shaped_sparse': ShapedSparseReward(total_steps=500000),
    }
    reward_fn = reward_fn_map.get(args.reward_type, EnergyReward())

    # Create env and wrap with PushTestWrapper
    base_env = TripleInvertedPendulumEnv(reward_fn=reward_fn)
    env = PushTestWrapper(base_env)

    # Load PPO agent
    agent = PPOAgent(obs_dim=6, action_dim=1)
    agent.net.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    agent.net.eval()

    # Run push test
    push_magnitudes = [0.5, 1.0, 1.5, 2.0, 2.5]
    results = run_push_test(env, agent, n_trials=args.n_trials,
                            push_magnitudes=push_magnitudes)

    # Save results
    os.makedirs('results', exist_ok=True)
    filepath = f'results/push_test_{args.reward_type}_seed{args.seed}.csv'
    with open(filepath, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['push_magnitude', 'mean_recovery', 'survival_rate'])
        for mag, res in results.items():
            writer.writerow([mag, res['mean_recovery'], res['survival_rate']])

    print(f"Saved push test results to {filepath}")


if __name__ == '__main__':
    run_push_test_cli()
