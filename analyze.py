import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import glob
from typing import Dict

SUBTITLE: str = '(Underactuated: 1D action, 6D state)'

def load_data(results_dir: str = 'results') -> pd.DataFrame:
    """Load all CSV files from the results directory, including LQR, SAC, and PPO."""
    all_data = []
    for filepath in glob.glob(os.path.join(results_dir, '*.csv')):
        filename = os.path.basename(filepath)
        # Skip push test files
        if 'push_test' in filename:
            continue
        # Expected formats:
        #   PPO/SAC: {reward_type}_seed{seed}.csv
        #   LQR:     lqr_seed{seed}.csv
        base = filename.replace('.csv', '')
        if base.startswith('lqr'):
            # LQR baseline: lqr_seed{N}.csv
            parts = base.split('_seed')
            if len(parts) == 2:
                reward_type = 'lqr'
                seed = int(parts[1])
                df = _read_csv_with_metadata(filepath)
                df['reward_type'] = reward_type
                df['seed'] = seed
                all_data.append(df)
        elif '_seed' in base:
            parts = base.split('_seed')
            if len(parts) == 2:
                reward_type = parts[0]
                seed = int(parts[1])
                df = _read_csv_with_metadata(filepath)
                df['reward_type'] = reward_type
                df['seed'] = seed
                all_data.append(df)
    return pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

def _read_csv_with_metadata(filepath: str) -> pd.DataFrame:
    """Read CSV, skipping metadata comment lines starting with #."""
    return pd.read_csv(filepath, comment='#')

def plot_convergence(df: pd.DataFrame) -> None:
    """Plot smoothed learning curves for all reward types."""
    plt.figure(figsize=(10, 6))
    
    # Smooth the total_reward column
    df['smoothed_reward'] = df.groupby(['reward_type', 'seed'])['total_reward'].transform(
        lambda x: x.rolling(50, min_periods=1).mean()
    )
    
    # Custom palette: PPO colors + LQR black + SAC dotted variants
    palette = _build_palette(df['reward_type'].unique())
    linestyles = _build_linestyles(df['reward_type'].unique())
    
    ax = sns.lineplot(data=df, x='episode', y='smoothed_reward', hue='reward_type',
                      palette=palette, style='reward_type', dashes=linestyles)
    plt.title('Learning Curves by Reward Formulation')
    plt.suptitle(SUBTITLE, fontsize=9, y=0.98)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward (Smoothed)')
    plt.tight_layout()
    plt.savefig('figures/convergence_curves.png', dpi=300)
    plt.close()

def plot_oscillation(df: pd.DataFrame) -> pd.DataFrame:
    """Boxplot of steady-state angle variance by reward type."""
    # Take the last 100 episodes of each run to measure steady state oscillation
    max_episodes = df.groupby(['reward_type', 'seed'])['episode'].max().reset_index()
    
    steady_state_data = []
    for _, row in max_episodes.iterrows():
        rt = row['reward_type']
        s = row['seed']
        max_ep = row['episode']
        run_df = df[(df['reward_type'] == rt) & (df['seed'] == s) & (df['episode'] >= max_ep - 100)]
        mean_var = run_df['angle_variance'].mean()
        steady_state_data.append({'reward_type': rt, 'seed': s, 'angle_variance': mean_var})
        
    steady_df = pd.DataFrame(steady_state_data)
    
    plt.figure(figsize=(8, 6))
    palette = _build_palette(steady_df['reward_type'].unique())
    sns.boxplot(data=steady_df, x='reward_type', y='angle_variance', hue='reward_type',
                palette=palette, legend=False)
    plt.title('Steady-State Oscillation by Reward Formulation')
    plt.suptitle(SUBTITLE, fontsize=9, y=0.98)
    plt.xlabel('Reward Type')
    plt.ylabel('Angle Variance (Lower is Better)')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('figures/oscillation_boxplot.png', dpi=300)
    plt.close()
    return steady_df

def plot_lyapunov(df: pd.DataFrame, steady_df: pd.DataFrame) -> pd.DataFrame:
    """Scatter plot of Lyapunov satisfaction rate vs angle variance."""
    # Average Lyapunov satisfaction rate over the whole training run
    lyap_df = df.groupby(['reward_type', 'seed'])['lyapunov_satisfaction_rate'].mean().reset_index()
    
    merged_df = pd.merge(lyap_df, steady_df, on=['reward_type', 'seed'])
    
    plt.figure(figsize=(8, 6))
    palette = _build_palette(merged_df['reward_type'].unique())
    sns.scatterplot(data=merged_df, x='lyapunov_satisfaction_rate', y='angle_variance',
                    hue='reward_type', s=100, palette=palette)
    plt.title('Lyapunov Satisfaction vs. Stability')
    plt.suptitle(SUBTITLE, fontsize=9, y=0.98)
    plt.xlabel('Lyapunov Satisfaction Rate (dV/dt < 0)')
    plt.ylabel('Angle Variance (Log Scale)')
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig('figures/lyapunov_scatter.png', dpi=300)
    plt.close()
    
    return merged_df

def generate_push_test_figure(results_dir: str = 'results') -> None:
    """Plot push test recovery: mean recovery steps vs push magnitude."""
    os.makedirs('figures', exist_ok=True)
    
    all_push_data = []
    for filepath in glob.glob(os.path.join(results_dir, 'push_test_*.csv')):
        filename = os.path.basename(filepath)
        # Expected: push_test_{reward_type}_seed{N}.csv
        base = filename.replace('.csv', '').replace('push_test_', '')
        parts = base.split('_seed')
        if len(parts) != 2:
            continue
        reward_type, seed_str = parts
        seed = int(seed_str)
        df = pd.read_csv(filepath)
        df['reward_type'] = reward_type
        df['seed'] = seed
        all_push_data.append(df)
    
    if not all_push_data:
        print("No push test data found.")
        return
    
    push_df = pd.concat(all_push_data, ignore_index=True)
    
    plt.figure(figsize=(10, 6))
    palette = _build_palette(push_df['reward_type'].unique())
    
    for rt in push_df['reward_type'].unique():
        rt_data = push_df[push_df['reward_type'] == rt]
        grouped = rt_data.groupby('push_magnitude').agg(
            mean_recovery=('mean_recovery', 'mean'),
            std_recovery=('mean_recovery', 'std')
        ).reset_index()
        color = palette.get(rt, None)
        plt.plot(grouped['push_magnitude'], grouped['mean_recovery'],
                 marker='o', label=rt, color=color, linewidth=2)
        plt.fill_between(grouped['push_magnitude'],
                         grouped['mean_recovery'] - grouped['std_recovery'],
                         grouped['mean_recovery'] + grouped['std_recovery'],
                         alpha=0.2, color=color)
    
    plt.title('Push Test Recovery by Reward Formulation')
    plt.suptitle(SUBTITLE, fontsize=9, y=0.98)
    plt.xlabel('Push Magnitude')
    plt.ylabel('Mean Recovery Steps')
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/push_test_recovery.png', dpi=300)
    plt.close()
    print("Generated push_test_recovery.png")

def generate_phase_portrait(checkpoint_dir: str = 'checkpoints',
                            results_dir: str = 'results',
                            n_episodes: int = 20) -> None:
    """
    Generate a phase portrait for energy and sparse policies.

    Loads trained checkpoints, rolls out each policy for n_episodes,
    records theta1/theta1_dot, and plots with Lyapunov level sets.
    """
    import torch
    from rewards.energy import EnergyReward
    from rewards.sparse import SparseReward
    from envs.pendulum_env import TripleInvertedPendulumEnv
    from agent.ppo import PPOAgent
    
    os.makedirs('figures', exist_ok=True)
    
    m, L, g = 1.0, 0.5, 9.81
    
    def lyapunov_level(theta1, theta1_dot):
        """Compute V(theta1, 0, 0, theta1_dot, 0, 0) for contour lines."""
        KE = 0.5 * m * (L**2) * (theta1_dot**2)
        PE = m * g * L * (1 - np.cos(theta1))
        return KE + PE
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for ax_idx, reward_type in enumerate(['energy', 'sparse']):
        ax = axes[ax_idx]
        all_theta1 = []
        all_theta1_dot = []
        angle_variances = []
        
        for seed in range(5):
            ckpt_path = os.path.join(checkpoint_dir, f'{reward_type}_seed{seed}.pt')
            if not os.path.exists(ckpt_path):
                continue
            
            reward_fn = EnergyReward() if reward_type == 'energy' else SparseReward()
            env = TripleInvertedPendulumEnv(reward_fn=reward_fn)
            
            agent = PPOAgent(obs_dim=6, action_dim=1)
            agent.net.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
            agent.net.eval()
            
            for _ in range(n_episodes):
                obs, _ = env.reset()
                traj_theta1 = []
                traj_theta1_dot = []
                traj_states = []
                for _ in range(500):
                    action, _, _ = agent.select_action(obs, deterministic=True)
                    obs, _, terminated, _, _ = env.step(action)
                    traj_theta1.append(obs[0])
                    traj_theta1_dot.append(obs[3])
                    traj_states.append(obs.copy())
                    if terminated:
                        break
                all_theta1.append(traj_theta1)
                all_theta1_dot.append(traj_theta1_dot)
                # Compute mean angle variance across trajectory
                if traj_states:
                    arr = np.array(traj_states)
                    angle_variances.append(np.var(arr[:, :3]))
        
        if not all_theta1:
            continue
        
        # Plot trajectories
        for t1, t1d in zip(all_theta1, all_theta1_dot):
            ax.plot(t1, t1d, alpha=0.3, linewidth=0.5, color='steelblue')
        
        # Lyapunov level sets
        theta1_grid = np.linspace(-1.0, 1.0, 100)
        theta1_dot_grid = np.linspace(-2.0, 2.0, 100)
        T1, T1D = np.meshgrid(theta1_grid, theta1_dot_grid)
        V_grid = lyapunov_level(T1, T1D)
        
        levels = [0.05, 0.1, 0.2]
        ax.contour(T1, T1D, V_grid, levels=levels, colors='red', linestyles='dashed', linewidths=1.0)
        
        # Equilibrium point
        ax.plot(0, 0, 'r*', markersize=15, label='Equilibrium (0,0)')
        
        mean_var = np.mean(angle_variances) if angle_variances else 0.0
        ax.set_title(f'{reward_type.capitalize()}\nMean Angle Variance: {mean_var:.4f}')
        ax.set_xlabel(r'$\theta_1$ (rad)')
        ax.set_ylabel(r'$\dot{\theta}_1$ (rad/s)')
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-2.0, 2.0)
        ax.legend(loc='upper right')
    
    plt.suptitle(f'Phase Portrait — {SUBTITLE}', fontsize=11)
    plt.tight_layout()
    plt.savefig('figures/phase_portrait.png', dpi=300)
    plt.close()
    print("Generated phase_portrait.png")

def _build_palette(reward_types: np.ndarray) -> Dict[str, str]:
    """Build a color palette for reward types including LQR and SAC."""
    ppo_colors = {
        'distance': 'steelblue',
        'energy': 'darkorange',
        'sparse': 'forestgreen',
        'shaped_sparse': 'crimson',
    }
    palette = {}
    for rt in reward_types:
        rt_str = str(rt)
        if rt_str == 'lqr':
            palette[rt_str] = 'black'
        elif rt_str.startswith('sac_'):
            base = rt_str.replace('sac_', '')
            palette[rt_str] = ppo_colors.get(base, 'gray')
        elif rt_str in ppo_colors:
            palette[rt_str] = ppo_colors[rt_str]
        else:
            print(f"Warning: unknown reward type '{rt_str}', using gray.")
            palette[rt_str] = 'gray'
    return palette

def _build_linestyles(reward_types: np.ndarray) -> Dict[str, tuple]:
    """Build linestyles: LQR = dashed, SAC = dotted, PPO = solid."""
    styles = {}
    for rt in reward_types:
        rt_str = str(rt)
        if rt_str == 'lqr':
            styles[rt_str] = (5, 2)  # dashed
        elif rt_str.startswith('sac_'):
            styles[rt_str] = (1, 2)  # dotted
        else:
            styles[rt_str] = ''  # solid
    return styles

def analyze():
    os.makedirs('figures', exist_ok=True)
    df = load_data()
    if df.empty:
        print("No data found in results/ directory.")
        return
        
    print("Generating convergence_curves.png...")
    plot_convergence(df)
    
    print("Generating oscillation_boxplot.png...")
    steady_df = plot_oscillation(df)
    
    print("Generating lyapunov_scatter.png...")
    merged_df = plot_lyapunov(df, steady_df)
    
    print("\nSummary Statistics (Mean across seeds):")
    summary = merged_df.groupby('reward_type').agg({
        'angle_variance': ['mean', 'std'],
        'lyapunov_satisfaction_rate': ['mean', 'std']
    }).round(4)
    print(summary)
    
    print("\nGenerating push_test_recovery.png...")
    generate_push_test_figure()
    
    print("Generating phase_portrait.png...")
    generate_phase_portrait()

if __name__ == '__main__':
    analyze()
