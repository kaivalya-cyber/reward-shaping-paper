"""run_all_experiments.py

Orchestrates all experiments for the paper: PPO training, integrator comparison,
LQR baseline, SAC baseline, and push tests.
"""
import multiprocessing
import subprocess
import sys
import os
import argparse
from typing import List, Tuple


def run_experiment(args: Tuple[str, int, str]) -> None:
    """Run a single PPO training experiment."""
    reward_type, seed, integrator = args
    print(f"Starting {reward_type} seed {seed} (integrator={integrator})...")
    subprocess.run(
        [sys.executable, 'train.py', '--reward_type', reward_type,
         '--seed', str(seed), '--integrator', integrator],
        check=True
    )
    print(f"Finished {reward_type} seed {seed}.")


def run_lqr_experiment(seed: int) -> None:
    """Run a single LQR baseline experiment."""
    print(f"Starting LQR baseline seed {seed}...")
    subprocess.run(
        [sys.executable, '-m', 'baselines.lqr', '--seed', str(seed)],
        check=True
    )
    print(f"Finished LQR seed {seed}.")


def run_sac_experiment(args: Tuple[str, int]) -> None:
    """Run a single SAC baseline experiment."""
    reward_type, seed = args
    print(f"Starting SAC {reward_type} seed {seed}...")
    subprocess.run(
        [sys.executable, '-m', 'baselines.sac', '--reward_type', reward_type,
         '--seed', str(seed)],
        check=True
    )
    print(f"Finished SAC {reward_type} seed {seed}.")


def run_push_test_experiment(args: Tuple[str, int]) -> None:
    """Run push test for a given reward_type and seed using the saved checkpoint."""
    reward_type, seed = args
    checkpoint_path = f"checkpoints/{reward_type}_seed{seed}.pt"
    if not os.path.exists(checkpoint_path):
        print(f"WARNING: Checkpoint {checkpoint_path} not found. Skipping push test.")
        return
    print(f"Running push test for {reward_type} seed {seed}...")
    subprocess.run(
        [sys.executable, '-m', 'metrics.stability', '--reward_type', reward_type,
         '--seed', str(seed), '--checkpoint', checkpoint_path],
        check=True
    )
    print(f"Finished push test {reward_type} seed {seed}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all experiments for Reward Shaping paper.")
    parser.add_argument('--integrator', type=str, default='rk4', choices=['euler', 'rk4'],
                        help='Integrator for PPO training (default: rk4).')
    parser.add_argument('--skip_ppo', action='store_true', help='Skip PPO training.')
    parser.add_argument('--skip_lqr', action='store_true', help='Skip LQR baseline.')
    parser.add_argument('--skip_sac', action='store_true', help='Skip SAC baseline.')
    parser.add_argument('--skip_pushtest', action='store_true', help='Skip push tests.')
    parser.add_argument('--skip_integrator', action='store_true',
                        help='Skip integrator comparison experiment.')
    args_parsed = parser.parse_args()

    os.makedirs('results', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)

    reward_types: List[str] = ['distance', 'energy', 'sparse', 'shaped_sparse']
    seeds: List[int] = [0, 1, 2, 3, 4]

    # ── PPO Training ──────────────────────────────────────────────────────
    if not args_parsed.skip_ppo:
        print("=" * 60)
        print(f"Running PPO training with integrator={args_parsed.integrator}")
        print("=" * 60)
        tasks = [(rt, s, args_parsed.integrator) for rt in reward_types for s in seeds]
        with multiprocessing.Pool(processes=4) as pool:
            pool.map(run_experiment, tasks)
        print("All PPO experiments finished!")

    # ── Integrator Comparison (Euler vs RK4 on energy reward) ─────────────
    if not args_parsed.skip_integrator:
        print("=" * 60)
        print("Running integrator comparison (Euler vs RK4 on energy reward)")
        print("=" * 60)
        comp_dir = 'results/integrator_comparison'
        os.makedirs(comp_dir, exist_ok=True)
        for integrator in ['euler', 'rk4']:
            for seed in seeds:
                out_name = f'{comp_dir}/energy_{integrator}_seed{seed}'
                print(f"Running energy, integrator={integrator}, seed={seed}...")
                subprocess.run(
                    [sys.executable, 'train.py', '--reward_type', 'energy',
                     '--seed', str(seed), '--integrator', integrator],
                    check=True
                )
                # Move results to comparison dir
                src = f'results/energy_seed{seed}.csv'
                dst = f'{comp_dir}/energy_{integrator}_seed{seed}.csv'
                if os.path.exists(src):
                    os.rename(src, dst)
                ckpt_src = f'checkpoints/energy_seed{seed}.pt'
                ckpt_dst = f'checkpoints/energy_{integrator}_seed{seed}.pt'
                if os.path.exists(ckpt_src):
                    os.rename(ckpt_src, ckpt_dst)
        print("Integrator comparison finished!")

    # ── LQR Baseline ─────────────────────────────────────────────────────
    if not args_parsed.skip_lqr:
        print("=" * 60)
        print("Running LQR baseline")
        print("=" * 60)
        tasks_lqr = [(s,) for s in seeds]
        with multiprocessing.Pool(processes=min(5, len(tasks_lqr))) as pool:
            pool.starmap(run_lqr_experiment, tasks_lqr)
        print("LQR baseline finished!")

    # ── SAC Baseline ─────────────────────────────────────────────────────
    if not args_parsed.skip_sac:
        print("=" * 60)
        print("Running SAC baseline")
        print("=" * 60)
        tasks_sac = [(rt, s) for rt in reward_types for s in seeds]
        with multiprocessing.Pool(processes=4) as pool:
            pool.map(run_sac_experiment, tasks_sac)
        print("SAC baseline finished!")

    # ── Push Tests ───────────────────────────────────────────────────────
    if not args_parsed.skip_pushtest:
        print("=" * 60)
        print("Running push tests")
        print("=" * 60)
        tasks_push = [(rt, s) for rt in reward_types for s in seeds]
        with multiprocessing.Pool(processes=4) as pool:
            pool.map(run_push_test_experiment, tasks_push)
        print("Push tests finished!")

    print("\nAll experiments completed!")


if __name__ == '__main__':
    main()
