"""baselines/lqr.py

Linear Quadratic Regulator baseline linearized around the upright equilibrium x* = 0.

Computes the Jacobian df/dx numerically, solves the Algebraic Riccati Equation with
scipy.linalg.solve_continuous_are, and rolls out the deterministic policy.

Output format matches PPO CSVs exactly so analyze.py can load without modification.
"""
import argparse
import os
import csv

import numpy as np
from scipy.linalg import solve_continuous_are

from envs.pendulum_env import TripleInvertedPendulumEnv
from rewards.energy import EnergyReward
from metrics.stability import compute_oscillation
from metrics.lyapunov import lyapunov_satisfaction_rate


class LQRController:
    """LQR controller linearized around x* = 0 for the triple inverted pendulum."""

    def __init__(self):
        self.m: float = 1.0
        self.L: float = 0.5
        self.g: float = 9.81
        self.dt: float = 0.02
        self.action_limit: float = 2.0

        # LQR cost matrices
        Q: np.ndarray = np.diag([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
        R: np.ndarray = np.array([[0.1]])

        # Compute linearization at x=0
        A, B = self._linearize()
        self.K: np.ndarray = self._solve_riccati(A, B, Q, R)

    def _derivatives(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Compute state derivatives f(x, u) at a given state and action."""
        t = state[:3]
        td = state[3:]
        tdd = (action[0] - self.m * self.g * self.L * np.sin(t)) / (self.m * self.L**2)
        return np.concatenate([td, tdd])

    def _linearize(self, epsilon: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        """
        Numerically compute Jacobians A = df/dx and B = df/du at x* = 0, u* = 0.

        A is 6x6, B is 6x1.
        """
        x0: np.ndarray = np.zeros(6, dtype=np.float64)
        u0: np.ndarray = np.zeros(1, dtype=np.float64)
        f0: np.ndarray = self._derivatives(x0, u0)

        A: np.ndarray = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            x_pert = x0.copy()
            x_pert[i] += epsilon
            f_pert = self._derivatives(x_pert, u0)
            A[:, i] = (f_pert - f0) / epsilon

        B: np.ndarray = np.zeros((6, 1), dtype=np.float64)
        u_pert = u0.copy()
        u_pert[0] += epsilon
        f_pert = self._derivatives(x0, u_pert)
        B[:, 0] = (f_pert - f0) / epsilon

        return A, B

    def _solve_riccati(self, A: np.ndarray, B: np.ndarray,
                       Q: np.ndarray, R: np.ndarray) -> np.ndarray:
        """Solve the continuous-time Algebraic Riccati Equation and return K."""
        P: np.ndarray = solve_continuous_are(A, B, Q, R)
        R_inv: np.ndarray = np.linalg.inv(R)
        K: np.ndarray = R_inv @ B.T @ P  # shape (1, 6)
        return K

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """LQR control law: u = -K @ x, clipped to action limits."""
        u: np.ndarray = -self.K @ obs  # shape (1,)
        u = np.clip(u, -self.action_limit, self.action_limit)
        return u


def run_lqr(seed: int, n_episodes: int = 500) -> None:
    """Run LQR baseline for n_episodes and save results as CSV."""
    controller = LQRController()

    # Use a dummy reward function for env initialization (not needed for LQR)
    reward_fn = EnergyReward()
    env = TripleInvertedPendulumEnv(reward_fn=reward_fn)

    fieldnames = ['episode', 'total_reward', 'ep_length', 'angle_variance',
                  'lyapunov_satisfaction_rate']

    os.makedirs('results', exist_ok=True)
    filepath: str = f'results/lqr_seed{seed}.csv'

    with open(filepath, mode='w', newline='') as csvfile:
        csvfile.write("# underactuation_ratio=6\n")
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for ep in range(n_episodes):
            obs, _ = env.reset(seed=seed + ep * 1000)
            trajectory: list = [obs.copy()]
            total_reward: float = 0.0
            ep_length: int = 0

            for _ in range(1000):
                action: np.ndarray = controller.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                trajectory.append(obs.copy())
                total_reward += float(reward)
                ep_length += 1
                if terminated or truncated:
                    break

            angle_var: float = compute_oscillation([trajectory], last_n=1)
            lyap_sat: float = lyapunov_satisfaction_rate([trajectory])

            writer.writerow({
                'episode': ep,
                'total_reward': total_reward,
                'ep_length': ep_length,
                'angle_variance': angle_var,
                'lyapunov_satisfaction_rate': lyap_sat,
            })

            if ep % 50 == 0:
                print(f"[lqr | seed {seed}] Episode {ep:05d} | "
                      f"Reward: {total_reward:8.2f} | "
                      f"Len: {ep_length:4d} | "
                      f"Lyap Sat: {lyap_sat:.3f}")

    print(f"Saved LQR results to {filepath}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LQR baseline for triple inverted pendulum.")
    parser.add_argument('--seed', type=int, required=True, help='Random seed.')
    parser.add_argument('--n_episodes', type=int, default=500,
                        help='Number of evaluation episodes.')
    args = parser.parse_args()
    run_lqr(seed=args.seed, n_episodes=args.n_episodes)


if __name__ == '__main__':
    main()
