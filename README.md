# Reward Shaping for Stability in Nonlinear Dynamical Systems

Research codebase for training PPO agents on a triple inverted pendulum with four reward formulations and measuring Lyapunov Satisfaction Rate (LSR) and steady-state angle variance.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run a single experiment
python train.py --reward_type energy --seed 0

# Run all experiments (4 reward types × 5 seeds)
python run_all_experiments.py

# Generate figures and summary statistics
python analyze.py
```

## Project Structure

```
reward_shaping_paper/
├── agent/              # PPO agent, Actor-Critic networks, rollout buffer
├── baselines/          # LQR and SAC baselines (Reviewer Fix 4)
├── configs/            # YAML configuration files
├── envs/               # Triple inverted pendulum environment, wrappers
├── metrics/            # Stability metrics, Lyapunov analysis, logger
├── rewards/            # Four reward formulations
├── train.py            # PPO training script
├── analyze.py          # Generate all paper figures
├── run_all_experiments.py  # Orchestrate all experiments
├── lsr_generalization.md   # Computing LSR without known Lyapunov (Fix 5)
└── requirements.txt
```

## Reviewer Fixes v2

The following five critical reviewer-requested improvements have been implemented:

### Fix 1: RK4 Integrator
- Replaced Euler integration with 4th-order Runge-Kutta (RK4) integrator
- Default integrator is `rk4` (4 substeps of 0.005s per 0.02s control step)
- Euler method preserved as `integrator='euler'`
- Physics derivatives factored into `_derivatives(state, action)` method
- **How to run:** `python train.py --reward_type energy --seed 0 --integrator rk4`
- **Integrator comparison:** `python run_all_experiments.py --integrator rk4` (also runs Euler comparison automatically)

### Fix 2: Underactuation Framing
- System explicitly documented as underactuated (6D state, 1D control → 6:1 ratio)
- Underactuation ratio logged on env creation and in train.py
- CSV output includes metadata comment `# underactuation_ratio=6`
- All figures annotated with subtitle "(Underactuated: 1D action, 6D state)"
- Config includes `underactuation_ratio`, `n_state_dims`, `n_action_dims`, and `system_description`

### Fix 3: Perturbation / Robustness Test
- `PushTestWrapper` applies configurable impulse to all three angular velocities
- `run_push_test()` sweeps push magnitudes [0.5, 1.0, 1.5, 2.0, 2.5] for 50 trials each
- Measures mean recovery steps and survival rate
- **How to run:** `python run_all_experiments.py` (includes push tests automatically)
- `generate_push_test_figure()` in analyze.py creates `figures/push_test_recovery.png`

### Fix 4: LQR Baseline + SAC Agent
- **LQR baseline** (`baselines/lqr.py`): Linearizes around x*=0 with numerical Jacobian, solves ARE via `scipy.linalg.solve_continuous_are`, runs 500 episodes
- **SAC baseline** (`baselines/sac.py`): Soft Actor-Critic with auto-tuned entropy, replay buffer (100k), 500k steps
- Both output CSVs with exactly the same column format as PPO
- LQR = dashed black, SAC = dotted with PPO color palette in figures
- **How to run LQR:** `python -m baselines.lqr --seed 0`
- **How to run SAC:** `python -m baselines.sac --reward_type energy --seed 0`

### Fix 5: Phase Portrait + LSR Generalization
- **Phase portrait** (`figures/phase_portrait.png`): theta1 vs theta1_dot trajectories for energy and sparse policies with Lyapunov level sets (V=0.05, 0.1, 0.2) and equilibrium marker
- **LSR generalization** (`lsr_generalization.md`): 200-300 word explainer covering SOS programming, neural Lyapunov functions, and GP-based data-driven approximation
- **How to generate:** `python analyze.py` (phase portrait generated automatically)

## CSV Format

All results use the same column format:

| episode | total_reward | ep_length | angle_variance | lyapunov_satisfaction_rate |

Additional columns for combined CSVs: `seed`, `reward_type`

## Dependencies

- Python ≥ 3.9
- PyTorch ≥ 2.0.0
- Gymnasium ≥ 0.29.0
- NumPy, SciPy, Matplotlib, Seaborn, Pandas, PyYAML
