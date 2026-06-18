import numpy as np

def lyapunov_energy(state: np.ndarray) -> float:
    """
    Computes V(x) = KE + PE for the triple inverted pendulum.
    """
    m, L, g = 1.0, 0.5, 9.81
    theta = state[:3]
    theta_dot = state[3:]
    
    KE = 0.5 * m * (L**2) * np.sum(theta_dot**2)
    PE = m * g * L * np.sum(1 - np.cos(theta))
    
    return float(KE + PE)

def compute_dV_dt(trajectory: list) -> np.ndarray:
    """
    Computes finite differences of lyapunov_energy along a trajectory.
    dt = 0.02
    """
    if len(trajectory) < 2:
        return np.array([])
        
    energies = np.array([lyapunov_energy(state) for state in trajectory])
    dV = np.diff(energies)
    dt = 0.02
    dV_dt = dV / dt
    return dV_dt

def lyapunov_satisfaction_rate(trajectories: list) -> float:
    """
    Fraction of timesteps where dV/dt < 0, averaged over all trajectories.
    This is the paper's key theoretical metric.
    """
    satisfaction_rates = []
    
    for traj in trajectories:
        dV_dt = compute_dV_dt(traj)
        if len(dV_dt) > 0:
            rate = np.mean(dV_dt < 0)
            satisfaction_rates.append(rate)
            
    if not satisfaction_rates:
        return 0.0
    return float(np.mean(satisfaction_rates))
