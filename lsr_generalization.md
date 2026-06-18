# Computing LSR When the Exact Lyapunov Function is Unknown

The Lyapunov Satisfaction Rate (LSR) metric introduced in this paper measures the fraction of timesteps where the time derivative of a candidate Lyapunov function \( V(x) \) is negative along system trajectories — i.e., \( \dot{V}(x) < 0 \). In our work, \( V(x) \) is the total mechanical energy of the triple inverted pendulum, which is a natural Lyapunov function for this mechanical system. However, for general nonlinear dynamical systems where an exact energy function is unavailable, a practitioner must discover or approximate a suitable \( V(x) \). We outline three principled approaches.

## 1. Sum-of-Squares (SOS) Programming

When system dynamics are polynomial or can be approximated by a Taylor expansion, SOS programming (Parrilo, 2000) can automatically synthesize a polynomial Lyapunov candidate. The approach casts the search for \( V(x) \) as a semidefinite program: find a polynomial \( V(x) \) such that \( V(x) - \epsilon \|x\|^2 \) and \( -\dot{V}(x) - \epsilon \|x\|^2 \) are both SOS polynomials (for some small \( \epsilon > 0 \)). The DSOS/SDSOS relaxations scale to moderately high-dimensional systems by restricting the search space to diagonally dominant SOS polynomials, trading some expressiveness for computational tractability. Once \( V(x) \) is found, LSR is computed via finite-difference approximation along trajectories as in this paper.

## 2. Neural Lyapunov Functions

Chang et al. (2019) proposed learning a neural network \( V_\phi(x) \) parameterized by \( \phi \) that satisfies Lyapunov conditions. The network is trained to be positive definite (\( V_\phi(x) > 0 \) for \( x \neq 0 \), \( V_\phi(0) = 0 \)) and to have negative orbital derivative (\( \dot{V}_\phi(x) < 0 \)) on sampled state-space points. The training loss penalizes violations: \( \mathcal{L}(\phi) = \mathbb{E}_x[\max(0, \dot{V}_\phi(x)) + \max(0, -V_\phi(x))] \). After training, \( V_\phi \) is used exactly as our energy function to compute LSR — evaluating \( \dot{V}_\phi \) via finite differences along rollouts. This approach generalizes to systems where no analytic energy is known.

## 3. Data-Driven Approximation with Gaussian Processes

When even the dynamics are partially unknown, one can estimate a surrogate energy proxy from rollout data using Gaussian Process (GP) regression. Features such as squared positions and velocities (akin to mechanical energy) are extracted from trajectories, and a GP regressor is fit to predict the total "energy-like" quantity. The GP posterior mean serves as \( V(x) \), and its analytic gradient provides \( \dot{V}(x) \) without finite differences. This approach is particularly useful in model-free RL settings where the LSR metric is desired for post-hoc stability analysis without access to a dynamics model.

Each method trades off between formal guarantees (SOS), representational flexibility (neural), and data efficiency (GP), allowing practitioners to choose based on their system's structure and available prior knowledge.

**References:**
- Parrilo, P. A. (2000). *Structured Semidefinite Programs and Semialgebraic Geometry Methods in Robustness and Optimization*. PhD thesis, Caltech.
- Chang, Y., Roohi, N., & Gao, S. (2019). *Neural Lyapunov Control*. NeurIPS 2019.
