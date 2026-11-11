"""Top-down car pixel-observation environment with drift-capable port-Hamiltonian dynamics.

Same design as ``data/point_mass.py`` — analytic batched dynamics as the single
source of truth, a pixel ``gym.Env`` around it, and matching collection helpers.

Dynamics (no bicycle model, no kinematic constraint): the car is a free planar
rigid body with *dynamic* tire forces, so it can understeer, oversteer and
slide sideways. State is canonical:

    q = (x, y, θ)          world position and heading
    p = (p_x, p_y, L)      world-frame linear momentum and angular momentum

    H(q, p) = |p_lin|² / 2m + L² / 2J + V_wall(x, y)

Because the momenta are world-frame, the Hamiltonian flow is canonical
(q̇ = M⁻¹p, ṗ = −∂V/∂q) — body-frame rotation of velocity never needs a
Coriolis term. Everything non-conservative enters as the port-Hamiltonian
terms

    ṗ = −∂V/∂q + G(q, a)·u_thr − R(q, p, a)·∂H/∂p

* Tires: two contact patches (front at +a, rear at −b along the body x-axis,
  front steered by δ). Patch i has lateral slip speed w_i = j_i·ν where
  ν = (u, v, r) is body-frame velocity and j_i is the patch's lateral Jacobian
  row. Its friction force is saturating, F = −F_max,i·tanh(w_i/v0), i.e. a
  state-dependent damping c_i(w_i) = F_max,i·tanh(w_i/v0)/w_i ≥ 0, so
  R = Σ c_i j_iᵀ j_i is PSD and tire forces only ever dissipate energy. When
  slip is large the force saturates and the car slides — that is the drift.
* Rear-wheel drive with a friction circle: throttle force F_x on the rear axle
  eats into the rear lateral grip, F_max,r → sqrt(F_max,r² − F_x²), so
  power-oversteer happens.
* Rolling resistance + quadratic aero drag on the longitudinal body axis, and a
  small yaw damping.
* V_wall: the same smooth quartic confining wall as ``data.point_mass``.

Integration is Strang splitting: half drift (exact, q += dt/2·M⁻¹p), full
momentum kick (RK4 on the dissipative + control force with q frozen), half
drift. ``analytic_car_step`` is used by the env and by the collectors alike.

Action is ``(throttle, steer)`` in [-1, 1]²; steer sets the front wheel angle
directly (δ = steer·δ_max).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pygame
import torch
from gymnasium import spaces
from tqdm import tqdm

from data.pendulum import PendulumMultiRolloutDataset as MultiRolloutDataset  # noqa: F401
from data.pendulum import PendulumStateDataset as StateDataset  # noqa: F401
from data.pendulum import preprocess_frame

# ── Physical constants (free choices for a toy car) ──────────────────────────
_DT = 0.05
_N_SUB = 4  # Strang substeps per env step (stiffest rate ≈ F_max/(m·v0) ≈ 12/s)
M = 1.0
J = 0.04  # yaw inertia (uniform 0.5×0.25 plate has 0.026; a bit higher for mass in the ends)
A_F = 0.15  # CoM -> front axle
B_R = 0.15  # CoM -> rear axle
F_MAX_FRONT = 4.0  # lateral grip limits; rear < front -> tends to oversteer
F_MAX_REAR = 3.0
V0 = 0.5  # tire slip-speed scale of tanh saturation
F_THROTTLE = 3.0  # max rear drive force
DELTA_MAX = 0.5  # max steering angle (rad)
C_ROLL = 0.1  # longitudinal rolling resistance
C_AERO = 0.1  # longitudinal quadratic drag (terminal speed ≈ sqrt(F_THROTTLE/C_AERO))
C_YAW = 0.02  # yaw damping
_L_WALL = 4.0  # half-width of the wall-free arena
_K_WALL = 50.0
CAR_LENGTH = 0.5  # rendered rectangle, world units (twice as long as wide)
CAR_WIDTH = 0.25


# ── Analytic (batched) dynamics ──────────────────────────────────────────────


def _grad_V(q_xy: torch.Tensor, k: float = _K_WALL, L: float = _L_WALL) -> torch.Tensor:
    """Per-axis soft quartic wall, as in ``data.point_mass._grad_V``. (..., 2) -> (..., 2)."""
    beyond = (q_xy.abs() - L).clamp_min(0.0)
    return k * torch.sign(q_xy) * beyond**3


def _rot(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cos(theta), torch.sin(theta)


def _tanc(w: torch.Tensor, v0: float = V0) -> torch.Tensor:
    """tanh(w/v0)/w, with its limit 1/v0 at w=0."""
    x = w / v0
    small = x.abs() < 1e-4
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, torch.full_like(x, 1.0 / v0), torch.tanh(safe) / (safe * v0))


def R_true(
    nu: torch.Tensor, throttle: torch.Tensor, steer: torch.Tensor
) -> torch.Tensor:
    """Body-frame dissipation matrix R(ν) such that the body-frame force is −R·ν.

    nu: (..., 3) = (u, v, r) body velocity; throttle, steer: (...,) in [-1, 1].
    Returns (..., 3, 3), symmetric PSD.
    """
    u, v, r = nu.unbind(-1)
    delta = steer * DELTA_MAX
    sd, cd = torch.sin(delta), torch.cos(delta)
    zero = torch.zeros_like(u)

    # lateral Jacobian rows j_i (w_i = j_i·ν)
    j_f = torch.stack([-sd, cd, A_F * cd], dim=-1)
    j_r = torch.stack([zero, torch.ones_like(u), -B_R * torch.ones_like(u)], dim=-1)
    w_f = (j_f * nu).sum(-1)
    w_r = (j_r * nu).sum(-1)

    # friction circle on the rear axle
    fx = throttle * F_THROTTLE
    fmax_r = (F_MAX_REAR**2 - fx**2).clamp_min(1e-2).sqrt()
    c_f = F_MAX_FRONT * _tanc(w_f)
    c_r = fmax_r * _tanc(w_r)

    R = c_f[..., None, None] * j_f[..., :, None] * j_f[..., None, :]
    R = R + c_r[..., None, None] * j_r[..., :, None] * j_r[..., None, :]
    long_diag = torch.stack([C_ROLL + C_AERO * u.abs(), zero, C_YAW + zero], dim=-1)
    return R + torch.diag_embed(long_diag)


def _kick_force(
    theta: torch.Tensor, p: torch.Tensor, throttle: torch.Tensor, steer: torch.Tensor
) -> torch.Tensor:
    """dp/dt from control + dissipation (no potential), world frame. p: (..., 3)."""
    c, s = _rot(theta)
    px, py, Lz = p.unbind(-1)
    # world momentum -> body velocity
    nu = torch.stack([(c * px + s * py) / M, (-s * px + c * py) / M, Lz / J], dim=-1)
    F_b = -(R_true(nu, throttle, steer) @ nu.unsqueeze(-1)).squeeze(-1)
    F_b = F_b + torch.stack(
        [throttle * F_THROTTLE, torch.zeros_like(throttle), torch.zeros_like(throttle)], dim=-1
    )
    fx, fy, tau = F_b.unbind(-1)
    return torch.stack([c * fx - s * fy, s * fx + c * fy, tau], dim=-1)


def analytic_car_step(
    q: torch.Tensor,
    p: torch.Tensor,
    a: torch.Tensor,
    dt: float = _DT,
    n_sub: int = _N_SUB,
    k: float = _K_WALL,
    L: float = _L_WALL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One env step of the car's port-Hamiltonian dynamics.

    q: (..., 3) = (x, y, θ); p: (..., 3) = (p_x, p_y, L_z) world-frame momenta;
    a: (..., 2) = (throttle, steer), clamped to [-1, 1]. Arbitrary batch shape.
    """
    a = a.clamp(-1.0, 1.0)
    throttle, steer = a[..., 0], a[..., 1]
    h = dt / n_sub
    inv_m = torch.tensor([1.0 / M, 1.0 / M, 1.0 / J], dtype=p.dtype, device=p.device)

    for _ in range(n_sub):
        q = q + (h / 2) * p * inv_m
        theta = q[..., 2]
        f = lambda pp: _kick_force(theta, pp, throttle, steer)  # noqa: E731
        wall = torch.cat([_grad_V(q[..., :2], k, L), torch.zeros_like(q[..., 2:])], dim=-1)
        k1 = f(p) - wall
        k2 = f(p + (h / 2) * k1) - wall
        k3 = f(p + (h / 2) * k2) - wall
        k4 = f(p + h * k3) - wall
        p = p + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        q = q + (h / 2) * p * inv_m
    return q, p


def body_velocity(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """(u, v, r): forward, lateral (left-positive) and yaw-rate velocities in the car frame."""
    c, s = _rot(q[..., 2])
    return torch.stack(
        [(c * p[..., 0] + s * p[..., 1]) / M, (-s * p[..., 0] + c * p[..., 1]) / M, p[..., 2] / J],
        dim=-1,
    )


def H_true(q: torch.Tensor, p: torch.Tensor, k: float = _K_WALL, L: float = _L_WALL) -> torch.Tensor:
    beyond = (q[..., :2].abs() - L).clamp_min(0.0)
    V = (0.25 * k * beyond**4).sum(-1)
    T = 0.5 * (p[..., :2] ** 2).sum(-1) / M + 0.5 * p[..., 2] ** 2 / J
    return T + V


def grad_H_true(
    q: torch.Tensor, p: torch.Tensor, k: float = _K_WALL, L: float = _L_WALL
) -> tuple[torch.Tensor, torch.Tensor]:
    gq = torch.cat([_grad_V(q[..., :2], k, L), torch.zeros_like(q[..., 2:])], dim=-1)
    gp = p * torch.tensor([1.0 / M, 1.0 / M, 1.0 / J], dtype=p.dtype, device=p.device)
    return gq, gp


# ── Pixel env ─────────────────────────────────────────────────────────────────


class CarPixelEnv(gym.Env):
    """Top-down car, (3, img_size, img_size) uint8 pixel observations.

    State is ``(x, y, θ, p_x, p_y, L_z)`` (see module docstring); ``step``
    calls ``analytic_car_step`` and returns reward 0.0 (physics-learning env,
    like ``PointMassPixelEnv``). The car is drawn as a blue rectangle (2:1) with a red
    stripe on its front edge so heading is visible. Action: ``(throttle, steer)``.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        img_size: int = 64,
        k: float = _K_WALL,
        L: float = _L_WALL,
        margin: float = 1.0,
        render_px: int = 200,
    ):
        super().__init__()
        self.img_size = img_size
        self.k, self.L = k, L
        self.half_extent = L + margin
        self.render_px = render_px
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0, high=255, shape=(3, img_size, img_size), dtype=np.uint8)
        self.state = np.zeros(6, dtype=np.float64)

    def _render_frame(self) -> np.ndarray:
        surf = pygame.Surface((self.render_px, self.render_px))
        surf.fill((255, 255, 255))
        x, y, th = self.state[:3]
        scale = self.render_px / (2 * self.half_extent)
        s, c = np.sin(th), np.cos(th)

        def to_px(lx: float, ly: float) -> tuple[float, float]:  # car frame -> screen
            wx, wy = x + c * lx - s * ly, y + s * lx + c * ly
            return ((wx + self.half_extent) * scale, (self.half_extent - wy) * scale)

        hl, hw = CAR_LENGTH / 2, CAR_WIDTH / 2
        pygame.draw.polygon(surf, (30, 30, 180), [to_px(hl, hw), to_px(-hl, hw), to_px(-hl, -hw), to_px(hl, -hw)])
        f = hl * 0.3  # front stripe
        pygame.draw.polygon(surf, (200, 40, 40), [to_px(hl, hw), to_px(hl - f, hw), to_px(hl - f, -hw), to_px(hl, -hw)])
        arr = pygame.surfarray.array3d(surf)
        return np.transpose(arr, (1, 0, 2))

    def _obs(self) -> np.ndarray:
        return (preprocess_frame(self._render_frame(), self.img_size) * 255).byte().numpy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.zeros(6, dtype=np.float64)
        return self._obs(), {}

    def set_state(self, x, y, theta, px=0.0, py=0.0, lz=0.0) -> np.ndarray:
        self.state = np.array([x, y, theta, px, py, lz], dtype=np.float64)
        return self._obs()

    def set_body_velocity(self, u: float, v: float, r: float) -> None:
        """Set momenta from body-frame (forward, lateral, yaw-rate) velocity at the current pose."""
        c, s = np.cos(self.state[2]), np.sin(self.state[2])
        self.state[3:] = [M * (c * u - s * v), M * (s * u + c * v), J * r]

    def step(self, action):
        q = torch.as_tensor(self.state[None, :3], dtype=torch.float64)
        p = torch.as_tensor(self.state[None, 3:], dtype=torch.float64)
        a = torch.as_tensor(np.asarray(action, dtype=np.float64)[None])
        q, p = analytic_car_step(q, p, a, k=self.k, L=self.L)
        self.state = torch.cat([q, p], dim=-1)[0].numpy().astype(np.float64)
        return self._obs(), 0.0, False, False, {}


# ── Seeding & collection ─────────────────────────────────────────────────────


def _random_seeds(n: int, L: float = _L_WALL, max_speed: float = 3.0) -> np.ndarray:
    """(x, y, θ, p_x, p_y, L_z) with random pose and a random body-frame velocity
    (including sideways, so slides are covered)."""
    xy = np.random.uniform(-L * 0.8, L * 0.8, size=(n, 2))
    th = np.random.uniform(-np.pi, np.pi, size=(n, 1))
    u = np.random.uniform(-max_speed, max_speed, size=(n, 1))
    v = np.random.uniform(-max_speed / 2, max_speed / 2, size=(n, 1))
    r = np.random.uniform(-3.0, 3.0, size=(n, 1))
    c, s = np.cos(th), np.sin(th)
    p = np.concatenate([M * (c * u - s * v), M * (s * u + c * v), J * r], axis=-1)
    return np.concatenate([xy, th, p], axis=-1)


def collect_seeded_random_rollouts(
    n_samples: int, rollout_len: int, img_size: int, max_speed: float = 3.0
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Short random-action rollouts from random seeds.

    Returns (frames (T+1,3,H,W) float [0,1], actions (T,2), states (T+1,6)) tuples.
    """
    seeds = _random_seeds(max(1, n_samples // rollout_len), max_speed=max_speed)
    env = CarPixelEnv(img_size=img_size)
    rollouts = []
    for seed in tqdm(seeds, desc="Collecting seeded random rollouts", dynamic_ncols=True):
        env.reset()
        obs = env.set_state(*map(float, seed))
        frames = [torch.from_numpy(obs).float() / 255.0]
        actions, states = [], [env.state.astype(np.float32).copy()]
        for _ in range(rollout_len):
            action = np.random.uniform(-1, 1, size=2).astype(np.float32)
            obs, *_ = env.step(action)
            frames.append(torch.from_numpy(obs).float() / 255.0)
            actions.append(action)
            states.append(env.state.astype(np.float32).copy())
        rollouts.append(
            (torch.stack(frames), torch.from_numpy(np.stack(actions)), torch.from_numpy(np.stack(states)))
        )
    return rollouts
