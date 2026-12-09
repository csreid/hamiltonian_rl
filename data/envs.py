"""Data-generation environments for the generic two-stage experiment.

``experiments/two_stage.py`` (pixels -> contrastive position chart -> finite-
difference velocity -> port-Hamiltonian dynamics) talks to an environment only
through ``TwoStageEnv``. To run the pipeline on a new system, subclass it,
fill in the methods, and add the class to ``ENVS``.

Conventions:
  states   (T+1, 2·q_dim) float32 — q in the first q_dim columns, then whatever
           the env's own momentum-like coordinates are (``velocity`` turns a
           state into the true q̇, which is what finite differences estimate)
  actions  (T, control_dim) float32
  frames   (N, 3, H, W) float in [0, 1], rendered from positions alone

``periodic`` marks which position coordinates are angles (period 2π). The
experiment only uses how many there are, to give the chart one circle per
angle, and evaluates the circles against the true angles. Angles in the
states may be unwrapped (continuous in time); ``render`` and
``sample_positions`` must accept any real angle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
import torch

from data import car as _car
from data import drone as _drone
from data.pendulum import _DRAG_COEFF as _PEND_DRAG
from data.pendulum import _DT as _PEND_DT
from data.pendulum import H_true as _pend_H_true
from data.pendulum import PendulumPixelEnv
from data.pendulum import collect_state_data as _pend_collect
from data.point_mass import _DRAG_COEFF as _PM_DRAG
from data.point_mass import _DT as _PM_DT
from data.point_mass import _K_WALL as _PM_K_WALL
from data.point_mass import _L_WALL as _PM_L_WALL
from data.point_mass import _U_MAX as _PM_U_MAX
from data.point_mass import _random_seeds as _pm_random_seeds
from data.point_mass import analytic_point_mass_step


@dataclass
class TwoStageEnv:
    """Interface the two-stage experiment needs. Dataclass fields are the env's
    tunable parameters (set from the CLI with ``--env-kw``)."""

    # Fixed facts about the system (ClassVars, so --env-kw cannot change them).
    name: ClassVar[str]
    q_dim: ClassVar[int]
    control_dim: ClassVar[int]
    dt: ClassVar[float]
    periodic: ClassVar[tuple[bool, ...]]  # per position coordinate: True for an angle
    physics: ClassVar[str | None] = None  # key into models._PHYSICS_REGISTRY; enables canonical h/r/b sources
    energy_names: ClassVar[tuple[str, ...]]  # one per energy_components column

    def params(self) -> dict:
        return asdict(self)

    def collect(self, n_episodes: int, max_steps: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Episodes of (states (T+1, 2·q_dim), actions (T, control_dim)). Uses the global RNGs."""
        raise NotImplementedError

    def render(self, q: torch.Tensor, img_size: int) -> torch.Tensor:
        """(N, q_dim) positions -> (N, 3, H, W) float frames in [0, 1], on q's device."""
        raise NotImplementedError

    def sample_positions(self, n: int, g: torch.Generator) -> torch.Tensor:
        """(n, q_dim) positions covering the region stage 1 should chart (jitter-pair anchors, probes)."""
        raise NotImplementedError

    def velocity(self, states: torch.Tensor) -> torch.Tensor:
        """(..., 2·q_dim) states -> (..., q_dim) true q̇."""
        raise NotImplementedError

    def energy_components(self, states: torch.Tensor) -> np.ndarray:
        """(T, 2·q_dim) states -> (T, k) energy terms that sum to the true energy.

        Split along any energetically decoupled subsystems (e.g. per axis), since
        theory then allows the learned H a separate scale per component."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 2-DoF point mass in a quartic-walled box (data.point_mass)
# ---------------------------------------------------------------------------


@dataclass
class PointMassEnv(TwoStageEnv):
    """``data.point_mass`` physics with a continuous anti-aliased torch renderer.

    The renderer matches ``PointMassPixelEnv``'s scene (white background, disc
    of radius 0.15 in colour (30, 30, 180), frame extent ±(L + margin),
    world-up = screen-up). The pygame env draws at integer pixel centres,
    which quantises position to 0.03 world units and puts up to ±0.3 units/s of
    noise into finite-difference velocity at Δt = 0.05; this one is continuous
    in q and fast enough to render contrastive pairs on the fly.
    """

    name: ClassVar[str] = "point_mass"
    q_dim: ClassVar[int] = 2
    control_dim: ClassVar[int] = 2
    dt: ClassVar[float] = _PM_DT
    periodic: ClassVar[tuple[bool, ...]] = (False, False)
    physics: ClassVar[str | None] = "point_mass"
    energy_names: ClassVar[tuple[str, ...]] = ("x", "y")

    damping: float = 0.0
    drag: float = _PM_DRAG
    wall_stiffness: float = _PM_K_WALL
    wall_L: float = _PM_L_WALL
    u_max: float = _PM_U_MAX
    max_speed: float = 4.0
    pos_box: float = 2.9  # sample_positions: uniform on [-pos_box, pos_box]²
    margin: float = 1.0
    radius: float = 0.15

    def collect(self, n_episodes, max_steps):
        seeds = _pm_random_seeds(n_episodes, L=self.wall_L, max_speed=self.max_speed)
        q = torch.as_tensor(seeds[:, :2].copy(), dtype=torch.float64)
        p = torch.as_tensor(seeds[:, 2:].copy(), dtype=torch.float64)
        U = torch.empty(n_episodes, max_steps, 2, dtype=torch.float64).uniform_(-self.u_max, self.u_max)
        states = [torch.cat([q, p], -1)]
        for t in range(max_steps):
            q, p = analytic_point_mass_step(q, p, U[:, t], dt=self.dt, damping=self.damping, drag=self.drag,
                                            k=self.wall_stiffness, L=self.wall_L, u_max=self.u_max)
            states.append(torch.cat([q, p], -1))
        S, A = torch.stack(states, 1).float(), U.float()
        return [(S[i].clone(), A[i].clone()) for i in range(n_episodes)]

    def render(self, q, img_size):
        half = self.wall_L + self.margin
        w = 2 * half / img_size
        c = -half + (torch.arange(img_size, device=q.device, dtype=q.dtype) + 0.5) * w
        gx = c.view(1, 1, -1)          # world x of column j
        gy = c.flip(0).view(1, -1, 1)  # world y of row i (row 0 = top)
        d = torch.sqrt((gx - q[:, 0].view(-1, 1, 1)) ** 2 + (gy - q[:, 1].view(-1, 1, 1)) ** 2)
        cov = ((self.radius - d) / w + 0.5).clamp(0.0, 1.0).unsqueeze(1)  # pixel coverage of the disc
        col = torch.tensor([30.0, 30.0, 180.0], device=q.device, dtype=q.dtype).view(1, 3, 1, 1) / 255.0
        return 1.0 - cov * (1.0 - col)

    def sample_positions(self, n, g):
        return (torch.rand(n, 2, generator=g) * 2 - 1) * self.pos_box

    def velocity(self, states):
        return states[..., 2:]  # unit mass: p = v

    def energy_components(self, states):
        q, v = states[:, :2], states[:, 2:]
        V = 0.25 * self.wall_stiffness * (q.abs() - self.wall_L).clamp_min(0.0) ** 4
        return (0.5 * v**2 + V).numpy()


# ---------------------------------------------------------------------------
# Torque-controlled pendulum (data.pendulum), one angle
# ---------------------------------------------------------------------------


@dataclass
class PendulumEnv(TwoStageEnv):
    """``data.pendulum`` state collector (energy pumping + PD near the top, with
    ε-random actions) and Pendulum-v1's own renderer.

    Rendering goes through a table of ``render_table_size`` pre-rendered angles
    on a uniform grid (nearest neighbour), as in ``pendulum_two_stage.py``: the
    render doesn't depend on θ̇, gym renders at ~3.4 ms/frame, and at 8192
    entries the quantisation (0.77 mrad) is far below a pixel at 64×64.
    """

    name: ClassVar[str] = "pendulum"
    q_dim: ClassVar[int] = 1
    control_dim: ClassVar[int] = 1
    dt: ClassVar[float] = _PEND_DT
    periodic: ClassVar[tuple[bool, ...]] = (True,)
    physics: ClassVar[str | None] = "pendulum"
    energy_names: ClassVar[tuple[str, ...]] = ("total",)

    damping: float = 0.0
    drag: float = _PEND_DRAG
    epsilon: float = 0.1  # fraction of steps with a uniform random action
    energy_k: float = 1.0
    render_table_size: int = 8192

    def __post_init__(self):
        self._tables: dict[tuple[int, str], torch.Tensor] = {}  # not a field, so not in params()

    def collect(self, n_episodes, max_steps):
        eps = _pend_collect(n_episodes=n_episodes, epsilon=self.epsilon, max_steps=max_steps,
                            energy_k=self.energy_k, damping=self.damping, drag=self.drag)
        return [(s, a.unsqueeze(-1)) for s, a in eps]  # actions (T,) -> (T, 1)

    def _table(self, img_size: int, device: torch.device) -> torch.Tensor:
        key = (img_size, str(device))
        if key not in self._tables:
            import os

            from tqdm import tqdm

            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
            cpu = next((t for (sz, _), t in self._tables.items() if sz == img_size), None)
            if cpu is None:
                env = PendulumPixelEnv(img_size=img_size)
                env.reset()
                n = self.render_table_size
                th = -np.pi + 2 * np.pi * np.arange(n) / n
                cpu = torch.stack([torch.from_numpy(env.set_state(float(t), 0.0))
                                   for t in tqdm(th, desc="Rendering pendulum angle table")])
                env.close()
            self._tables[key] = cpu.to(device)  # uint8 (n, 3, H, W)
        return self._tables[key]

    def render(self, q, img_size):
        table = self._table(img_size, q.device)
        n = len(table)
        idx = torch.round((q[:, 0] + np.pi) / (2 * np.pi / n)).long() % n
        return table[idx].to(q.dtype) / 255.0

    def sample_positions(self, n, g):
        return (torch.rand(n, 1, generator=g) * 2 - 1) * np.pi

    def velocity(self, states):
        return states[..., 1:]

    def energy_components(self, states):
        return _pend_H_true(states[:, :1], states[:, 1:]).numpy()


# ---------------------------------------------------------------------------
# Top-down drifting car (data.car): (x, y) flat, heading θ an angle
# ---------------------------------------------------------------------------


def _box_coverage(lx: torch.Tensor, ly: torch.Tensor, cx: float, hx: float, hy: float, w: float) -> torch.Tensor:
    """Anti-aliased coverage of the box |lx − cx| ≤ hx, |ly| ≤ hy (box-frame coordinates).

    Uses the box's max-norm distance (exact on edges, slightly rounded at the
    corners): coverage ≈ clamp(−sd/w + ½, 0, 1), continuous in the pose.
    """
    sd = torch.maximum((lx - cx).abs() - hx, ly.abs() - hy)
    return (-sd / w + 0.5).clamp(0.0, 1.0)


@dataclass
class CarEnv(TwoStageEnv):
    """``data.car``: a free planar rigid body with saturating tire forces, so it
    can understeer, oversteer and drift. q = (x, y, θ); p = (p_x, p_y, L_z) are
    world-frame momenta, so q̇ = (p_x/M, p_y/M, L_z/J).

    Episodes: random seeds (``data.car._random_seeds``: random pose and body-
    frame velocity, sideways included), then uniform random (throttle, steer)
    actions, each held for ``action_hold`` steps, stepped for every episode at
    once with ``analytic_car_step``.

    Rendering: a torch renderer of ``CarPixelEnv``'s scene (white background,
    blue 2:1 rectangle with a red stripe on its front edge so heading is
    visible, frame extent ±(L + margin), world-up = screen-up), anti-aliased
    and continuous in the pose. At 64×64 and draw_scale 1 the car is about
    3×1.6 px with a half-pixel stripe, which leaves heading barely
    resolvable, so ``draw_scale`` (default 2) enlarges the drawn car; it is
    purely visual. ``--img-size 128`` is the other lever.

    Stage 2 caveat: throttle acts along the body axis (an input matrix that
    depends on θ) and steering enters through the tire dissipation R(q, p, a),
    so ``HamiltonianFlowModel``'s constant B cannot represent the true control
    path. There is no canonical car physics in the model registry either.
    """

    name: ClassVar[str] = "car"
    q_dim: ClassVar[int] = 3
    control_dim: ClassVar[int] = 2
    dt: ClassVar[float] = _car._DT
    periodic: ClassVar[tuple[bool, ...]] = (False, False, True)
    physics: ClassVar[str | None] = None
    energy_names: ClassVar[tuple[str, ...]] = ("x", "y", "yaw")

    wall_stiffness: float = _car._K_WALL
    wall_L: float = _car._L_WALL
    max_speed: float = 3.0  # seed body-frame speed range (lateral is half, yaw rate ±3 rad/s)
    action_hold: int = 1  # steps each random action is held
    pos_box: float = 3.2  # sample_positions: (x, y) uniform on [-pos_box, pos_box]² (seeds use 0.8·L)
    margin: float = 1.0
    draw_scale: float = 2.0

    def collect(self, n_episodes, max_steps):
        seeds = torch.as_tensor(_car._random_seeds(n_episodes, L=self.wall_L, max_speed=self.max_speed))
        q, p = seeds[:, :3].clone(), seeds[:, 3:].clone()
        n_draw = -(-max_steps // self.action_hold)
        U = torch.empty(n_episodes, n_draw, 2, dtype=torch.float64).uniform_(-1.0, 1.0)
        U = U.repeat_interleave(self.action_hold, dim=1)[:, :max_steps]
        states = [torch.cat([q, p], -1)]
        for t in range(max_steps):
            q, p = _car.analytic_car_step(q, p, U[:, t], k=self.wall_stiffness, L=self.wall_L)
            states.append(torch.cat([q, p], -1))
        S, A = torch.stack(states, 1).float(), U.float()
        return [(S[i].clone(), A[i].clone()) for i in range(n_episodes)]

    def render(self, q, img_size):
        half = self.wall_L + self.margin
        w = 2 * half / img_size
        c = -half + (torch.arange(img_size, device=q.device, dtype=q.dtype) + 0.5) * w
        gx = c.view(1, 1, -1)          # world x of column j
        gy = c.flip(0).view(1, -1, 1)  # world y of row i (row 0 = top)
        dx, dy = gx - q[:, 0].view(-1, 1, 1), gy - q[:, 1].view(-1, 1, 1)
        cth, sth = torch.cos(q[:, 2]).view(-1, 1, 1), torch.sin(q[:, 2]).view(-1, 1, 1)
        lx, ly = cth * dx + sth * dy, -sth * dx + cth * dy  # pixel centre in the car frame
        hl = 0.5 * _car.CAR_LENGTH * self.draw_scale
        hw = 0.5 * _car.CAR_WIDTH * self.draw_scale
        f = 0.3 * hl  # front stripe depth, as in CarPixelEnv
        body = _box_coverage(lx, ly, 0.0, hl, hw, w).unsqueeze(1)
        stripe = _box_coverage(lx, ly, hl - f / 2, f / 2, hw, w).unsqueeze(1)
        blue = torch.tensor([30.0, 30.0, 180.0], device=q.device, dtype=q.dtype).view(1, 3, 1, 1) / 255.0
        red = torch.tensor([200.0, 40.0, 40.0], device=q.device, dtype=q.dtype).view(1, 3, 1, 1) / 255.0
        img = 1.0 - body * (1.0 - blue)
        return img * (1.0 - stripe) + red * stripe

    def sample_positions(self, n, g):
        xy = (torch.rand(n, 2, generator=g) * 2 - 1) * self.pos_box
        th = (torch.rand(n, 1, generator=g) * 2 - 1) * np.pi
        return torch.cat([xy, th], -1)

    def velocity(self, states):
        inv_m = torch.tensor([1.0 / _car.M, 1.0 / _car.M, 1.0 / _car.J], dtype=states.dtype, device=states.device)
        return states[..., 3:] * inv_m

    def energy_components(self, states):
        xy, p = states[:, :2], states[:, 3:]
        V = 0.25 * self.wall_stiffness * (xy.abs() - self.wall_L).clamp_min(0.0) ** 4
        T_lin = 0.5 * p[:, :2] ** 2 / _car.M
        T_yaw = 0.5 * p[:, 2:] ** 2 / _car.J
        return torch.cat([T_lin + V, T_yaw], -1).numpy()


# ---------------------------------------------------------------------------
# Quadrotor with an onboard camera (data.drone): (x, y, z, roll, pitch) flat,
# yaw an angle; MuJoCo renders the FPV view of a textured room
# ---------------------------------------------------------------------------


@dataclass
class DroneEnv(TwoStageEnv):
    """``data.drone``: analytic SE(3) rigid-body quadrotor, egocentric camera.

    q = (x, y, z, roll, pitch, yaw) (ZYX Euler; yaw unwrapped in the states);
    the momentum columns are (P_world, Π_body), and ``velocity`` maps them to
    the true q̇ through the Euler-rate kinematics. Roll and pitch are treated
    as flat coordinates because the collector's cascaded controller keeps tilt
    under ``tilt_max`` (plus noise overshoot), far from gimbal lock.

    Frames are the onboard ``fpv`` camera, so position must be inferred from
    the scene (distinct walls, wall/floor landmarks). Rendering is a CPU loop
    over MuJoCo offscreen renders (~500 frames/s at 64 px), much slower than
    the torch renderers of the other envs.

    Stage 2 caveat: thrust acts along body z (input matrix depends on q), so
    ``HamiltonianFlowModel``'s constant B cannot represent the control path;
    there is no canonical drone physics in the model registry.
    """

    name: ClassVar[str] = "drone"
    q_dim: ClassVar[int] = 6
    control_dim: ClassVar[int] = 4
    dt: ClassVar[float] = _drone._DT
    periodic: ClassVar[tuple[bool, ...]] = (False, False, False, False, False, True)
    physics: ClassVar[str | None] = None
    energy_names: ClassVar[tuple[str, ...]] = ("x", "y", "z", "rot")

    c_lin: float = _drone.C_LIN
    c_rot: float = _drone.C_ROT
    wall_stiffness: float = _drone._K_WALL
    wall_L: float = _drone._L_WALL
    tilt_max: float = 0.5  # controller's commanded tilt limit (rad)
    hold: int = 20  # steps per random waypoint
    noise: float = 0.15  # Gaussian action noise
    epsilon: float = 0.05  # fraction of uniform-random actions
    pos_box: float = 4.0  # sample_positions: (x, y) uniform on [-pos_box, pos_box]²

    def __post_init__(self):
        self._renderers: dict[int, _drone.DroneRenderer] = {}

    def collect(self, n_episodes, max_steps):
        S, A = _drone.collect_controlled_rollouts(
            n_episodes, max_steps, tilt_max=self.tilt_max, hold=self.hold, noise=self.noise,
            epsilon=self.epsilon, c_lin=self.c_lin, c_rot=self.c_rot, k=self.wall_stiffness, L=self.wall_L)
        return [(S[i].clone(), A[i].clone()) for i in range(n_episodes)]

    def render(self, q, img_size):
        if img_size not in self._renderers:
            self._renderers[img_size] = _drone.DroneRenderer(img_size)
        imgs = self._renderers[img_size].render(q.detach().cpu().double().numpy(), "fpv")
        return torch.from_numpy(imgs).permute(0, 3, 1, 2).to(device=q.device, dtype=q.dtype) / 255.0

    def sample_positions(self, n, g):
        u = torch.rand(n, 6, generator=g) * 2 - 1
        xy = u[:, :2] * self.pos_box
        z = _drone._Z_LO + (u[:, 2:3] + 1) / 2 * (_drone._Z_HI - _drone._Z_LO)
        tilt = u[:, 3:5] * self.tilt_max
        yaw = u[:, 5:] * np.pi
        return torch.cat([xy, z, tilt, yaw], -1)

    def velocity(self, states):
        return _drone.state_velocity(states)

    def energy_components(self, states):
        s = states.double()
        return _drone.H_components(s[:, :3], s[:, 6:9], s[:, 9:], self.wall_stiffness, self.wall_L).numpy()


ENVS: dict[str, type[TwoStageEnv]] = {
    PointMassEnv.name: PointMassEnv,
    PendulumEnv.name: PendulumEnv,
    CarEnv.name: CarEnv,
    DroneEnv.name: DroneEnv,
}


def make_env(name: str, **params) -> TwoStageEnv:
    if name not in ENVS:
        raise ValueError(f"unknown env {name!r}; choose from {sorted(ENVS)}")
    return ENVS[name](**params)
