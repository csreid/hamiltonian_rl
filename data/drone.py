"""Quadrotor with an onboard camera: analytic port-Hamiltonian rigid-body
dynamics in torch, rendered by MuJoCo.

Same design rule as the other envs: the batched torch dynamics below are the
single source of truth. MuJoCo is used *only* as a renderer — the drone is a
mocap body whose pose is written from our state before each render, so no
MuJoCo physics ever runs (the model has no joints).

Dynamics — free rigid body in SE(3), gravity, a soft quartic "room", and a
direct body wrench (collective thrust along body z, three body torques):

    pos ∈ ℝ³, R ∈ SO(3)                      (body → world)
    P = M·ṗos  (world-frame linear momentum)
    Π = J·ω    (body-frame angular momentum, J diagonal)

    H = |P|²/2M + ½ Πᵀ J⁻¹ Π + M g z + V_wall(pos)

    ṗos = P/M,      Ṙ = R ω̂
    Ṗ = −∂V/∂pos + f·R e₃ − c_lin·P/M
    Π̇ = Π × ω + τ − c_rot·ω

The dissipation is a constant diagonal R ⪰ 0 (linear rotor/aero drag), so
energy only leaves through the drag and the input port.

Integration: Strang splitting. Drift (exact): pos += h/2·P/M,
R ← R·exp(h/2·ω̂). Kick with pos and R frozen: the linear part is a linear
ODE and is solved exactly (exact damped path); the angular part (Euler's
equations with torque and damping) uses RK4.

Attitude coordinates for the outside world (``states``) are ZYX Euler angles
(roll φ, pitch θ, yaw ψ). They are singular at θ = ±π/2; the data collector
keeps tilt bounded, so this is never approached in practice. Internally the
integrator uses R and never touches Euler angles.

Action is in [-1, 1]⁴: (thrust, τx, τy, τz); thrust a₀ = 0 is hover.
"""

from __future__ import annotations

import atexit
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # must precede `import mujoco`

import gymnasium as gym  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from gymnasium import spaces  # noqa: E402

# ── Physical constants (toy quadrotor) ───────────────────────────────────────
_DT = 0.05
_N_SUB = 4
M = 1.0
G = 9.81
J_DIAG = (0.02, 0.02, 0.035)
F_MAX = 2.0 * M * G  # collective thrust at a₀ = 1 (hover at a₀ = 0)
TAU_MAX = (0.4, 0.4, 0.15)
C_LIN = 0.3  # linear translational drag
C_ROT = 0.005  # linear rotational drag

# Soft walls: force-free box |x|,|y| ≤ L, Z_LO ≤ z ≤ Z_HI; quartic outside.
_L_WALL = 4.0
_Z_LO = 0.8
_Z_HI = 3.4
_K_WALL = 50.0

# Visible room (must lie outside the reachable region with margin).
ROOM_HALF = 5.0
ROOM_HEIGHT = 4.5


# ── SO(3) helpers ────────────────────────────────────────────────────────────


def hat(w: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) skew matrix."""
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape[:-1], 3, 3)


def expm_so3(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues: exp(ŵ), batched, exact (series near 0)."""
    th2 = (w * w).sum(-1, keepdim=True)[..., None]
    th = th2.sqrt()
    small = th < 1e-4
    ts = torch.where(small, torch.ones_like(th), th)
    A = torch.where(small, 1 - th2 / 6, torch.sin(ts) / ts)
    B = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(ts)) / ts**2)
    W = hat(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(W)
    return eye + A * W + B * (W @ W)


def euler_to_R(eul: torch.Tensor) -> torch.Tensor:
    """ZYX (roll, pitch, yaw) -> R = Rz(ψ) Ry(θ) Rx(φ). (..., 3) -> (..., 3, 3)."""
    cr, sr = torch.cos(eul[..., 0]), torch.sin(eul[..., 0])
    cp, sp = torch.cos(eul[..., 1]), torch.sin(eul[..., 1])
    cy, sy = torch.cos(eul[..., 2]), torch.sin(eul[..., 2])
    return torch.stack([
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp, cp * sr, cp * cr,
    ], -1).reshape(*eul.shape[:-1], 3, 3)


def R_to_euler(R: torch.Tensor) -> torch.Tensor:
    """Inverse of ``euler_to_R`` (yaw in (-π, π])."""
    pitch = -torch.asin(R[..., 2, 0].clamp(-1.0, 1.0))
    roll = torch.atan2(R[..., 2, 1], R[..., 2, 2])
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    return torch.stack([roll, pitch, yaw], -1)


def euler_rates(eul: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Body angular velocity -> ZYX Euler-angle rates (φ̇, θ̇, ψ̇)."""
    sr, cr = torch.sin(eul[..., 0]), torch.cos(eul[..., 0])
    cp, tp = torch.cos(eul[..., 1]), torch.tan(eul[..., 1])
    wx, wy, wz = omega.unbind(-1)
    s = wy * sr + wz * cr
    return torch.stack([wx + s * tp, wy * cr - wz * sr, s / cp], -1)


def euler_to_quat_np(eul: np.ndarray) -> np.ndarray:
    """ZYX Euler -> MuJoCo quaternion (w, x, y, z). (..., 3) -> (..., 4)."""
    hr, hp, hy = eul[..., 0] / 2, eul[..., 1] / 2, eul[..., 2] / 2
    cr, sr, cp, sp, cy, sy = np.cos(hr), np.sin(hr), np.cos(hp), np.sin(hp), np.cos(hy), np.sin(hy)
    return np.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], -1)


# ── Analytic (batched) dynamics ──────────────────────────────────────────────


def _quartic_out(s: torch.Tensor, lo, hi, k: float) -> tuple[torch.Tensor, torch.Tensor]:
    """V = ¼k·d⁴ for distance d outside [lo, hi]; returns (V, dV/ds)."""
    over, under = (s - hi).clamp_min(0.0), (lo - s).clamp_min(0.0)
    return 0.25 * k * (over**4 + under**4), k * (over**3 - under**3)


def V_wall(pos: torch.Tensor, k: float = _K_WALL, L: float = _L_WALL) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-axis soft walls. pos (..., 3) -> (V per axis (..., 3), ∂V/∂pos (..., 3))."""
    lo = torch.tensor([-L, -L, _Z_LO], dtype=pos.dtype, device=pos.device)
    hi = torch.tensor([L, L, _Z_HI], dtype=pos.dtype, device=pos.device)
    return _quartic_out(pos, lo, hi, k)


def analytic_drone_step(
    pos: torch.Tensor,
    R: torch.Tensor,
    P: torch.Tensor,
    Pi: torch.Tensor,
    a: torch.Tensor,
    dt: float = _DT,
    n_sub: int = _N_SUB,
    c_lin: float = C_LIN,
    c_rot: float = C_ROT,
    k: float = _K_WALL,
    L: float = _L_WALL,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One env step. pos, P, Pi: (..., 3); R: (..., 3, 3); a: (..., 4) in [-1, 1]."""
    a = a.clamp(-1.0, 1.0)
    f = (a[..., :1] + 1.0) * 0.5 * F_MAX
    tau = a[..., 1:] * torch.tensor(TAU_MAX, dtype=a.dtype, device=a.device)
    J = torch.tensor(J_DIAG, dtype=Pi.dtype, device=Pi.device)
    gvec = torch.tensor([0.0, 0.0, -M * G], dtype=P.dtype, device=P.device)
    h = dt / n_sub

    def ang(pi):
        om = pi / J
        return torch.linalg.cross(pi, om) + tau - c_rot * om

    for _ in range(n_sub):
        pos = pos + (h / 2) * P / M
        R = R @ expm_so3((h / 2) * Pi / J)

        F = f * R[..., :, 2] + gvec - V_wall(pos, k, L)[1]  # constant over the kick
        if c_lin > 0:
            decay = float(np.exp(-c_lin * h / M))
            P_inf = F * (M / c_lin)
            P = P_inf + (P - P_inf) * decay
        else:
            P = P + h * F

        k1 = ang(Pi)
        k2 = ang(Pi + (h / 2) * k1)
        k3 = ang(Pi + (h / 2) * k2)
        k4 = ang(Pi + h * k3)
        Pi = Pi + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

        pos = pos + (h / 2) * P / M
        R = R @ expm_so3((h / 2) * Pi / J)
    return pos, R, P, Pi


def H_components(pos, P, Pi, k: float = _K_WALL, L: float = _L_WALL) -> torch.Tensor:
    """(..., 4) energy split (x, y, z, rot); sums to H. Translational axes are
    energetically decoupled; rotational KE is its own block."""
    Vw = V_wall(pos, k, L)[0]
    T = 0.5 * P**2 / M
    grav = torch.zeros_like(pos)
    grav[..., 2] = M * G * pos[..., 2]
    J = torch.tensor(J_DIAG, dtype=Pi.dtype, device=Pi.device)
    rot = 0.5 * (Pi**2 / J).sum(-1, keepdim=True)
    return torch.cat([T + Vw + grav, rot], -1)


def H_true(pos, P, Pi, k: float = _K_WALL, L: float = _L_WALL) -> torch.Tensor:
    return H_components(pos, P, Pi, k, L).sum(-1)


def to_state(pos, R, P, Pi) -> torch.Tensor:
    """(..., 12) = (x, y, z, roll, pitch, yaw, P_world, Π_body)."""
    return torch.cat([pos, R_to_euler(R), P, Pi], -1)


def state_velocity(states: torch.Tensor) -> torch.Tensor:
    """(..., 12) -> (..., 6) true q̇ = (ṗos, φ̇, θ̇, ψ̇)."""
    J = torch.tensor(J_DIAG, dtype=states.dtype, device=states.device)
    return torch.cat([states[..., 6:9] / M, euler_rates(states[..., 3:6], states[..., 9:12] / J)], -1)


# ── Data-collection controller ───────────────────────────────────────────────


def cascaded_controller(
    pos, R, P, Pi, target_xyz, target_yaw_rate, tilt_max: float
) -> torch.Tensor:
    """Batched position → attitude → rate cascade, returns normalised (..., 4) actions.

    Gains are chosen for a 20 Hz zero-order-hold loop (rate gain · dt = 0.5).
    """
    J = torch.tensor(J_DIAG, dtype=Pi.dtype, device=Pi.device)
    v = P / M
    om = Pi / J
    eul = R_to_euler(R)
    roll, pitch, yaw = eul.unbind(-1)

    acc = 1.0 * (target_xyz - pos) - 1.5 * v  # desired world acceleration
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    ax = cy * acc[..., 0] + sy * acc[..., 1]  # in the yaw-aligned frame
    ay = -sy * acc[..., 0] + cy * acc[..., 1]
    pitch_d = torch.atan(ax / G).clamp(-tilt_max, tilt_max)
    roll_d = (-torch.atan(ay / G)).clamp(-tilt_max, tilt_max)

    om_d = torch.stack([3.0 * (roll_d - roll), 3.0 * (pitch_d - pitch), target_yaw_rate], -1)
    tau = J * 10.0 * (om_d - om) - torch.linalg.cross(Pi, om)
    a_tau = tau / torch.tensor(TAU_MAX, dtype=tau.dtype, device=tau.device)

    az = 3.0 * (target_xyz[..., 2] - pos[..., 2]) - 2.5 * v[..., 2]
    f = M * (G + az) / R[..., 2, 2].clamp_min(0.5)
    a_f = 2.0 * f / F_MAX - 1.0
    return torch.cat([a_f[..., None], a_tau], -1).clamp(-1.0, 1.0)


def random_seeds(n: int, tilt: float = 0.3, max_speed: float = 1.5, max_rate: float = 1.0,
                 L: float = _L_WALL) -> tuple[torch.Tensor, ...]:
    """Random (pos, R, P, Π) inside the force-free box, float64."""
    pos = torch.empty(n, 3, dtype=torch.float64)
    pos[:, :2].uniform_(-0.8 * L, 0.8 * L)
    pos[:, 2].uniform_(_Z_LO + 0.3, _Z_HI - 0.3)
    eul = torch.empty(n, 3, dtype=torch.float64)
    eul[:, :2].uniform_(-tilt, tilt)
    eul[:, 2].uniform_(-np.pi, np.pi)
    P = torch.empty(n, 3, dtype=torch.float64).uniform_(-max_speed, max_speed) * M
    P[:, 2] *= 0.5
    Pi = torch.empty(n, 3, dtype=torch.float64).uniform_(-max_rate, max_rate)
    Pi = Pi * torch.tensor(J_DIAG, dtype=torch.float64)
    return pos, euler_to_R(eul), P, Pi


def collect_controlled_rollouts(
    n_episodes: int,
    max_steps: int,
    tilt_max: float = 0.5,
    hold: int = 20,
    noise: float = 0.15,
    epsilon: float = 0.05,
    c_lin: float = C_LIN,
    c_rot: float = C_ROT,
    k: float = _K_WALL,
    L: float = _L_WALL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched episodes flown by ``cascaded_controller`` toward random waypoints
    (resampled every ``hold`` steps), with Gaussian action noise and ε-uniform
    actions. Returns (states (N, T+1, 12) with yaw unwrapped, actions (N, T, 4)), float32.
    """
    pos, R, P, Pi = random_seeds(n_episodes, L=L)
    states, actions = [to_state(pos, R, P, Pi)], []
    tgt = yaw_rate = None
    for t in range(max_steps):
        if t % hold == 0:
            tgt = torch.empty(n_episodes, 3, dtype=torch.float64)
            tgt[:, :2].uniform_(-0.9 * L, 0.9 * L)
            tgt[:, 2].uniform_(_Z_LO + 0.2, _Z_HI - 0.2)
            yaw_rate = torch.empty(n_episodes, dtype=torch.float64).uniform_(-1.5, 1.5)
        a = cascaded_controller(pos, R, P, Pi, tgt, yaw_rate, tilt_max)
        a = a + noise * torch.randn_like(a)
        rand = torch.rand(n_episodes, 1, dtype=torch.float64) < epsilon
        a = torch.where(rand, torch.empty_like(a).uniform_(-1, 1), a).clamp(-1, 1)
        pos, R, P, Pi = analytic_drone_step(pos, R, P, Pi, a, c_lin=c_lin, c_rot=c_rot, k=k, L=L)
        states.append(to_state(pos, R, P, Pi))
        actions.append(a)
    S = torch.stack(states, 1)
    S[..., 5] = torch.from_numpy(np.unwrap(S[..., 5].numpy(), axis=1))
    return S.float(), torch.stack(actions, 1).float()


# ── MuJoCo scene (render-only) ───────────────────────────────────────────────

_H, _R = ROOM_HALF, ROOM_HEIGHT
SCENE_XML = f"""
<mujoco model="drone_room">
  <visual>
    <headlight ambient=".35 .35 .35" diffuse=".45 .45 .45" specular="0 0 0"/>
    <quality shadowsize="0"/>
    <map znear="0.01"/>
  </visual>
  <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1=".75 .75 .72" rgb2=".35 .35 .38" width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="5 5"/>
    <texture name="wn" type="2d" builtin="checker" rgb1=".25 .35 .75" rgb2=".45 .55 .9" width="256" height="256"/>
    <material name="wn" texture="wn" texrepeat="5 2"/>
    <texture name="ws" type="2d" builtin="gradient" rgb1=".85 .3 .25" rgb2=".45 .1 .1" width="256" height="256"/>
    <material name="ws" texture="ws" texrepeat="1 1"/>
    <texture name="we" type="2d" builtin="checker" rgb1=".25 .7 .3" rgb2=".15 .45 .2" width="256" height="256"/>
    <material name="we" texture="we" texrepeat="10 4"/>
    <texture name="ww" type="2d" builtin="checker" rgb1=".9 .8 .25" rgb2=".95 .95 .85" width="256" height="256"/>
    <material name="ww" texture="ww" texrepeat="3 1"/>
    <material name="ceil" rgba=".92 .92 .95 1"/>
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 {_R - 0.1}" dir="0.3 0.2 -1" diffuse=".5 .5 .5" castshadow="false"/>
    <geom name="floor"   type="plane" size="{_H} {_H} .1" material="floor"/>
    <geom name="ceiling" type="plane" pos="0 0 {_R}" xyaxes="1 0 0 0 -1 0" size="{_H} {_H} .1" material="ceil"/>
    <geom name="wall_n" type="plane" pos="0 {_H} {_R / 2}"  xyaxes="1 0 0 0 0 1"  size="{_H} {_R / 2} .1" material="wn"/>
    <geom name="wall_s" type="plane" pos="0 -{_H} {_R / 2}" xyaxes="-1 0 0 0 0 1" size="{_H} {_R / 2} .1" material="ws"/>
    <geom name="wall_e" type="plane" pos="{_H} 0 {_R / 2}"  xyaxes="0 -1 0 0 0 1" size="{_H} {_R / 2} .1" material="we"/>
    <geom name="wall_w" type="plane" pos="-{_H} 0 {_R / 2}" xyaxes="0 1 0 0 0 1"  size="{_H} {_R / 2} .1" material="ww"/>

    <!-- landmarks: on the walls / corners / floor, outside the reachable region -->
    <geom type="cylinder" pos="-1.5 {_H - 0.02} 2.6" zaxis="0 1 0" size=".6 .02" rgba="1 1 1 1"/>
    <geom type="box" pos="2.0 {_H - 0.02} 1.4" size=".9 .02 .4" rgba=".1 .1 .1 1"/>
    <geom type="box" pos="{_H - 0.02} 1.0 2.0" size=".02 .3 1.2" rgba=".95 .5 .1 1"/>
    <geom type="sphere" pos="{_H} -2.5 1.2" size=".7" rgba=".6 .2 .8 1"/>
    <geom type="box" pos="-{_H - 0.02} -1.0 1.8" euler="0.785 0 0" size=".02 .7 .7" rgba=".1 .6 .8 1"/>
    <geom type="box" pos="0.5 -{_H - 0.02} 2.8" size="1.6 .02 .25" rgba="1 1 1 1"/>
    <geom type="cylinder" pos="{_H - 0.3} {_H - 0.3} {_R / 2}" size=".3 {_R / 2}" rgba=".9 .9 .2 1"/>
    <geom type="cylinder" pos="-{_H - 0.3} -{_H - 0.3} {_R / 2}" size=".3 {_R / 2}" rgba=".2 .9 .9 1"/>
    <geom type="box" pos="-2.0 1.5 .01" size="1.0 .5 .01" rgba=".85 .15 .15 1"/>
    <geom type="cylinder" pos="2.0 -2.0 .01" size=".8 .01" rgba=".1 .3 .9 1"/>

    <camera name="overview" pos="-{_H - 0.2} -{_H - 0.2} {_R - 0.2}" mode="targetbody" target="drone" fovy="70"/>

    <body name="drone" mocap="true" pos="0 0 1.5">
      <geom group="2" type="box" size=".08 .08 .03" rgba=".15 .15 .15 1"/>
      <geom group="2" type="box" size=".22 .015 .01" euler="0 0 0.785" rgba=".3 .3 .3 1"/>
      <geom group="2" type="box" size=".22 .015 .01" euler="0 0 -0.785" rgba=".3 .3 .3 1"/>
      <geom group="2" type="cylinder" pos=".155 .155 .02" size=".1 .005" rgba=".9 .2 .2 .7"/>
      <geom group="2" type="cylinder" pos=".155 -.155 .02" size=".1 .005" rgba=".9 .2 .2 .7"/>
      <geom group="2" type="cylinder" pos="-.155 .155 .02" size=".1 .005" rgba=".2 .2 .2 .7"/>
      <geom group="2" type="cylinder" pos="-.155 -.155 .02" size=".1 .005" rgba=".2 .2 .2 .7"/>
      <!-- MuJoCo cameras look along their −z with +y up: forward = body +x, up = body +z -->
      <camera name="fpv" pos=".1 0 0" xyaxes="0 -1 0 0 0 1" fovy="90"/>
    </body>
  </worldbody>
</mujoco>
"""


class DroneRenderer:
    """Renders batches of drone poses from the onboard ``fpv`` camera (drone
    geoms hidden) or the ``overview`` camera (drone visible)."""

    def __init__(self, img_size: int = 64):
        self.model = mujoco.MjModel.from_xml_string(SCENE_XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, img_size, img_size)
        self.opt_fpv = mujoco.MjvOption()
        self.opt_fpv.geomgroup[2] = 0
        self.opt_all = mujoco.MjvOption()
        self._closed = False
        atexit.register(self.close)  # free the GL context before interpreter teardown

    def render(self, q: np.ndarray, camera: str = "fpv") -> np.ndarray:
        """(N, 6) poses (x, y, z, roll, pitch, yaw) -> (N, H, W, 3) uint8."""
        q = np.asarray(q, dtype=np.float64).reshape(-1, 6)
        quats = euler_to_quat_np(q[:, 3:])
        opt = self.opt_fpv if camera == "fpv" else self.opt_all
        out = []
        for xyz, quat in zip(q[:, :3], quats):
            self.data.mocap_pos[0] = xyz
            self.data.mocap_quat[0] = quat
            mujoco.mj_forward(self.model, self.data)
            self.renderer.update_scene(self.data, camera=camera, scene_option=opt)
            out.append(self.renderer.render().copy())
        return np.stack(out)

    def close(self):
        if not self._closed:
            self._closed = True
            self.renderer.close()


# ── Gym env ──────────────────────────────────────────────────────────────────


class DronePixelEnv(gym.Env):
    """Quadrotor with (3, img_size, img_size) uint8 onboard-camera observations.

    Reward 0.0 (physics-learning env). ``state`` is the 12-vector of ``to_state``.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, img_size: int = 64, c_lin: float = C_LIN, c_rot: float = C_ROT):
        super().__init__()
        self.img_size = img_size
        self.c_lin, self.c_rot = c_lin, c_rot
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(0, 255, shape=(3, img_size, img_size), dtype=np.uint8)
        self._renderer = DroneRenderer(img_size)
        self._set(*random_seeds(1))

    def _set(self, pos, R, P, Pi):
        self._x = (pos, R, P, Pi)
        self.state = to_state(pos, R, P, Pi)[0].numpy()

    def _obs(self) -> np.ndarray:
        return self._renderer.render(self.state[None, :6], "fpv")[0].transpose(2, 0, 1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            torch.manual_seed(seed)
        self._set(*random_seeds(1))
        return self._obs(), {}

    def set_state(self, pos, euler, P=(0, 0, 0), Pi=(0, 0, 0)) -> np.ndarray:
        t = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float64))[None]  # noqa: E731
        self._set(t(pos), euler_to_R(t(euler)), t(P), t(Pi))
        return self._obs()

    def step(self, action):
        a = torch.as_tensor(np.asarray(action, dtype=np.float64))[None]
        self._set(*analytic_drone_step(*self._x, a, c_lin=self.c_lin, c_rot=self.c_rot))
        return self._obs(), 0.0, False, False, {}

    def render(self):
        return self._renderer.render(self.state[None, :6], "overview")[0]

    def close(self):
        self._renderer.close()
