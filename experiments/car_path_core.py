"""MPPI path following for the car: shared by the pygame demo and the Streamlit page.

See ``experiments/car_path_demo.py`` for what the planners and the cost do.
``simulate`` drives a whole path offline and returns per-step frames for playback.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import yaml

from data.car import _DT, analytic_car_step, body_velocity
from data.envs import CarEnv
from experiments.pendulum_two_stage import FrameEncoder
from experiments.two_stage import ChartLayout, encode_positions, wrap_t
from hamilton_rl.models import HamiltonianFlowModel
from hamilton_rl.mppi import MPPIConfig, mppi_plan, shift_mean

DS = 0.05  # path resampling step (m)
CLOSE_DIST = 0.4  # a path ending this close to its start is a loop
MAX_SPEED = 8.0  # only sizes the path search window


# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------


class Track:
    """A drawn path, resampled every DS metres, with points in the planner's coordinates."""

    def __init__(self, drawn: list[tuple[float, float]]):
        pts = np.asarray(drawn, dtype=np.float64)
        self.closed = len(pts) > 10 and np.linalg.norm(pts[-1] - pts[0]) < CLOSE_DIST
        if self.closed:
            pts = np.vstack([pts, pts[:1]])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(2, int(s[-1] / DS))
        si = np.linspace(0.0, s[-1], n + 1)
        world = np.stack([np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])], 1)
        if self.closed:
            world = world[:-1]  # the endpoint duplicates the start
        self.world = world  # (N, 2) metres
        tangent = np.gradient(world, axis=0)
        self.heading = np.arctan2(tangent[:, 1], tangent[:, 0])
        self.length_world = float(si[-1])
        self.set_coords(torch.as_tensor(world, dtype=torch.float32), scale=1.0)

    def set_coords(self, coords: torch.Tensor, scale: float):
        """Planner-coordinate copies of the points; scale = planner length per metre."""
        self.coords = coords
        self.scale = scale
        seg = (coords[1:] - coords[:-1]).norm(dim=-1)
        self.s = torch.cat([seg.new_zeros(1), seg.cumsum(0)])
        self.total = float(self.s[-1] + ((coords[0] - coords[-1]).norm() if self.closed else 0.0))

    def __len__(self):
        return len(self.world)

    def window(self, i_raw: int, back: int, ahead: int):
        """Points i_raw−back … i_raw+ahead (wrapping on a loop): raw indices, coords, arc length from i_raw."""
        raw = torch.arange(i_raw - back, i_raw + ahead + 1)
        n = len(self)
        if self.closed:
            idx = raw % n
            s_raw = self.s[idx] + torch.div(raw, n, rounding_mode="floor") * self.total
        else:
            idx = raw.clamp(0, n - 1)
            s_raw = self.s[idx]
        s0 = self.s[i_raw % n] + (i_raw // n) * self.total if self.closed else self.s[min(max(i_raw, 0), n - 1)]
        return raw, self.coords[idx], s_raw - s0


# ---------------------------------------------------------------------------
# Planners
# ---------------------------------------------------------------------------


class TruthPlanner:
    name = "truth"

    def __init__(self, env: CarEnv, device):
        self.env, self.device = env, device

    def prepare(self, track: Track):
        track.set_coords(torch.as_tensor(track.world, dtype=torch.float32), scale=1.0)
        self.to_world = lambda xy: xy

    def reset(self, state: np.ndarray):
        pass

    def observe(self, state: np.ndarray):
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        self.q, self.p = s[:3], s[3:]

    def position(self) -> torch.Tensor:
        return self.q[:2].cpu()

    @torch.no_grad()
    def rollout(self, U: torch.Tensor) -> torch.Tensor:
        """(K, H, 2) actions -> (K, H, 2) imagined positions."""
        K = U.shape[0]
        q, p = self.q.expand(K, 3).clone(), self.p.expand(K, 3).clone()
        xy = []
        for t in range(U.shape[1]):
            q, p = analytic_car_step(q, p, U[:, t], k=self.env.wall_stiffness, L=self.env.wall_L)
            xy.append(q[:, :2])
        return torch.stack(xy, 1)


class LearnedPlanner:
    name = "learned"

    def __init__(self, run_dir: Path, env: CarEnv, device):
        hp = yaml.safe_load((run_dir / "results.yaml").read_text())["hparams"]
        ckpt = torch.load(run_dir / "dynamics.pt", map_location=device)
        if ckpt.get("env") != "car":
            raise ValueError(f"{run_dir} is a {ckpt.get('env')!r} run, not a car run")
        self.env, self.device = env, device
        self.layout = ChartLayout(env.periodic)
        self.enc = FrameEncoder(3, self.layout.width, img_size=hp["img_size"]).to(device)
        self.enc.load_state_dict(torch.load(run_dir / "encoder.pt", map_location=device))
        self.enc.eval()
        self.model = HamiltonianFlowModel(**ckpt["config"]).to(device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.kw = {"img_size": hp["img_size"], "pixel_noise": 0.0}
        self.dt = ckpt["config"]["dt"]

    def _encode(self, poses: np.ndarray) -> torch.Tensor:
        """True poses, used only to render the camera frames -> chart coordinates."""
        q = torch.as_tensor(poses, dtype=torch.float32).reshape(-1, 3)
        return encode_positions(self.env, self.layout, self.enc, q, self.kw, self.device)

    def prepare(self, track: Track):
        poses = np.concatenate([track.world, track.heading[:, None]], 1)
        chart = self._encode(poses)[:, :2]
        seg_c = (chart[1:] - chart[:-1]).norm(dim=-1).sum().item()
        track.set_coords(chart, scale=seg_c / max(track.length_world, 1e-6))
        # Screen display only: affine chart -> world fitted on the path's own point pairs.
        X = np.concatenate([chart.numpy(), np.ones((len(chart), 1))], 1)
        W, *_ = np.linalg.lstsq(X, track.world, rcond=None)
        self.to_world = lambda xy: np.concatenate([xy, np.ones((len(xy), 1))], 1) @ W

    def reset(self, state: np.ndarray):
        self.q_prev = None

    def observe(self, state: np.ndarray):
        q = self._encode(state[:3])[0]
        if self.q_prev is None:
            self.q_prev = q.clone()
        q[2] = self.q_prev[2] + wrap_t(q[2] - self.q_prev[2])  # keep the angle continuous
        self.q, self.p = q.to(self.device), ((q - self.q_prev) / self.dt).to(self.device)
        self.q_prev = q

    def position(self) -> torch.Tensor:
        return self.q[:2].cpu()

    @torch.no_grad()
    def rollout(self, U: torch.Tensor) -> torch.Tensor:
        K = U.shape[0]
        q, p = self.q.expand(K, 3).clone(), self.p.expand(K, 3).clone()
        xy = []
        for t in range(U.shape[1]):
            q, p = self.model.controlled_step(q, p, U[:, t])
            xy.append(q[:, :2].detach())
        return torch.stack(xy, 1)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class PathFollower:
    def __init__(self, planner, track: Track, kw, device):
        self.planner, self.track, self.kw, self.device = planner, track, kw, device
        self.cfg = MPPIConfig(horizon=kw["horizon"], n_samples=kw["samples"], n_iterations=kw["iterations"],
                              noise_std=kw["noise"], temperature=kw["temperature"], action_low=-1.0, action_high=1.0)
        self.ahead = int(kw["horizon"] * _DT * MAX_SPEED * 1.3 / DS) + 1
        self.back = 10
        planner.prepare(track)
        self.reset()

    def reset(self):
        tr = self.track
        self.state = np.array([*tr.world[0], tr.heading[0], 0.0, 0.0, 0.0])
        self.mean = torch.zeros(self.cfg.horizon, 2, device=self.device)
        self.i_raw, self.steps, self.lap_start, self.laps = 0, 0, 0, []
        self.finished, self.plan_ms, self.plan_xy = False, 0.0, None
        self.planner.reset(self.state)
        self.planner.observe(self.state)

    def _nearest(self, xy: torch.Tensor):
        """(..., 2) planner positions -> (squared distance, arc length from current progress, raw index)."""
        raw, P, s_rel = self.track.window(self.i_raw, self.back, self.ahead)
        P, s_rel = P.to(xy.device), s_rel.to(xy.device)
        d2 = ((xy[..., None, :] - P) ** 2).sum(-1)
        d2min, j = d2.min(-1)
        return d2min, s_rel[j], raw.to(xy.device)[j]

    def _cost(self, U: torch.Tensor) -> torch.Tensor:
        kw, tr = self.kw, self.track
        xy = self.planner.rollout(U)  # (K, H, 2)
        d2, s_rel, _ = self._nearest(xy)
        width = kw["lane_width"] * tr.scale
        lat = (d2 / width**2).sum(1)
        off = (d2 > width**2).float().sum(1)
        progress = s_rel[:, -1] / tr.scale  # metres gained by the end of the horizon
        smooth = (U[:, 1:] - U[:, :-1]).pow(2).sum((1, 2))
        c = kw["w_lateral"] * lat + kw["w_off"] * off - kw["w_progress"] * progress + kw["w_smooth"] * smooth
        return c / (c.std() + 1e-6)  # scale-free, so one temperature works for any model/weights

    def step(self):
        if self.finished:
            return
        t0 = time.perf_counter()
        self.mean = mppi_plan(self.mean, self._cost, self.cfg)
        self.plan_ms = 1000 * (time.perf_counter() - t0)
        self.plan_xy = self.planner.rollout(self.mean[None])[0].cpu().numpy()
        u = self.mean[0].detach().cpu().double()
        self.mean = shift_mean(self.mean)

        q = torch.as_tensor(self.state[None, :3])
        p = torch.as_tensor(self.state[None, 3:])
        q, p = analytic_car_step(q, p, u[None], k=self.planner.env.wall_stiffness, L=self.planner.env.wall_L)
        self.state = torch.cat([q, p], -1)[0].numpy()
        self.steps += 1
        self.planner.observe(self.state)

        _, _, raw = self._nearest(self.planner.position())
        self.i_raw = int(raw)
        n = len(self.track)
        if self.track.closed and self.i_raw // n > len(self.laps):
            self.laps.append((self.steps - self.lap_start) * _DT)
            self.lap_start = self.steps
        if not self.track.closed and self.i_raw >= n - 2:
            self.finished = True

    def progress_frac(self) -> float:
        """Fraction of the path (or of one lap) covered so far."""
        n = len(self.track)
        return min(1.0, max(0.0, self.i_raw / (n if self.track.closed else max(1, n - 1))))

    def done(self) -> bool:
        return self.finished or (self.track.closed and len(self.laps) >= 1)

    def deviation(self) -> float:
        d2, _, _ = self._nearest(self.planner.position())
        return float(d2.sqrt()) / self.track.scale




# Default planner/cost settings (the pygame demo's CLI defaults).
DEFAULT_KW = {
    "horizon": 30, "samples": 512, "iterations": 2, "noise": 0.5, "temperature": 0.3,
    "lane_width": 0.3, "w_lateral": 1.0, "w_off": 20.0, "w_progress": 10.0, "w_smooth": 0.1,
}


def simulate(
    follower: PathFollower,
    max_time: float,
    progress: Callable[[PathFollower], bool] | None = None,
) -> list[dict] | None:
    """Drive until the path is finished (or one lap of a loop), capped at max_time s.

    progress(follower) is called every 5 steps; returning False aborts (-> None).
    Each frame: state (6,), plan (H, 2) world-frame planned positions, t, speed,
    dev (m off the path), plan_ms, laps (lap times so far).
    """
    frames = []
    max_steps = int(max_time / _DT)
    planner = follower.planner
    while not follower.done() and follower.steps < max_steps:
        follower.step()
        st = follower.state
        q, p = torch.as_tensor(st[None, :3]), torch.as_tensor(st[None, 3:])
        u, v, _ = body_velocity(q, p)[0].tolist()
        frames.append({
            "state": st.copy(),
            "plan": np.asarray(planner.to_world(follower.plan_xy)),
            "t": follower.steps * _DT,
            "speed": float(np.hypot(u, v)),
            "dev": follower.deviation(),
            "plan_ms": follower.plan_ms,
            "laps": list(follower.laps),
        })
        if progress is not None and follower.steps % 5 == 0 and progress(follower) is False:
            return None
    if frames:
        frames[-1]["finished"] = follower.done()
    return frames
