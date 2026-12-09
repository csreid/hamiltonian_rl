"""Streamlit page: draw a path, MPPI drives the car along it, then play it back.

Usage (from the repo root, ideally on the GPU workstation):
    streamlit run app.py               # all apps, this one under "Car path MPPI"
    streamlit run car_path_planner.py  # this page alone

Draw a path on the canvas (end it near its start for a loop). "Drive" runs the
whole drive server-side, for each selected planner, then the canvas plays the
recordings back at real time with play/pause/replay and a scrubber. With both
planners selected, both cars run the same path side by side.

Planners (see ``experiments/car_path_demo.py`` for the details and the cost):
  truth    the analytic car model, planning from the true state
  learned  a ``two_stage.py`` car run's stage-2 model in its stage-1 chart,
           planning from pixels only
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
import torch
import yaml

from data.car import _DT, CAR_LENGTH, CAR_WIDTH
from data.envs import make_env
from experiments.car_path_core import DEFAULT_KW, LearnedPlanner, PathFollower, Track, TruthPlanner, simulate

MODELS = Path("models")
CANVAS_PX = 640
COLORS = {"truth": "#1e1eb4", "learned": "#1a9850"}

CSS = """
.car-root { display: flex; flex-direction: column; gap: 6px; font-family: var(--st-font, sans-serif); }
.car-root canvas { border: 1px solid #ccc; border-radius: 4px; cursor: crosshair; touch-action: none;
                   max-width: 100%; height: auto; }
.car-root .controls { display: flex; align-items: center; gap: 8px; }
.car-root .controls input[type=range] { flex: 1; }
.car-root button { padding: 2px 10px; }
.car-root .clock { font-variant-numeric: tabular-nums; min-width: 5em; text-align: right; }
"""

JS = """
export default function (component) {
  const { data, setStateValue, parentElement } = component;
  const prev = parentElement.__carDemo;
  if (prev) { cancelAnimationFrame(prev.raf); prev.root.remove(); }
  const d = data || {};
  const size = d.size, half = d.half, L = d.wall_L, dt = d.dt;
  const hl = d.car_length / 2, hw = d.car_width / 2;

  const root = document.createElement('div');
  root.className = 'car-root';
  root.innerHTML = `<canvas width="${size}" height="${size}"></canvas>
    <div class="controls"><button class="play">Pause</button><button class="replay">Replay</button>
    <input class="scrub" type="range" min="0" max="0" value="0" step="1"><span class="clock"></span></div>`;
  parentElement.appendChild(root);
  const cv = root.querySelector('canvas'), ctx = cv.getContext('2d');
  const playBtn = root.querySelector('.play'), replayBtn = root.querySelector('.replay');
  const scrub = root.querySelector('.scrub'), clock = root.querySelector('.clock');

  const S = size / (2 * half);
  const tx = (x) => (x + half) * S, ty = (y) => (half - y) * S;
  const results = d.results || {};
  const names = Object.keys(results);
  const nFrames = names.length ? Math.max(...names.map((n) => results[n].x.length)) : 0;
  const st = { raf: 0, root, drawing: null, hideResults: false,
               playing: nFrames > 0, idx: 0, base: 0, t0: performance.now() };
  parentElement.__carDemo = st;
  scrub.max = Math.max(0, nFrames - 1);
  root.querySelector('.controls').style.visibility = nFrames ? 'visible' : 'hidden';

  const toWorld = (ev) => {
    const r = cv.getBoundingClientRect();
    const px = (ev.clientX - r.left) * (cv.width / r.width), py = (ev.clientY - r.top) * (cv.height / r.height);
    return [px / S - half, half - py / S];
  };
  cv.addEventListener('pointerdown', (ev) => {
    cv.setPointerCapture(ev.pointerId);
    st.drawing = [toWorld(ev)];
    st.hideResults = true;
    st.playing = false;
  });
  cv.addEventListener('pointermove', (ev) => {
    if (!st.drawing) return;
    const w = toWorld(ev), last = st.drawing[st.drawing.length - 1];
    if (Math.hypot(w[0] - last[0], w[1] - last[1]) > 0.05) st.drawing.push(w);
  });
  const finish = () => {
    if (!st.drawing) return;
    const pts = st.drawing;
    if (pts.length >= 2) setStateValue('path', pts);
    else { st.drawing = null; st.hideResults = false; }
  };
  cv.addEventListener('pointerup', finish);
  cv.addEventListener('pointercancel', finish);

  const restartFrom = (i) => { st.base = i; st.idx = i; st.t0 = performance.now(); };
  playBtn.onclick = () => {
    if (!nFrames) return;
    if (st.playing) { st.playing = false; return; }
    restartFrom(st.idx >= nFrames - 1 ? 0 : st.idx);
    st.playing = true;
  };
  replayBtn.onclick = () => { if (nFrames) { restartFrom(0); st.playing = true; } };
  scrub.oninput = () => { restartFrom(parseInt(scrub.value)); };

  function polyline(pts, closed) {
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(tx(p[0]), ty(p[1])) : ctx.moveTo(tx(p[0]), ty(p[1]))));
    if (closed) ctx.closePath();
    ctx.stroke();
  }
  function car(x, y, th, color) {
    ctx.save();
    ctx.translate(tx(x), ty(y));
    ctx.rotate(-th);  // screen y points down
    ctx.fillStyle = color;
    ctx.fillRect(-hl * S, -hw * S, 2 * hl * S, 2 * hw * S);
    const f = 0.3 * hl;
    ctx.fillStyle = '#c82828';
    ctx.fillRect((hl - f) * S, -hw * S, f * S, 2 * hw * S);
    ctx.restore();
  }
  function draw() {
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, size, size);
    ctx.strokeStyle = '#999'; ctx.lineWidth = 1;
    ctx.strokeRect(tx(-L), ty(L), 2 * L * S, 2 * L * S);
    const path = st.drawing || d.path;
    const closed = st.drawing ? false : d.closed;
    if (path && path.length > 1) {
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      if (!st.drawing) { ctx.strokeStyle = '#e1ebfa'; ctx.lineWidth = 2 * d.lane_width * S; polyline(path, closed); }
      ctx.strokeStyle = '#7896dc'; ctx.lineWidth = 2; polyline(path, closed);
    } else {
      ctx.fillStyle = '#666'; ctx.font = '16px sans-serif'; ctx.textAlign = 'center';
      ctx.fillText('Drag to draw a path (end near the start for a loop)', size / 2, size / 2);
      ctx.textAlign = 'start';
    }
    if (st.hideResults) return;
    const hud = [];
    names.forEach((n) => {
      const r = results[n], i = Math.min(st.idx, r.x.length - 1), c = r.color;
      const j0 = Math.max(0, i - 400);
      const trail = [];
      for (let j = j0; j <= i; j++) trail.push([r.x[j], r.y[j]]);
      ctx.globalAlpha = 0.45; ctx.strokeStyle = c; ctx.lineWidth = 2; polyline(trail, false);
      const pl = r.plan[i], plan = [];
      for (let k = 0; k + 1 < pl.length; k += 2) plan.push([pl[k], pl[k + 1]]);
      ctx.globalAlpha = 0.9; ctx.setLineDash([5, 4]); ctx.strokeStyle = '#f08c1e'; polyline(plan, false);
      ctx.setLineDash([]); ctx.globalAlpha = 1;
      car(r.x[i], r.y[i], r.th[i], c);
      hud.push([c, `${n.padEnd(8)} t ${r.t[i].toFixed(2)} s  speed ${r.speed[i].toFixed(1)} m/s  off ${r.dev[i].toFixed(2)} m`]);
    });
    ctx.font = '13px monospace';
    hud.forEach(([c, s], k) => { ctx.fillStyle = c; ctx.fillText(s, 8, 18 + 16 * k); });
  }
  function frame(now) {
    if (st.playing && nFrames) {
      st.idx = Math.min(st.base + Math.floor((now - st.t0) / 1000 / dt), nFrames - 1);
      if (st.idx >= nFrames - 1) st.playing = false;
      scrub.value = st.idx;
    }
    playBtn.textContent = st.playing ? 'Pause' : 'Play';
    clock.textContent = `${(st.idx * dt).toFixed(2)} s`;
    draw();
    st.raf = requestAnimationFrame(frame);
  }
  st.raf = requestAnimationFrame(frame);
  return () => { cancelAnimationFrame(st.raf); root.remove(); };
}
"""

car_canvas = st.components.v2.component("car_path_canvas", css=CSS, js=JS)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def car_runs() -> list[Path]:
    """two_stage.py car runs with everything the learned planner needs, newest first."""
    dirs = {p.parent for p in MODELS.glob("two_stage_car_*/*/dynamics.pt")
            if (p.parent / "encoder.pt").exists() and (p.parent / "results.yaml").exists()}
    return sorted(dirs, key=lambda p: p.name, reverse=True)


@st.cache_resource
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def get_planner(kind: str, run_dir: str | None):
    env_kw = torch.load(Path(run_dir) / "dynamics.pt", map_location="cpu").get("env_kw", {}) if run_dir else {}
    env = make_env("car", **env_kw)
    if kind == "truth":
        return TruthPlanner(env, get_device())
    return LearnedPlanner(Path(run_dir), env, get_device())


def compact(frames: list[dict], color: str) -> dict:
    """Recorded frames -> JSON-friendly arrays for the canvas (plans subsampled 2×)."""
    s = np.stack([f["state"] for f in frames])
    r3 = lambda a: np.round(np.asarray(a, dtype=float), 3).tolist()  # noqa: E731
    return {
        "x": r3(s[:, 0]), "y": r3(s[:, 1]), "th": r3(s[:, 2]),
        "plan": [r3(f["plan"][::2].ravel()) for f in frames],
        "t": [round(f["t"], 2) for f in frames],
        "speed": r3([f["speed"] for f in frames]),
        "dev": r3([f["dev"] for f in frames]),
        "color": color,
    }


def summary(frames: list[dict], closed: bool) -> dict:
    last = frames[-1]
    if closed:
        result = f"lap {last['laps'][0]:.2f} s" if last["laps"] else f"no lap in {last['t']:.1f} s"
    else:
        result = f"finished in {last['t']:.2f} s" if last.get("finished") else f"not finished in {last['t']:.1f} s"
    return {
        "result": result,
        "mean speed (m/s)": round(float(np.mean([f["speed"] for f in frames])), 2),
        "max off path (m)": round(float(np.max([f["dev"] for f in frames])), 2),
        "mean plan (ms/step)": round(float(np.mean([f["plan_ms"] for f in frames])), 1),
    }


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Car Path MPPI", layout="wide")
st.title("Car path following: MPPI on true vs. learned dynamics")
ss = st.session_state
ss.setdefault("path", None)
ss.setdefault("results", {})
ss.setdefault("canvas_path", None)  # last path the canvas reported (survives "Clear path")

with st.sidebar:
    st.header("Planner")
    runs = car_runs()
    run = st.selectbox("Learned model (two_stage.py car run)", [None, *runs],
                       format_func=lambda p: "none (truth only)" if p is None else str(p.relative_to(MODELS)))
    if run is not None:
        hp = yaml.safe_load((run / "results.yaml").read_text())
        res = hp.get("results", {})
        st.caption(f"energy affine R² {res.get('energy/affine_r2', float('nan')):.3f} · "
                   f"heading winding ok {res.get('stage1/winding_ok_q2', float('nan')):.2f}")
    available = ["truth"] + (["learned"] if run is not None else [])
    chosen = st.multiselect("Drive with", available, default=available)
    with st.expander("MPPI and cost settings"):
        kw = {
            "horizon": st.number_input("Horizon (steps of 0.05 s)", 5, 200, DEFAULT_KW["horizon"]),
            "samples": st.number_input("Samples", 16, 8192, DEFAULT_KW["samples"], step=64),
            "iterations": st.number_input("Iterations per step", 1, 10, DEFAULT_KW["iterations"]),
            "noise": st.number_input("Action noise std", 0.01, 2.0, DEFAULT_KW["noise"]),
            "temperature": st.number_input("Temperature (on std-normalised costs)", 0.01, 10.0, DEFAULT_KW["temperature"]),
            "lane_width": st.number_input("Lane half-width (m)", 0.05, 2.0, DEFAULT_KW["lane_width"]),
            "w_lateral": st.number_input("w lateral", 0.0, 100.0, DEFAULT_KW["w_lateral"]),
            "w_off": st.number_input("w off-lane", 0.0, 1000.0, DEFAULT_KW["w_off"]),
            "w_progress": st.number_input("w progress (per m)", 0.0, 1000.0, DEFAULT_KW["w_progress"]),
            "w_smooth": st.number_input("w smooth", 0.0, 100.0, DEFAULT_KW["w_smooth"]),
            "seed": 0,
        }
        max_time = st.number_input("Max simulated time per drive (s)", 1.0, 600.0, 60.0)
    st.caption(f"device: {get_device()}")

env = get_planner("truth", str(run) if run else None).env
track = Track(ss.path) if ss.path and len(ss.path) >= 2 else None

c1, c2 = st.columns([1, 3])
drive = c1.button("Drive", type="primary", disabled=track is None or not chosen)
if c2.button("Clear path", disabled=ss.path is None):
    ss.path, ss.results = None, {}
    st.rerun()

if drive:
    ss.results = {}
    for name in chosen:
        torch.manual_seed(kw["seed"])
        planner = get_planner(name, str(run) if run else None)
        follower = PathFollower(planner, Track(ss.path), kw, get_device())
        bar = st.progress(0.0, text=f"driving with {name}…")

        def progress(fl, bar=bar, name=name):
            bar.progress(fl.progress_frac(), text=f"driving with {name}: sim {fl.steps * _DT:.1f} s")
            return True

        frames = simulate(follower, max_time, progress)
        bar.empty()
        if frames:
            ss.results[name] = {"frames": frames, "closed": track.closed}

canvas_col, info_col = st.columns([3, 2])
with canvas_col:
    data = {
        "size": CANVAS_PX, "half": env.wall_L + env.margin, "wall_L": env.wall_L, "dt": _DT,
        "car_length": CAR_LENGTH, "car_width": CAR_WIDTH, "lane_width": kw["lane_width"],
        "path": None if track is None else np.round(track.world, 3).tolist(),
        "closed": bool(track.closed) if track is not None else False,
        "results": {n: compact(r["frames"], COLORS[n]) for n, r in ss.results.items()},
    }
    out = car_canvas(data=data, key="car_canvas", default={"path": None}, on_path_change=lambda: None)
    new_path = getattr(out, "path", None)
    if new_path and new_path != ss.canvas_path:  # a newly drawn path
        ss.canvas_path, ss.path, ss.results = new_path, new_path, {}
        st.rerun()

with info_col:
    if ss.results:
        st.subheader("Results")
        st.table({n: summary(r["frames"], r["closed"]) for n, r in ss.results.items()})
        st.caption("Orange dashes: each planner's current plan (learned: mapped to the screen by an affine "
                   "fit between the path's chart and world points). Faint line: trail.")
    elif track is not None:
        st.info(f"{'Loop' if track.closed else 'Open path'} of {track.length_world:.1f} m. Press **Drive**.")
    else:
        st.info("Draw a path on the canvas.")
