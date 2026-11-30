"""Two-stage identifiability experiment: pixels -> (q, q̇) -> port-Hamiltonian dynamics.

Splits the pixel-to-dynamics problem at the kinematic/dynamic boundary:

  Stage 1 (kinematic). A *single-frame* encoder f(x_t) -> S¹ is trained
  contrastively, with no dynamics and no decoder. Its angle φ_t = atan2(f(x_t))
  is unwrapped along each rollout, and the velocity is a finite difference of
  φ, so velocity is never learned: it is fixed by the position chart and Δt.

  Stage 2 (dynamic). ``StatePHGN``, the same model as
  ``pendulum_statebased_offline.py``, is trained on the estimated (φ, φ̇)
  episodes exactly as it would be on ground truth (seed from one state, roll
  out, state-space MSE).

``--state-source`` picks one rung of the ladder, so each rung adds one source
of error:

  true      ground-truth (θ, θ̇)                 -> state-based baseline
  true_fd   true θ, finite-difference θ̇           -> isolates velocity-estimation error
  encoded   encoder φ, finite-difference φ̇        -> the full two-stage pipeline

What theory predicts: if stage 1 recovers the angle up to rotation/reflection
(φ = ±θ + c) and Δt is known, then (φ, φ̇) is (θ, θ̇) up to that symmetry, and
stage 2 is Duong et al.'s setting, so H_learned should be an affine function of
the true energy (scale fixed too if B is fixed). The headline metrics are
therefore ``energy/affine_r2`` (learned H vs true energy at matched samples,
affine fit) and, for stage 1, ``stage1/angle_err_rad`` and
``stage1/vel_slope`` (φ̇ ≈ k·θ̇; k = ±1 is an isometric chart).

Stage-1 positive pairs (``--pair-mode``):

  angle_jitter  two renders of the same angle, jittered by N(0, σ²) in angle
                (Zimmermann et al. 2021 setting; uses the true angle to build
                the pair, i.e. it assumes a symmetry/augmentation oracle)
  temporal      frames (x_t, x_{t+k}) from the training rollouts; uses no
                ground truth, so the chart need not be isometric

Caveat about finite differences: any finite difference of positions over one
Δt depends on the actions applied during that interval. The central difference
used here is p_t + (Δt/4)·B·(u_t − u_{t−1}) + O(Δt²), so (q, p̂) is not exactly
Markov under the recorded actions when the action jumps. ``true_fd`` measures
exactly this effect, separately from any encoder error.

Rendering: frames are drawn from a pre-rendered table of ``--render-table-size``
angles on a uniform grid (nearest neighbour). The Pendulum render does not
depend on θ̇, and at the default 8192 entries the quantisation (0.77 mrad) is
far below one pixel at 64×64. Rendering every state directly costs ~3.4 ms/frame.

Run (workstation):
    just run experiments/pendulum_two_stage.py --state-source encoded
"""

from __future__ import annotations

import os
import sys

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.pendulum import (  # noqa: E402
    _DRAG_COEFF,
    _DT,
    _G,
    PendulumPixelEnv,
    PendulumStateDataset,
    collect_state_data,
    collect_state_random_trajectories,
    collect_state_val_trajectories,
)
from experiments.pendulum_statebased_offline import _eval_loss, _train_epoch  # noqa: E402
from hamilton_rl.checkpoint import make_run_dir, save_state_model  # noqa: E402
from hamilton_rl.cli_config import config_option  # noqa: E402
from hamilton_rl.models import StatePHGN  # noqa: E402


# ---------------------------------------------------------------------------
# Stage 1: single-frame position encoder (from ~/src/phase-identifiability)
# ---------------------------------------------------------------------------


class FrameEncoder(nn.Module):
    """CNN on one (3, H, W) frame -> z in R^dim (no decoder, no dynamics)."""

    def __init__(self, in_ch: int = 3, dim: int = 2, width: int = 32, img_size: int = 64):
        super().__init__()
        c = width
        side = img_size // 16  # four stride-2 convs
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, c, 5, 2, 2), nn.GroupNorm(8, c), nn.GELU(),
            nn.Conv2d(c, 2 * c, 3, 2, 1), nn.GroupNorm(8, 2 * c), nn.GELU(),
            nn.Conv2d(2 * c, 2 * c, 3, 2, 1), nn.GroupNorm(8, 2 * c), nn.GELU(),
            nn.Conv2d(2 * c, 2 * c, 3, 2, 1), nn.GroupNorm(8, 2 * c), nn.GELU(),
            nn.Flatten(),
            nn.Linear(2 * c * side * side, 256), nn.GELU(),
            nn.Linear(256, dim),
        )
        # Mean training frame, subtracted from every input. The frames are mostly
        # static background, so without centering every frame embeds to nearly
        # the same point at init and the normalised InfoNCE can stay collapsed.
        self.register_buffer("x_mean", torch.zeros(in_ch, img_size, img_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x - self.x_mean)


def info_nce(anchor: torch.Tensor, positive: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE on the unit circle, sim = -||a - p||² / τ (vMF setting)."""
    anchor, positive = F.normalize(anchor, dim=-1), F.normalize(positive, dim=-1)
    logits = -torch.cdist(anchor, positive).pow(2) / tau
    labels = torch.arange(len(anchor), device=anchor.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def render_table(n: int, img_size: int) -> torch.Tensor:
    """(n, 3, H, W) uint8 renders at θ_j = -π + 2πj/n."""
    env = PendulumPixelEnv(img_size=img_size)
    env.reset()
    th = -np.pi + 2 * np.pi * np.arange(n) / n
    frames = [torch.from_numpy(env.set_state(float(t), 0.0)) for t in tqdm(th, desc="Rendering angle table")]
    env.close()
    return torch.stack(frames)


def table_index(theta: torch.Tensor, n: int) -> torch.Tensor:
    """Nearest render-table index for (any shape) angles."""
    return torch.round((theta + np.pi) / (2 * np.pi / n)).long() % n


def frames_for(table, idx, pixel_noise, g, dev):
    x = table[idx].float().div(255.0)
    if pixel_noise > 0:
        x = x + pixel_noise * torch.randn(x.shape, generator=g)
    return x.to(dev)


def train_encoder(table, train_episodes, kw, dev, writer) -> FrameEncoder:
    g = torch.Generator().manual_seed(kw["seed"])
    n = len(table)
    enc = FrameEncoder(3, 2, img_size=kw["img_size"]).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=kw["enc_lr"])
    total = kw["enc_epochs"] * kw["enc_steps_per_epoch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)

    # Temporal mode: positives are (x_t, x_{t+k}) from the training rollouts.
    if kw["pair_mode"] == "temporal":
        S = torch.stack([s[:, 0] for s, _ in train_episodes])  # (N, T+1) true θ, used only to pick frames
        traj_idx = table_index(S, n)
        k = kw["temporal_k"]
        mean_idx = traj_idx.reshape(-1)  # mean over the frames actually observed
    else:
        mean_idx = torch.arange(n)
    with torch.no_grad():
        total_frame = sum(table[c].float().div(255.0).sum(0) for c in mean_idx.split(4096))
        enc.x_mean.copy_((total_frame / len(mean_idx)).to(dev))

    bs = kw["enc_batch_size"]
    step = 0
    for ep in tqdm(range(kw["enc_epochs"]), desc="Stage 1 (encoder)", dynamic_ncols=True):
        enc.train()
        tot = 0.0
        for _ in range(kw["enc_steps_per_epoch"]):
            if kw["pair_mode"] == "angle_jitter":
                i = torch.randint(n, (bs,), generator=g)
                eps = torch.randn(bs, generator=g) * kw["sigma"]
                j = (i + torch.round(eps / (2 * np.pi / n)).long()) % n
            else:
                r = torch.randint(traj_idx.shape[0], (bs,), generator=g)
                t = torch.randint(traj_idx.shape[1] - k, (bs,), generator=g)
                i, j = traj_idx[r, t], traj_idx[r, t + k]
            a = frames_for(table, i, kw["pixel_noise"], g, dev)
            p = frames_for(table, j, kw["pixel_noise"], g, dev)
            loss = info_nce(enc(a), enc(p), kw["tau"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            step += 1
        writer.add_scalar("stage1/loss", tot / kw["enc_steps_per_epoch"], ep)
        for key, v in chart_topology(enc, table, kw, dev).items():
            writer.add_scalar(key, v, ep)
    return enc


@torch.no_grad()
def encode_angles(enc, table, theta: torch.Tensor, kw, dev, g) -> torch.Tensor:
    """φ = atan2(f(x)) for the frames rendered at (any shape) true angles θ."""
    enc.eval()
    flat = table_index(theta.reshape(-1), len(table))
    out = []
    for c in range(0, len(flat), 4096):
        z = enc(frames_for(table, flat[c : c + 4096], kw["pixel_noise"], g, dev))
        out.append(torch.atan2(z[:, 1], z[:, 0]).cpu())
    return torch.cat(out).reshape(theta.shape)


# ---------------------------------------------------------------------------
# Building (q, p̂) episodes
# ---------------------------------------------------------------------------


@torch.no_grad()
def chart_topology(enc, table, kw, dev) -> dict:
    """Is θ -> φ a diffeomorphism of the circle? Walk the whole render table.

    winding   net turns of φ while θ goes once around (±1 for a good chart,
              0 for a fold/collapse, ±2 for a double cover)
    fold_frac fraction of table steps where φ moves against the majority
              direction (0 for a monotone chart)
    max_step  largest |Δφ| between neighbouring table angles, relative to the
              uniform step 2π/n (a large value means a near-discontinuity)
    """
    th = torch.from_numpy(-np.pi + 2 * np.pi * np.arange(len(table)) / len(table)).float()
    phi = encode_angles(enc, table, th, {**kw, "pixel_noise": 0.0}, dev, torch.Generator()).numpy()
    d = wrap(np.diff(np.append(phi, phi[0])))
    winding = int(np.round(d.sum() / (2 * np.pi)))
    major = np.sign(d.sum()) or 1.0
    return {
        "stage1/winding": float(winding),
        "stage1/fold_frac": float(np.mean(np.sign(d) == -major)),
        "stage1/max_step_ratio": float(np.abs(d).max() / (2 * np.pi / len(table))),
    }


def finite_difference(q: torch.Tensor, actions: torch.Tensor, scheme: str, dt: float):
    """(T+1,) unwrapped positions, (T,) actions -> (states (T', 2), actions (T'-1,), kept idx).

    central : p̂_t = (q_{t+1} - q_{t-1}) / 2Δt   for t = 1..T-1
    backward: p̂_t = (q_t - q_{t-1}) / Δt          for t = 1..T
    """
    if scheme == "central":
        p = (q[2:] - q[:-2]) / (2 * dt)
        idx = torch.arange(1, len(q) - 1)
    else:
        p = (q[1:] - q[:-1]) / dt
        idx = torch.arange(1, len(q))
    states = torch.stack([q[idx], p], dim=-1)
    return states, actions[idx[:-1]], idx


def build_episodes(episodes, source, kw, enc=None, table=None, dev=None, g=None):
    """Return (model-coordinate episodes, matched true states) for one source."""
    if source == "true":
        return episodes, [s for s, _ in episodes]
    out, truth = [], []
    if source == "encoded":
        theta = torch.stack([s[:, 0] for s, _ in episodes])
        phi = encode_angles(enc, table, theta, kw, dev, g).numpy()
        q_all = torch.from_numpy(np.unwrap(phi, axis=1)).float()
    for e, (states, actions) in enumerate(episodes):
        q = states[:, 0] if source == "true_fd" else q_all[e]
        s_hat, a_hat, idx = finite_difference(q, actions, kw["fd_scheme"], _DT)
        out.append((s_hat, a_hat))
        truth.append(states[idx])
    return out, truth


# ---------------------------------------------------------------------------
# Metrics / figures
# ---------------------------------------------------------------------------


def true_energy(states: torch.Tensor) -> np.ndarray:
    """E = ½θ̇² + 1.5g(1 + cos θ) (matches pendulum_statebased_offline._true_hamiltonian)."""
    th, thd = states[..., 0].numpy(), states[..., 1].numpy()
    return 0.5 * thd**2 + 1.5 * _G * (1.0 + np.cos(th))


def _affine(x, y):
    a, b = np.polyfit(x, y, 1)
    r2 = 1.0 - np.sum((y - (a * x + b)) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(a), float(b), float(r2)


def chart_report(model_eps, truth) -> dict:
    """How (q, p̂) relates to the true (θ, θ̇): circle alignment + velocity slope."""
    q = torch.cat([s[:, 0] for s, _ in model_eps]).numpy()
    p = torch.cat([s[:, 1] for s, _ in model_eps]).numpy()
    th = torch.cat([s[:, 0] for s in truth]).numpy()
    thd = torch.cat([s[:, 1] for s in truth]).numpy()
    best = None
    for sgn in (1.0, -1.0):
        d = q - sgn * th
        c = float(np.angle(np.exp(1j * d).mean()))
        err = float(np.abs(wrap(d - c)).mean())
        if best is None or err < best[0]:
            best = (err, sgn, c)
    err, sgn, c = best
    k, b, r2 = _affine(thd, p)
    return {
        "chart/angle_err_rad": err,
        "chart/orientation": sgn,
        "chart/offset_rad": c,
        "chart/vel_slope": k,
        "chart/vel_intercept": b,
        "chart/vel_r2": r2,
        "chart/vel_rmse": float(np.sqrt(np.mean((p - (k * thd + b)) ** 2))),
    }


@torch.no_grad()
def energy_report(model, model_eps, truth, device) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    S = torch.cat([s for s, _ in model_eps]).to(device)
    H = model.H(S[:, :1], S[:, 1:]).squeeze(-1).cpu().numpy()
    E = np.concatenate([true_energy(s) for s in truth])
    a, b, r2 = _affine(E, H)
    rank = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    rho = float(np.corrcoef(rank(E), rank(H))[0, 1])
    return {"energy/affine_r2": r2, "energy/slope": a, "energy/intercept": b, "energy/spearman": rho}, E, H


@torch.no_grad()
def energy_figure(model, model_eps, E, H, rep, device) -> plt.Figure:
    model.eval()
    S = torch.cat([s for s, _ in model_eps])
    qd = wrap(S[:, 0].numpy())
    pd = S[:, 1].numpy()
    plo, phi_ = np.percentile(pd, [0.5, 99.5])
    gq, gp = torch.meshgrid(torch.linspace(-np.pi, np.pi, 160), torch.linspace(plo, phi_, 160), indexing="xy")
    Hg = model.H(gq.reshape(-1, 1).to(device), gp.reshape(-1, 1).to(device)).reshape(gq.shape).cpu().numpy()

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    im = ax[0].imshow(Hg, origin="lower", aspect="auto", extent=[-np.pi, np.pi, plo, phi_], cmap="viridis")
    ax[0].scatter(qd[::7], pd[::7], s=1, alpha=0.15, color="white")
    ax[0].set_xlabel("q (model coordinate, wrapped)")
    ax[0].set_ylabel("p̂ (model coordinate)")
    ax[0].set_title("Learned H over model phase space + data")
    fig.colorbar(im, ax=ax[0], label="H_learned")

    rng = np.random.default_rng(0)
    i = rng.choice(len(E), size=min(4000, len(E)), replace=False)
    ax[1].scatter(E[i], H[i], s=3, alpha=0.25)
    x = np.array([E.min(), E.max()])
    ax[1].plot(x, rep["energy/slope"] * x + rep["energy/intercept"], color="crimson",
               label=f"y = {rep['energy/slope']:.3f}x + {rep['energy/intercept']:.2f}\n"
                     f"affine R² = {rep['energy/affine_r2']:.3f}")
    ax[1].set_xlabel("E_true(θ, θ̇) at matched samples")
    ax[1].set_ylabel("H_learned(q, p̂)")
    ax[1].legend(fontsize=9)
    ax[1].set_title("Energy identifiability")
    fig.tight_layout()
    return fig


def chart_figure(model_eps, truth, rep) -> plt.Figure:
    q = torch.cat([s[:, 0] for s, _ in model_eps]).numpy()
    p = torch.cat([s[:, 1] for s, _ in model_eps]).numpy()
    th = torch.cat([s[:, 0] for s in truth]).numpy()
    thd = torch.cat([s[:, 1] for s in truth]).numpy()
    i = np.random.default_rng(0).choice(len(q), size=min(4000, len(q)), replace=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(wrap(th[i]), wrap(q[i] - rep["chart/offset_rad"]), s=2, alpha=0.3)
    ax[0].set_xlabel("θ")
    ax[0].set_ylabel("q − offset (wrapped)")
    ax[0].set_title(f"position chart, mean |err| = {rep['chart/angle_err_rad']:.3f} rad")
    ax[1].scatter(thd[i], p[i], s=2, alpha=0.3)
    ax[1].set_xlabel("θ̇")
    ax[1].set_ylabel("p̂")
    ax[1].set_title(f"velocity: slope {rep['chart/vel_slope']:.3f}, R² {rep['chart/vel_r2']:.4f}")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.command()
@config_option
@click.option("--state-source", type=click.Choice(["true", "true_fd", "encoded"]), default="encoded", show_default=True,
              help="Which (q, p) stage 2 trains on (see module docstring)")
@click.option("--seed", type=int, default=0, show_default=True)
# data (same collectors/defaults as pendulum_statebased_offline.py)
@click.option("--n-episodes", type=int, default=200, show_default=True)
@click.option("--epsilon", type=float, default=0.1, show_default=True, help="Fraction of steps with random uniform action")
@click.option("--energy-k", type=float, default=1.0, show_default=True)
@click.option("--max-steps", type=int, default=200, show_default=True)
@click.option("--damping", type=float, default=0.0, show_default=True)
@click.option("--drag", type=float, default=_DRAG_COEFF, show_default=True, help="Quadratic drag (data and --r-source=canonical)")
@click.option("--n-val-episodes", type=int, default=50, show_default=True, help="Val episodes per type")
@click.option("--fd-scheme", type=click.Choice(["central", "backward"]), default="central", show_default=True)
# stage 1
@click.option("--encoder-ckpt", type=click.Path(exists=True, dir_okay=False), default=None,
              help="Load a stage-1 encoder.pt instead of training one")
@click.option("--pair-mode", type=click.Choice(["angle_jitter", "temporal"]), default="angle_jitter", show_default=True)
@click.option("--sigma", type=float, default=0.1, show_default=True, help="angle_jitter: std (rad) between views")
@click.option("--temporal-k", type=int, default=1, show_default=True, help="temporal: frame offset of the positive")
@click.option("--tau", type=float, default=0.2, show_default=True)
@click.option("--pixel-noise", type=float, default=0.0, show_default=True, help="Gaussian pixel noise per observation")
@click.option("--img-size", type=int, default=64, show_default=True)
@click.option("--render-table-size", type=int, default=8192, show_default=True)
@click.option("--enc-epochs", type=int, default=30, show_default=True)
@click.option("--enc-steps-per-epoch", type=int, default=150, show_default=True)
@click.option("--enc-batch-size", type=int, default=256, show_default=True)
@click.option("--enc-lr", type=float, default=1e-3, show_default=True)
# stage 2 model (same as pendulum_statebased_offline.py)
@click.option("--hidden-dim", type=int, default=256, show_default=True)
@click.option("--dt", type=float, default=0.1, show_default=True)
@click.option("--separable/--no-separable", default=True, show_default=True)
@click.option("--h-source", type=click.Choice(["learned", "canonical"]), default="learned", show_default=True)
@click.option("--r-source", type=click.Choice(["learned", "fixed_damping", "canonical"]), default="learned", show_default=True)
@click.option("--b-source", type=click.Choice(["learned", "fixed_ones", "canonical"]), default="learned", show_default=True)
@click.option("--quadratic-t/--no-quadratic-t", default=True, show_default=True)
@click.option("--state-dep-r", is_flag=True, default=False)
@click.option("--integrator", type=click.Choice(["auto", "rk4", "leapfrog"]), default="auto", show_default=True)
# stage 2 training
@click.option("--epochs", type=int, default=3000, show_default=True)
@click.option("--batch-size", type=int, default=16, show_default=True)
@click.option("--h-lr", type=float, default=1e-4, show_default=True)
@click.option("--structural-lr", type=float, default=1e-2, show_default=True)
@click.option("--grad-clip", type=float, default=1.0, show_default=True)
@click.option("--seq-len-start", type=int, default=5, show_default=True)
@click.option("--curriculum-epochs", type=int, default=1000, show_default=True,
              help="Linear rollout-length ramp to the full episode over this many epochs "
                   "(0 = statebased's EMA-loss gate, which can stall when p̂ is noisy)")
@click.option("--ema-alpha", type=float, default=0.99, show_default=True)
@click.option("--seq-len-advance-threshold", type=float, default=0.005, show_default=True)
@click.option("--log-every", type=int, default=5, show_default=True)
@click.option("--val-every", type=int, default=50, show_default=True)
def main(**kw):
    sys.stdout.reconfigure(line_buffering=True)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    torch.manual_seed(kw["seed"])
    np.random.seed(kw["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  state_source={kw['state_source']}")

    tag = f"pendulum_two_stage_{kw['state_source']}"
    writer = SummaryWriter(comment=f"_{tag}")
    run_dir = make_run_dir(tag)
    writer.add_text("hparams", "```\n" + yaml.dump(kw, sort_keys=False) + "\n```")

    data_kw = dict(damping=kw["damping"], drag=kw["drag"])
    train_raw = collect_state_data(n_episodes=kw["n_episodes"], epsilon=kw["epsilon"],
                                   energy_k=kw["energy_k"], max_steps=kw["max_steps"], **data_kw)
    val_raw = {
        "energy_pump": collect_state_val_trajectories(n_episodes=kw["n_val_episodes"], max_steps=kw["max_steps"],
                                                      energy_k=kw["energy_k"], **data_kw),
        "random": collect_state_random_trajectories(n_episodes=kw["n_val_episodes"], max_steps=kw["max_steps"], **data_kw),
    }

    # ---- Stage 1 ----
    enc = table = None
    g = torch.Generator().manual_seed(kw["seed"] + 1)
    if kw["state_source"] == "encoded":
        table = render_table(kw["render_table_size"], kw["img_size"])
        if kw["encoder_ckpt"]:
            enc = FrameEncoder(3, 2, img_size=kw["img_size"]).to(device)
            enc.load_state_dict(torch.load(kw["encoder_ckpt"], map_location=device))
        else:
            enc = train_encoder(table, train_raw, kw, device, writer)
        torch.save(enc.state_dict(), run_dir / "encoder.pt")
        topo = chart_topology(enc, table, kw, device)
        print("Stage 1 topology:", topo)
        if abs(topo["stage1/winding"]) != 1 or topo["stage1/fold_frac"] > 0:
            print("WARNING: stage-1 chart is not a diffeomorphism of the circle; "
                  "stage 2 is then not testing the theory's assumption.")

    train_eps, train_truth = build_episodes(train_raw, kw["state_source"], kw, enc, table, device, g)
    val = {k: build_episodes(v, kw["state_source"], kw, enc, table, device, g) for k, v in val_raw.items()}

    results = dict(topo) if kw["state_source"] == "encoded" else {}
    eval_eps = [e for k in val for e in val[k][0]]
    eval_truth = [t for k in val for t in val[k][1]]
    if kw["state_source"] != "true":
        rep = chart_report(eval_eps, eval_truth)
        results.update(rep)
        for k, v in rep.items():
            writer.add_scalar(k, v, 0)
        fig = chart_figure(eval_eps, eval_truth, rep)
        writer.add_figure("chart/scatter", fig, 0)
        fig.savefig(run_dir / "chart.png", dpi=110)
        plt.close(fig)
        print("Stage 1 chart:", {k: round(v, 4) for k, v in rep.items()})

    # ---- Stage 2 ----
    loader = DataLoader(PendulumStateDataset(train_eps), batch_size=kw["batch_size"], shuffle=True,
                        pin_memory=device.type == "cuda")
    model = StatePHGN(
        hidden_dim=kw["hidden_dim"], dt=kw["dt"], control_dim=1, separable=kw["separable"],
        h_source=kw["h_source"], r_source=kw["r_source"], b_source=kw["b_source"],
        damping=kw["damping"], drag=kw["drag"], quadratic_t=kw["quadratic_t"],
        state_dep_r=kw["state_dep_r"], integrator=kw["integrator"],
    ).to(device)
    groups = []
    if list(model.hamiltonian.parameters()):
        groups.append({"params": list(model.hamiltonian.parameters()), "lr": kw["h_lr"]})
    if model.structural_parameters():
        groups.append({"params": model.structural_parameters(), "lr": kw["structural_lr"]})
    opt = torch.optim.Adam(groups)

    full_seq_len = train_eps[0][1].shape[0]
    seq_len, ema = kw["seq_len_start"], None
    metrics = {}
    for epoch in tqdm(range(kw["epochs"]), desc="Stage 2 (dynamics)", dynamic_ncols=True):
        metrics = _train_epoch(model=model, loader=loader, optimizer=opt, grad_clip=kw["grad_clip"],
                               device=device, seq_len=seq_len)
        ema = metrics["train/loss"] if ema is None else kw["ema_alpha"] * ema + (1 - kw["ema_alpha"]) * metrics["train/loss"]
        if kw["curriculum_epochs"] > 0:
            frac = min(1.0, (epoch + 1) / kw["curriculum_epochs"])
            seq_len = int(round(kw["seq_len_start"] + frac * (full_seq_len - kw["seq_len_start"])))
        elif ema < kw["seq_len_advance_threshold"] and seq_len < full_seq_len:
            seq_len += 1

        if (epoch + 1) % kw["log_every"] == 0:
            for k, v in metrics.items():
                writer.add_scalar(k, v, epoch)
            writer.add_scalar("train/seq_len", seq_len, epoch)
            writer.add_scalar("structure/b", model.get_b().item(), epoch)

        last = epoch + 1 == kw["epochs"]
        if kw["val_every"] > 0 and ((epoch + 1) % kw["val_every"] == 0 or last):
            for name, (eps, _) in val.items():
                writer.add_scalar(f"val/loss/{name}", _eval_loss(model, eps, device), epoch)
            rep, E, H = energy_report(model, eval_eps, eval_truth, device)
            for k, v in rep.items():
                writer.add_scalar(k, v, epoch)
            fig = energy_figure(model, eval_eps, E, H, rep, device)
            writer.add_figure("energy/landscape", fig, epoch)
            if last:
                fig.savefig(run_dir / "energy.png", dpi=110)
            plt.close(fig)
            tqdm.write(f"  epoch {epoch + 1:5d} seq_len={seq_len:3d} loss={metrics['train/loss']:.5f} "
                       f"affine_R2={rep['energy/affine_r2']:.4f} b={model.get_b().item():.3f}")

    rep, _, _ = energy_report(model, eval_eps, eval_truth, device)
    results.update(rep)
    results["structure/b"] = float(model.get_b().item())
    for name, (eps, _) in val.items():
        results[f"val/loss/{name}"] = _eval_loss(model, eps, device)
    results = {k: float(v) for k, v in results.items()}
    (run_dir / "results.yaml").write_text(yaml.dump({"hparams": kw, "results": results}, sort_keys=False))
    save_state_model(run_dir, "final", model, kw, metrics, kw["epochs"] - 1,
                     data_config={k: kw[k] for k in ("n_episodes", "epsilon", "energy_k", "max_steps", "damping", "drag",
                                                     "state_source", "fd_scheme")})
    print("\nResults:", yaml.dump(results, sort_keys=False), sep="\n")
    print(f"Wrote {run_dir}")
    writer.close()
    sys.stdout.flush()  # os._exit skips buffered output when stdout is piped
    os._exit(0)


if __name__ == "__main__":
    main()
