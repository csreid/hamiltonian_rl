"""Two-stage identifiability experiment on the 2-DoF point mass: pixels -> (q, q̇) -> PH dynamics.

The point-mass analog of ``pendulum_two_stage.py``. With no periodic coordinate
the stage-1 chart is a map from a box in R² to R², so there is no
circle-embedding/winding obstruction (the pendulum encoder's failure mode).

  Stage 1 (kinematic). A single-frame encoder f(x_t) -> R² (unnormalised) is
  trained with Gaussian InfoNCE. q̂_t = f(x_t); p̂ is a finite difference of q̂
  along each rollout, so velocity is never learned.

  Stage 2 (dynamic). ``HamiltonianFlowModel(latent_dim=4, physics="point_mass",
  phi_source="identity")`` is trained directly on the (q̂, p̂) episodes by
  closed-loop rollout MSE in state space (seed from one state).

``--state-source`` picks the rung:

  true      ground-truth (x, y, vx, vy)
  true_fd   true (x, y), finite-difference velocity
  encoded   encoder q̂, finite-difference p̂

Metrics:
  chart/*    affine fit q̂ ≈ A q + b (R², residual), and A's singular values:
             equal singular values = similarity (rotation/reflection + scale),
             the Zimmermann et al. 2021 prediction for Gaussian InfoNCE with
             --pair-mode jitter. vel_r2: p̂ against A·q̇.
  energy/*   learned H against the true energy at matched samples: one affine
             fit (affine_r2) and a per-axis fit H ≈ a_x E_x + a_y E_y + k
             (peraxis_r2, a_x, a_y). The axes are energetically decoupled, so
             theory allows a separate scale per axis when the chart is
             axis-aligned; a rotated chart mixes them.

Stage-1 positive pairs (``--pair-mode``):
  jitter    renders at q and q + N(0, σ²I), with q uniform on the box
            [-pos_box, pos_box]² (uses the true position to build pairs)
  temporal  frames (x_t, x_{t+k}) from the training rollouts (no ground truth)

Rendering: a continuous anti-aliased torch renderer that matches
``PointMassPixelEnv``'s scene (white background, disc of radius 0.15 in colour
(30, 30, 180), frame extent ±(L + 1), world-up = screen-up). The pygame env
draws at integer pixel centres on a 200 px canvas, which quantises position to
6/200 = 0.03 world units, and so puts up to ±0.3 units/s of noise into
finite-difference velocity at Δt = 0.05. The torch renderer avoids that and
is fast enough to render contrastive pairs on the fly.

Run (workstation):
    just run experiments/point_mass_two_stage.py --state-source encoded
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
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.point_mass import (  # noqa: E402
    _DRAG_COEFF,
    _DT,
    _K_WALL,
    _L_WALL,
    _U_MAX,
    StateDataset,
    collect_state_data,
)
from experiments.pendulum_two_stage import FrameEncoder  # noqa: E402
from hamilton_rl.checkpoint import make_run_dir  # noqa: E402
from hamilton_rl.cli_config import config_option  # noqa: E402
from hamilton_rl.models import HamiltonianFlowModel  # noqa: E402

_MARGIN = 1.0  # PointMassPixelEnv default: frame shows [-(L+margin), L+margin]²
_RADIUS = 0.15  # PointMassPixelEnv default mass_radius (world units)
_COLOR = torch.tensor([30.0, 30.0, 180.0]) / 255.0


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render(q: torch.Tensor, img_size: int = 64, L: float = _L_WALL) -> torch.Tensor:
    """(N, 2) world positions -> (N, 3, H, W) float frames in [0, 1].

    Pixel coverage ≈ clamp((r − d)/w + ½, 0, 1), with d the distance from the
    pixel centre to the disc centre and w the pixel width: a standard
    anti-aliasing approximation that is continuous in q.
    """
    half = L + _MARGIN
    w = 2 * half / img_size
    c = -half + (torch.arange(img_size, device=q.device, dtype=q.dtype) + 0.5) * w
    gx = c.view(1, 1, -1)              # world x of column j
    gy = c.flip(0).view(1, -1, 1)      # world y of row i (row 0 = top)
    d = torch.sqrt((gx - q[:, 0].view(-1, 1, 1)) ** 2 + (gy - q[:, 1].view(-1, 1, 1)) ** 2)
    cov = ((_RADIUS - d) / w + 0.5).clamp(0.0, 1.0).unsqueeze(1)  # (N, 1, H, W)
    col = _COLOR.to(q.device, q.dtype).view(1, 3, 1, 1)
    return 1.0 - cov * (1.0 - col)


def gaussian_info_nce(a: torch.Tensor, p: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE with sim = −||a − p||²/τ in unnormalised R^d."""
    logits = -torch.cdist(a, p).pow(2) / tau
    labels = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


# ---------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------


def train_encoder(train_episodes, kw, dev, writer) -> FrameEncoder:
    g = torch.Generator().manual_seed(kw["seed"])
    enc = FrameEncoder(3, 2, img_size=kw["img_size"]).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=kw["enc_lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, kw["enc_epochs"] * kw["enc_steps_per_epoch"])
    Q = torch.stack([s[:, :2] for s, _ in train_episodes])  # (N, T+1, 2)
    box, bs, k = kw["pos_box"], kw["enc_batch_size"], kw["temporal_k"]

    # Input centering: mean frame over the positions stage 1 will see.
    with torch.no_grad():
        if kw["pair_mode"] == "temporal":
            sample = Q.reshape(-1, 2)[torch.randint(Q.shape[0] * Q.shape[1], (8192,), generator=g)]
        else:
            sample = (torch.rand(8192, 2, generator=g) * 2 - 1) * box
        enc.x_mean.copy_(render(sample.to(dev), kw["img_size"]).mean(0))

    for ep in tqdm(range(kw["enc_epochs"]), desc="Stage 1 (encoder)", dynamic_ncols=True):
        enc.train()
        tot = 0.0
        for _ in range(kw["enc_steps_per_epoch"]):
            if kw["pair_mode"] == "jitter":
                qa = (torch.rand(bs, 2, generator=g) * 2 - 1) * box
                qb = qa + kw["sigma"] * torch.randn(bs, 2, generator=g)
            else:
                r = torch.randint(Q.shape[0], (bs,), generator=g)
                t = torch.randint(Q.shape[1] - k, (bs,), generator=g)
                qa, qb = Q[r, t], Q[r, t + k]
            xa, xb = render(qa.to(dev), kw["img_size"]), render(qb.to(dev), kw["img_size"])
            if kw["pixel_noise"] > 0:
                xa = xa + kw["pixel_noise"] * torch.randn_like(xa)
                xb = xb + kw["pixel_noise"] * torch.randn_like(xb)
            loss = gaussian_info_nce(enc(xa), enc(xb), kw["tau"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        writer.add_scalar("stage1/loss", tot / kw["enc_steps_per_epoch"], ep)
        if (ep + 1) % max(1, kw["enc_epochs"] // 10) == 0 or ep + 1 == kw["enc_epochs"]:
            rep = grid_chart(enc, kw, dev)
            for key, v in rep.items():
                writer.add_scalar(key, v, ep)
            tqdm.write(f"  stage1 ep {ep + 1}: loss {tot / kw['enc_steps_per_epoch']:.4f}  "
                       f"grid affine R² {rep['stage1/grid_affine_r2']:.4f}  sv ratio {rep['stage1/grid_sv_ratio']:.3f}")
    return enc


@torch.no_grad()
def encode_positions(enc, q: torch.Tensor, kw, dev) -> torch.Tensor:
    """(..., 2) true positions -> (..., 2) encoder outputs for their rendered frames."""
    enc.eval()
    flat = q.reshape(-1, 2)
    out = []
    for c in range(0, len(flat), 4096):
        x = render(flat[c : c + 4096].to(dev), kw["img_size"])
        if kw["pixel_noise"] > 0:
            x = x + kw["pixel_noise"] * torch.randn_like(x)
        out.append(enc(x).cpu())
    return torch.cat(out).reshape(q.shape)


def affine_fit(X: np.ndarray, Y: np.ndarray):
    """Least-squares Y ≈ X A^T + b. Returns (A, b, R² pooled over columns, residual RMSE)."""
    Xa = np.concatenate([X, np.ones((len(X), 1))], 1)
    W, *_ = np.linalg.lstsq(Xa, Y, rcond=None)
    res = Y - Xa @ W
    r2 = 1.0 - (res**2).sum() / ((Y - Y.mean(0)) ** 2).sum()
    return W[:-1].T, W[-1], float(r2), float(np.sqrt((res**2).mean()))


def grid_chart(enc, kw, dev) -> dict:
    """Affine-ness of the chart on a uniform grid over the box (no dynamics involved)."""
    s = torch.linspace(-kw["pos_box"], kw["pos_box"], 48)
    q = torch.stack(torch.meshgrid(s, s, indexing="xy"), -1).reshape(-1, 2)
    qh = encode_positions(enc, q, kw, dev).numpy()
    A, _, r2, _ = affine_fit(q.numpy(), qh)
    sv = np.linalg.svd(A, compute_uv=False)
    return {"stage1/grid_affine_r2": r2, "stage1/grid_sv_ratio": float(sv[1] / sv[0])}


# ---------------------------------------------------------------------------
# Building (q, p̂) episodes
# ---------------------------------------------------------------------------


def build_episodes(episodes, source, kw, enc=None, dev=None):
    """Return (model-coordinate episodes, matched true states (T', 4))."""
    if source == "true":
        return episodes, [s for s, _ in episodes]
    Q = torch.stack([s[:, :2] for s, _ in episodes])  # (N, T+1, 2)
    if source == "encoded":
        Q = encode_positions(enc, Q, kw, dev)
    out, truth = [], []
    for e, (states, actions) in enumerate(episodes):
        q = Q[e]
        if kw["fd_scheme"] == "central":
            p = (q[2:] - q[:-2]) / (2 * _DT)
            idx = torch.arange(1, len(q) - 1)
        else:
            p = (q[1:] - q[:-1]) / _DT
            idx = torch.arange(1, len(q))
        out.append((torch.cat([q[idx], p], -1), actions[idx[:-1]]))
        truth.append(states[idx])
    return out, truth


# ---------------------------------------------------------------------------
# Metrics / figures
# ---------------------------------------------------------------------------


def axis_energies(s: torch.Tensor, k: float, L: float) -> np.ndarray:
    """(T, 4) true states -> (T, 2) per-axis energies E_i = ½v_i² + ¼k(|x_i| − L)₊⁴."""
    q, p = s[:, :2], s[:, 2:]
    V = 0.25 * k * (q.abs() - L).clamp_min(0.0) ** 4
    return (0.5 * p**2 + V).numpy()


def chart_report(model_eps, truth) -> dict:
    qh = torch.cat([s[:, :2] for s, _ in model_eps]).numpy()
    ph = torch.cat([s[:, 2:] for s, _ in model_eps]).numpy()
    q = torch.cat([s[:, :2] for s in truth]).numpy()
    v = torch.cat([s[:, 2:] for s in truth]).numpy()
    A, _, r2, rmse = affine_fit(q, qh)
    U, sv, Vt = np.linalg.svd(A)
    scale = float(np.sqrt(sv[0] * sv[1]))
    # Velocity under the fitted chart: p̂ should be A·v.
    pv = v @ A.T
    vel_r2 = 1.0 - ((ph - pv) ** 2).sum() / ((ph - ph.mean(0)) ** 2).sum()
    # Rotation angle of the closest similarity (polar decomposition), in degrees.
    Rm = U @ Vt
    rot = float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0])))
    return {
        "chart/affine_r2": r2,
        "chart/affine_rmse_rel": rmse / scale,
        "chart/scale": scale,
        "chart/sv_ratio": float(sv[1] / sv[0]),
        "chart/det_sign": float(np.sign(np.linalg.det(A))),
        "chart/rotation_deg": rot,
        "chart/vel_r2": float(vel_r2),
    }


@torch.no_grad()
def energy_report(model, model_eps, truth, kw, device):
    model.eval()
    S = torch.cat([s for s, _ in model_eps]).to(device)
    H = model.hamiltonian(S[:, :2], S[:, 2:]).reshape(-1).cpu().numpy()
    Ei = np.concatenate([axis_energies(s, kw["wall_stiffness"], _L_WALL) for s in truth])
    E = Ei.sum(1)
    a, b = np.polyfit(E, H, 1)
    r2 = 1.0 - ((H - (a * E + b)) ** 2).sum() / ((H - H.mean()) ** 2).sum()
    W, _, r2_axis, _ = affine_fit(Ei, H[:, None])
    return {
        "energy/affine_r2": float(r2),
        "energy/slope": float(a),
        "energy/intercept": float(b),
        "energy/peraxis_r2": float(r2_axis),
        "energy/a_x": float(W[0, 0]),
        "energy/a_y": float(W[0, 1]),
    }, E, H


def energy_figure(E, H, rep) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    i = np.random.default_rng(0).choice(len(E), size=min(5000, len(E)), replace=False)
    ax.scatter(E[i], H[i], s=3, alpha=0.25)
    x = np.array([E.min(), E.max()])
    ax.plot(x, rep["energy/slope"] * x + rep["energy/intercept"], color="crimson",
            label=f"affine R² = {rep['energy/affine_r2']:.3f}\n"
                  f"per-axis R² = {rep['energy/peraxis_r2']:.3f} "
                  f"(a_x={rep['energy/a_x']:.2f}, a_y={rep['energy/a_y']:.2f})")
    ax.set_xlabel("E_true at matched samples")
    ax.set_ylabel("H_learned(q̂, p̂)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def chart_figure(model_eps, truth) -> plt.Figure:
    """Grid of true positions coloured by x and y, mapped through the chart."""
    qh = torch.cat([s[:, :2] for s, _ in model_eps]).numpy()
    q = torch.cat([s[:, :2] for s in truth]).numpy()
    i = np.random.default_rng(0).choice(len(q), size=min(6000, len(q)), replace=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for a, j, name in ((ax[0], 0, "x"), (ax[1], 1, "y")):
        sc = a.scatter(qh[i, 0], qh[i, 1], c=q[i, j], s=2, cmap="coolwarm")
        a.set_title(f"q̂ coloured by true {name}")
        a.set_aspect("equal")
        fig.colorbar(sc, ax=a)
    fig.tight_layout()
    return fig


@torch.no_grad()
def rollout_loss(model, eps, device) -> float:
    model.eval()
    S = torch.stack([s for s, _ in eps]).to(device)
    A = torch.stack([a for _, a in eps]).to(device)
    q, p = S[:, 0, :2], S[:, 0, 2:]
    tot = 0.0
    for t in range(A.shape[1]):
        q, p = model.controlled_step(q, p, A[:, t])
        tot += F.mse_loss(torch.cat([q, p], -1), S[:, t + 1]).item()
    return tot / A.shape[1]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.command()
@config_option
@click.option("--state-source", type=click.Choice(["true", "true_fd", "encoded"]), default="encoded", show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
# data
@click.option("--n-episodes", type=int, default=200, show_default=True)
@click.option("--n-val-episodes", type=int, default=50, show_default=True)
@click.option("--max-steps", type=int, default=200, show_default=True)
@click.option("--damping", type=float, default=0.0, show_default=True)
@click.option("--drag", type=float, default=_DRAG_COEFF, show_default=True)
@click.option("--max-speed", type=float, default=4.0, show_default=True)
@click.option("--wall-stiffness", type=float, default=_K_WALL, show_default=True,
              help="Only used for the true-energy metric; data uses data.point_mass's _K_WALL")
@click.option("--fd-scheme", type=click.Choice(["central", "backward"]), default="central", show_default=True)
# stage 1
@click.option("--encoder-ckpt", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--pair-mode", type=click.Choice(["jitter", "temporal"]), default="jitter", show_default=True)
@click.option("--sigma", type=float, default=0.15, show_default=True, help="jitter: position std (world units)")
@click.option("--pos-box", type=float, default=2.9, show_default=True, help="jitter: anchors uniform on [-b, b]²")
@click.option("--temporal-k", type=int, default=1, show_default=True)
@click.option("--tau", type=float, default=1.0, show_default=True)
@click.option("--pixel-noise", type=float, default=0.0, show_default=True)
@click.option("--img-size", type=int, default=64, show_default=True)
@click.option("--enc-epochs", type=int, default=30, show_default=True)
@click.option("--enc-steps-per-epoch", type=int, default=150, show_default=True)
@click.option("--enc-batch-size", type=int, default=256, show_default=True)
@click.option("--enc-lr", type=float, default=1e-3, show_default=True)
# stage 2 model
@click.option("--dt", type=float, default=_DT, show_default=True)
@click.option("--h-source", type=click.Choice(["learned", "canonical"]), default="learned", show_default=True)
@click.option("--r-source", type=click.Choice(["learned", "fixed_damping", "canonical"]), default="learned", show_default=True)
@click.option("--b-source", type=click.Choice(["learned", "fixed_ones", "canonical"]), default="learned", show_default=True)
@click.option("--quadratic-t/--no-quadratic-t", default=True, show_default=True)
@click.option("--state-dep-r/--no-state-dep-r", default=True, show_default=True,
              help="Needed for a learned R to express quadratic drag")
@click.option("--integrator", type=click.Choice(["rk4", "leapfrog"]), default="leapfrog", show_default=True)
# stage 2 training
@click.option("--epochs", type=int, default=3000, show_default=True)
@click.option("--batch-size", type=int, default=16, show_default=True)
@click.option("--h-lr", type=float, default=1e-4, show_default=True)
@click.option("--structural-lr", type=float, default=1e-2, show_default=True)
@click.option("--grad-clip", type=float, default=1.0, show_default=True)
@click.option("--seq-len-start", type=int, default=5, show_default=True)
@click.option("--max-seq-len", type=int, default=50, show_default=True,
              help="Training rollouts are random windows of at most this length")
@click.option("--curriculum-epochs", type=int, default=1000, show_default=True)
@click.option("--log-every", type=int, default=5, show_default=True)
@click.option("--val-every", type=int, default=50, show_default=True)
def main(**kw):
    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(kw["seed"])
    np.random.seed(kw["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  state_source={kw['state_source']}")
    tag = f"point_mass_two_stage_{kw['state_source']}"
    writer = SummaryWriter(comment=f"_{tag}")
    run_dir = make_run_dir(tag)
    writer.add_text("hparams", "```\n" + yaml.dump(kw, sort_keys=False) + "\n```")

    data_kw = dict(max_steps=kw["max_steps"], damping=kw["damping"], drag=kw["drag"], max_speed=kw["max_speed"])
    train_raw = collect_state_data(n_episodes=kw["n_episodes"], **data_kw)
    val_raw = collect_state_data(n_episodes=kw["n_val_episodes"], **data_kw)

    # ---- Stage 1 ----
    enc = None
    results = {}
    if kw["state_source"] == "encoded":
        if kw["encoder_ckpt"]:
            enc = FrameEncoder(3, 2, img_size=kw["img_size"]).to(device)
            enc.load_state_dict(torch.load(kw["encoder_ckpt"], map_location=device))
        else:
            enc = train_encoder(train_raw, kw, device, writer)
        torch.save(enc.state_dict(), run_dir / "encoder.pt")
        results.update(grid_chart(enc, kw, device))

    train_eps, _ = build_episodes(train_raw, kw["state_source"], kw, enc, device)
    val_eps, val_truth = build_episodes(val_raw, kw["state_source"], kw, enc, device)
    if kw["state_source"] != "true":
        rep = chart_report(val_eps, val_truth)
        results.update(rep)
        for k, v in rep.items():
            writer.add_scalar(k, v, 0)
        fig = chart_figure(val_eps, val_truth)
        writer.add_figure("chart/scatter", fig, 0)
        fig.savefig(run_dir / "chart.png", dpi=110)
        plt.close(fig)
        print("Stage 1 chart:", {k: round(v, 4) for k, v in rep.items()})

    # ---- Stage 2 ----
    loader = DataLoader(StateDataset(train_eps), batch_size=kw["batch_size"], shuffle=True,
                        pin_memory=device.type == "cuda")
    model = HamiltonianFlowModel(
        latent_dim=4, control_dim=2, separable=True, h_source=kw["h_source"], r_source=kw["r_source"],
        b_source=kw["b_source"], dt=kw["dt"], damping=kw["damping"], drag=kw["drag"],
        integrator=kw["integrator"], quadratic_t=kw["quadratic_t"], state_dep_r=kw["state_dep_r"],
        physics="point_mass", phi_source="identity",
    ).to(device)
    struct = model.structural_parameters()
    struct_ids = {id(p) for p in struct}
    rest = [p for p in model.parameters() if id(p) not in struct_ids]
    groups = [g for g in ({"params": rest, "lr": kw["h_lr"]}, {"params": struct, "lr": kw["structural_lr"]}) if g["params"]]
    opt = torch.optim.Adam(groups)
    print(f"Stage 2 parameters: {sum(p.numel() for p in model.parameters()):,}")

    T_full = train_eps[0][1].shape[0]
    max_len = min(kw["max_seq_len"], T_full)
    for epoch in tqdm(range(kw["epochs"]), desc="Stage 2 (dynamics)", dynamic_ncols=True):
        frac = min(1.0, (epoch + 1) / max(1, kw["curriculum_epochs"]))
        seq_len = int(round(kw["seq_len_start"] + frac * (max_len - kw["seq_len_start"])))
        model.train()
        tot = 0.0
        for states, actions in loader:
            states, actions = states.to(device), actions.to(device)
            t0 = np.random.randint(0, T_full - seq_len + 1)  # random window start
            q, p = states[:, t0, :2], states[:, t0, 2:]
            loss = 0.0
            for i in range(seq_len):
                q, p = model.controlled_step(q, p, actions[:, t0 + i])
                loss = loss + F.mse_loss(torch.cat([q, p], -1), states[:, t0 + i + 1])
            loss = loss / seq_len
            opt.zero_grad()
            loss.backward()
            if kw["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), kw["grad_clip"])
            opt.step()
            tot += loss.item()
        if (epoch + 1) % kw["log_every"] == 0:
            writer.add_scalar("train/loss", tot / len(loader), epoch)
            writer.add_scalar("train/seq_len", seq_len, epoch)
        last = epoch + 1 == kw["epochs"]
        if kw["val_every"] > 0 and ((epoch + 1) % kw["val_every"] == 0 or last):
            vl = rollout_loss(model, val_eps, device)
            writer.add_scalar("val/rollout_loss", vl, epoch)
            rep, E, H = energy_report(model, val_eps, val_truth, kw, device)
            for k, v in rep.items():
                writer.add_scalar(k, v, epoch)
            if last:
                fig = energy_figure(E, H, rep)
                writer.add_figure("energy/scatter", fig, epoch)
                fig.savefig(run_dir / "energy.png", dpi=110)
                plt.close(fig)
            tqdm.write(f"  epoch {epoch + 1:5d} seq_len={seq_len:3d} loss={tot / len(loader):.5f} "
                       f"val={vl:.5f} affine_R2={rep['energy/affine_r2']:.4f} peraxis_R2={rep['energy/peraxis_r2']:.4f}")

    rep, _, _ = energy_report(model, val_eps, val_truth, kw, device)
    results.update(rep)
    results["val/rollout_loss"] = rollout_loss(model, val_eps, device)
    B = model.get_B().detach().cpu().numpy()
    results.update({f"structure/B_{i}{j}": float(B[i, j]) for i in range(B.shape[0]) for j in range(B.shape[1])})
    results = {k: float(v) for k, v in results.items()}
    (run_dir / "results.yaml").write_text(yaml.dump({"hparams": kw, "results": results}, sort_keys=False))
    torch.save({"config": model.config, "state_dict": model.state_dict()}, run_dir / "dynamics.pt")
    print("\nResults:\n" + yaml.dump(results, sort_keys=False))
    print(f"Wrote {run_dir}")
    writer.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
