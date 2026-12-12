"""Two-stage identifiability experiment on any ``data.envs`` environment: pixels -> (q, q̇) -> PH dynamics.

The env-generic version of ``point_mass_two_stage.py`` (which stays as the
record of the point-mass runs). The environment supplies the physics, the
renderer and the ground truth used for metrics; see ``data/envs.py``.

  Stage 1 (kinematic). A single-frame encoder is trained with Gaussian
  InfoNCE on a product of lines and circles: one unnormalised output per flat
  position coordinate, and one 2-vector per angle, projected onto a circle
  whose radius is learned with the encoder (or fixed by ``--circle-radius``).
  The radius is the angle part's scale: like the flat part's free scale, it
  has to match how far apart positive pairs are, or the true chart stops being
  the loss optimum. q̂_t reads the flat outputs directly and each
  angle as atan2 of its 2-vector. Angles are unwrapped along each rollout and
  p̂ is a finite difference of q̂, so velocity is never learned.

  Stage 2 (dynamic). ``HamiltonianFlowModel(latent_dim=2·q_dim,
  phi_source="identity", periodic_q=env.periodic)`` is trained directly on the
  (q̂, p̂) episodes by closed-loop rollout MSE in state space (seed from one
  state). Angles enter its learned nets as (cos, sin), and angle errors in the
  loss are wrapped to (−π, π].

The only privileged structure stage 1 uses (beyond Δt and the actions, which
stage 2 assumes anyway) is how many position coordinates are flat and how
many are angles; with ``--pair-mode jitter`` it also uses true positions to
build the positive pairs.

``--state-source`` picks the rung:

  true      ground-truth (q, q̇)
  true_fd   true q, finite-difference q̇
  encoded   encoder q̂, finite-difference p̂

Metrics:
  chart/* (flat coordinates)   affine fit q̂ ≈ A q + b (R², residual), and A's
             singular values: equal singular values = similarity (rotation/
             reflection + scale), the Zimmermann et al. 2021 prediction for
             Gaussian InfoNCE with --pair-mode jitter.
  chart/*_q<j> (angle j)       a circle can only be recovered up to φ = ±θ + c:
             orientation (±1), offset c, mean |angle error|, and the slope of
             φ̇ against θ̇ (±1 for an isometric chart; unlike the flat part,
             the angle's scale is fixed in radians).
  chart/vel_r2                 p̂ against the velocity the fitted chart predicts.
  stage1/winding_ok_q<j>, stage1/fold_frac_q<j>
             walk angle j once around at fixed other coordinates: fraction of
             walks whose φ also goes once around (|winding| = 1; 0 means a
             fold/collapse, 2 a double cover), and fraction of steps where φ
             moves against the majority direction (0 for a monotone chart).
  energy/*   learned H against the true energy at matched samples: one affine
             fit (affine_r2) and a per-component fit H ≈ Σ a_i E_i + k
             (component_r2, a_<name>), over the env's energetically decoupled
             components (per axis for the point mass).

Stage-1 positive pairs (``--pair-mode``):
  jitter    renders at q and q + N(0, diag(σ²)), q from the env's
            sample_positions; σ is --sigma for flat coordinates and
            --sigma-angle for angles (uses the true position to build pairs)
  temporal  frames (x_t, x_{t+k}) from the training rollouts (no ground truth)

Environment parameters go in ``--env-kw``, e.g.
``--env-kw damping=0.1,drag=0.0`` (or YAML ``'{damping: 0.1}'``, or an
``env_kw:`` mapping in --config).

Run (workstation):
    just run experiments/two_stage.py --env point_mass --state-source encoded
    just run experiments/two_stage.py --env pendulum --state-source encoded
    just run experiments/two_stage.py --env car --state-source encoded --pair-mode temporal
"""

from __future__ import annotations

import copy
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

from data.envs import ENVS, TwoStageEnv, make_env  # noqa: E402
from data.point_mass import StateDataset  # noqa: E402
from experiments.pendulum_two_stage import FrameEncoder  # noqa: E402
from experiments.point_mass_two_stage import affine_fit, gaussian_info_nce  # noqa: E402
from hamilton_rl.checkpoint import make_run_dir  # noqa: E402
from hamilton_rl.cli_config import config_option  # noqa: E402
from hamilton_rl.models import HamiltonianFlowModel  # noqa: E402


class YamlMapping(click.ParamType):
    """A mapping: ``key=value[,key=value...]`` (shell-safe, values parsed as YAML),
    YAML text like ``'{damping: 0.1}'``, or a mapping directly in --config."""

    name = "mapping"

    def convert(self, value, param, ctx):
        if isinstance(value, dict):
            return value
        value = (value or "").strip()
        if value and not value.startswith("{") and "=" in value:
            out = {}
            for item in value.split(","):
                k, sep, v = item.partition("=")
                if not sep or not k.strip():
                    self.fail(f"expected key=value pairs separated by commas, got {item!r}", param, ctx)
                try:
                    out[k.strip()] = yaml.safe_load(v.strip())
                except yaml.YAMLError as e:
                    self.fail(f"bad value for {k.strip()!r}: {e}", param, ctx)
            return out
        try:
            out = yaml.safe_load(value) if value else {}
        except yaml.YAMLError as e:
            self.fail(f"not valid YAML: {e}", param, ctx)
        if not isinstance(out, dict):
            self.fail(f"expected key=value pairs or a mapping like '{{damping: 0.1}}', got {value!r}", param, ctx)
        return out


def wrap(a):
    """Wrap angles to [−π, π) (numpy)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def wrap_t(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles to (−π, π] (torch, differentiable with unit slope)."""
    return torch.atan2(torch.sin(a), torch.cos(a))


class ChartLayout:
    """Encoder output layout: the flat coordinates' outputs, then one 2-vector per angle.

    Only the counts matter for training; the env's coordinate order is kept so
    metrics can compare latent coordinate j with true coordinate j.
    """

    def __init__(self, periodic: tuple[bool, ...]):
        self.periodic = tuple(periodic)
        self.flat = [i for i, c in enumerate(periodic) if not c]
        self.circ = [i for i, c in enumerate(periodic) if c]
        self.width = len(self.flat) + 2 * len(self.circ)

    def embedding(self, z: torch.Tensor, radius: float | torch.Tensor,
                  flat_rms: torch.Tensor | None = None, flat_scale: float = 1.0) -> torch.Tensor:
        """Point in R^n_flat × (radius·S¹)^n_circ that InfoNCE compares.

        flat_rms (see ``flat_spread``): divide the flat part by it and multiply
        by flat_scale, which fixes the flat part's scale instead of leaving it free.
        """
        nf = len(self.flat)
        zf = z[:, :nf] if flat_rms is None else z[:, :nf] / flat_rms * flat_scale
        if not self.circ:
            return zf
        u = F.normalize(z[:, nf:].reshape(len(z), -1, 2), dim=-1) * radius
        return torch.cat([zf, u.reshape(len(z), -1)], dim=-1)

    def scale_vector(self, radius: float | torch.Tensor, flat_scale: float) -> torch.Tensor:
        """Per-column scale turning ``embedding(z, 1, rms, 1)`` into ``embedding(z, radius, rms, flat_scale)``."""
        radius = torch.as_tensor(radius, dtype=torch.float32)
        return torch.cat([torch.full((len(self.flat),), float(flat_scale), device=radius.device),
                          radius.reshape(1).expand(2 * len(self.circ))])

    def flat_spread(self, *zs: torch.Tensor) -> torch.Tensor:
        """RMS per-coordinate deviation of the flat outputs over all given batches."""
        zf = torch.cat([z[:, : len(self.flat)] for z in zs])
        return (zf - zf.mean(0)).pow(2).mean().sqrt().clamp_min(1e-6)

    def positions(self, z: torch.Tensor) -> torch.Tensor:
        """(B, width) encoder outputs -> (B, q_dim) chart coordinates (angles in (−π, π])."""
        nf = len(self.flat)
        q = z.new_empty(len(z), len(self.periodic))
        q[:, self.flat] = z[:, :nf]
        pairs = z[:, nf:].reshape(len(z), -1, 2)
        q[:, self.circ] = torch.atan2(pairs[..., 1], pairs[..., 0])
        return q


# ---------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------


def render_obs(env: TwoStageEnv, q: torch.Tensor, kw) -> torch.Tensor:
    x = env.render(q, kw["img_size"])
    if kw["pixel_noise"] > 0:
        x = x + kw["pixel_noise"] * torch.randn_like(x)
    return x


def queue_info_nce(q: torch.Tensor, keys: torch.Tensor, tau: float) -> torch.Tensor:
    """InfoNCE with sim = −||q − k||²/τ; q_i's positive is keys[i], every other key is a negative."""
    logits = -torch.cdist(q, keys).pow(2) / tau
    return F.cross_entropy(logits, torch.arange(len(q), device=q.device))


def extrapolate(layout: ChartLayout, zp: torch.Tensor, za: torch.Tensor, kk: torch.Tensor) -> torch.Tensor:
    """Constant-velocity prediction k steps past ``za`` from the step ``zp`` -> ``za``, in embedding space.

    zp, za: (B, width) embeddings (``layout.embedding``) of frames t−1 and t; kk: (B,) steps.
    Flat part: za + k·(za − zp). Circles: φ_t + k·wrap(φ_t − φ_{t−1}), put back on the circle
    at za's radius (extrapolating the 2-D vector linearly would leave the circle).
    """
    nf = len(layout.flat)
    k = kk.to(za.dtype)[:, None]
    flat = za[:, :nf] + k * (za[:, :nf] - zp[:, :nf])
    if not layout.circ:
        return flat
    ca, cp = za[:, nf:].reshape(len(za), -1, 2), zp[:, nf:].reshape(len(zp), -1, 2)
    phi_a, phi_p = torch.atan2(ca[..., 1], ca[..., 0]), torch.atan2(cp[..., 1], cp[..., 0])
    phi = phi_a + k * wrap_t(phi_a - phi_p)
    u = torch.stack([torch.cos(phi), torch.sin(phi)], -1) * ca.norm(dim=-1, keepdim=True)
    return torch.cat([flat, u.reshape(len(za), -1)], -1)


def circle_part(layout: ChartLayout, z: torch.Tensor, radius) -> torch.Tensor:
    """(..., width) encoder outputs -> (..., 2·n_circ) circle embedding at ``radius``."""
    u = F.normalize(z[..., len(layout.flat):].reshape(*z.shape[:-1], -1, 2), dim=-1) * radius
    return u.reshape(*z.shape[:-1], -1)


def candidate_info_nce(za: torch.Tensor, zb: torch.Tensor, zn: torch.Tensor, tau: float) -> torch.Tensor:
    """Anchor za[i] against its positive zb[i] and its own negatives zn[i] (A, m, e), sim = −‖·‖²/τ."""
    cand = torch.cat([zb[:, None], zn], 1)                        # (A, 1 + m, e)
    logits = -(za[:, None] - cand).pow(2).sum(-1) / tau
    return F.cross_entropy(logits, torch.zeros(len(za), dtype=torch.long, device=za.device))


class OracleChart(torch.nn.Module):
    """The true chart, as a stand-in encoder for --oracle-loss: true flat coordinates times a
    learned per-coordinate scale, each true angle as (cos, sin) times a radius (learned, or fixed
    to --circle-radius like the encoder's). Same output layout as ``layout.embedding``, so every
    stage-1 loss term can be evaluated on it unchanged."""

    def __init__(self, layout: ChartLayout, sigma: torch.Tensor, tau: float, radius: float | None, dev):
        super().__init__()
        self.flat, self.circ = list(layout.flat), list(layout.circ)
        # Start at the Zimmermann scale √(τ/2)/σ per coordinate (exact for jitter pairs).
        c = float(np.sqrt(tau / 2))
        self.log_s = torch.nn.Parameter(torch.log(c / sigma[self.flat]).float().to(dev))
        r0 = torch.log(c / sigma[self.circ]).float() if radius is None else torch.full((len(self.circ),), float(np.log(radius)))
        self.log_r = torch.nn.Parameter(r0.to(dev), requires_grad=radius is None)

    def raw(self, q: torch.Tensor) -> torch.Tensor:
        """(..., d) true positions -> (..., n_flat + 2·n_circ): flat coordinates, then (cos, sin) per angle."""
        ang = q[..., self.circ]
        trig = torch.stack([torch.cos(ang), torch.sin(ang)], -1).reshape(*q.shape[:-1], -1)
        return torch.cat([q[..., self.flat], trig], -1)

    def scale(self, detach_r: bool = False) -> torch.Tensor:
        r = self.log_r.exp()
        r = r.detach() if detach_r else r
        return torch.cat([self.log_s.exp(), r.repeat_interleave(2)])


def hard_negative_loss(layout, ya, yb, yn, radius, tau) -> torch.Tensor:
    """Circle-only InfoNCE: anchor i against its positive and its own m same-position negatives.

    ya, yb: (A, width); yn: (A, m, width), all with gradient. Distances use only the circle
    embedding, and the negatives share the anchor's flat position, so the only way to pick
    the positive is the angle: the circle is pushed to encode it and away from position.
    """
    ua, ub, un = circle_part(layout, ya, radius), circle_part(layout, yb, radius), circle_part(layout, yn, radius)
    return candidate_info_nce(ua, ub, un, tau)


def coord_hard_negative_loss(layout, ya, yb, yn, radius, rms, flat_scale, tau) -> torch.Tensor:
    """Full-embedding InfoNCE: anchor i against its positive and its m one-coordinate-off negatives.

    ya, yb: (A, width); yn: (A, m, width), all with gradient. Each negative matches the anchor in
    every coordinate but one (see --hard-mode coord), so separating it from the positive needs
    that coordinate in the chart -- pressure on every coordinate, whatever the dimension.
    """
    A, m, w = yn.shape
    za = layout.embedding(ya, radius, rms, flat_scale)
    zb = layout.embedding(yb, radius, rms, flat_scale)
    zn = layout.embedding(yn.reshape(A * m, w), radius, rms, flat_scale).reshape(A, m, -1)
    return candidate_info_nce(za, zb, zn, tau)


@torch.no_grad()
def chart_flat_cache(layout, enc, frames_at, n: int, dev) -> torch.Tensor:
    """Current flat chart coordinates of every training frame: (n, n_flat) on ``dev``."""
    enc.eval()
    out = torch.cat([enc(frames_at(c))[:, : len(layout.flat)] for c in torch.arange(n, device=dev).split(4096)])
    enc.train()
    return out


def train_encoder(env: TwoStageEnv, layout: ChartLayout, train_episodes, kw, dev, writer) -> FrameEncoder:
    g = torch.Generator().manual_seed(kw["seed"])
    d = env.q_dim
    enc = FrameEncoder(3, layout.width, img_size=kw["img_size"]).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=kw["enc_lr"])
    Q = torch.stack([s[:, :d] for s, _ in train_episodes])  # (N, T+1, d)
    bs, k = kw["enc_batch_size"], kw["temporal_k"]
    k_max = max(k, kw["temporal_k_max"] or k)
    sigma = torch.tensor([kw["sigma_angle"] if c else kw["sigma"] for c in env.periodic])
    # --sigma-rel: jitter std per coordinate = s × that coordinate's std under the position
    # distribution (scale-free across metres and radians), with s annealed geometrically from
    # --sigma-rel-start to --sigma-rel over --sigma-anneal-epochs (coarse to fine). Any diagonal σ
    # keeps the true chart as the optimum (scaled by √(τ/2)/σ_i); a larger σ keeps the loss away
    # from saturation, so the global structure is settled before the fine one.
    sigma_rel = kw["sigma_rel"]
    if sigma_rel is not None:
        if kw["pair_mode"] != "jitter":
            raise click.UsageError("--sigma-rel only applies to --pair-mode jitter")
        pos_std = env.sample_positions(8192, g).std(0)
        s_start = kw["sigma_rel_start"] if kw["sigma_rel_start"] is not None else sigma_rel
        n_anneal = max(1, kw["sigma_anneal_epochs"] or kw["enc_epochs"])

        def rel_at(ep_: int) -> float:
            frac = min(1.0, ep_ / max(1, n_anneal - 1))
            return float(s_start * (sigma_rel / s_start) ** frac)

        sigma = rel_at(0) * pos_std
    # One shared circle radius, learned unless --circle-radius fixes it. Not weight-decayed.
    log_radius = torch.nn.Parameter(torch.tensor(float(np.log(kw["circle_radius"] or 1.0)), dtype=torch.float32, device=dev),
                                    requires_grad=kw["circle_radius"] is None)
    if layout.circ and kw["circle_radius"] is None:
        opt.add_param_group({"params": [log_radius], "weight_decay": 0.0})
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, kw["enc_epochs"] * kw["enc_steps_per_epoch"])
    flat_norm = kw["flat_norm"] and bool(layout.flat)
    flat_scale = kw["flat_scale"] if flat_norm else 1.0
    # Negative queue (MoCo): keys from an EMA copy of the encoder, stored at radius 1 and flat
    # scale 1 (scaled at use), so the radius and flat scale can keep changing under them.
    use_queue = kw["queue_size"] > 0
    vel_comp = kw["vel_comp"]
    if vel_comp and (kw["pair_mode"] != "temporal" or use_queue or kw["hard_negatives"]):
        raise click.UsageError("--vel-comp needs --pair-mode temporal, without --queue-size or --hard-negatives")

    # Training frames by flat index into Q (temporal mode). With --frame-cache every training
    # position is rendered once up front and kept as uint8 on ``dev``; otherwise rendered per use.
    T1 = Q.shape[1]
    Qf = Q.reshape(-1, d)
    use_cache = kw["pair_mode"] == "temporal" and kw["frame_cache"]
    if use_cache:
        with torch.no_grad():
            frames = torch.cat([(env.render(c.to(dev), kw["img_size"]).clamp(0, 1) * 255).round().to(torch.uint8)
                                for c in tqdm(Qf.split(2048), desc="Caching training frames", dynamic_ncols=True)])

    def frames_at(idx: torch.Tensor) -> torch.Tensor:
        if not use_cache:
            return render_obs(env, Qf[idx.cpu()].to(dev), kw)
        x = frames[idx.to(dev)].float() / 255.0
        return x + kw["pixel_noise"] * torch.randn_like(x) if kw["pixel_noise"] > 0 else x

    # Same-position hard negatives for the angles (see hard_negative_loss). Jitter: true positions,
    # like jitter pairs themselves. Temporal: nearest training frames in the current flat chart
    # (other episodes only) -- no ground truth.
    coord_mode = kw["hard_mode"] == "coord"
    if coord_mode and kw["hard_negatives"] and kw["pair_mode"] != "jitter":
        raise click.UsageError("--hard-mode coord is only implemented for --pair-mode jitter")
    n_hard = kw["hard_negatives"] if coord_mode or (layout.circ and layout.flat) else 0
    # Extra circle-only term (same position, random angle) alongside the main hard negatives:
    # pushes the angles into the circle and position out of it (jitter only).
    n_chard = kw["circle_hard_negatives"] if layout.circ and layout.flat else 0
    if n_chard and kw["pair_mode"] != "jitter":
        raise click.UsageError("--circle-hard-negatives is only implemented for --pair-mode jitter")
    n_anchor = min(bs, kw["hard_anchors"])
    flat_cols = torch.tensor(layout.flat)
    circ_cols = torch.tensor(layout.circ)

    def jitter_negatives(qa_: torch.Tensor, m: int, mode: str) -> torch.Tensor:
        """(A, d) true anchor positions -> (A, m, d) hard-negative positions (jitter mode)."""
        A = len(qa_)
        if mode == "coord":
            # Anchor + the positives' own jitter on every coordinate, then one coordinate
            # (uniform choice) redrawn from the position distribution.
            qn_ = qa_[:, None] + sigma * torch.randn(A, m, d, generator=g)
            fresh = env.sample_positions(A * m, g).reshape(A, m, d)
            redraw = F.one_hot(torch.randint(d, (A, m), generator=g), d).bool()
            return torch.where(redraw, fresh, qn_)
        # Same position (up to jitter), random angles.
        qn_ = qa_[:, None].repeat(1, m, 1)
        qn_[..., flat_cols] += sigma[flat_cols] * torch.randn(A, m, len(flat_cols), generator=g)
        qn_[..., circ_cols] = (torch.rand(A, m, len(circ_cols), generator=g) * 2 - 1) * np.pi
        return qn_

    # Jitter pool: render a fixed set of anchors, their jittered positives and hard negatives once
    # (uint8 on ``dev``), then train from it at GPU speed instead of rendering every step.
    use_pool = kw["pair_mode"] == "jitter" and kw["jitter_pool"] > 0
    img_shape = (3, kw["img_size"], kw["img_size"])

    def render_u8(q: torch.Tensor, what: str) -> torch.Tensor:
        with torch.no_grad():
            return torch.cat([(env.render(c.to(dev), kw["img_size"]).clamp(0, 1) * 255).round().to(torch.uint8)
                              for c in tqdm(q.split(2048), desc=f"Pool: rendering {what}", dynamic_ncols=True)])

    def from_u8(x: torch.Tensor) -> torch.Tensor:
        x = x.float() / 255.0
        return x + kw["pixel_noise"] * torch.randn_like(x) if kw["pixel_noise"] > 0 else x

    def build_pool():
        PA = env.sample_positions(n_pool, g)
        PB = PA[:, None] + sigma * torch.randn(n_pool, n_pos, d, generator=g)
        a = render_u8(PA, "anchors")
        b = render_u8(PB.reshape(-1, d), "positives").reshape(n_pool, n_pos, *img_shape)
        n = c = PN = PC = None
        if n_hard:
            PN = jitter_negatives(PA, n_hard, kw["hard_mode"])
            n = render_u8(PN.reshape(-1, d), "hard negatives").reshape(n_pool, n_hard, *img_shape)
        if n_chard:
            PC = jitter_negatives(PA, n_chard, "circle")
            c = render_u8(PC.reshape(-1, d), "circle hard negatives").reshape(n_pool, n_chard, *img_shape)
        return a, b, n, c, (PA, PB, PN, PC)

    if use_pool:
        n_pool, n_pos = kw["jitter_pool"], kw["pool_positives"]
        if sigma_rel is not None and kw["sigma_rel_start"] is not None and not kw["pool_refresh"]:
            raise click.UsageError("an annealed --sigma-rel with --jitter-pool needs --pool-refresh "
                                   "(the pool is rendered at the σ current when it is built)")
        if n_pool < bs:
            raise click.UsageError("--jitter-pool must be at least --enc-batch-size")
        pool_a, pool_b, pool_n, pool_c, pool_q = build_pool()

    # Input centering: mean frame over the positions stage 1 will see.
    with torch.no_grad():
        if use_pool:
            enc.x_mean.copy_(pool_a[:8192].float().mean(0) / 255.0)
        elif kw["pair_mode"] == "temporal":
            sample_idx = torch.randint(len(Qf), (8192,), generator=g)
            enc.x_mean.copy_(torch.cat([frames_at(c) for c in sample_idx.split(2048)]).mean(0))
        else:
            sample = env.sample_positions(8192, g)
            enc.x_mean.copy_(torch.cat([env.render(c.to(dev), kw["img_size"]) for c in sample.split(2048)]).mean(0))

    if use_queue:
        # Copied after input centering, so the key encoder gets the same x_mean buffer
        # (the EMA below only moves parameters, never buffers).
        key_enc = copy.deepcopy(enc).requires_grad_(False)
        queue = torch.zeros(kw["queue_size"], layout.width, device=dev)
        q_ptr, q_fill = 0, 0

    ep_id = torch.arange(Q.shape[0], device=dev).repeat_interleave(Q.shape[1])

    # --oracle-loss: the same objective on the same batches, with the encoder replaced by the true
    # chart (only its scales fitted). Oracle below encoder = the true chart is better under our own
    # objective and optimisation isn't finding it; encoder below oracle = the objective prefers
    # something else, so no optimisation fix can recover the true chart.
    use_oracle = kw["oracle_loss"]
    if use_oracle:
        oracle = OracleChart(layout, sigma, kw["tau"], kw["circle_radius"], dev)
        o_opt = torch.optim.Adam([p for p in oracle.parameters() if p.requires_grad], lr=0.05)
        if use_queue:
            o_queue = torch.zeros(kw["queue_size"], layout.width, device=dev)

    for ep in tqdm(range(kw["enc_epochs"]), desc="Stage 1 (encoder)", dynamic_ncols=True):
        if sigma_rel is not None:
            sigma = rel_at(ep) * pos_std  # jitter_negatives/build_pool read it at call time
            writer.add_scalar("stage1/sigma_rel", rel_at(ep), ep)
        if use_pool and kw["pool_refresh"] and ep > 0 and ep % kw["pool_refresh"] == 0:
            del pool_a, pool_b, pool_n, pool_c
            pool_a, pool_b, pool_n, pool_c, pool_q = build_pool()  # fresh poses: the encoder can't memorise the pool
        hard_on = n_hard and ep >= kw["hard_start_epoch"]
        if hard_on and kw["pair_mode"] == "temporal":
            cache = chart_flat_cache(layout, enc, frames_at, len(Qf), dev)
        enc.train()
        tot, tot_hard, tot_chard, tot_main = 0.0, 0.0, 0.0, 0.0
        o_tot, o_main_tot = 0.0, 0.0
        for _ in range(kw["enc_steps_per_epoch"]):
            qp_t = qn_t = qc_t = None  # true positions of the extra frames (for --oracle-loss)
            if use_pool:
                pidx = torch.randperm(n_pool, generator=g)[:bs].to(dev)  # distinct anchors: no false negatives
                jb = torch.randint(n_pos, (bs,), generator=g)
                xa = from_u8(pool_a[pidx])
                xb = from_u8(pool_b[pidx, jb.to(dev)])
                pc_ = pidx.cpu()
                qa_t, qb_t = pool_q[0][pc_], pool_q[1][pc_, jb]
            elif kw["pair_mode"] == "jitter":
                qa = env.sample_positions(bs, g)
                qb = qa + sigma * torch.randn(bs, d, generator=g)
                xa, xb = render_obs(env, qa.to(dev), kw), render_obs(env, qb.to(dev), kw)
                qa_t, qb_t = qa, qb
            else:
                r = torch.randint(Q.shape[0], (bs,), generator=g)
                t = torch.randint(int(vel_comp), T1 - k_max, (bs,), generator=g)  # --vel-comp: needs t−1
                kk = torch.randint(k, k_max + 1, (bs,), generator=g)  # = k when --temporal-k-max is unset
                ia = r * T1 + t
                xa, xb = frames_at(ia), frames_at(ia + kk)
                qa_t, qb_t = Qf[ia], Qf[ia + kk]
                if vel_comp:
                    xp = frames_at(ia - 1)
                    qp_t = Qf[ia - 1]
            if hard_on:
                qn = None
                if use_pool:
                    xn = from_u8(pool_n[pidx[:n_anchor]].reshape(-1, *img_shape))
                    qn_t = pool_q[2][pc_[:n_anchor]]
                elif kw["pair_mode"] == "jitter":
                    qn = jitter_negatives(qa[:n_anchor], n_hard, kw["hard_mode"])
                else:
                    a_idx = ia[:n_anchor].to(dev)
                    dist = torch.cdist(cache[a_idx], cache)
                    if kw["hard_match"] == "ring":
                        # Negatives as far from the anchor (in the chart) as its positive is, so
                        # nearness in position can't single the positive out; only the angle can.
                        b_idx = (ia[:n_anchor] + kk[:n_anchor]).to(dev)
                        d_pos = (cache[a_idx] - cache[b_idx]).norm(dim=-1, keepdim=True)
                        dist = (dist - d_pos).abs()
                    dist[ep_id[None] == ep_id[a_idx][:, None]] = float("inf")
                    pool = dist.topk(kw["hard_pool"], largest=False).indices        # (A, pool)
                    pick = torch.randint(kw["hard_pool"], (n_anchor, n_hard), generator=g).to(dev)
                    n_idx = pool.gather(1, pick).reshape(-1)
                    xn = frames_at(n_idx)
                    qn_t = Qf[n_idx.cpu()].reshape(n_anchor, n_hard, d)
                if qn is not None:
                    xn = render_obs(env, qn.reshape(-1, d).to(dev), kw)
                    qn_t = qn
            radius = log_radius.exp()
            ya, yb = enc(xa), enc(xb)
            rms = layout.flat_spread(ya, yb) if flat_norm else None
            if vel_comp:
                # Velocity-compensated critic: x_{t+k}'s positive is the constant-velocity
                # extrapolation from (x_{t−1}, x_t) in the current chart, so the spread around it
                # is from accelerations only, not from the (unseen) velocity.
                yp = enc(xp)
                za = layout.embedding(ya, radius, rms, flat_scale)
                zp = layout.embedding(yp, radius, rms, flat_scale)
                zb = layout.embedding(yb, radius, rms, flat_scale)
                loss = gaussian_info_nce(extrapolate(layout, zp, za, kk.to(dev)), zb, kw["tau"])
            elif not use_queue:
                za = layout.embedding(ya, radius, rms, flat_scale)
                zb = layout.embedding(yb, radius, rms, flat_scale)
                loss = gaussian_info_nce(za, zb, kw["tau"])
            else:
                with torch.no_grad():
                    ka_raw, kb_raw = key_enc(xa), key_enc(xb)
                    krms = layout.flat_spread(ka_raw, kb_raw) if flat_norm else None
                    ka = layout.embedding(ka_raw, 1.0, krms, 1.0)
                    kb = layout.embedding(kb_raw, 1.0, krms, 1.0)
                scale = layout.scale_vector(radius, flat_scale)
                za, zb = layout.embedding(ya, 1.0, rms, 1.0) * scale, layout.embedding(yb, 1.0, rms, 1.0) * scale
                n_old = q_fill  # queue entries this step's loss sees (the oracle uses the same slots)
                old = queue[:n_old] * scale
                loss = 0.5 * (queue_info_nce(za, torch.cat([kb * scale, old]), kw["tau"])
                              + queue_info_nce(zb, torch.cat([ka * scale, old]), kw["tau"]))
            tot_main += loss.item()
            if hard_on:
                yn = enc(xn).reshape(n_anchor, n_hard, -1)
                if coord_mode:
                    hard = coord_hard_negative_loss(layout, ya[:n_anchor], yb[:n_anchor], yn, radius.detach(),
                                                    rms, flat_scale, kw["tau"])
                else:
                    hard = hard_negative_loss(layout, ya[:n_anchor], yb[:n_anchor], yn, radius.detach(), kw["tau"])
                loss = loss + kw["hard_weight"] * hard
                tot_hard += hard.item()
            if n_chard and ep >= kw["hard_start_epoch"]:
                if use_pool:
                    xc = from_u8(pool_c[pidx[:n_anchor]].reshape(-1, *img_shape))
                    qc_t = pool_q[3][pc_[:n_anchor]]
                else:
                    qc_t = jitter_negatives(qa[:n_anchor], n_chard, "circle")
                    xc = render_obs(env, qc_t.reshape(-1, d).to(dev), kw)
                yc = enc(xc).reshape(n_anchor, n_chard, -1)
                chard = hard_negative_loss(layout, ya[:n_anchor], yb[:n_anchor], yc, radius.detach(), kw["tau"])
                loss = loss + kw["hard_weight"] * chard
                tot_chard += chard.item()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if use_queue:
                with torch.no_grad():
                    m = kw["key_momentum"]
                    for pk, pq in zip(key_enc.parameters(), enc.parameters()):
                        pk.mul_(m).add_(pq.detach(), alpha=1 - m)
                    idx = (q_ptr + torch.arange(len(kb), device=dev)) % len(queue)
                    queue[idx] = kb
                    q_ptr, q_fill = (q_ptr + len(kb)) % len(queue), min(len(queue), q_fill + len(kb))
            tot += loss.item()
            if use_oracle:
                o_sc, o_sc_h = oracle.scale(), oracle.scale(detach_r=True)
                ra, rb = oracle.raw(qa_t.to(dev)), oracle.raw(qb_t.to(dev))
                oa, ob = ra * o_sc, rb * o_sc
                if vel_comp:
                    o_loss = gaussian_info_nce(extrapolate(layout, oracle.raw(qp_t.to(dev)) * o_sc, oa, kk.to(dev)),
                                               ob, kw["tau"])
                elif not use_queue:
                    o_loss = gaussian_info_nce(oa, ob, kw["tau"])
                else:
                    o_old = o_queue[:n_old] * o_sc
                    o_loss = 0.5 * (queue_info_nce(oa, torch.cat([ob, o_old]), kw["tau"])
                                    + queue_info_nce(ob, torch.cat([oa, o_old]), kw["tau"]))
                o_main = o_loss.item()
                nc = 2 * len(layout.circ)
                if qn_t is not None:
                    rn = oracle.raw(qn_t.to(dev))
                    ra_, rb_ = ra[:n_anchor], rb[:n_anchor]
                    if coord_mode:
                        o_hard = candidate_info_nce(ra_ * o_sc_h, rb_ * o_sc_h, rn * o_sc_h, kw["tau"])
                    else:  # circle-only, radius detached as for the encoder
                        o_hard = candidate_info_nce((ra_ * o_sc_h)[:, -nc:], (rb_ * o_sc_h)[:, -nc:],
                                                    (rn * o_sc_h)[..., -nc:], kw["tau"])
                    o_loss = o_loss + kw["hard_weight"] * o_hard
                if qc_t is not None:
                    rc = oracle.raw(qc_t.to(dev))
                    o_chard = candidate_info_nce((ra[:n_anchor] * o_sc_h)[:, -nc:], (rb[:n_anchor] * o_sc_h)[:, -nc:],
                                                 (rc * o_sc_h)[..., -nc:], kw["tau"])
                    o_loss = o_loss + kw["hard_weight"] * o_chard
                o_opt.zero_grad()
                if o_loss.requires_grad:
                    o_loss.backward()
                    o_opt.step()
                o_tot += o_loss.item()
                o_main_tot += o_main
                if use_queue:
                    o_queue[idx] = rb.detach()  # same slots as the encoder's keys
        n_steps = kw["enc_steps_per_epoch"]
        writer.add_scalar("stage1/loss", tot / kw["enc_steps_per_epoch"], ep)
        writer.add_scalar("stage1/main_loss", tot_main / n_steps, ep)
        if use_oracle:
            writer.add_scalar("stage1/oracle_loss", o_tot / n_steps, ep)
            writer.add_scalar("stage1/oracle_main_loss", o_main_tot / n_steps, ep)
            writer.add_scalar("stage1/oracle_gap", (tot - o_tot) / n_steps, ep)
            for i, j in enumerate(layout.flat):
                writer.add_scalar(f"stage1/oracle_scale_q{j}", oracle.log_s[i].exp().item(), ep)
            for i, j in enumerate(layout.circ):
                writer.add_scalar(f"stage1/oracle_radius_q{j}", oracle.log_r[i].exp().item(), ep)
        if layout.circ:
            writer.add_scalar("stage1/circle_radius", log_radius.exp().item(), ep)
        if n_hard:
            writer.add_scalar("stage1/hard_loss", tot_hard / kw["enc_steps_per_epoch"], ep)
        if n_chard:
            writer.add_scalar("stage1/circle_hard_loss", tot_chard / kw["enc_steps_per_epoch"], ep)
        if (ep + 1) % max(1, kw["enc_epochs"] // 10) == 0 or ep + 1 == kw["enc_epochs"]:
            rep = probe_chart(env, layout, enc, kw, dev)
            for key, v in rep.items():
                writer.add_scalar(key, v, ep)
            if layout.circ:
                rep = {"stage1/circle_radius": log_radius.exp().item(), **rep}
            if n_chard:
                rep = {"stage1/circle_hard_loss": tot_chard / kw["enc_steps_per_epoch"], **rep}
            if sigma_rel is not None:
                rep = {"stage1/sigma_rel": rel_at(ep), **rep}
            if use_oracle:
                rep = {"stage1/main_loss": tot_main / n_steps, "stage1/oracle_loss": o_tot / n_steps,
                       "stage1/oracle_main_loss": o_main_tot / n_steps,
                       "stage1/oracle_gap": (tot - o_tot) / n_steps, **rep}
            if n_hard:
                rep = {"stage1/hard_loss": tot_hard / kw["enc_steps_per_epoch"], **rep}
            summary = "  ".join(f"{key.removeprefix('stage1/')} {v:.4f}" for key, v in rep.items())
            tqdm.write(f"  stage1 ep {ep + 1}: loss {tot / kw['enc_steps_per_epoch']:.4f}  {summary}")
    enc.circle_radius = float(log_radius.exp().item())
    return enc


@torch.no_grad()
def encode_positions(env: TwoStageEnv, layout: ChartLayout, enc, q: torch.Tensor, kw, dev) -> torch.Tensor:
    """(..., q_dim) true positions -> (..., q_dim) chart coordinates of their rendered frames."""
    enc.eval()
    flat = q.reshape(-1, env.q_dim)
    out = [layout.positions(enc(render_obs(env, flat[c : c + 4096].to(dev), kw))).cpu()
           for c in range(0, len(flat), 4096)]
    return torch.cat(out).reshape(q.shape)


def probe_chart(env: TwoStageEnv, layout: ChartLayout, enc, kw, dev) -> dict:
    """Chart quality on fixed probe positions (no dynamics involved).

    Flat part: affine fit on a sample of positions. Each angle: walk it once
    around at 8 fixed settings of the other coordinates (clean frames).

    Entanglement (both kinds of coordinate present): flat_angle_leak is the
    gain in the flat part's affine R² when the angles (as cos, sin) are added
    as regressors (0 for a good chart); circle_r2_q<j> is the R² of
    (cos φ, sin φ) as a linear function of (cos θ, sin θ) (1 for a good chart),
    and circle_pos_leak_q<j> the R² of (cos φ, sin φ) from the flat
    coordinates (0 for a good chart).
    """
    g = torch.Generator().manual_seed(12345)
    rep = {}
    f, c = layout.flat, layout.circ
    q = env.sample_positions(4096, g)
    qh = encode_positions(env, layout, enc, q, kw, dev)
    qn, qhn = q.numpy(), qh.numpy()
    if f:
        A, _, r2, _ = affine_fit(qn[:, f], qhn[:, f])
        sv = np.linalg.svd(A, compute_uv=False)
        rep.update({"stage1/probe_affine_r2": r2, "stage1/probe_sv_ratio": float(sv[-1] / sv[0]),
                    "stage1/probe_scale": float(np.prod(sv) ** (1.0 / len(f)))})
        if c:  # how much of the flat chart is explained once the angles are allowed in too
            ang = np.concatenate([np.cos(qn[:, c]), np.sin(qn[:, c])], 1)
            _, _, r2_all, _ = affine_fit(np.concatenate([qn[:, f], ang], 1), qhn[:, f])
            rep["stage1/flat_angle_leak"] = r2_all - r2
    for j in c:
        # Good chart: (cos φ, sin φ) is exactly linear in (cos θ, sin θ) (rotation/reflection).
        circ = np.stack([np.cos(qhn[:, j]), np.sin(qhn[:, j])], 1)
        _, _, r2_ang, _ = affine_fit(np.stack([np.cos(qn[:, j]), np.sin(qn[:, j])], 1), circ)
        rep[f"stage1/circle_r2_q{j}"] = r2_ang
        if f:  # ...and carries no position
            _, _, r2_pos, _ = affine_fit(qn[:, f], circ)
            rep[f"stage1/circle_pos_leak_q{j}"] = r2_pos
    # Per-coordinate decodability: R² of each true coordinate (an angle as its (cos, sin))
    # as an affine function of the whole chart (flat outputs and each chart angle's cos, sin).
    # Unit-free, unlike the singular-value ratio: low r2 means that coordinate is (linearly) missing.
    feats = np.concatenate([qhn[:, f]] + [np.stack([np.cos(qhn[:, j]), np.sin(qhn[:, j])], 1) for j in c], 1)
    for j in range(qn.shape[1]):
        target = np.stack([np.cos(qn[:, j]), np.sin(qn[:, j])], 1) if j in c else qn[:, j : j + 1]
        rep[f"stage1/decode_r2_q{j}"] = affine_fit(feats, target)[2]
    # ...and nonlinearly: k-nearest-neighbour regression in the standardised chart, fitted on 3/4
    # of the probe positions and scored on the rest. High knn but low affine decode = the
    # coordinate is in the chart but folded/mixed with others (e.g. egocentric), not missing.
    fz = (feats - feats.mean(0)) / feats.std(0).clip(1e-8)
    n_fit = 3 * len(fz) // 4
    fz_t = torch.from_numpy(fz).float()
    nn_idx = torch.cdist(fz_t[n_fit:], fz_t[:n_fit]).topk(10, largest=False).indices.numpy()
    for j in range(qn.shape[1]):
        target = np.stack([np.cos(qn[:, j]), np.sin(qn[:, j])], 1) if j in c else qn[:, j : j + 1]
        pred, y = target[:n_fit][nn_idx].mean(1), target[n_fit:]
        rep[f"stage1/knn_r2_q{j}"] = float(1.0 - ((y - pred) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())
    n_walk = 512
    base = env.sample_positions(8, g)
    walk = torch.linspace(-np.pi, np.pi, n_walk + 1)[:-1]
    clean = {**kw, "pixel_noise": 0.0}
    for j in layout.circ:
        q = base[:, None, :].repeat(1, n_walk, 1)
        q[:, :, j] = walk
        phi = encode_positions(env, layout, enc, q, clean, dev)[..., j].numpy()  # (8, n_walk)
        dphi = wrap(np.diff(np.concatenate([phi, phi[:, :1]], axis=1), axis=1))
        winding = np.round(dphi.sum(1) / (2 * np.pi))
        major = np.where(dphi.sum(1, keepdims=True) < 0, -1.0, 1.0)
        rep[f"stage1/winding_ok_q{j}"] = float(np.mean(np.abs(winding) == 1))
        rep[f"stage1/fold_frac_q{j}"] = float(np.mean(np.sign(dphi) == -major))
    return rep


# ---------------------------------------------------------------------------
# Building (q, p̂) episodes
# ---------------------------------------------------------------------------


def build_episodes(env: TwoStageEnv, layout: ChartLayout, episodes, source, kw, enc=None, dev=None):
    """Return (model-coordinate episodes (q, q̇-estimate), matched true states)."""
    d = env.q_dim
    if source == "true":
        return [(torch.cat([s[:, :d], env.velocity(s)], -1), a) for s, a in episodes], [s for s, _ in episodes]
    Q = torch.stack([s[:, :d] for s, _ in episodes])  # (N, T+1, d)
    if source == "encoded":
        Q = encode_positions(env, layout, enc, Q, kw, dev)
    if layout.circ:  # continuous angles along time, so finite differences don't see the 2π jumps
        Q[..., layout.circ] = torch.from_numpy(np.unwrap(Q[..., layout.circ].numpy(), axis=1)).to(Q.dtype)
    out, truth = [], []
    for e, (states, actions) in enumerate(episodes):
        q = Q[e]
        if kw["fd_scheme"] == "central":
            p = (q[2:] - q[:-2]) / (2 * env.dt)
            idx = torch.arange(1, len(q) - 1)
        else:
            p = (q[1:] - q[:-1]) / env.dt
            idx = torch.arange(1, len(q))
        out.append((torch.cat([q[idx], p], -1), actions[idx[:-1]]))
        truth.append(states[idx])
    return out, truth


# ---------------------------------------------------------------------------
# Metrics / figures
# ---------------------------------------------------------------------------


def state_error(pred: torch.Tensor, target: torch.Tensor, circ_mask: torch.Tensor) -> torch.Tensor:
    """pred − target, with angle coordinates wrapped (a full turn off is no error)."""
    diff = pred - target
    return torch.where(circ_mask, wrap_t(diff), diff)


def chart_report(env: TwoStageEnv, layout: ChartLayout, model_eps, truth) -> dict:
    d = env.q_dim
    qh = torch.cat([s[:, :d] for s, _ in model_eps]).numpy()
    ph = torch.cat([s[:, d:] for s, _ in model_eps]).numpy()
    q = torch.cat([s[:, :d] for s in truth]).numpy()
    v = torch.cat([env.velocity(s) for s in truth]).numpy()
    rep = {}
    pv = np.zeros_like(ph)  # velocity the fitted chart predicts for p̂
    f = layout.flat
    if f:
        A, _, r2, rmse = affine_fit(q[:, f], qh[:, f])
        U, sv, Vt = np.linalg.svd(A)
        scale = float(np.prod(sv) ** (1.0 / len(f)))
        pv[:, f] = v[:, f] @ A.T
        rep.update({
            "chart/affine_r2": r2,
            "chart/affine_rmse_rel": rmse / scale,
            "chart/scale": scale,
            "chart/sv_ratio": float(sv[-1] / sv[0]),
            "chart/det_sign": float(np.sign(np.linalg.det(A))),
        })
        if len(f) == 2:  # rotation angle of the closest similarity (polar decomposition)
            Rm = U @ Vt
            rep["chart/rotation_deg"] = float(np.degrees(np.arctan2(Rm[1, 0], Rm[0, 0])))
    for j in layout.circ:
        best = None
        for sgn in (1.0, -1.0):
            dlt = qh[:, j] - sgn * q[:, j]
            off = float(np.angle(np.exp(1j * dlt).mean()))
            err = float(np.abs(wrap(dlt - off)).mean())
            if best is None or err < best[0]:
                best = (err, sgn, off)
        err, sgn, off = best
        pv[:, j] = sgn * v[:, j]
        k, _, r2v, _ = affine_fit(v[:, [j]], ph[:, [j]])
        rep.update({
            f"chart/angle_err_rad_q{j}": err,
            f"chart/orientation_q{j}": sgn,
            f"chart/offset_rad_q{j}": off,
            f"chart/vel_slope_q{j}": float(k[0, 0]),
            f"chart/vel_r2_q{j}": r2v,
        })
    rep["chart/vel_r2"] = float(1.0 - ((ph - pv) ** 2).sum() / ((ph - ph.mean(0)) ** 2).sum())
    return rep


@torch.no_grad()
def energy_report(env: TwoStageEnv, model, model_eps, truth, device):
    model.eval()
    d = env.q_dim
    S = torch.cat([s for s, _ in model_eps]).to(device)
    H = model.state_energy(S[:, :d], S[:, d:]).reshape(-1).cpu().numpy()
    Ei = np.concatenate([env.energy_components(s) for s in truth])
    E = Ei.sum(1)
    a, b = np.polyfit(E, H, 1)
    r2 = 1.0 - ((H - (a * E + b)) ** 2).sum() / ((H - H.mean()) ** 2).sum()
    W, _, r2_comp, _ = affine_fit(Ei, H[:, None])
    rep = {
        "energy/affine_r2": float(r2),
        "energy/slope": float(a),
        "energy/intercept": float(b),
        "energy/component_r2": float(r2_comp),
    }
    rep.update({f"energy/a_{n}": float(W[0, i]) for i, n in enumerate(env.energy_names)})
    return rep, E, H


def energy_figure(env: TwoStageEnv, E, H, rep) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    i = np.random.default_rng(0).choice(len(E), size=min(5000, len(E)), replace=False)
    ax.scatter(E[i], H[i], s=3, alpha=0.25)
    x = np.array([E.min(), E.max()])
    comps = ", ".join(f"a_{n}={rep[f'energy/a_{n}']:.2f}" for n in env.energy_names)
    ax.plot(x, rep["energy/slope"] * x + rep["energy/intercept"], color="crimson",
            label=f"affine R² = {rep['energy/affine_r2']:.3f}\n"
                  f"per-component R² = {rep['energy/component_r2']:.3f} ({comps})")
    ax.set_xlabel("E_true at matched samples")
    ax.set_ylabel("H_learned(q̂, p̂)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def chart_figure(env: TwoStageEnv, layout: ChartLayout, model_eps, truth, rep) -> plt.Figure:
    """Flat part: the first two flat chart coordinates, coloured by each true flat
    coordinate. Each angle: true θ against the chart angle minus its offset."""
    d = env.q_dim
    qh = torch.cat([s[:, :d] for s, _ in model_eps]).numpy()
    q = torch.cat([s[:, :d] for s in truth]).numpy()
    i = np.random.default_rng(0).choice(len(q), size=min(6000, len(q)), replace=False)
    f = layout.flat
    fig, ax = plt.subplots(1, d, figsize=(5.5 * d, 5), squeeze=False)
    panels = iter(ax[0])
    if f:
        x = qh[i, f[0]]
        y = qh[i, f[1]] if len(f) > 1 else np.zeros(len(i))
        for j in f:
            a = next(panels)
            sc = a.scatter(x, y, c=q[i, j], s=2, cmap="coolwarm")
            a.set_title(f"flat chart coloured by true q_{j}")
            a.set_aspect("equal")
            fig.colorbar(sc, ax=a)
    for j in layout.circ:
        a = next(panels)
        a.scatter(wrap(q[i, j]), wrap(qh[i, j] - rep[f"chart/offset_rad_q{j}"]), s=2, alpha=0.3)
        a.set_xlabel(f"true q_{j} (wrapped)")
        a.set_ylabel("chart angle − offset (wrapped)")
        a.set_title(f"angle q_{j}: orientation {rep[f'chart/orientation_q{j}']:+.0f}, "
                    f"mean |err| {rep[f'chart/angle_err_rad_q{j}']:.3f} rad")
    fig.tight_layout()
    return fig


@torch.no_grad()
def frames_figure(env: TwoStageEnv, episodes, kw, n: int = 8) -> plt.Figure:
    """What the encoder sees: n evenly spaced frames from the first episode, plus
    one frame from each of n other episodes (clean renders, true positions)."""
    d = env.q_dim
    s0 = episodes[0][0]
    q = torch.cat([s0[torch.linspace(0, len(s0) - 1, n).long(), :d],
                   torch.stack([episodes[i % len(episodes)][0][0, :d] for i in range(1, n + 1)])])
    x = env.render(q, kw["img_size"]).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()
    fig, ax = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
    for a, img, qi in zip(ax.ravel(), x, q.numpy()):
        a.imshow(img)
        a.set_title(" ".join(f"{v:.2f}" for v in qi), fontsize=6)
        a.axis("off")
    fig.tight_layout()
    return fig


@torch.no_grad()
def rollout_loss(model, eps, d, circ_mask, device) -> float:
    model.eval()
    S = torch.stack([s for s, _ in eps]).to(device)
    A = torch.stack([a for _, a in eps]).to(device)
    q, p = S[:, 0, :d], S[:, 0, d:]
    tot = 0.0
    for t in range(A.shape[1]):
        q, p = model.controlled_step(q, p, A[:, t])
        tot += state_error(torch.cat([q, p], -1), S[:, t + 1], circ_mask).pow(2).mean().item()
    return tot / A.shape[1]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.command()
@config_option
@click.option("--env", "env_name", type=click.Choice(sorted(ENVS)), default="point_mass", show_default=True)
@click.option("--env-kw", type=YamlMapping(), default="{}", show_default=True,
              help="Env parameters, e.g. draw_scale=3,damping=0.1 (or YAML '{draw_scale: 3}'); "
                   "see the env's dataclass fields in data/envs.py")
@click.option("--state-source", type=click.Choice(["true", "true_fd", "encoded"]), default="encoded", show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
# data
@click.option("--n-episodes", type=int, default=200, show_default=True)
@click.option("--n-val-episodes", type=int, default=50, show_default=True)
@click.option("--max-steps", type=int, default=200, show_default=True)
@click.option("--fd-scheme", type=click.Choice(["central", "backward"]), default="central", show_default=True)
# stage 1
@click.option("--encoder-ckpt", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--pair-mode", type=click.Choice(["jitter", "temporal"]), default="jitter", show_default=True)
@click.option("--sigma", type=float, default=0.15, show_default=True,
              help="jitter: position std of flat coordinates (world units)")
@click.option("--sigma-angle", type=float, default=0.1, show_default=True, help="jitter: std of angles (rad)")
@click.option("--sigma-rel", type=float, default=None,
              help="jitter: per-coordinate std = this × the coordinate's std under the position "
                   "distribution (overrides --sigma/--sigma-angle); the final value if annealed")
@click.option("--sigma-rel-start", type=float, default=None,
              help="--sigma-rel: anneal geometrically from this value (coarse) down to --sigma-rel")
@click.option("--sigma-anneal-epochs", type=int, default=None,
              help="--sigma-rel-start: epochs over which to anneal [default: all of --enc-epochs]")
@click.option("--circle-radius", type=float, default=None,
              help="Fix the radius of each angle's circle in the InfoNCE embedding [default: learned]. "
                   "For Gaussian angle jitter of std s, the matched value is sqrt(tau/2)/s.")
@click.option("--temporal-k", type=int, default=1, show_default=True)
@click.option("--temporal-k-max", type=int, default=None,
              help="temporal: draw each pair's offset uniformly from [temporal-k, temporal-k-max] "
                   "[default: always temporal-k]")
@click.option("--vel-comp/--no-vel-comp", default=False, show_default=True,
              help="temporal: velocity-compensated critic -- x_{t+k} is compared with the constant-velocity "
                   "extrapolation from (x_{t-1}, x_t) in the chart, not with x_t")
@click.option("--oracle-loss/--no-oracle-loss", default=False, show_default=True,
              help="Diagnostic: also evaluate the stage-1 objective on every batch with the encoder "
                   "replaced by the true chart (only per-coordinate scales / radius fitted). Logs "
                   "oracle_loss and oracle_gap = encoder loss − oracle loss (> 0: the true chart is "
                   "better and optimisation isn't finding it; < 0: the objective prefers another chart)")
@click.option("--hard-negatives", type=int, default=0, show_default=True,
              help="Angles: m same-position negatives per anchor in an extra circle-only InfoNCE term "
                   "(jitter: true positions with random angles; temporal: nearest frames of other "
                   "episodes in the current flat chart). 0 = off")
@click.option("--hard-mode", type=click.Choice(["circle", "coord"]), default="circle", show_default=True,
              help="--hard-negatives: circle = same position, random angle, circle-only term (above); "
                   "coord = every coordinate matches the anchor (up to jitter) except one, redrawn at "
                   "random, full-embedding term (jitter only)")
@click.option("--circle-hard-negatives", type=int, default=0, show_default=True,
              help="jitter: m same-position, random-angle negatives per anchor in an extra circle-only "
                   "term, alongside --hard-negatives (e.g. with --hard-mode coord); 0 = off")
@click.option("--hard-start-epoch", type=int, default=0, show_default=True,
              help="--hard-negatives: switch the extra term on at this epoch (temporal: lets the "
                   "flat chart it mines neighbours from form first)")
@click.option("--hard-match", type=click.Choice(["ring", "nearest"]), default="ring", show_default=True,
              help="--hard-negatives, temporal: ring = frames whose chart distance to the anchor matches "
                   "the positive's (position can't separate them); nearest = nearest frames")
@click.option("--hard-anchors", type=int, default=64, show_default=True,
              help="--hard-negatives: anchors per step that get the extra term")
@click.option("--hard-pool", type=int, default=64, show_default=True,
              help="--hard-negatives, temporal: draw negatives from this many nearest frames")
@click.option("--hard-weight", type=float, default=1.0, show_default=True,
              help="--hard-negatives: weight of the extra term")
@click.option("--frame-cache/--no-frame-cache", default=True, show_default=True,
              help="temporal: render every training position once up front (uint8 on the training "
                   "device) instead of re-rendering each step; needed for slow renderers (drone)")
@click.option("--jitter-pool", type=int, default=0, show_default=True,
              help="jitter: pre-render this many anchors with their positives and hard negatives once "
                   "(uint8 on the training device) and train from that pool; 0 = render every step")
@click.option("--pool-refresh", type=int, default=0, show_default=True,
              help="--jitter-pool: re-render the whole pool from fresh poses every this many epochs "
                   "(0 = never); keeps the encoder from memorising a fixed pool")
@click.option("--pool-positives", type=int, default=2, show_default=True,
              help="--jitter-pool: jittered positives rendered per anchor")
@click.option("--queue-size", type=int, default=0, show_default=True,
              help="Extra negatives: a queue of this many recent keys from an EMA copy of the encoder "
                   "(MoCo); 0 = in-batch negatives only")
@click.option("--key-momentum", type=float, default=0.99, show_default=True,
              help="--queue-size: EMA momentum of the key encoder")
@click.option("--flat-norm/--no-flat-norm", default=False, show_default=True,
              help="Standardise the flat outputs by their batch RMS before the loss (fixes the flat scale)")
@click.option("--flat-scale", type=float, default=3.0, show_default=True,
              help="--flat-norm: flat coordinates' RMS in the InfoNCE embedding")
@click.option("--tau", type=float, default=1.0, show_default=True)
@click.option("--pixel-noise", type=float, default=0.0, show_default=True)
@click.option("--img-size", type=int, default=64, show_default=True)
@click.option("--enc-epochs", type=int, default=30, show_default=True)
@click.option("--enc-steps-per-epoch", type=int, default=150, show_default=True)
@click.option("--enc-batch-size", type=int, default=256, show_default=True)
@click.option("--enc-lr", type=float, default=1e-3, show_default=True)
# stage 2 model
@click.option("--dt", type=float, default=None, help="Model integration step [default: the env's dt]")
@click.option("--h-source", type=click.Choice(["learned", "canonical"]), default="learned", show_default=True)
@click.option("--r-source", type=click.Choice(["learned", "fixed_damping", "canonical"]), default="learned", show_default=True)
@click.option("--b-source", type=click.Choice(["learned", "fixed_ones", "canonical"]), default="learned", show_default=True)
@click.option("--quadratic-t/--no-quadratic-t", default=True, show_default=True)
@click.option("--state-dep-r/--no-state-dep-r", default=True, show_default=True,
              help="Needed for a learned R to express quadratic drag")
@click.option("--state-dep-b/--no-state-dep-b", default=False, show_default=True,
              help="Configuration-dependent input matrix B(q) = B0 + MLP(q) (e.g. thrust along a "
                   "body axis); all-learned sources only")
@click.option("--state-dep-mass/--no-state-dep-mass", default=False, show_default=True,
              help="Learned configuration-dependent mass M(q) (Duong et al.): H = ½pᵀM⁻¹(q)p + V(q), "
                   "with p = M(q)q̇ from the finite-difference velocity. Needs --integrator rk4")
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
    try:
        env = make_env(kw["env_name"], **kw["env_kw"])
    except TypeError as e:
        raise click.BadParameter(str(e), param_hint="'--env-kw'") from e
    kw["env_kw"] = env.params()  # record the full resolved env parameters
    if env.physics is None and "canonical" in (kw["h_source"], kw["r_source"], kw["b_source"]):
        raise click.UsageError(f"env {env.name!r} has no canonical physics; use learned/fixed sources")
    kw["dt"] = env.dt if kw["dt"] is None else kw["dt"]
    d = env.q_dim
    layout = ChartLayout(env.periodic)

    torch.manual_seed(kw["seed"])
    np.random.seed(kw["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    circ_mask = torch.tensor(list(env.periodic) + [False] * d, device=device)
    print(f"Device: {device}  env={env.name}  state_source={kw['state_source']}  periodic={env.periodic}")
    tag = f"two_stage_{env.name}_{kw['state_source']}"
    writer = SummaryWriter(comment=f"_{tag}")
    run_dir = make_run_dir(tag)
    writer.add_text("hparams", "```\n" + yaml.dump(kw, sort_keys=False) + "\n```")

    train_raw = env.collect(kw["n_episodes"], kw["max_steps"])
    val_raw = env.collect(kw["n_val_episodes"], kw["max_steps"])
    print(f"  Collected {len(train_raw)} train / {len(val_raw)} val episodes ({kw['max_steps']} steps each).")
    if kw["state_source"] == "encoded":
        fig = frames_figure(env, val_raw, kw)
        writer.add_figure("data/frames", fig, 0)
        fig.savefig(run_dir / "frames.png", dpi=110)
        plt.close(fig)

    # ---- Stage 1 ----
    enc = None
    results = {}
    if kw["state_source"] == "encoded":
        if kw["encoder_ckpt"]:
            enc = FrameEncoder(3, layout.width, img_size=kw["img_size"]).to(device)
            enc.load_state_dict(torch.load(kw["encoder_ckpt"], map_location=device))
        else:
            enc = train_encoder(env, layout, train_raw, kw, device, writer)
            if layout.circ:
                results["stage1/circle_radius"] = enc.circle_radius
        torch.save(enc.state_dict(), run_dir / "encoder.pt")
        probe = probe_chart(env, layout, enc, kw, device)
        results.update(probe)
        bad = [j for j in layout.circ if probe[f"stage1/winding_ok_q{j}"] < 1 or probe[f"stage1/fold_frac_q{j}"] > 0]
        if bad:
            print(f"WARNING: stage-1 chart is not a diffeomorphism of the circle for angle(s) {bad}; "
                  "finite-difference velocities will have jumps there.")

    train_eps, _ = build_episodes(env, layout, train_raw, kw["state_source"], kw, enc, device)
    val_eps, val_truth = build_episodes(env, layout, val_raw, kw["state_source"], kw, enc, device)
    if kw["state_source"] != "true":
        rep = chart_report(env, layout, val_eps, val_truth)
        results.update(rep)
        for k, v in rep.items():
            writer.add_scalar(k, v, 0)
        fig = chart_figure(env, layout, val_eps, val_truth, rep)
        writer.add_figure("chart/scatter", fig, 0)
        fig.savefig(run_dir / "chart.png", dpi=110)
        plt.close(fig)
        print("Stage 1 chart:", {k: round(v, 4) for k, v in rep.items()})

    # ---- Stage 2 ----
    loader = DataLoader(StateDataset(train_eps), batch_size=kw["batch_size"], shuffle=True,
                        pin_memory=device.type == "cuda")
    model = HamiltonianFlowModel(
        latent_dim=2 * d, control_dim=env.control_dim, separable=True, h_source=kw["h_source"],
        r_source=kw["r_source"], b_source=kw["b_source"], dt=kw["dt"],
        damping=getattr(env, "damping", 0.0), drag=getattr(env, "drag", 0.0),
        integrator=kw["integrator"], quadratic_t=kw["quadratic_t"], state_dep_r=kw["state_dep_r"],
        state_dep_b=kw["state_dep_b"], state_dep_mass=kw["state_dep_mass"],
        # physics only selects the canonical h/r/b modules; with all-learned sources it is unused.
        physics=env.physics or "pendulum", phi_source="identity", periodic_q=env.periodic,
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
            q, p = states[:, t0, :d], states[:, t0, d:]
            loss = 0.0
            for i in range(seq_len):
                q, p = model.controlled_step(q, p, actions[:, t0 + i])
                loss = loss + state_error(torch.cat([q, p], -1), states[:, t0 + i + 1], circ_mask).pow(2).mean()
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
            vl = rollout_loss(model, val_eps, d, circ_mask, device)
            writer.add_scalar("val/rollout_loss", vl, epoch)
            rep, E, H = energy_report(env, model, val_eps, val_truth, device)
            for k, v in rep.items():
                writer.add_scalar(k, v, epoch)
            if last:
                fig = energy_figure(env, E, H, rep)
                writer.add_figure("energy/scatter", fig, epoch)
                fig.savefig(run_dir / "energy.png", dpi=110)
                plt.close(fig)
            tqdm.write(f"  epoch {epoch + 1:5d} seq_len={seq_len:3d} loss={tot / len(loader):.5f} "
                       f"val={vl:.5f} affine_R2={rep['energy/affine_r2']:.4f} "
                       f"component_R2={rep['energy/component_r2']:.4f}")

    rep, _, _ = energy_report(env, model, val_eps, val_truth, device)
    results.update(rep)
    results["val/rollout_loss"] = rollout_loss(model, val_eps, d, circ_mask, device)
    B = model.get_B().detach().cpu().numpy()
    key = "B0" if kw["state_dep_b"] else "B"  # state-dependent: the constant part B0 of B(q)
    results.update({f"structure/{key}_{i}{j}": float(B[i, j]) for i in range(B.shape[0]) for j in range(B.shape[1])})
    if kw["state_dep_b"]:
        # How much B(q) varies over the validation states: RMS deviation from its mean, per entry.
        with torch.no_grad():
            Bq = model.get_B(torch.cat([s[:, :d] for s, _ in val_eps]).to(device)).cpu()
        dev_rms = (Bq - Bq.mean(0)).pow(2).mean(0).sqrt().numpy()
        results.update({f"structure/B_rms_dev_{i}{j}": float(dev_rms[i, j])
                        for i in range(dev_rms.shape[0]) for j in range(dev_rms.shape[1])})
    results = {k: float(v) for k, v in results.items()}
    (run_dir / "results.yaml").write_text(yaml.dump({"hparams": kw, "results": results}, sort_keys=False))
    torch.save({"config": model.config, "env": env.name, "env_kw": kw["env_kw"], "state_dict": model.state_dict()},
               run_dir / "dynamics.pt")
    print("\nResults:\n" + yaml.dump(results, sort_keys=False))
    print(f"Wrote {run_dir}")
    writer.close()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
