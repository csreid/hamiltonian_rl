"""Pendulum world-model components.

Two independently trained halves plus a wrapper that stitches them:

    TemporalAutoencoder       Phase 1 — pixels ↔ latent h_t
        encoder             causal LSTM over per-frame CNN features → (mu, logvar),
                            or a memoryless two-frame stack (encoder_type="framestack")
        f_psi               normalizing flow h_q → s, h_q = h[:, :dim/2] (decoder input is s)
        decoder             q → frame
        next_frame_decoder  (h_t, a_t) → frame_{t+1} (auxiliary predictive head;
                            the only place h_p = h[:, dim/2:] gets a training signal)

    HamiltonianFlowModel  Phase 2 — port-Hamiltonian dynamics on precomputed h_t
        phi_q, phi_p        independent normalizing flows h_q ↔ q, h_p ↔ p
                            (block-diagonal — no mixing across the h_q/h_p split)
        hamiltonian         H(q, p), optionally separable T(p) + V(q)
        J/R/B               canonical symplectic J; learned or fixed dissipation
                            (optionally state-dependent, R = R(z)) and control
                            matrices.  dz/dt = (J − R(z)) ∇H(z) + B u

    StatePHGN             Same port-Hamiltonian ODE as HamiltonianFlowModel,
                          but on ground-truth pendulum state (θ, θ̇) directly —
                          no autoencoder/flow, used by the offline
                          state-based experiment and its checkpoints.

    WorldModel            autoencoder + dynamics; owns the dreaming stitch and
                          single-file checkpoint save/load.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from data.pendulum import _DRAG_COEFF, _G, B_TRUE, R_pp_true
from data.point_mass import _DRAG_COEFF as _PM_DRAG_COEFF
from data.point_mass import _K_WALL as _PM_K_WALL
from data.point_mass import _L_WALL as _PM_L_WALL
from data.point_mass import B_TRUE as _PM_B_TRUE
from data.point_mass import R_pp_true as _pm_R_pp_true


# ---------------------------------------------------------------------------
# Per-frame CNN
# ---------------------------------------------------------------------------


class FlexFrameCNN(nn.Module):
    """Per-frame CNN: (B, C, H, W) → (B, feat_dim).

    Works for any H, W that are multiples of 8.  The flatten size is
    computed from a dry-run so no hardcoded assumption.
    """

    def __init__(
        self, img_ch: int = 3, feat_dim: int = 256, img_size: int = 64
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(img_ch, 32, 3, stride=2, padding=1),  # H/2
            nn.LeakyReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # H/4
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),  # H/8
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.LeakyReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, img_ch, img_size, img_size)).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat, feat_dim), nn.LeakyReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


# ---------------------------------------------------------------------------
# Encoder: image sequence → flat latent vector
# ---------------------------------------------------------------------------


class HardConcreteGate(nn.Module):
    """Per-dimension L0 gate (Louizos et al. 2017, https://arxiv.org/abs/1712.01312).

    Learns one logit per latent dim controlling whether that dim is used at
    all, separately from its value — unlike L1, kept dims pay no magnitude
    penalty and dropped dims are exactly zero, not just discouraged.
    """

    def __init__(
        self,
        dim: int,
        temperature: float = 2.0 / 3.0,
        stretch: tuple[float, float] = (-0.1, 1.1),
        init_open_prob: float = 0.5,
        init_std: float = 0.01,
    ):
        super().__init__()
        self.temperature = temperature
        self.gamma, self.zeta = stretch
        # init_open_prob=0.5 (log_alpha≈0) keeps the initial stochastic gate
        # samples centered in the unclipped region of the stretch interval —
        # starting near-saturated-open (e.g. 0.9) makes samples land above 1
        # and get hard-clamped almost every step, zeroing the reconstruction
        # gradient into log_alpha and leaving only the smooth, dim-symmetric
        # L0 penalty gradient, which drags every dim down in lockstep instead
        # of letting useful dims diverge from useless ones. Small per-dim
        # jitter (std=0.01, per Louizos et al.) breaks the tie so dims don't
        # start bit-identical either.
        init_logit = math.log(init_open_prob / (1 - init_open_prob))
        self.log_alpha = nn.Parameter(torch.full((dim,), init_logit) + init_std * torch.randn(dim))

    def _stretch(self, s: torch.Tensor) -> torch.Tensor:
        return (s * (self.zeta - self.gamma) + self.gamma).clamp(0.0, 1.0)

    def forward(self, sample_shape: tuple[int, ...] = ()) -> torch.Tensor:
        """Returns a gate mask of shape sample_shape + (dim,) — stochastic if training, hard if eval.

        Per Louizos et al., the gate answers "does this dim exist in the
        architecture" — a property of the model, ideally sampled once per
        step and shared across every example. In practice a single sample
        per step is too high-variance for this small offline setup: it
        exposes the whole downstream network (decoder, dynamics) to one
        coin-flip realization of the architecture every step instead of an
        implicit average over many, which destabilizes training broadly
        (reconstruction degrades, not just the gate). sample_shape lets the
        caller restore batch-size-many independent draws per step (e.g. one
        per trajectory, broadcast across time) to keep gradient variance
        sane, while still sharing the draw across time within an example so
        a dim can't be "on for this frame, off for that frame" of the same
        trajectory to hedge against an unlucky draw — that per-timestep
        hedging is what caused gates to converge to a uniform, non-sparse
        probability instead of differentiating. A dim that draws near-zero
        for one example/step doesn't get starved: log_alpha still gets a
        real gradient through the unclipped pathwise sample, and gets an
        independent fresh draw next step. init_open_prob=0.5 (log_alpha≈0)
        keeps draws centered in the unclipped region of the stretch
        interval so gradient stays alive from the start.
        """
        if self.training:
            shape = (*sample_shape, *self.log_alpha.shape)
            u = torch.rand(shape, device=self.log_alpha.device, dtype=self.log_alpha.dtype)
            u = u.clamp(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + self.log_alpha) / self.temperature)
        else:
            s = torch.sigmoid(self.log_alpha)
        # Eval mode computes s from log_alpha alone, shape (dim,) regardless of
        # sample_shape — expand so callers always get sample_shape + (dim,),
        # matching the training branch, instead of relying on implicit
        # broadcasting (which breaks once a caller reshapes/unsqueezes the
        # result rather than multiplying it directly).
        return self._stretch(s).expand(*sample_shape, *self.log_alpha.shape)

    def l0_penalty(self) -> torch.Tensor:
        """Expected number of active dims (differentiable) — the L0 regularizer."""
        return torch.sigmoid(self.log_alpha - self.temperature * math.log(-self.gamma / self.zeta)).sum()

    @torch.no_grad()
    def effective_dim(self) -> float:
        return float(self.l0_penalty().item())


class FlexLSTMEncoder(nn.Module):
    """Causal LSTM encoder: image sequence → (mu, logvar) flat vectors.

    (B, T, C, H, W) → (B, latent_dim), (B, latent_dim)

    Forward-only so that h_t at training matches h_t at inference. Actions are
    excluded — momentum is recoverable from frame differences, and actions enter
    the dynamics model separately via the control port.
    """

    def __init__(
        self,
        img_ch: int = 3,
        feat_dim: int = 256,
        latent_dim: int = 32,
        img_size: int = 64,
        num_layers: int = 1,
        use_gate: bool = False,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_layers = num_layers
        self.frame_cnn = FlexFrameCNN(img_ch=img_ch, feat_dim=feat_dim, img_size=img_size)
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=feat_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.mu_head = nn.Linear(feat_dim, latent_dim)
        self.logvar_head = nn.Linear(feat_dim, latent_dim)
        self.gate = HardConcreteGate(latent_dim) if use_gate else None

    def _embed_frames(self, imgs: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = imgs.shape
        return self.frame_cnn(imgs.reshape(B * T, C, H, W)).reshape(B, T, -1)

    def forward(
        self, imgs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a sequence of frames to (mu, logvar).

        Args:
            imgs:    (B, T, C, H, W)
            lengths: (B,) actual sequence lengths; if None the full T is used.

        Returns:
            mu, logvar: each (B, latent_dim)
        """
        feats = self._embed_frames(imgs)  # (B, T, feat_dim)

        if lengths is not None:
            packed = pack_padded_sequence(
                feats, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, (h_n, _) = self.lstm(packed)
        else:
            _, (h_n, _) = self.lstm(feats)

        h = h_n[-1]  # (B, feat_dim) — final layer's hidden state at the last step
        mu = self.mu_head(h)
        if self.gate is not None:
            mu = mu * self.gate()
        return mu, self.logvar_head(h)

    def forward_all(
        self, imgs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode each timestep → per-step (mu, logvar).

        Args:
            imgs:    (B, T, C, H, W)
            lengths: (B,) actual sequence lengths; if None, full T is used.

        Returns:
            mu_all, logvar_all: each (B, T, latent_dim)
        """
        B, T = imgs.shape[:2]
        feats = self._embed_frames(imgs)  # (B, T, feat_dim)

        if lengths is not None:
            packed = pack_padded_sequence(
                feats, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            out, _ = self.lstm(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        else:
            out, _ = self.lstm(feats)

        # out: (B, T, feat_dim) — per-timestep forward hidden states
        mu_all = self.mu_head(out)
        if self.gate is not None:
            mu_all = mu_all * self.gate((mu_all.shape[0],)).unsqueeze(1)
        return mu_all, self.logvar_head(out)


class FrameStackEncoder(nn.Module):
    """Two-frame stacked encoder: (frame_{t-1}, frame_t) → (mu, logvar) at t.

    Drop-in replacement for FlexLSTMEncoder (same forward_all interface and
    frame_cnn attribute) that replaces the recurrent hidden state with a
    memoryless function of the current and previous frame embeddings —
    momentum is identifiable from two consecutive frames, so in principle no
    longer history is needed. At t=0 the frame is paired with itself, which
    carries no motion evidence, matching the LSTM's blindness to velocity at
    the first step.
    """

    def __init__(
        self,
        img_ch: int = 3,
        feat_dim: int = 256,
        latent_dim: int = 32,
        img_size: int = 64,
        use_gate: bool = False,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.frame_cnn = FlexFrameCNN(img_ch=img_ch, feat_dim=feat_dim, img_size=img_size)
        self.fuse = nn.Sequential(
            nn.Linear(2 * feat_dim, feat_dim),
            nn.LeakyReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.LeakyReLU(),
        )
        self.mu_head = nn.Linear(feat_dim, latent_dim)
        self.logvar_head = nn.Linear(feat_dim, latent_dim)
        self.gate = HardConcreteGate(latent_dim) if use_gate else None

    def _embed_frames(self, imgs: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = imgs.shape
        return self.frame_cnn(imgs.reshape(B * T, C, H, W)).reshape(B, T, -1)

    def forward_all(
        self, imgs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode each timestep → per-step (mu, logvar).

        Args:
            imgs:    (B, T, C, H, W)
            lengths: accepted for interface parity with FlexLSTMEncoder and
                     ignored — each output depends only on frames t-1 and t,
                     so padded positions never contaminate valid ones.

        Returns:
            mu_all, logvar_all: each (B, T, latent_dim)
        """
        feats = self._embed_frames(imgs)                       # (B, T, feat_dim)
        prev = torch.cat([feats[:, :1], feats[:, :-1]], dim=1)  # frame_{-1} := frame_0
        out = self.fuse(torch.cat([prev, feats], dim=-1))      # (B, T, feat_dim)
        mu_all = self.mu_head(out)
        if self.gate is not None:
            mu_all = mu_all * self.gate((mu_all.shape[0],)).unsqueeze(1)
        return mu_all, self.logvar_head(out)

    def forward(
        self, imgs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a sequence to the final step's (mu, logvar), each (B, latent_dim)."""
        if lengths is None:
            mu_all, logvar_all = self.forward_all(imgs[:, -2:])
            return mu_all[:, -1], logvar_all[:, -1]
        mu_all, logvar_all = self.forward_all(imgs)
        idx = (lengths.to(imgs.device) - 1).view(-1, 1, 1).expand(-1, 1, mu_all.shape[-1])
        return mu_all.gather(1, idx).squeeze(1), logvar_all.gather(1, idx).squeeze(1)


# ---------------------------------------------------------------------------
# Normalizing flow (RealNVP-style affine coupling)
# ---------------------------------------------------------------------------


class AffineCouplingLayer(nn.Module):
    """Affine coupling layer for a RealNVP-style normalizing flow.

    Splits input in half; one half conditions scale/translate for the other.
    Alternating which half passes through gives a universal bijection.
    Zero-initialised output layers so the flow starts as identity.
    """

    def __init__(self, dim: int, mask_first: bool):
        super().__init__()
        d1 = dim // 2
        d2 = dim - d1
        self.d1 = d1
        self.mask_first = mask_first
        d_cond = d1 if mask_first else d2
        d_out = d2 if mask_first else d1

        self.scale_net = nn.Sequential(
            nn.Linear(d_cond, 128), nn.ReLU(),
            nn.Linear(128, d_out), nn.Tanh(),  # bounded → exp never blows up
        )
        self.translate_net = nn.Sequential(
            nn.Linear(d_cond, 128), nn.ReLU(),
            nn.Linear(128, d_out),
        )
        nn.init.zeros_(self.scale_net[-2].weight)
        nn.init.zeros_(self.scale_net[-2].bias)
        nn.init.zeros_(self.translate_net[-1].weight)
        nn.init.zeros_(self.translate_net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :self.d1], x[..., self.d1:]
        if self.mask_first:
            s, t = self.scale_net(x1), self.translate_net(x1)
            return torch.cat([x1, x2 * s.exp() + t], dim=-1)
        else:
            s, t = self.scale_net(x2), self.translate_net(x2)
            return torch.cat([x1 * s.exp() + t, x2], dim=-1)

    def forward_with_logdet(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x1, x2 = x[..., :self.d1], x[..., self.d1:]
        if self.mask_first:
            s, t = self.scale_net(x1), self.translate_net(x1)
            out = torch.cat([x1, x2 * s.exp() + t], dim=-1)
        else:
            s, t = self.scale_net(x2), self.translate_net(x2)
            out = torch.cat([x1 * s.exp() + t, x2], dim=-1)
        return out, s.sum(dim=-1)  # log|det J| contribution for this layer

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y[..., :self.d1], y[..., self.d1:]
        if self.mask_first:
            s, t = self.scale_net(y1), self.translate_net(y1)
            return torch.cat([y1, (y2 - t) * (-s).exp()], dim=-1)
        else:
            s, t = self.scale_net(y2), self.translate_net(y2)
            return torch.cat([(y1 - t) * (-s).exp(), y2], dim=-1)


class NormalizingFlow(nn.Module):
    """Stack of affine coupling layers: LSTM latent z ↔ Hamiltonian phase space (q, p).

    Bijective differentiable map so the two spaces carry identical information.
    forward() maps z → (q, p); inverse() maps (q, p) → z.
    """

    def __init__(self, dim: int, n_layers: int = 6):
        super().__init__()
        self.layers = nn.ModuleList([
            AffineCouplingLayer(dim, mask_first=(i % 2 == 0))
            for i in range(n_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def forward_with_logdet(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_det = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for layer in self.layers:
            x, ld = layer.forward_with_logdet(x)
            log_det = log_det + ld
        return x, log_det

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        for layer in reversed(self.layers):
            y = layer.inverse(y)
        return y


class IdentityFlow(nn.Module):
    """No-op stand-in for NormalizingFlow: q/p are h itself, unchanged.

    Selected via HamiltonianFlowModel(phi_source="identity") once the
    encoder is trained jointly with the dynamics model — with h no longer
    frozen, phi's original job (bridge an already-fixed h into phase space)
    is gone, and keeping it learned just gives the model a second way to
    satisfy the dynamics loss (warp phi) that doesn't require h itself to
    become phase-space-like. Being parameter-free doesn't block gradient
    flow: the identity's Jacobian is I, so 100% of the dynamics loss's
    gradient reaches h (and so the encoder) undiminished, with none of it
    absorbed by phi's own weights.
    """

    def __init__(self, dim: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def forward_with_logdet(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x, torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return y


# ---------------------------------------------------------------------------
# Hamiltonian nets
# ---------------------------------------------------------------------------


class QuadraticKinetic(nn.Module):
    """Physical kinetic energy T(p) = ½ pᵀ M⁻¹ p with a learned constant mass.

    M⁻¹ = L Lᵀ where L is lower-triangular with softplus-positive diagonal, so
    the inverse mass matrix is symmetric positive definite by construction.
    Compared to a free MLP this enforces: convexity of T in p, T(0) = 0 and
    ∇T(0) = 0 (a state at rest stays at rest), and T(p) = T(−p) (time-reversal
    symmetry of the undamped flow).  Initialised to M⁻¹ = I, i.e. T = ½‖p‖².

    Output is (B, 1) to match the MLP kinetic head interface.
    """

    def __init__(self, q_dim: int):
        super().__init__()
        self.mass_chol = nn.Parameter(torch.zeros(q_dim, q_dim))
        with torch.no_grad():
            # softplus(x) = 1 ⇔ x = log(e − 1): start at M⁻¹ = I
            self.mass_chol.diagonal().fill_(math.log(math.e - 1))

    def _L(self) -> torch.Tensor:
        return self.mass_chol.tril(-1) + torch.diag(F.softplus(self.mass_chol.diagonal()))

    def M_inv(self) -> torch.Tensor:
        """Inverse mass matrix M⁻¹ = L Lᵀ (symmetric positive definite)."""
        L = self._L()
        return L @ L.T

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        Lp = p @ self._L()  # rows are (Lᵀp)ᵀ, so ‖Lᵀp‖² = pᵀ L Lᵀ p
        return 0.5 * Lp.pow(2).sum(dim=-1, keepdim=True)


def _periodic_or_none(periodic) -> tuple[bool, ...] | None:
    """Normalise a periodic-coordinate mask: None when no coordinate is periodic."""
    if periodic is None:
        return None
    periodic = tuple(bool(c) for c in periodic)
    return periodic if any(periodic) else None


class PeriodicEmbed(nn.Module):
    """(..., n) -> (..., n_flat + 2·n_periodic): flat coordinates pass through,
    each periodic one becomes (cos x, sin x).

    The first layer of any learned net that reads an angle, so the net is
    2π-periodic in it by construction: with unwrapped angles a spinning
    trajectory reaches q = 50 rad, where a plain MLP has never seen data and
    nothing ties V(q) to V(q + 2π). Parameter-free, so autograd through it
    gives ∂/∂q directly and leapfrog needs no change.
    """

    def __init__(self, periodic: tuple[bool, ...]):
        super().__init__()
        self.register_buffer("_flat", torch.tensor([not c for c in periodic]), persistent=False)
        self.register_buffer("_circ", torch.tensor(list(periodic)), persistent=False)
        self.out_dim = (len(periodic) - sum(periodic)) + 2 * sum(periodic)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x[..., self._circ]
        return torch.cat([x[..., self._flat], torch.cos(a), torch.sin(a)], dim=-1)


class MLPHamiltonianNet(nn.Module):
    """H(q, p) implemented as an MLP.

    Separable mode: H = T(p) + V(q), matching the physical structure where
    kinetic energy depends only on momentum and potential only on position.
    This true separability is what makes an explicit symplectic (leapfrog)
    step possible: ∂H/∂p depends only on p and ∂H/∂q only on q.

    Args:
        latent_dim:  total phase-space dimension (q_dim = p_dim = latent_dim // 2)
        separable:   if True, use T + V decomposition
        quadratic_t: if True (requires separable), T is a PSD quadratic form
                     (QuadraticKinetic) instead of a free MLP
        periodic_q:  optional per-q-coordinate mask; periodic coordinates enter
                     the potential (or joint) net as (cos q, sin q)
    """

    def __init__(
        self,
        latent_dim: int,
        separable: bool = True,
        quadratic_t: bool = False,
        periodic_q: tuple[bool, ...] | None = None,
    ):
        super().__init__()
        if quadratic_t and not separable:
            raise ValueError(
                "quadratic_t requires a separable Hamiltonian H = T(p) + V(q); "
                "pass separable=True or quadratic_t=False."
            )
        self.separable = separable
        q_dim = latent_dim // 2
        periodic_q = _periodic_or_none(periodic_q)
        if periodic_q is not None and len(periodic_q) != q_dim:
            raise ValueError(f"periodic_q has {len(periodic_q)} entries for q_dim={q_dim}")
        # Joint (non-separable) net only: embeds q before concatenating p.
        self.q_embed = PeriodicEmbed(periodic_q) if periodic_q is not None and not separable else None
        q_in = PeriodicEmbed(periodic_q).out_dim if periodic_q is not None else q_dim

        if separable:
            self.kinetic = QuadraticKinetic(q_dim) if quadratic_t else nn.Sequential(
                nn.Linear(q_dim, 256),
                nn.Softplus(),
                nn.Linear(256, 256),
                nn.Softplus(),
                nn.Linear(256, 1),
            )
            embed = [PeriodicEmbed(periodic_q)] if periodic_q is not None else []
            self.potential = nn.Sequential(
                *embed,
                nn.Linear(q_in, 256),
                nn.Softplus(),
                nn.Linear(256, 256),
                nn.Softplus(),
                nn.Linear(256, 1),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(q_in + (latent_dim - q_dim), 256),
                nn.Softplus(),
                nn.Linear(256, 256),
                nn.Softplus(),
                nn.Linear(256, 1),
            )

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        if self.separable:
            T = self.kinetic(p).squeeze(-1)
            V = self.potential(q).squeeze(-1)
            return T + V
        if self.q_embed is not None:
            q = self.q_embed(q)
        return self.net(torch.cat([q, p], dim=-1)).squeeze(-1)


class CanonicalHamiltonian(nn.Module):
    """H(q, p) = T(p) + V(q) fixed to the true pendulum's closed-form Hamiltonian.

    Parameterless — a drop-in replacement for ``MLPHamiltonianNet`` wherever a
    1-DOF (q, p) pair is meant to represent physical (θ, θ̇) exactly, matching
    ``data.pendulum.H_true``/``analytic_pendulum_step``. Exposes ``kinetic``/
    ``potential`` like ``MLPHamiltonianNet``'s separable branch so the leapfrog
    path's ``_grad_V``/``_grad_T``/``_dissipation_substep`` (which call those
    directly) work unmodified.
    """

    def kinetic(self, p: torch.Tensor) -> torch.Tensor:
        return 0.5 * p**2

    def potential(self, q: torch.Tensor, g: float = _G) -> torch.Tensor:
        return 1.5 * g * (1.0 + torch.cos(q))

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return (self.kinetic(p) + self.potential(q)).squeeze(-1)


class CanonicalDissipation(nn.Module):
    """R_pp(z) fixed to the true pendulum's linear damping + quadratic drag.

    Parameterless. Matches the ``get_L``/``get_R_pp`` shape contract: given
    p of shape (..., 1), returns R_pp of shape (..., 1, 1).
    """

    def __init__(self, damping: float, drag: float):
        super().__init__()
        self.damping = damping
        self.drag = drag

    def R_pp(self, p: torch.Tensor) -> torch.Tensor:
        return R_pp_true(p, self.damping, self.drag).unsqueeze(-1)


class CanonicalHamiltonianPointMass(nn.Module):
    """H(q, p) = T(p) + V(q) fixed to the true point mass's closed-form Hamiltonian.

    Parameterless — the point-mass analog of ``CanonicalHamiltonian``, for a
    2-DOF (q, p) = ((x, y), (vx, vy)) block, matching
    ``data.point_mass.H_true``/``analytic_point_mass_step``. ``kinetic``/
    ``potential`` sum over the 2 physical dims with ``keepdim=True`` so
    ``forward``'s final ``squeeze(-1)`` collapses to one scalar per sample
    exactly as ``CanonicalHamiltonian`` does for its 1-DOF block, and so
    ``BlockHamiltonian`` (which calls ``potential``/``kinetic`` directly,
    without going through ``forward``) sees the same (..., 1) contract as its
    other blocks.
    """

    def kinetic(self, p: torch.Tensor) -> torch.Tensor:
        return 0.5 * (p**2).sum(dim=-1, keepdim=True)

    def potential(self, q: torch.Tensor, k: float = _PM_K_WALL, L: float = _PM_L_WALL) -> torch.Tensor:
        beyond = (q.abs() - L).clamp_min(0.0)
        return (0.25 * k * beyond**4).sum(dim=-1, keepdim=True)

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return (self.kinetic(p) + self.potential(q)).squeeze(-1)


class CanonicalDissipationPointMass(nn.Module):
    """R_pp(z) fixed to the true point mass's linear damping + quadratic drag.

    Parameterless. Point-mass analog of ``CanonicalDissipation``: given p of
    shape (..., 2), returns R_pp of shape (..., 2, 2) — already the right
    shape from ``data.point_mass.R_pp_true`` (diagonal, decoupled per axis),
    unlike the 1-DOF pendulum version which needs an extra ``unsqueeze(-1)``.
    """

    def __init__(self, damping: float, drag: float):
        super().__init__()
        self.damping = damping
        self.drag = drag

    def R_pp(self, p: torch.Tensor) -> torch.Tensor:
        return _pm_R_pp_true(p, self.damping, self.drag)


class BlockHamiltonian(nn.Module):
    """H(q, p) = H_phys(q[..., :n_phys], p[..., :n_phys]) + H_nuisance(q[..., n_phys:], p[..., n_phys:]).

    Lets a physical sub-block of phase space be pinned to a canonical
    Hamiltonian (or kept separately learned) while the remaining "nuisance"
    dimensions — padding for a wider latent space than the true system's
    DOF — keep their own always-learned Hamiltonian. Both blocks are
    individually T(p) + V(q)-separable, so their sum is too: leapfrog and the
    RK4/dynamics code, which only ever call ``hamiltonian(q, p).sum()`` then
    autograd, need no changes. Both blocks must be separable (T(p) + V(q)).
    """

    def __init__(self, phys: nn.Module, nuisance: nn.Module | None, n_phys: int):
        super().__init__()
        self.phys = phys
        self.nuisance = nuisance
        self.n_phys = n_phys

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        H = self.phys(q[..., : self.n_phys], p[..., : self.n_phys])
        if self.nuisance is not None:
            H = H + self.nuisance(q[..., self.n_phys :], p[..., self.n_phys :])
        return H

    def kinetic(self, p: torch.Tensor) -> torch.Tensor:
        T = self.phys.kinetic(p[..., : self.n_phys])
        if self.nuisance is not None:
            T = T + self.nuisance.kinetic(p[..., self.n_phys :])
        return T

    def potential(self, q: torch.Tensor) -> torch.Tensor:
        V = self.phys.potential(q[..., : self.n_phys])
        if self.nuisance is not None:
            V = V + self.nuisance.potential(q[..., self.n_phys :])
        return V


# ---------------------------------------------------------------------------
# Decoders: flat latent vector → image
# ---------------------------------------------------------------------------


def _leaky_hard_sigmoid(x: torch.Tensor, outer_slope: float = 0.01) -> torch.Tensor:
    """Hard sigmoid in [-3, 3] (slope=1/6) with a leaky tail outside.

    Exactly matches nn.Hardsigmoid in the inner region:
        f(x) = x/6 + 0.5   for x ∈ [-3, 3]

    Outside, lines connect continuously at (-3, 0) and (3, 1) with slope
    `outer_slope`, so gradients never vanish completely.
    """
    inner = x / 6.0 + 0.5
    lo = outer_slope * (x + 3.0)           # passes through (-3, 0)
    hi = outer_slope * (x - 3.0) + 1.0    # passes through (3, 1)
    return torch.where(x < -3.0, lo, torch.where(x > 3.0, hi, inner))


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = F.leaky_relu(self.conv1(x), negative_slope=0.2)
        x = F.leaky_relu(self.conv2(x), negative_slope=0.2)
        return x


class FlexDecoder(nn.Module):
    """Decoder: (B, q_dim) → (B, img_ch, img_size, img_size).

    A linear layer expands the flat q vector to pos_ch * 4 * 4, which is
    reshaped to (B, pos_ch, 4, 4) as the spatial seed for progressive upsampling.

    img_size must equal 4 * 2^k for some k ≥ 1 (e.g. 8, 16, 32, 64, 128).
    """

    def __init__(
        self,
        q_dim: int = 16,
        pos_ch: int = 16,
        img_ch: int = 3,
        img_size: int = 64,
    ):
        super().__init__()
        self.pos_ch = pos_ch
        n_blocks = int(math.log2(img_size // 4))
        assert 4 * (2**n_blocks) == img_size, f"img_size must be 4·2^k, got {img_size}"

        self.expand = nn.Linear(q_dim, pos_ch * 4 * 4)
        blocks = [_DecoderBlock(pos_ch)]
        for _ in range(n_blocks - 1):
            blocks.append(_DecoderBlock(64))
        self.blocks = nn.ModuleList(blocks)
        self.out_conv = nn.Conv2d(64, img_ch, 1)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        B = q.shape[0]
        x = self.expand(q).reshape(B, self.pos_ch, 4, 4)
        for block in self.blocks:
            x = block(x)
        return _leaky_hard_sigmoid(self.out_conv(x))


class NextFrameDecoder(nn.Module):
    """Predicts frame_{t+1} from (h_t, a_t).

    Projects the concatenated latent + action to a spatial seed, then
    progressively upsamples to the full image resolution — same architecture
    as FlexDecoder but conditioned on the action taken.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        control_dim: int = 1,
        pos_ch: int = 16,
        img_ch: int = 3,
        img_size: int = 64,
    ):
        super().__init__()
        self.pos_ch = pos_ch
        n_blocks = int(math.log2(img_size // 4))
        assert 4 * (2**n_blocks) == img_size, f"img_size must be 4·2^k, got {img_size}"

        in_dim = latent_dim + control_dim
        self.expand = nn.Linear(in_dim, pos_ch * 4 * 4)
        blocks = [_DecoderBlock(pos_ch)]
        for _ in range(n_blocks - 1):
            blocks.append(_DecoderBlock(64))
        self.blocks = nn.ModuleList(blocks)
        self.out_conv = nn.Conv2d(64, img_ch, 1)

    def forward(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, latent_dim)
            a: (B, control_dim) or (B,) — action at time t
        """
        if a.dim() == 1:
            a = a.unsqueeze(-1)
        x = self.expand(torch.cat([h, a], dim=-1)).reshape(h.shape[0], self.pos_ch, 4, 4)
        for block in self.blocks:
            x = block(x)
        return _leaky_hard_sigmoid(self.out_conv(x))


class NextFrameCritic(nn.Module):
    """InfoNCE critic: scores whether a candidate frame is the true frame_{t+1}.

    A pixel-MSE next-frame decoder gets almost no gradient on the momentum
    half of h, since adjacent frames differ very little. This critic instead
    asks "which of these frames follows (h_t, a_t)?" with hard negatives
    drawn from the same trajectory, which can only be answered by using the
    velocity information in h.

    Candidates for the anchor at time t are frames t+k for a fixed offset
    list ``ks``; ``ks[0]`` must be +1 (the positive). Offset -1 is the
    momentum-flipped negative: for undamped dynamics, frame t-1 is where the
    system would be one step on if p were reversed. With damping it is
    still a hard negative (same position neighbourhood, opposite direction).
    Candidates that fall outside the window are masked out.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        control_dim: int = 1,
        img_ch: int = 3,
        img_size: int = 64,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        init_temp: float = 0.1,
    ):
        super().__init__()
        self.proj_h = nn.Sequential(
            nn.Linear(latent_dim + control_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.frame_cnn = FlexFrameCNN(img_ch=img_ch, feat_dim=hidden_dim, img_size=img_size)
        self.proj_f = nn.Linear(hidden_dim, embed_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp)))

    def embed_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, T1, C, H, W) -> (B, T1, E), L2-normalised."""
        B, T1 = frames.shape[:2]
        f = self.proj_f(self.frame_cnn(frames.reshape(B * T1, *frames.shape[2:])))
        return F.normalize(f.reshape(B, T1, -1), dim=-1)

    def embed_anchor(self, h: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """(B, T, D), (B, T) or (B, T, A) -> (B, T, E), L2-normalised."""
        if a.dim() == 2:
            a = a.unsqueeze(-1)
        return F.normalize(self.proj_h(torch.cat([h, a], dim=-1)), dim=-1)

    def nce_loss(
        self,
        h: torch.Tensor,
        a: torch.Tensor,
        frames: torch.Tensor,
        offsets: tuple[int, ...] = (1, -1),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """InfoNCE over same-trajectory candidates.

        Args:
            h:       (B, T, D) latents for anchors t = 0..T-1
            a:       (B, T) or (B, T, A) actions at those anchors
            frames:  (B, T+1, C, H, W) the full window; frame t+1 is the positive
            offsets: candidate offsets k; offsets[0] must be +1

        Returns:
            (loss, top1_accuracy), both scalar tensors.
        """
        assert offsets[0] == 1, "offsets[0] is the positive and must be +1"
        B, T = h.shape[:2]
        anchor = self.embed_anchor(h, a)                       # (B, T, E)
        cand_all = self.embed_frames(frames)                   # (B, T+1, E)

        ks = torch.tensor(offsets, device=h.device)            # (K,)
        idx = torch.arange(T, device=h.device)[:, None] + ks[None]   # (T, K)
        valid = (idx >= 0) & (idx <= T)                        # (T, K)
        cand = cand_all[:, idx.clamp(0, T)]                    # (B, T, K, E)

        scale = self.log_scale.clamp(max=math.log(100.0)).exp()
        logits = scale * torch.einsum("bte,btke->btk", anchor, cand)
        logits = logits.masked_fill(~valid[None], float("-inf"))

        target = torch.zeros(B * T, dtype=torch.long, device=h.device)
        flat = logits.reshape(B * T, -1)
        loss = F.cross_entropy(flat, target)
        acc = (flat.argmax(dim=-1) == target).float().mean()
        return loss, acc.detach()


# ---------------------------------------------------------------------------
# TemporalAutoencoder — Phase 1: reconstruction-only model
# ---------------------------------------------------------------------------


class TemporalAutoencoder(nn.Module):
    """Phase 1 model: temporal encoder + normalizing flow + CNN decoders. No dynamics.

    The latent h_t produced by the encoder is what the Phase 2 dynamics model
    (HamiltonianFlowModel) consumes.  Decoding goes h_q = h[:, :q_dim] →
    f_psi(h_q) → frame — only the first half of h ever reaches the current-
    frame decoder, so it's structurally pressured to hold position-like
    information (a single frame can't reveal velocity). next_frame_decoder
    sees the full h_t, so h_p = h[:, q_dim:] gets its only training signal
    from predicting the next frame.

    Args:
        latent_dim:   flat latent dimension of h_t (decoder sees latent_dim // 2)
        feat_dim:     per-frame CNN embedding size and encoder hidden size
        pos_ch:       spatial channel depth for the decoders' 4×4 seed
        img_size:     spatial resolution of input/output frames
        img_ch:       image channels (3 for RGB)
        control_dim:  dimension of the action fed to next_frame_decoder
        num_layers:   number of stacked LSTM layers (lstm encoder only)
        encoder_type: "lstm" (causal LSTM over frame embeddings) or "framestack"
                      (memoryless two-consecutive-frame encoder)
        use_gate:     learn a per-dim L0 hard-concrete gate on the latent mean
                      (see HardConcreteGate), in place of/alongside L1 sparsity
    """

    def __init__(
        self,
        latent_dim: int = 32,
        feat_dim: int = 256,
        pos_ch: int = 8,
        img_size: int = 64,
        img_ch: int = 3,
        control_dim: int = 1,
        num_layers: int = 1,
        encoder_type: str = "lstm",
        use_gate: bool = False,
        contrastive: bool = False,
        contrastive_temp: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.config = {
            "latent_dim": latent_dim,
            "feat_dim": feat_dim,
            "pos_ch": pos_ch,
            "img_size": img_size,
            "img_ch": img_ch,
            "control_dim": control_dim,
            "num_layers": num_layers,
            "encoder_type": encoder_type,
            "use_gate": use_gate,
            "contrastive": contrastive,
            "contrastive_temp": contrastive_temp,
        }
        q_dim = latent_dim // 2

        if encoder_type == "lstm":
            self.encoder = FlexLSTMEncoder(
                img_ch=img_ch,
                feat_dim=feat_dim,
                latent_dim=latent_dim,
                img_size=img_size,
                num_layers=num_layers,
                use_gate=use_gate,
            )
        elif encoder_type == "framestack":
            self.encoder = FrameStackEncoder(
                img_ch=img_ch,
                feat_dim=feat_dim,
                latent_dim=latent_dim,
                img_size=img_size,
                use_gate=use_gate,
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type!r}")
        self.f_psi = NormalizingFlow(q_dim)
        self.decoder = FlexDecoder(
            q_dim=q_dim, pos_ch=pos_ch, img_ch=img_ch, img_size=img_size
        )
        self.next_frame_decoder = NextFrameDecoder(
            latent_dim=latent_dim, control_dim=control_dim,
            pos_ch=pos_ch, img_ch=img_ch, img_size=img_size,
        )
        # Optional InfoNCE critic giving h_p a sharper momentum signal than
        # next-frame pixel MSE (see NextFrameCritic). Phase 1 / joint only;
        # nothing downstream of the encoder uses it.
        self.next_frame_critic = (
            NextFrameCritic(
                latent_dim=latent_dim, control_dim=control_dim, img_ch=img_ch,
                img_size=img_size, init_temp=contrastive_temp,
            )
            if contrastive
            else None
        )

    @property
    def q_dim(self) -> int:
        return self.latent_dim // 2

    def decode_latent(self, h: torch.Tensor) -> torch.Tensor:
        """h (B, latent_dim) → frame (B, C, H, W) via f_psi(h_q) + decoder.

        Only the first half of h (h_q) ever reaches the decoder — a single
        frame can only tell you position, never velocity, so the current-
        frame path is structurally blind to the second half (h_p).
        """
        s = self.f_psi(h[:, :self.q_dim])
        return self.decoder(s)

    @torch.no_grad()
    def dream_frames(
        self,
        context_frames: torch.Tensor,
        actions: torch.Tensor,
        n_steps: int | None = None,
        max_context_len: int = 0,
    ) -> torch.Tensor:
        """Dynamics-free rollout: iteratively predict frame_{t+1} from (h_t, a_t).

        No Hamiltonian/dynamics model involved — h_t comes from re-encoding
        the frame buffer through this autoencoder's own encoder, and
        frame_{t+1} = next_frame_decoder(h_t, a_t), the same
        action-conditioned one-step predictor trained alongside
        reconstruction in ``_train_epoch_phase1``. This is the baseline
        counterpart to ``WorldModel.dream``'s Hamiltonian rollout.

        Args:
            context_frames:  (n_context, C, H, W) real frames seeding the buffer.
            actions:         (T,) actions; action at rollout step k is
                              actions[n_context - 1 + k], matching WorldModel.dream.
            n_steps:         rollout length; clipped to the available actions
                              (None = as far as the actions allow).
            max_context_len: if > 0, re-encode only the most recent
                              max_context_len frames of the buffer each step
                              (sliding window) instead of the whole growing
                              buffer.

        Returns:
            (n, C, H, W) dreamed frames on CPU; n may be 0 if no actions remain.
        """
        device = next(self.parameters()).device
        n_context = context_frames.shape[0]
        buffer = [f.to(device) for f in context_frames]

        max_steps = len(actions) - (n_context - 1)
        n = max_steps if n_steps is None else min(n_steps, max_steps)

        dreamed = []
        for k in range(max(n, 0)):
            window = buffer if max_context_len <= 0 else buffer[-max_context_len:]
            ctx = torch.stack(window).unsqueeze(0)  # (1, L, C, H, W)
            mu_all, _ = self.encoder.forward_all(ctx)
            h = mu_all[:, -1]  # (1, latent_dim)
            u = actions[n_context - 1 + k].view(1, 1).to(device=device, dtype=torch.float32)
            frame_pred = self.next_frame_decoder(h, u)  # (1, C, H, W)
            buffer.append(frame_pred.squeeze(0))
            dreamed.append(frame_pred.squeeze(0).cpu())

        if not dreamed:
            C, H, W = context_frames.shape[1:]
            return torch.empty(0, C, H, W)
        return torch.stack(dreamed)


# ---------------------------------------------------------------------------
# HamiltonianFlowModel — Phase 2: dynamics-only model
# ---------------------------------------------------------------------------


N_PHYS = 1  # the true pendulum's DOF — size of the "physical" q/p sub-block

# Registry of "canonical" physics a HamiltonianFlowModel's physical block can
# be pinned to, selected by the ``physics`` ctor arg (a plain string, so it
# round-trips through the checkpoint config with no pickled callables). Each
# entry supplies the physical DOF count, the parameterless canonical H/R
# modules, and the true control gain — add an entry here for a new
# environment rather than duplicating HamiltonianFlowModel.
_PHYSICS_REGISTRY: dict[str, dict] = {
    "pendulum": {
        "n_phys": N_PHYS,
        "hamiltonian_cls": CanonicalHamiltonian,
        "dissipation_cls": CanonicalDissipation,
        "b_true": B_TRUE,
    },
    "point_mass": {
        "n_phys": 2,
        "hamiltonian_cls": CanonicalHamiltonianPointMass,
        "dissipation_cls": CanonicalDissipationPointMass,
        "b_true": _PM_B_TRUE,
    },
}


def _block_diag_pp(a: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """Assemble a block-diagonal momentum matrix from two (possibly batched) blocks.

    a: (n, n) or (B, n, n). b: (m, m) or (B, m, m), or None (returns a as-is).
    A non-batched block is broadcast across the other's batch size.
    """
    if b is None:
        return a
    batched = a.dim() == 3 or b.dim() == 3
    if not batched:
        n, m = a.shape[-1], b.shape[-1]
        out = a.new_zeros(n + m, n + m)
        out[:n, :n] = a
        out[n:, n:] = b
        return out
    B = a.shape[0] if a.dim() == 3 else b.shape[0]
    a = a if a.dim() == 3 else a.unsqueeze(0).expand(B, *a.shape)
    b = b if b.dim() == 3 else b.unsqueeze(0).expand(B, *b.shape)
    n, m = a.shape[-1], b.shape[-1]
    out = a.new_zeros(B, n + m, n + m)
    out[:, :n, :n] = a
    out[:, n:, n:] = b
    return out


class LearnedDissipationBlock(nn.Module):
    """Learned PSD momentum-block dissipation R_pp = L Lᵀ for a sub-block of size block_dim.

    Constant Cholesky factor L, or (if state_dep) a small MLP mapping the
    *full* phase-space point z (dim full_dim) to L(z)'s lower-triangular
    entries — zero-initialised so training starts from the constant baseline
    (see the original state-dependent-R design note this replaces).

    periodic_q (state_dep only): per-q-coordinate mask over the first
    full_dim // 2 entries of z; periodic ones enter the MLP as (cos q, sin q).
    """

    def __init__(
        self,
        block_dim: int,
        full_dim: int,
        state_dep: bool,
        periodic_q: tuple[bool, ...] | None = None,
    ):
        super().__init__()
        self.block_dim = block_dim
        self.full_dim = full_dim
        self.state_dep = state_dep
        if state_dep:
            n_tril = block_dim * (block_dim + 1) // 2
            periodic_q = _periodic_or_none(periodic_q)
            embed = []
            if periodic_q is not None:
                if len(periodic_q) != full_dim // 2:
                    raise ValueError(f"periodic_q has {len(periodic_q)} entries for q_dim={full_dim // 2}")
                embed = [PeriodicEmbed(periodic_q + (False,) * (full_dim - len(periodic_q)))]
            self.r_net = nn.Sequential(
                *embed,
                nn.Linear(embed[0].out_dim if embed else full_dim, 64),
                nn.Tanh(),
                nn.Linear(64, n_tril),
            )
            nn.init.zeros_(self.r_net[-1].weight)
            nn.init.zeros_(self.r_net[-1].bias)
            self.register_buffer(
                "_tril_idx", torch.tril_indices(block_dim, block_dim), persistent=False
            )
        else:
            self.L_param = nn.Parameter(torch.zeros(block_dim, block_dim))
            nn.init.normal_(self.L_param, std=1e-2)

    def L(self, z: torch.Tensor | None = None) -> torch.Tensor:
        if not self.state_dep:
            L_lower = self.L_param.tril(-1)
            diag_pos = F.softplus(self.L_param.diagonal())
            return L_lower + torch.diag(diag_pos)
        squeeze = z is None
        if z is None:
            z = self.r_net[-1].weight.new_zeros(1, self.full_dim)
        entries = self.r_net(z)  # (B, block_dim*(block_dim+1)//2)
        L = entries.new_zeros(z.shape[0], self.block_dim, self.block_dim)
        L[:, self._tril_idx[0], self._tril_idx[1]] = entries
        diag_pos = F.softplus(L.diagonal(dim1=-2, dim2=-1))
        L = L.tril(-1) + torch.diag_embed(diag_pos)
        return L.squeeze(0) if squeeze else L

    def R_pp(self, z: torch.Tensor | None = None) -> torch.Tensor:
        L = self.L(z)
        return L @ L.transpose(-2, -1)


class PositionDependentMassHamiltonian(nn.Module):
    """H(q, p) = ½ pᵀ M⁻¹(q) p + V(q) with a learned configuration-dependent mass
    (Duong et al., "Port-Hamiltonian Neural ODE Networks on Lie Groups", eq. 40).

    M⁻¹(q) = L(q) L(q)ᵀ + εI with L(q) = L0 + ΔL(q): L0 a constant lower-
    triangular factor with softplus-positive diagonal (as QuadraticKinetic), ΔL
    a small MLP of q filling the lower triangle, last layer zero-initialised —
    so training starts from the constant-mass model M⁻¹ = (1 + ε) I. The εI
    term keeps M⁻¹ positive definite even where L(q) degenerates.

    Not separable (T depends on q), so it needs a non-splitting integrator (RK4).
    Needed whenever the position chart is curvilinear: Euler angles (drone
    attitude), or a stage-1 chart that is a nonlinear warp of the true one.
    periodic_q: angles enter both nets as (cos q, sin q).
    """

    separable = False

    def __init__(self, q_dim: int, periodic_q: tuple[bool, ...] | None = None, eps: float = 1e-3,
                 hidden: int = 64):
        super().__init__()
        self.q_dim, self.eps = q_dim, eps
        periodic_q = _periodic_or_none(periodic_q)
        if periodic_q is not None and len(periodic_q) != q_dim:
            raise ValueError(f"periodic_q has {len(periodic_q)} entries for q_dim={q_dim}")
        q_in = PeriodicEmbed(periodic_q).out_dim if periodic_q is not None else q_dim

        def embed():
            return [PeriodicEmbed(periodic_q)] if periodic_q is not None else []

        self.mass_chol = nn.Parameter(torch.zeros(q_dim, q_dim))
        with torch.no_grad():
            self.mass_chol.diagonal().fill_(math.log(math.e - 1))  # softplus = 1: start at M⁻¹ ≈ I
        n_tril = q_dim * (q_dim + 1) // 2
        self.l_net = nn.Sequential(*embed(), nn.Linear(q_in, hidden), nn.Tanh(), nn.Linear(hidden, n_tril))
        nn.init.zeros_(self.l_net[-1].weight)
        nn.init.zeros_(self.l_net[-1].bias)
        self.register_buffer("_tril_idx", torch.tril_indices(q_dim, q_dim), persistent=False)
        self.potential = nn.Sequential(
            *embed(),
            nn.Linear(q_in, 256),
            nn.Softplus(),
            nn.Linear(256, 256),
            nn.Softplus(),
            nn.Linear(256, 1),
        )

    def L(self, q: torch.Tensor) -> torch.Tensor:
        """(B, q_dim) -> (B, q_dim, q_dim) lower-triangular factor L(q)."""
        L0 = self.mass_chol.tril(-1) + torch.diag(F.softplus(self.mass_chol.diagonal()))
        dL = q.new_zeros(*q.shape[:-1], self.q_dim, self.q_dim)
        dL[..., self._tril_idx[0], self._tril_idx[1]] = self.l_net(q)
        return L0 + dL

    def M_inv(self, q: torch.Tensor) -> torch.Tensor:
        """Inverse mass M⁻¹(q) = L Lᵀ + εI, (B, q_dim, q_dim), symmetric positive definite."""
        L = self.L(q)
        return L @ L.transpose(-1, -2) + self.eps * torch.eye(self.q_dim, device=q.device, dtype=q.dtype)

    def kinetic(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        Ltp = (self.L(q).transpose(-1, -2) @ p.unsqueeze(-1)).squeeze(-1)  # pᵀ L Lᵀ p = ‖Lᵀp‖²
        return 0.5 * (Ltp.pow(2).sum(-1) + self.eps * p.pow(2).sum(-1))

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.kinetic(q, p) + self.potential(q).squeeze(-1)


class StateDependentInput(nn.Module):
    """Learned configuration-dependent input matrix B(q) = B0 + N(q), (B, q_dim, control_dim).

    B0 is a learned constant; N is a small MLP with a zero-initialised last
    layer, so training starts from the constant-B model. B depends on q only
    (not p), like a physical input matrix (thrust along the body axis), which
    keeps the leapfrog step's kicks exactly invertible. periodic_q: angles
    enter N as (cos q, sin q).
    """

    def __init__(self, q_dim: int, control_dim: int, periodic_q: tuple[bool, ...] | None = None, hidden: int = 64):
        super().__init__()
        self.q_dim, self.control_dim = q_dim, control_dim
        self.B0 = nn.Parameter(torch.zeros(q_dim, control_dim))
        nn.init.normal_(self.B0, std=1e-2)
        periodic_q = _periodic_or_none(periodic_q)
        embed = [PeriodicEmbed(periodic_q)] if periodic_q is not None else []
        self.net = nn.Sequential(
            *embed,
            nn.Linear(embed[0].out_dim if embed else q_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, q_dim * control_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        return self.B0 + self.net(q).reshape(*q.shape[:-1], self.q_dim, self.control_dim)


class HamiltonianFlowModel(nn.Module):
    """Phase 2 model: learns Φ mapping precomputed h_t → (q, p) for Hamiltonian dynamics.

    Completely separate from Phase 1 (TemporalAutoencoder). Takes precomputed
    LSTM encoder outputs h_t as input — no encoder or decoder.

    The controlled ODE integrated with RK4: dz/dt = (J − R(z)) ∇H(z) + B u

    Args:
        latent_dim:  dimension of h_t (= TemporalAutoencoder.latent_dim)
        control_dim: dimension of control input u
        separable:   if True, use T + V Hamiltonian decomposition
        h_source:    "learned" (MLP) or "canonical" (fixed to the true
                     pendulum's closed-form H)
        r_source:    "learned", "fixed_damping" (constant damping·I, no
                     learned params), or "canonical" (fixed to the true
                     pendulum's linear damping + quadratic drag)
        b_source:    "learned", "fixed_ones", or "canonical" (fixed B = 3,
                     matching the env's true control gain)
        dt:          integration step size
        damping:     dissipation coefficient used by r_source="fixed_damping"
                     and (together with drag) by r_source="canonical"
        drag:        quadratic-drag coefficient used by r_source="canonical"
                     (matches data.pendulum's true dissipation)
        quadratic_t: if True (requires separable), kinetic energy is a PSD
                     quadratic form T(p) = ½ pᵀM⁻¹p with learned constant mass
        physics:     which environment's true physics "canonical" h/r/b_source
                     are pinned to — "pendulum" (default, 1-DOF) or
                     "point_mass" (2-DOF) — see ``_PHYSICS_REGISTRY``. Ignored
                     when h_source == r_source == b_source == "learned".
        state_dep_r: if True, learned R blocks use a state-dependent
                     R_pp(z) = L(z) L(z)ᵀ (small MLP) instead of a constant
                     matrix — needed for a *learned* R to express something
                     like the env's quadratic drag ṗ ∝ −p|p|. Canonical R is
                     always state-dependent regardless of this flag.
        active_phase_dims: ablation — if set to K, only the first K of the
                     q_dim canonical pairs (q_1..K, p_1..K) are ever fed as
                     input to H/R; the rest are masked to zero before every
                     hamiltonian/kinetic/potential/R_pp call, which by itself
                     already zeroes ∂H/∂z there (H has no dependence left on a
                     masked coordinate). controlled_step/reverse_step also
                     hard-freeze those dims to their pre-step value, as a
                     backstop against a learned, state-dependent R or B
                     leaking a nonzero rate into them some other way. None
                     (default) disables the ablation — every dim stays active.
        periodic_q:  optional per-q-coordinate mask of angles. Learned nets
                     that read q (the potential/joint H net and a state-
                     dependent learned R) see each angle as (cos q, sin q), so
                     they are 2π-periodic in it and q itself can stay
                     unwrapped. Canonical modules are unaffected. None or
                     all-False builds exactly the non-periodic model.
        state_dep_b: if True (all-learned sources only), the input matrix is
                     configuration-dependent, B(q) = B0 + MLP(q) (see
                     StateDependentInput) — e.g. thrust along a body axis
                     whose direction depends on the attitude. get_B() then
                     returns the constant part B0; get_B(q) the full B(q).
        state_dep_mass: if True (all-learned sources, rk4 only), H = ½ pᵀM⁻¹(q)p
                     + V(q) with a learned configuration-dependent mass (see
                     PositionDependentMassHamiltonian). The model's external
                     state is then (q, q̇), velocity, as the two-stage data is:
                     controlled_step / reverse_step convert to the canonical
                     momentum p = M(q) q̇ (Legendre transform), integrate, and
                     convert back with q̇ = M⁻¹(q) p; state_energy(q, q̇)
                     evaluates H at the corresponding momentum.

    Any h/r/b_source other than "learned" only ever applies to a designated
    "physical" sub-block of the (q, p) phase space, sized and pinned to a
    concrete environment's true physics by the ``physics`` arg (see
    ``_PHYSICS_REGISTRY`` — "pendulum", 1-DOF, or "point_mass", 2-DOF), but
    latent_dim may be much wider to give Phase 1 room for a richer embedding.
    The remaining "nuisance" dimensions keep
    their own learned H/R/B, block-separate from the physical pair (see
    BlockHamiltonian) — EXCEPT that whichever of h/r/b_source == "canonical"
    has its nuisance block dropped too (H: omitted from the sum; R, B: fixed
    at zero, not learned). Without this, a wide nuisance block gives the
    optimizer a free, unconstrained MLP to route real dynamics through
    instead of the pinned physical block, silently defeating the point of
    "canonical" — it would report a fit while the physical sub-block goes
    unused. "fixed_damping"/"fixed_ones" (r/b only) do NOT drop their
    nuisance block, since they're not asserting the true physics, only a
    fixed structural form for the physical block. When h_source ==
    r_source == b_source == "learned" (the default), this reduces exactly
    to a single monolithic learned H/R/B over the whole space, as before.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        control_dim: int = 1,
        separable: bool = True,
        h_source: str = "learned",
        r_source: str = "learned",
        b_source: str = "learned",
        dt: float = 0.1,
        damping: float = 0.0,
        drag: float = _DRAG_COEFF,
        integrator: str = "rk4",
        quadratic_t: bool = False,
        state_dep_r: bool = False,
        physics: str = "pendulum",
        active_phase_dims: int | None = None,
        phi_source: str = "learned",
        periodic_q: tuple[bool, ...] | list[bool] | None = None,
        state_dep_b: bool = False,
        state_dep_mass: bool = False,
    ):
        super().__init__()
        if physics not in _PHYSICS_REGISTRY:
            raise ValueError(f"physics must be one of {list(_PHYSICS_REGISTRY)}, got {physics!r}")
        if integrator not in ("rk4", "leapfrog"):
            raise ValueError(f"integrator must be 'rk4' or 'leapfrog', got {integrator!r}")
        if integrator == "leapfrog" and not separable:
            raise ValueError(
                "leapfrog requires a separable Hamiltonian H = T(p) + V(q); "
                "pass separable=True or use integrator='rk4'."
            )
        for name, value, choices in (
            ("h_source", h_source, ("learned", "canonical")),
            ("r_source", r_source, ("learned", "fixed_damping", "canonical")),
            ("b_source", b_source, ("learned", "fixed_ones", "canonical")),
            ("phi_source", phi_source, ("learned", "identity")),
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {value!r}")
        block_mode = not (h_source == r_source == b_source == "learned")
        if block_mode and not separable:
            raise ValueError(
                "h/r/b_source != 'learned' requires separable=True "
                "(canonical physics is T(p) + V(q)-separable)"
            )
        self.latent_dim = latent_dim
        self.dt = dt
        self.h_source = h_source
        self.r_source = r_source
        self.b_source = b_source
        self.separable = separable
        self.integrator = integrator
        self._learned_state_dep_r = state_dep_r
        self.block_mode = block_mode
        if state_dep_b and block_mode:
            raise ValueError("state_dep_b requires h_source == r_source == b_source == 'learned'")
        self._state_dep_b = state_dep_b
        if state_dep_mass and block_mode:
            raise ValueError("state_dep_mass requires h_source == r_source == b_source == 'learned'")
        if state_dep_mass and integrator == "leapfrog":
            raise ValueError("state_dep_mass makes H non-separable; use integrator='rk4'")
        self.state_dep_mass = state_dep_mass
        self.physics = physics
        self.phi_source = phi_source
        _phys_cfg = _PHYSICS_REGISTRY[physics]
        self.config = {
            "latent_dim": latent_dim,
            "control_dim": control_dim,
            "separable": separable,
            "h_source": h_source,
            "r_source": r_source,
            "b_source": b_source,
            "dt": dt,
            "damping": damping,
            "drag": drag,
            "integrator": integrator,
            "quadratic_t": quadratic_t,
            "state_dep_r": state_dep_r,
            "physics": physics,
            "active_phase_dims": active_phase_dims,
            "phi_source": phi_source,
            "periodic_q": None if periodic_q is None else [bool(c) for c in periodic_q],
            "state_dep_b": state_dep_b,
            "state_dep_mass": state_dep_mass,
        }
        q_dim = latent_dim // 2
        periodic_q = _periodic_or_none(periodic_q)
        if periodic_q is not None and len(periodic_q) != q_dim:
            raise ValueError(f"periodic_q has {len(periodic_q)} entries for q_dim={q_dim}")
        self.periodic_q = periodic_q
        p_dim = latent_dim - q_dim
        self.q_dim = q_dim
        self.n_phys = min(_phys_cfg["n_phys"], q_dim) if block_mode else q_dim
        n_nuis = q_dim - self.n_phys
        self._n_nuis = n_nuis

        self.active_phase_dims = active_phase_dims
        if active_phase_dims is not None:
            if active_phase_dims <= 0 or active_phase_dims > min(q_dim, p_dim):
                raise ValueError(
                    f"active_phase_dims must be in [1, min(q_dim, p_dim)] = "
                    f"[1, {min(q_dim, p_dim)}], got {active_phase_dims}"
                )
            active_mask_q = torch.zeros(q_dim)
            active_mask_q[:active_phase_dims] = 1.0
            active_mask_p = torch.zeros(p_dim)
            active_mask_p[:active_phase_dims] = 1.0
            self.register_buffer("_active_mask_q", active_mask_q)
            self.register_buffer("_active_mask_p", active_mask_p)

        # Independent flows over h_q = h[:, :q_dim] and h_p = h[:, q_dim:] —
        # block-diagonal by construction, so q can only ever come from h_q and
        # p only from h_p (matching the same split Phase 1's f_psi enforces).
        # phi_source="identity" swaps in a parameter-free no-op (see
        # IdentityFlow) — q, p become h itself, so the encoder alone has to
        # organize h into phase space, with no learned phi to absorb the
        # dynamics loss's gradient into its own weights instead.
        _flow_cls = NormalizingFlow if phi_source == "learned" else IdentityFlow
        self.phi_q = _flow_cls(q_dim)
        self.phi_p = _flow_cls(p_dim)

        # ── H ──
        if state_dep_mass:
            self.hamiltonian = PositionDependentMassHamiltonian(q_dim, periodic_q)
        elif not block_mode:
            self.hamiltonian = MLPHamiltonianNet(
                latent_dim, separable=separable, quadratic_t=quadratic_t, periodic_q=periodic_q
            )
        else:
            phys_h = (
                _phys_cfg["hamiltonian_cls"]()
                if h_source == "canonical"
                else MLPHamiltonianNet(
                    2 * self.n_phys, separable=True, quadratic_t=quadratic_t,
                    periodic_q=periodic_q and periodic_q[: self.n_phys],
                )
            )
            nuis_h = (
                MLPHamiltonianNet(
                    2 * n_nuis, separable=True, quadratic_t=quadratic_t,
                    periodic_q=periodic_q and periodic_q[self.n_phys :],
                )
                if n_nuis > 0 and h_source != "canonical"
                else None
            )
            self.hamiltonian = BlockHamiltonian(phys_h, nuis_h, self.n_phys)

        # J is ALWAYS the canonical symplectic structure [[0, I], [-I, 0]].
        # A learned constant J buys nothing over canonical here: the change of
        # variables p' = C^-T p turns any block coupling C into canonical while
        # keeping H separable, so C is absorbed by the kinetic net's first layer
        # (and by phi).  Fixing J keeps leapfrog trivially valid and symplectic.
        J_fixed = torch.zeros(latent_dim, latent_dim)
        J_fixed[:q_dim, q_dim:] = torch.eye(q_dim)
        J_fixed[q_dim:, :q_dim] = -torch.eye(q_dim)
        self.register_buffer("J_fixed", J_fixed)

        # ── R and B ──
        if not block_mode:
            # Exactly the old learn_structure=True branch: a single learned R
            # over the momentum block, R = [[0, 0], [0, L Lᵀ]] (nonzero qq-block
            # would break q̇ = ∂H/∂p), and a single learned B.
            self._r_learned = LearnedDissipationBlock(q_dim, latent_dim, state_dep_r, periodic_q)
            if state_dep_b:
                self.B_net = StateDependentInput(q_dim, control_dim, periodic_q)
            else:
                self.B = nn.Parameter(torch.zeros(q_dim, control_dim))
                nn.init.normal_(self.B, std=1e-2)
            self._has_dissipation = True
        else:
            if r_source == "learned":
                self._r_phys = LearnedDissipationBlock(self.n_phys, latent_dim, state_dep_r, periodic_q)
            elif r_source == "fixed_damping":
                self.register_buffer(
                    "_r_phys_fixed", damping * torch.eye(self.n_phys)
                )
            else:  # canonical
                self._r_canonical = _phys_cfg["dissipation_cls"](damping, drag)
            self._r_nuis = (
                LearnedDissipationBlock(n_nuis, latent_dim, state_dep_r, periodic_q)
                if n_nuis > 0 and r_source != "canonical"
                else None
            )

            if b_source == "learned":
                self.B_phys = nn.Parameter(torch.zeros(self.n_phys, control_dim))
                nn.init.normal_(self.B_phys, std=1e-2)
            elif b_source == "fixed_ones":
                # Diagonal, not all-ones: for a multi-DOF physical block (e.g.
                # the point mass's 2 decoupled axes), an all-ones matrix would
                # spuriously couple every control input into every physical
                # dim. torch.eye reduces to the old scalar behavior when
                # n_phys == control_dim == 1 (the pendulum).
                self.register_buffer("B_phys_fixed", torch.eye(self.n_phys, control_dim))
            else:  # canonical
                self.register_buffer(
                    "B_phys_fixed", _phys_cfg["b_true"] * torch.eye(self.n_phys, control_dim)
                )
            if n_nuis > 0:
                if b_source == "canonical":
                    self.register_buffer("B_nuis_fixed", torch.zeros(n_nuis, control_dim))
                else:
                    self.B_nuis = nn.Parameter(torch.zeros(n_nuis, control_dim))
                    nn.init.normal_(self.B_nuis, std=1e-2)

            self._has_dissipation = (
                r_source in ("learned", "canonical")
                or (r_source == "fixed_damping" and damping > 0)
                or n_nuis > 0
            )

    # ── Structure matrix accessors ──────────────────────────────────────────

    def get_J(self) -> torch.Tensor:
        return self.J_fixed

    @property
    def state_dep_r(self) -> bool:
        """Whether get_R_pp actually needs z to be evaluated correctly.

        True if a *learned* R block is state-dependent, or (regardless of
        that flag) whenever the physical block is pinned to canonical R,
        which is inherently a function of p.
        """
        return self._learned_state_dep_r or (self.block_mode and self.r_source == "canonical")

    def get_R_pp(self, z: torch.Tensor | None = None) -> torch.Tensor:
        """Momentum-block of R — the only part that can be nonzero.

        (q_dim, q_dim), or (B, q_dim, q_dim) if any consulted block is
        state-dependent and z = cat(q, p) of shape (B, latent_dim) is given.
        z=None evaluates state-dependent blocks at their z=0 baseline.
        """
        if not self.block_mode:
            z_in = z if self._learned_state_dep_r else None
            return self._r_learned.R_pp(z_in)

        if self.r_source == "canonical":
            # p_phys unbatched (n_phys,) at the z=None baseline -> R_pp (n_phys, n_phys);
            # batched (B, n_phys) when z is given -> R_pp (B, n_phys, n_phys).
            p_phys = (
                self.J_fixed.new_zeros(self.n_phys)
                if z is None
                else z[..., self.q_dim : self.q_dim + self.n_phys]
            )
            r_pp_phys = self._r_canonical.R_pp(p_phys)
        elif self.r_source == "fixed_damping":
            r_pp_phys = self._r_phys_fixed
        else:  # learned
            z_in = z if self._learned_state_dep_r else None
            r_pp_phys = self._r_phys.R_pp(z_in)

        r_pp_nuis = None
        if self._r_nuis is not None:
            z_in = z if self._learned_state_dep_r else None
            r_pp_nuis = self._r_nuis.R_pp(z_in)
        elif self._n_nuis > 0:
            # r_source == "canonical" dropped the learned nuisance block entirely
            # (no free MLP left to route dissipation through) — nuisance dims get
            # exactly zero dissipation, not just "unspecified".
            r_pp_nuis = self.J_fixed.new_zeros(self._n_nuis, self._n_nuis)

        return _block_diag_pp(r_pp_phys, r_pp_nuis)

    def get_R(self, z: torch.Tensor | None = None) -> torch.Tensor:
        q_dim = self.q_dim
        R_pp = self.get_R_pp(z)
        R = R_pp.new_zeros(*R_pp.shape[:-2], self.latent_dim, self.latent_dim)
        R[..., q_dim:, q_dim:] = R_pp
        return R

    def get_B(self, q: torch.Tensor | None = None) -> torch.Tensor:
        """Input matrix, (q_dim, control_dim). With state_dep_b: B(q), (B, q_dim, control_dim),
        when q is given, else the constant part B0."""
        if self._state_dep_b:
            return self.B_net.B0 if q is None else self.B_net(self._masked_q(q))
        if not self.block_mode:
            return self.B
        b_phys = self.B_phys if self.b_source == "learned" else self.B_phys_fixed
        if self._n_nuis > 0:
            b_nuis = self.B_nuis_fixed if self.b_source == "canonical" else self.B_nuis
            return torch.cat([b_phys, b_nuis], dim=0)
        return b_phys

    def r_parameters(self) -> list[nn.Parameter]:
        """The learned R parameters (empty if R is fully fixed) — for the structural_lr group."""
        if not self.block_mode:
            return list(self._r_learned.parameters())
        params = list(self._r_phys.parameters()) if self.r_source == "learned" else []
        if self._r_nuis is not None:
            params += list(self._r_nuis.parameters())
        return params

    def b_parameters(self) -> list[nn.Parameter]:
        """The learned B parameters (empty if B is fully fixed) — for the structural_lr group."""
        if self._state_dep_b:
            return list(self.B_net.parameters())
        if not self.block_mode:
            return [self.B]
        params = [self.B_phys] if self.b_source == "learned" else []
        if self._n_nuis > 0 and self.b_source != "canonical":
            params.append(self.B_nuis)
        return params

    def structural_parameters(self) -> list[nn.Parameter]:
        """The learned structure parameters (R and B) — for the structural_lr group."""
        return self.r_parameters() + self.b_parameters()

    def to_momentum(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """state_dep_mass: canonical momentum p = M(q) q̇ of velocity v at q."""
        return torch.linalg.solve(self.hamiltonian.M_inv(self._masked_q(q)), v.unsqueeze(-1)).squeeze(-1)

    def to_velocity(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """state_dep_mass: q̇ = M⁻¹(q) p (= ∂H/∂p)."""
        return (self.hamiltonian.M_inv(self._masked_q(q)) @ p.unsqueeze(-1)).squeeze(-1)

    def state_energy(self, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """H at an external state (q, s): s is q̇ with state_dep_mass, else the momentum itself."""
        p = self.to_momentum(q, s) if self.state_dep_mass else s
        return self.hamiltonian(self._masked_q(q), self._masked_p(p))

    def _control_force(self, q: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """B u, with B evaluated at q when it is state-dependent. (B, q_dim)."""
        if self._state_dep_b:
            return (self.get_B(q) @ u.unsqueeze(-1)).squeeze(-1)
        return u @ self.get_B().T

    def _masked_q(self, q: torch.Tensor) -> torch.Tensor:
        """q with dims >= active_phase_dims zeroed (no-op unless the ablation is set)."""
        return q * self._active_mask_q if self.active_phase_dims is not None else q

    def _masked_p(self, p: torch.Tensor) -> torch.Tensor:
        """p with dims >= active_phase_dims zeroed (no-op unless the ablation is set)."""
        return p * self._active_mask_p if self.active_phase_dims is not None else p

    def _masked_z(self, z: torch.Tensor) -> torch.Tensor:
        """cat(q, p) with dims >= active_phase_dims zeroed in each half."""
        if self.active_phase_dims is None:
            return z
        return torch.cat([self._masked_q(z[..., : self.q_dim]), self._masked_p(z[..., self.q_dim :])], dim=-1)

    def _freeze_inactive(
        self, q0: torch.Tensor, p0: torch.Tensor, q1: torch.Tensor, p1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hard-override dims >= active_phase_dims to their pre-step value.

        Masking H/R's *input* already zeroes ∂H/∂z for those dims, but a
        state-dependent R or a learned B could still couple a nonzero rate
        into them (e.g. an R_pp row mixing an inactive dim with an active
        one). This is the actual guarantee that they're constants of motion.
        """
        if self.active_phase_dims is None:
            return q1, p1
        q_out = torch.where(self._active_mask_q.bool(), q1, q0)
        p_out = torch.where(self._active_mask_p.bool(), p1, p0)
        return q_out, p_out

    def _apply_R_pp(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """R_pp(z) @ v per sample; z = cat(q, p) is only consulted when R is state-dependent."""
        R_pp = self.get_R_pp(z if self.state_dep_r else None)
        if R_pp.dim() == 2:
            return v @ R_pp  # R_pp symmetric
        return (R_pp @ v.unsqueeze(-1)).squeeze(-1)

    # ── Dynamics ────────────────────────────────────────────────────────────

    @torch.enable_grad()
    def _dynamics(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(J − R(z)) ∇H at z = (q, p), written out blockwise for canonical J:

            q̇ = ∂H/∂p,   ṗ = −∂H/∂q − R_pp(z) ∂H/∂p

        R is evaluated at the *current* state, so each RK4 stage sees the
        dissipation appropriate to its own stage point.
        """
        half = self.latent_dim // 2
        z_ = torch.cat([q, p], dim=-1).requires_grad_(True)
        H_val = self.hamiltonian(self._masked_q(z_[:, :half]), self._masked_p(z_[:, half:])).sum()
        grad_H = torch.autograd.grad(H_val, z_, create_graph=self.training)[0]
        g_q, g_p = grad_H[:, :half], grad_H[:, half:]
        dq = g_p
        dp = -g_q
        if self._has_dissipation:
            dp = dp - self._apply_R_pp(self._masked_z(z_), g_p)
        return dq, dp

    def _controlled_dynamics(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dq, dp = self._dynamics(q, p)
        dp = dp + self._control_force(q, u)
        return dq, dp

    @torch.enable_grad()
    def controlled_step(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: torch.Tensor,
        dt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One integration step of dz/dt = (J − R) ∇H + B u.

        Dispatches on self.integrator: 'rk4' (classic 4-stage, works for any
        structure) or 'leapfrog' (Strang split — symplectic Störmer-Verlet on
        the conservative + control part, with the dissipative R substep folded
        symmetrically around it; requires canonical J and separable H).
        """
        if dt is None:
            dt = self.dt
        if self.state_dep_mass:  # external state is (q, q̇): integrate in canonical (q, M(q)q̇)
            q_next, m_next = self._rk4_step(q, self.to_momentum(q, p), u, dt)
            return self._freeze_inactive(q, p, q_next, self.to_velocity(q_next, m_next))
        if self.integrator == "leapfrog":
            q_next, p_next = self._leapfrog_step(q, p, u, dt)
        else:
            q_next, p_next = self._rk4_step(q, p, u, dt)
        return self._freeze_inactive(q, p, q_next, p_next)

    def _rk4_step(
        self, q: torch.Tensor, p: torch.Tensor, u: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classic 4-stage explicit RK4 on the full field (J − R(z))∇H + Bu."""
        dq1, dp1 = self._controlled_dynamics(q, p, u)
        dq2, dp2 = self._controlled_dynamics(q + 0.5 * dt * dq1, p + 0.5 * dt * dp1, u)
        dq3, dp3 = self._controlled_dynamics(q + 0.5 * dt * dq2, p + 0.5 * dt * dp2, u)
        dq4, dp4 = self._controlled_dynamics(q + dt * dq3, p + dt * dp3, u)
        q_next = q + (dt / 6.0) * (dq1 + 2 * dq2 + 2 * dq3 + dq4)
        p_next = p + (dt / 6.0) * (dp1 + 2 * dp2 + 2 * dp3 + dp4)
        return q_next, p_next

    def _grad_H(
        self, q: torch.Tensor, p: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(∂H/∂q, ∂H/∂p) at (q, p). Keeps the graph for backprop through steps.

        With separable H = T(p) + V(q), ∂H/∂q = ∇V(q) and ∂H/∂p = ∇T(p), so the
        returned halves are exactly the per-coordinate forces leapfrog needs.
        """
        half = self.latent_dim // 2
        z_ = torch.cat([q, p], dim=-1).requires_grad_(True)
        H_val = self.hamiltonian(self._masked_q(z_[:, :half]), self._masked_p(z_[:, half:])).sum()
        g = torch.autograd.grad(H_val, z_, create_graph=self.training)[0]
        return g[:, :half], g[:, half:]

    @torch.enable_grad()
    def _grad_V(self, q: torch.Tensor) -> torch.Tensor:
        """∇V(q) alone — skips the kinetic net entirely (separable H only)."""
        q_ = q.clone().requires_grad_(True)
        V_val = self.hamiltonian.potential(self._masked_q(q_)).sum()
        return torch.autograd.grad(V_val, q_, create_graph=self.training)[0]

    @torch.enable_grad()
    def _grad_T(self, p: torch.Tensor) -> torch.Tensor:
        """∇T(p) alone — skips the potential net entirely (separable H only)."""
        p_ = p.clone().requires_grad_(True)
        T_val = self.hamiltonian.kinetic(self._masked_p(p_)).sum()
        return torch.autograd.grad(T_val, p_, create_graph=self.training)[0]

    def _dissipation_substep(
        self, q: torch.Tensor, p: torch.Tensor, tau: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Substep of the dissipative flow ż = −R ∇H over (possibly negative) time tau.

        R acts only on the momentum block, so q is untouched and ṗ = −R_pp ∂H/∂p.
        Only called from the leapfrog path (separable H), so ∂H/∂p = ∇T(p).

        With a constant R and a quadratic kinetic energy the flow is linear,
        ṗ = −R_pp M⁻¹ p, and is integrated EXACTLY via a matrix exponential —
        tau < 0 then gives the exact anti-damping inverse, keeping the damped
        step exactly reversible.  (This also matches the env's exponential
        damping θ̇ *= exp(−c·dt).)

        With a state-dependent R (still quadratic kinetic) R_pp(z) is frozen at
        the substep's entry state and the same matrix-exp flow is applied.
        This is only O(tau²)-accurate in R's state variation, but — unlike an
        explicit Euler step — remains strictly dissipative for tau > 0 no
        matter how large R_pp(z) gets, since exp(−tau A) never overshoots
        through zero.  The tau < 0 substep freezes R at *its* entry state
        (the damped endpoint), so the inverse is exact only for constant R and
        O(tau²) otherwise — same order as the MLP-kinetic fallback below.

        With an MLP kinetic the flow is nonlinear; falls back to explicit
        Euler, whose tau < 0 step inverts the forward one only to O(tau²).
        """
        kin = self.hamiltonian.kinetic
        z = self._masked_z(torch.cat([q, p], dim=-1)) if self.state_dep_r else None
        R_pp = self.get_R_pp(z)
        if isinstance(kin, QuadraticKinetic):
            A = R_pp @ kin.M_inv()  # (d, d) or (B, d, d)
            if A.dim() == 2:
                return q, p @ torch.matrix_exp(-tau * A).T
            return q, (torch.matrix_exp(-tau * A) @ p.unsqueeze(-1)).squeeze(-1)
        g_T = self._grad_T(p)
        if R_pp.dim() == 2:
            return q, p - tau * g_T @ R_pp  # R_pp symmetric
        return q, p - tau * (R_pp @ g_T.unsqueeze(-1)).squeeze(-1)

    def _leapfrog_step(
        self, q: torch.Tensor, p: torch.Tensor, u: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strang split: D(dt/2) ∘ Leapfrog(dt) ∘ D(dt/2).

        The symplectic core is canonical kick-drift-kick on ż = J∇H, with the
        constant control force Bu folded into the two half-kicks (exact ZOH).
        The dissipative flow ż = −R∇H is Strang-split symmetrically around it so
        the composite stays 2nd-order and reduces to pure symplectic leapfrog
        when R = 0.

        Each kick/drift needs only one half of ∇H, and separable H (required
        for leapfrog) makes the halves independent, so _grad_V/_grad_T run just
        the sub-network they need instead of the full Hamiltonian.
        """
        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, dt / 2)

        # Control force Bu (zero-order hold u); with a state-dependent B each half-kick
        # evaluates B at its own q, like ∇V, so the step stays exactly invertible.
        p = p - (dt / 2) * self._grad_V(q) + (dt / 2) * self._control_force(q, u)
        q = q + dt * self._grad_T(p)
        p = p - (dt / 2) * self._grad_V(q) + (dt / 2) * self._control_force(q, u)

        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, dt / 2)
        return q, p

    @torch.enable_grad()
    def reverse_step(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: torch.Tensor,
        dt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inverse of controlled_step: recover (q_t, p_t) from (q_{t+1}, p_{t+1}) and u_t.

        Leapfrog: exact inverse.  The symplectic core is ρ-reversible
        (ρ: p ↦ −p, same u since forces depend only on q), so it inverts by
        running kick-drift-kick with flipped signs; the dissipation substeps
        invert with negative tau — exactly when T is quadratic (matrix-exp
        flow), to O(dt²) with an MLP kinetic.  RK4: approximate inverse via a
        −dt step (no exact inverse exists for an explicit RK step).
        """
        if dt is None:
            dt = self.dt
        if self.state_dep_mass:
            q_prev, m_prev = self._rk4_step(q, self.to_momentum(q, p), u, -dt)
            return self._freeze_inactive(q, p, q_prev, self.to_velocity(q_prev, m_prev))
        if self.integrator == "leapfrog":
            q_prev, p_prev = self._leapfrog_step_inverse(q, p, u, dt)
        else:
            q_prev, p_prev = self._rk4_step(q, p, u, -dt)
        return self._freeze_inactive(q, p, q_prev, p_prev)

    def _leapfrog_step_inverse(
        self, q: torch.Tensor, p: torch.Tensor, u: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact inverse of _leapfrog_step: D(−dt/2) ∘ core⁻¹ ∘ D(−dt/2)."""
        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, -dt / 2)

        p = p + (dt / 2) * self._grad_V(q) - (dt / 2) * self._control_force(q, u)
        q = q - dt * self._grad_T(p)
        p = p + (dt / 2) * self._grad_V(q) - (dt / 2) * self._control_force(q, u)

        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, -dt / 2)
        return q, p

    # ── Phase-space helpers ─────────────────────────────────────────────────

    def encode(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h_t → (q, p) via block-diagonal (phi_q, phi_p)."""
        q_dim = self.latent_dim // 2
        q = self.phi_q(h[:, :q_dim])
        p = self.phi_p(h[:, q_dim:])
        return q, p

    def encode_with_logdet(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """h_t → (q, p, log_det) via (phi_q, phi_p). log_det is per-sample log|det J|,
        summed across the two independent blocks."""
        q_dim = self.latent_dim // 2
        q, log_det_q = self.phi_q.forward_with_logdet(h[:, :q_dim])
        p, log_det_p = self.phi_p.forward_with_logdet(h[:, q_dim:])
        return q, p, log_det_q + log_det_p

    def decode(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """(q, p) → h_t via (phi_q⁻¹, phi_p⁻¹), concatenated back to h_q ++ h_p."""
        return torch.cat([self.phi_q.inverse(q), self.phi_p.inverse(p)], dim=-1)


# ---------------------------------------------------------------------------
# StatePHGN — same port-Hamiltonian ODE, ground-truth phase space
# ---------------------------------------------------------------------------


class _HamiltonianMLP(nn.Module):
    """H(q, p) = T(p) + V(q_enc) (separable) or a joint MLP over (q_enc, p).

    Kinetic energy is a pure function of p — matches the pendulum's true
    T = ½θ̇² and is what makes an explicit symplectic (leapfrog) step
    possible: ∂H/∂p depends only on p and ∂H/∂q only on q, mirroring
    ``MLPHamiltonianNet`` above.
    """

    def __init__(
        self,
        q_enc_dim: int,
        p_dim: int,
        hidden: int = 256,
        separable: bool = True,
        quadratic_t: bool = True,
    ):
        super().__init__()
        if quadratic_t and not separable:
            raise ValueError(
                "quadratic_t requires a separable Hamiltonian H = T(p) + V(q); "
                "pass separable=True or quadratic_t=False."
            )
        self.separable = separable
        if separable:
            self.kinetic = QuadraticKinetic(p_dim) if quadratic_t else nn.Sequential(
                nn.Linear(p_dim, hidden),
                nn.Softplus(),
                nn.Linear(hidden, hidden),
                nn.Softplus(),
                nn.Linear(hidden, 1),
            )
            self.potential = nn.Sequential(
                nn.Linear(q_enc_dim, hidden),
                nn.Softplus(),
                nn.Linear(hidden, hidden),
                nn.Softplus(),
                nn.Linear(hidden, 1),
            )
        else:
            self.net = nn.Sequential(
                nn.Linear(q_enc_dim + p_dim, hidden),
                nn.Softplus(),
                nn.Linear(hidden, hidden),
                nn.Softplus(),
                nn.Linear(hidden, 1),
            )

    def forward(self, q_enc: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        if self.separable:
            T = self.kinetic(p).squeeze(-1)
            V = self.potential(q_enc).squeeze(-1)
            return T + V
        return self.net(torch.cat([q_enc, p], dim=-1)).squeeze(-1)


class _StackedPositionEncoder(nn.Module):
    """Maps a window of stacked (cosθ, sinθ) position frames to a (q, p) seed.

    Position-only analog of the pixel pipeline's frame-stacking-to-latent
    encoder (see TemporalAutoencoder): θ̇ is never handed to the model
    directly, so it has to infer momentum from how position moves across the
    window, the same way the LSTM encoder infers it from consecutive frames.
    """

    def __init__(self, context_frames: int, q_dim: int, p_dim: int, hidden: int = 64):
        super().__init__()
        self.context_frames = context_frames
        self.q_dim = q_dim
        self.net = nn.Sequential(
            nn.Linear(2 * q_dim * context_frames, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, q_dim + p_dim),
        )

    def forward(self, pos_window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pos_window: (B, context_frames, 2*q_dim) stacked (cosθ, sinθ). Returns (q, p)."""
        out = self.net(pos_window.reshape(pos_window.shape[0], -1))
        return out[:, : self.q_dim], out[:, self.q_dim :]


class StatePHGN(nn.Module):
    """Controlled port-Hamiltonian model operating on ground-truth pendulum state.

    Phase space: z = (θ, θ̇) with q = z[:1], p = z[1:]
    ODE: dz/dt = (J − R(z)) ∇H(z) + [0, b] u

    Mirrors ``HamiltonianFlowModel`` (the pixel-pipeline dynamics model) as
    closely as the fixed 1-D phase space allows:

      - J is always the canonical symplectic structure — never learned (see
        get_J for why a learned constant J buys nothing here either).
      - R is restricted to the momentum block, R = [[0, 0], [0, L(z)L(z)ᵀ]];
        optionally state-dependent (state_dep_r) to express the env's
        quadratic drag ṗ ∝ −θ̇|θ̇|, whose effective damping grows with speed
        (a constant R can only express linear/viscous damping).
      - T(p) can be a learned PSD quadratic form (quadratic_t, default) or a
        free MLP.
      - Integrated with RK4 or leapfrog (Strang-split symplectic
        Störmer-Verlet); leapfrog requires a separable H and is the default
        whenever that holds.

    Args:
        hidden_dim:   width of Hamiltonian MLP hidden layers
        dt:           integration step size (should match env timestep, 0.1
                      for Pendulum-v1 here)
        control_dim:  dimension of control input u (1 for Pendulum-v1)
        separable:    use T(p) + V(q) Hamiltonian decomposition
        quadratic_t:  T(p) = ½pᵀM⁻¹p with a learned constant mass, instead of
                      a free MLP (requires separable=True)
        state_dep_r:  learned R uses R_pp(z) from a small MLP over the current
                      state instead of a constant matrix. Canonical R is
                      always state-dependent regardless of this flag.
        integrator:   "auto" (leapfrog if separable else rk4), "rk4", or
                      "leapfrog" (requires separable=True)
        h_source:     "learned" (MLP) or "canonical" (fixed to the true
                      pendulum's closed-form H)
        r_source:     "learned", "fixed_damping", or "canonical" (fixed to
                      the true pendulum's linear damping + quadratic drag)
        b_source:     "learned", "fixed_ones", or "canonical" (fixed b = 3)
        drag:         quadratic-drag coefficient used by r_source="canonical"

    Unlike ``HamiltonianFlowModel``, Q_DIM = P_DIM = 1 always (this operates
    directly on ground-truth (θ, θ̇)), so there's no "nuisance" sub-block to
    worry about — h/r/b_source apply to the whole (only) phase-space pair.
    """

    Q_DIM = 1
    P_DIM = 1
    STATE_DIM = 2  # Q_DIM + P_DIM
    Q_ENC_DIM = 2  # sin(θ), cos(θ)

    def __init__(
        self,
        hidden_dim: int = 256,
        dt: float = 0.1,
        control_dim: int = 1,
        separable: bool = True,
        h_source: str = "learned",
        r_source: str = "learned",
        b_source: str = "learned",
        damping: float = 0.0,
        drag: float = _DRAG_COEFF,
        quadratic_t: bool = True,
        state_dep_r: bool = False,
        integrator: str = "auto",
        input_mode: str = "full_state",
        context_frames: int = 2,
    ):
        super().__init__()
        if integrator not in ("auto", "rk4", "leapfrog"):
            raise ValueError(f"integrator must be 'auto', 'rk4' or 'leapfrog', got {integrator!r}")
        if integrator == "leapfrog" and not separable:
            raise ValueError(
                "leapfrog requires a separable Hamiltonian H = T(p) + V(q); "
                "pass separable=True or integrator='rk4'."
            )
        for name, value, choices in (
            ("h_source", h_source, ("learned", "canonical")),
            ("r_source", r_source, ("learned", "fixed_damping", "canonical")),
            ("b_source", b_source, ("learned", "fixed_ones", "canonical")),
            ("input_mode", input_mode, ("full_state", "stacked_position")),
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {value!r}")
        if input_mode == "stacked_position" and context_frames < 2:
            raise ValueError(
                f"context_frames must be >= 2 to disambiguate velocity, got {context_frames!r}"
            )
        if integrator == "auto":
            integrator = "leapfrog" if separable else "rk4"

        self.dt = dt
        self.control_dim = control_dim
        self.h_source = h_source
        self.r_source = r_source
        self.b_source = b_source
        self.separable = separable
        self._learned_state_dep_r = state_dep_r
        self.integrator = integrator
        self.input_mode = input_mode
        self.context_frames = context_frames
        self.config = {
            "hidden_dim": hidden_dim,
            "dt": dt,
            "control_dim": control_dim,
            "separable": separable,
            "h_source": h_source,
            "r_source": r_source,
            "b_source": b_source,
            "damping": damping,
            "drag": drag,
            "quadratic_t": quadratic_t,
            "state_dep_r": state_dep_r,
            "integrator": integrator,  # resolved value, never "auto"
            "input_mode": input_mode,
            "context_frames": context_frames,
        }

        self.hamiltonian = (
            CanonicalHamiltonian()
            if h_source == "canonical"
            else _HamiltonianMLP(
                q_enc_dim=self.Q_ENC_DIM,
                p_dim=self.P_DIM,
                hidden=hidden_dim,
                separable=separable,
                quadratic_t=quadratic_t,
            )
        )

        self.position_encoder = (
            _StackedPositionEncoder(
                context_frames=context_frames,
                q_dim=self.Q_DIM,
                p_dim=self.P_DIM,
                hidden=hidden_dim // 4,
            )
            if input_mode == "stacked_position"
            else None
        )

        # J is ALWAYS the canonical symplectic structure. A learned constant J
        # buys nothing over canonical: the change of variables p' = c^-1 p
        # turns any 1-D coupling into canonical while keeping H separable, so
        # it's absorbed by the kinetic net's first layer. Fixing J also keeps
        # leapfrog trivially valid and symplectic.
        self.register_buffer("J_fixed", torch.tensor([[0.0, 1.0], [-1.0, 0.0]]))

        if r_source == "learned":
            self._r = LearnedDissipationBlock(
                self.P_DIM, self.Q_ENC_DIM + self.P_DIM, state_dep_r
            )
        elif r_source == "fixed_damping":
            self.register_buffer("R_pp_fixed", torch.tensor([[damping]]))
        else:  # canonical
            self._r_canonical = CanonicalDissipation(damping, drag)

        if b_source == "learned":
            self.b = nn.Parameter(torch.zeros(self.P_DIM, control_dim))
            nn.init.normal_(self.b, std=1e-2)
        elif b_source == "fixed_ones":
            self.register_buffer("b_fixed", torch.ones(self.P_DIM, control_dim))
        else:  # canonical
            self.register_buffer("b_fixed", torch.full((self.P_DIM, control_dim), B_TRUE))

        self._has_dissipation = (
            r_source in ("learned", "canonical") or (r_source == "fixed_damping" and damping > 0)
        )

    # ── Structure matrix helpers ────────────────────────────────────────────

    def get_J(self) -> torch.Tensor:
        return self.J_fixed

    @property
    def state_dep_r(self) -> bool:
        return self._learned_state_dep_r or self.r_source == "canonical"

    def get_R_pp(self, z: torch.Tensor | None = None) -> torch.Tensor:
        """Momentum-block of R — the only part that can be nonzero.

        (P_DIM, P_DIM), or (B, P_DIM, P_DIM) for state-dependent R with z
        given (see ``_r_input`` for the z convention).
        """
        if self.r_source == "fixed_damping":
            return self.R_pp_fixed
        if self.r_source == "canonical":
            # Unbatched (P_DIM,) at the z=None baseline -> R_pp (P_DIM, P_DIM);
            # batched (B, P_DIM) when z is given -> R_pp (B, P_DIM, P_DIM).
            p = (
                self.J_fixed.new_zeros(self.P_DIM)
                if z is None
                else z[..., self.Q_ENC_DIM :]
            )
            return self._r_canonical.R_pp(p)
        z_in = z if self._learned_state_dep_r else None
        return self._r.R_pp(z_in)

    def get_R(self, z: torch.Tensor | None = None) -> torch.Tensor:
        R_pp = self.get_R_pp(z)
        R = R_pp.new_zeros(*R_pp.shape[:-2], self.STATE_DIM, self.STATE_DIM)
        R[..., self.Q_DIM :, self.Q_DIM :] = R_pp
        return R

    def get_b(self) -> torch.Tensor:
        return self.b if self.b_source == "learned" else self.b_fixed

    def structural_parameters(self) -> list[nn.Parameter]:
        """The learned structure parameters (R and b) — for the structural_lr group."""
        r_params = list(self._r.parameters()) if self.r_source == "learned" else []
        b_params = [self.b] if self.b_source == "learned" else []
        return r_params + b_params

    def _apply_R_pp(self, R_pp: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """R_pp @ v per sample."""
        if R_pp.dim() == 2:
            return v @ R_pp  # R_pp symmetric
        return (R_pp @ v.unsqueeze(-1)).squeeze(-1)

    # ── Phase-space helpers ─────────────────────────────────────────────────

    def split(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split flat state s (B, 3) → q (B, 2), p (B, 1)."""
        return s[:, : self.Q_DIM], s[:, self.Q_DIM :]

    @property
    def seed_len(self) -> int:
        """Number of leading timesteps ``encode_seed`` consumes to produce (q, p)."""
        return self.context_frames if self.input_mode == "stacked_position" else 1

    def encode_seed(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """states: (B, seed_len, STATE_DIM) window immediately preceding a rollout.

        full_state: split() the last frame's ground-truth (θ, θ̇) directly.
        stacked_position: encode the window's (cosθ, sinθ) positions with
        position_encoder — θ̇ is never exposed to the model, which has to
        infer it from how position moves across the window (see
        _StackedPositionEncoder).
        """
        if self.input_mode == "full_state":
            return self.split(states[:, -1])
        theta = states[:, :, : self.Q_DIM]  # (B, seed_len, Q_DIM)
        pos = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1)  # (B, seed_len, 2*Q_DIM)
        return self.position_encoder(pos)

    @staticmethod
    def encode_q(q: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.sin(q), torch.cos(q)], dim=-1)

    def H(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        if self.h_source == "canonical":
            return self.hamiltonian(q, p)
        return self.hamiltonian(self.encode_q(q), p)

    def _r_input(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor | None:
        return torch.cat([self.encode_q(q), p], dim=-1) if self.state_dep_r else None

    # ── Dynamics (RK4) ──────────────────────────────────────────────────────

    @torch.enable_grad()
    def _dynamics(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(J − R(z)) ∇H at z = (q, p), written blockwise for canonical J:

            q̇ = ∂H/∂p,   ṗ = −∂H/∂q − R_pp(z) ∂H/∂p + b u
        """
        q_ = q.clone().requires_grad_(True)
        p_ = p.clone().requires_grad_(True)
        H_val = self.H(q_, p_).sum()
        g_q, g_p = torch.autograd.grad(H_val, [q_, p_], create_graph=self.training)
        dq = g_p
        dp = -g_q
        if self._has_dissipation:
            R_pp = self.get_R_pp(self._r_input(q, p))
            dp = dp - self._apply_R_pp(R_pp, g_p)
        Bu = u @ self.get_b().T  # (B, P_DIM)
        dp = dp + Bu
        return dq, dp

    def _rk4_step(
        self, q: torch.Tensor, p: torch.Tensor, u: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classic 4-stage explicit RK4 on the full field (J − R(z))∇H + bu."""
        dq1, dp1 = self._dynamics(q, p, u)
        dq2, dp2 = self._dynamics(q + 0.5 * dt * dq1, p + 0.5 * dt * dp1, u)
        dq3, dp3 = self._dynamics(q + 0.5 * dt * dq2, p + 0.5 * dt * dp2, u)
        dq4, dp4 = self._dynamics(q + dt * dq3, p + dt * dp3, u)
        q_next = q + (dt / 6.0) * (dq1 + 2 * dq2 + 2 * dq3 + dq4)
        p_next = p + (dt / 6.0) * (dp1 + 2 * dp2 + 2 * dp3 + dp4)
        return q_next, p_next

    # ── Dynamics (leapfrog) ─────────────────────────────────────────────────

    @torch.enable_grad()
    def _grad_V(self, q: torch.Tensor) -> torch.Tensor:
        """∇V(q) alone — skips the kinetic net entirely (separable H only)."""
        q_ = q.clone().requires_grad_(True)
        q_in = q_ if self.h_source == "canonical" else self.encode_q(q_)
        V_val = self.hamiltonian.potential(q_in).sum()
        return torch.autograd.grad(V_val, q_, create_graph=self.training)[0]

    @torch.enable_grad()
    def _grad_T(self, p: torch.Tensor) -> torch.Tensor:
        """∇T(p) alone — skips the potential net entirely (separable H only)."""
        p_ = p.clone().requires_grad_(True)
        T_val = self.hamiltonian.kinetic(p_).sum()
        return torch.autograd.grad(T_val, p_, create_graph=self.training)[0]

    def _dissipation_substep(
        self, q: torch.Tensor, p: torch.Tensor, tau: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Substep of the dissipative flow ż = −R∇H over (possibly negative) time tau.

        R acts only on the momentum block, so q is untouched and ṗ = −R_pp ∂H/∂p.
        With a constant R and quadratic kinetic energy the flow is linear,
        ṗ = −R_pp M⁻¹ p, integrated exactly via a matrix exponential (also
        matches the env's exponential damping θ̇ *= exp(−c·dt)). With
        state-dependent R, R_pp(z) is frozen at the substep's entry state and
        the same matrix-exp flow is applied — exact for constant R, O(tau²)
        otherwise. With an MLP kinetic the flow is nonlinear; falls back to
        explicit Euler.
        """
        kin = self.hamiltonian.kinetic
        R_pp = self.get_R_pp(self._r_input(q, p))
        if isinstance(kin, QuadraticKinetic):
            A = R_pp @ kin.M_inv()
            if A.dim() == 2:
                return q, p @ torch.matrix_exp(-tau * A).T
            return q, (torch.matrix_exp(-tau * A) @ p.unsqueeze(-1)).squeeze(-1)
        g_T = self._grad_T(p)
        if R_pp.dim() == 2:
            return q, p - tau * g_T @ R_pp  # R_pp symmetric
        return q, p - tau * (R_pp @ g_T.unsqueeze(-1)).squeeze(-1)

    def _leapfrog_step(
        self, q: torch.Tensor, p: torch.Tensor, u: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strang split: D(dt/2) ∘ Leapfrog(dt) ∘ D(dt/2).

        The symplectic core is canonical kick-drift-kick on ż = J∇H, with the
        constant control force bu folded into the two half-kicks (exact ZOH).
        The dissipative flow ż = −R∇H is Strang-split symmetrically around it
        so the composite stays 2nd-order and reduces to pure symplectic
        leapfrog when R = 0.
        """
        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, dt / 2)

        Bu = u @ self.get_b().T  # constant force on p (zero-order hold)
        p = p - (dt / 2) * self._grad_V(q) + (dt / 2) * Bu
        q = q + dt * self._grad_T(p)
        p = p - (dt / 2) * self._grad_V(q) + (dt / 2) * Bu

        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, dt / 2)
        return q, p

    # ── Public step ─────────────────────────────────────────────────────────

    @torch.enable_grad()
    def step(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: torch.Tensor,
        dt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One integration step of dz/dt = (J − R) ∇H + control.

        Dispatches on self.integrator: 'rk4' (classic 4-stage, works for any
        structure) or 'leapfrog' (Strang-split symplectic Störmer-Verlet;
        requires separable H).
        """
        if dt is None:
            dt = self.dt
        if self.integrator == "leapfrog":
            return self._leapfrog_step(q, p, u, dt)
        return self._rk4_step(q, p, u, dt)


# ---------------------------------------------------------------------------
# PointMassPHGN — same port-Hamiltonian ODE, ground-truth point-mass state
# ---------------------------------------------------------------------------


class PointMassPHGN(nn.Module):
    """Controlled port-Hamiltonian model operating on ground-truth point-mass state.

    Phase space: z = (x, y, vx, vy) with q = z[:2], p = z[2:]
    ODE: dz/dt = (J − R(z)) ∇H(z) + [0, B] u

    The point-mass analog of ``StatePHGN`` — same structure, same
    RK4/leapfrog integration, same h/r/b_source plumbing — but with
    ``Q_DIM = P_DIM = 2`` and no angle to encode (``encode_q`` is the
    identity: there's nothing analogous to ``StatePHGN``'s sin/cos wrap,
    which is the entire point of this environment). See ``StatePHGN`` for the
    full design rationale; only the differences are re-documented here.

    Args:
        hidden_dim:   width of Hamiltonian MLP hidden layers
        dt:           integration step size (matches data.point_mass, 0.05)
        control_dim:  dimension of control input u (2 for the point mass)
        separable:    use T(p) + V(q) Hamiltonian decomposition
        quadratic_t:  T(p) = ½pᵀM⁻¹p with a learned constant mass, instead of
                      a free MLP (requires separable=True)
        state_dep_r:  learned R uses R_pp(z) from a small MLP over the current
                      state instead of a constant matrix. Canonical R is
                      always state-dependent regardless of this flag.
        integrator:   "auto" (leapfrog if separable else rk4), "rk4", or
                      "leapfrog" (requires separable=True)
        h_source:     "learned" (MLP) or "canonical" (fixed to the true point
                      mass's closed-form H)
        r_source:     "learned", "fixed_damping", or "canonical" (fixed to
                      the true point mass's linear damping + quadratic drag)
        b_source:     "learned", "fixed_ones", or "canonical" (fixed to the
                      true per-axis control gain, B_TRUE * I₂)
        damping:      dissipation coefficient used by r_source="fixed_damping"
                      and (together with drag) by r_source="canonical"
        drag:         quadratic-drag coefficient used by r_source="canonical"
    """

    Q_DIM = 2
    P_DIM = 2
    STATE_DIM = 4  # Q_DIM + P_DIM
    Q_ENC_DIM = 2  # (x, y) — no encoding needed, unlike the pendulum's sin/cos

    def __init__(
        self,
        hidden_dim: int = 256,
        dt: float = 0.05,
        control_dim: int = 2,
        separable: bool = True,
        h_source: str = "learned",
        r_source: str = "learned",
        b_source: str = "learned",
        damping: float = 0.0,
        drag: float = _PM_DRAG_COEFF,
        quadratic_t: bool = True,
        state_dep_r: bool = False,
        integrator: str = "auto",
    ):
        super().__init__()
        if integrator not in ("auto", "rk4", "leapfrog"):
            raise ValueError(f"integrator must be 'auto', 'rk4' or 'leapfrog', got {integrator!r}")
        if integrator == "leapfrog" and not separable:
            raise ValueError(
                "leapfrog requires a separable Hamiltonian H = T(p) + V(q); "
                "pass separable=True or integrator='rk4'."
            )
        for name, value, choices in (
            ("h_source", h_source, ("learned", "canonical")),
            ("r_source", r_source, ("learned", "fixed_damping", "canonical")),
            ("b_source", b_source, ("learned", "fixed_ones", "canonical")),
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {value!r}")
        if integrator == "auto":
            integrator = "leapfrog" if separable else "rk4"

        self.dt = dt
        self.control_dim = control_dim
        self.h_source = h_source
        self.r_source = r_source
        self.b_source = b_source
        self.separable = separable
        self._learned_state_dep_r = state_dep_r
        self.integrator = integrator
        self.config = {
            "hidden_dim": hidden_dim,
            "dt": dt,
            "control_dim": control_dim,
            "separable": separable,
            "h_source": h_source,
            "r_source": r_source,
            "b_source": b_source,
            "damping": damping,
            "drag": drag,
            "quadratic_t": quadratic_t,
            "state_dep_r": state_dep_r,
            "integrator": integrator,  # resolved value, never "auto"
        }

        self.hamiltonian = (
            CanonicalHamiltonianPointMass()
            if h_source == "canonical"
            else _HamiltonianMLP(
                q_enc_dim=self.Q_ENC_DIM,
                p_dim=self.P_DIM,
                hidden=hidden_dim,
                separable=separable,
                quadratic_t=quadratic_t,
            )
        )

        # J is ALWAYS the canonical symplectic structure — see StatePHGN's
        # get_J docstring for why a learned constant J buys nothing here.
        J_fixed = torch.zeros(self.STATE_DIM, self.STATE_DIM)
        J_fixed[: self.Q_DIM, self.Q_DIM :] = torch.eye(self.Q_DIM)
        J_fixed[self.Q_DIM :, : self.Q_DIM] = -torch.eye(self.Q_DIM)
        self.register_buffer("J_fixed", J_fixed)

        if r_source == "learned":
            self._r = LearnedDissipationBlock(
                self.P_DIM, self.Q_ENC_DIM + self.P_DIM, state_dep_r
            )
        elif r_source == "fixed_damping":
            self.register_buffer("R_pp_fixed", damping * torch.eye(self.P_DIM))
        else:  # canonical
            self._r_canonical = CanonicalDissipationPointMass(damping, drag)

        if b_source == "learned":
            self.b = nn.Parameter(torch.zeros(self.P_DIM, control_dim))
            nn.init.normal_(self.b, std=1e-2)
        elif b_source == "fixed_ones":
            # eye, not ones: the point mass's 2 axes are decoupled, so a
            # naive fixed baseline shouldn't route x-force into y-momentum.
            self.register_buffer("b_fixed", torch.eye(self.P_DIM, control_dim))
        else:  # canonical
            self.register_buffer("b_fixed", _PM_B_TRUE * torch.eye(self.P_DIM, control_dim))

        self._has_dissipation = (
            r_source in ("learned", "canonical") or (r_source == "fixed_damping" and damping > 0)
        )

    # ── Structure matrix helpers ────────────────────────────────────────────

    def get_J(self) -> torch.Tensor:
        return self.J_fixed

    @property
    def state_dep_r(self) -> bool:
        return self._learned_state_dep_r or self.r_source == "canonical"

    def get_R_pp(self, z: torch.Tensor | None = None) -> torch.Tensor:
        """Momentum-block of R — the only part that can be nonzero.

        (P_DIM, P_DIM), or (B, P_DIM, P_DIM) for state-dependent R with z
        given (see ``_r_input`` for the z convention).
        """
        if self.r_source == "fixed_damping":
            return self.R_pp_fixed
        if self.r_source == "canonical":
            p = (
                self.J_fixed.new_zeros(self.P_DIM)
                if z is None
                else z[..., self.Q_ENC_DIM :]
            )
            return self._r_canonical.R_pp(p)
        z_in = z if self._learned_state_dep_r else None
        return self._r.R_pp(z_in)

    def get_R(self, z: torch.Tensor | None = None) -> torch.Tensor:
        R_pp = self.get_R_pp(z)
        R = R_pp.new_zeros(*R_pp.shape[:-2], self.STATE_DIM, self.STATE_DIM)
        R[..., self.Q_DIM :, self.Q_DIM :] = R_pp
        return R

    def get_b(self) -> torch.Tensor:
        return self.b if self.b_source == "learned" else self.b_fixed

    def structural_parameters(self) -> list[nn.Parameter]:
        """The learned structure parameters (R and b) — for the structural_lr group."""
        r_params = list(self._r.parameters()) if self.r_source == "learned" else []
        b_params = [self.b] if self.b_source == "learned" else []
        return r_params + b_params

    def _apply_R_pp(self, R_pp: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """R_pp @ v per sample."""
        if R_pp.dim() == 2:
            return v @ R_pp  # R_pp symmetric
        return (R_pp @ v.unsqueeze(-1)).squeeze(-1)

    # ── Phase-space helpers ─────────────────────────────────────────────────

    def split(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Split flat state s (B, 4) → q (B, 2), p (B, 2)."""
        return s[:, : self.Q_DIM], s[:, self.Q_DIM :]

    @staticmethod
    def encode_q(q: torch.Tensor) -> torch.Tensor:
        """Identity — (x, y) has no periodicity to encode, unlike θ."""
        return q

    def H(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return self.hamiltonian(self.encode_q(q), p)

    def _r_input(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor | None:
        return torch.cat([self.encode_q(q), p], dim=-1) if self.state_dep_r else None

    # ── Dynamics (RK4) ──────────────────────────────────────────────────────

    @torch.enable_grad()
    def _dynamics(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(J − R(z)) ∇H at z = (q, p), written blockwise for canonical J:

            q̇ = ∂H/∂p,   ṗ = −∂H/∂q − R_pp(z) ∂H/∂p + B u
        """
        q_ = q.clone().requires_grad_(True)
        p_ = p.clone().requires_grad_(True)
        H_val = self.H(q_, p_).sum()
        g_q, g_p = torch.autograd.grad(H_val, [q_, p_], create_graph=self.training)
        dq = g_p
        dp = -g_q
        if self._has_dissipation:
            R_pp = self.get_R_pp(self._r_input(q, p))
            dp = dp - self._apply_R_pp(R_pp, g_p)
        Bu = u @ self.get_b().T  # (B, P_DIM)
        dp = dp + Bu
        return dq, dp

    def _rk4_step(
        self, q: torch.Tensor, p: torch.Tensor, u: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classic 4-stage explicit RK4 on the full field (J − R(z))∇H + Bu."""
        dq1, dp1 = self._dynamics(q, p, u)
        dq2, dp2 = self._dynamics(q + 0.5 * dt * dq1, p + 0.5 * dt * dp1, u)
        dq3, dp3 = self._dynamics(q + 0.5 * dt * dq2, p + 0.5 * dt * dp2, u)
        dq4, dp4 = self._dynamics(q + dt * dq3, p + dt * dp3, u)
        q_next = q + (dt / 6.0) * (dq1 + 2 * dq2 + 2 * dq3 + dq4)
        p_next = p + (dt / 6.0) * (dp1 + 2 * dp2 + 2 * dp3 + dp4)
        return q_next, p_next

    # ── Dynamics (leapfrog) ─────────────────────────────────────────────────

    @torch.enable_grad()
    def _grad_V(self, q: torch.Tensor) -> torch.Tensor:
        """∇V(q) alone — skips the kinetic net entirely (separable H only)."""
        q_ = q.clone().requires_grad_(True)
        V_val = self.hamiltonian.potential(self.encode_q(q_)).sum()
        return torch.autograd.grad(V_val, q_, create_graph=self.training)[0]

    @torch.enable_grad()
    def _grad_T(self, p: torch.Tensor) -> torch.Tensor:
        """∇T(p) alone — skips the potential net entirely (separable H only)."""
        p_ = p.clone().requires_grad_(True)
        T_val = self.hamiltonian.kinetic(p_).sum()
        return torch.autograd.grad(T_val, p_, create_graph=self.training)[0]

    def _dissipation_substep(
        self, q: torch.Tensor, p: torch.Tensor, tau: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Substep of the dissipative flow ż = −R∇H over (possibly negative) time tau.

        See ``StatePHGN._dissipation_substep`` for the exactness discussion —
        identical here, just over a 2-vector momentum.
        """
        kin = self.hamiltonian.kinetic
        R_pp = self.get_R_pp(self._r_input(q, p))
        if isinstance(kin, QuadraticKinetic):
            A = R_pp @ kin.M_inv()
            if A.dim() == 2:
                return q, p @ torch.matrix_exp(-tau * A).T
            return q, (torch.matrix_exp(-tau * A) @ p.unsqueeze(-1)).squeeze(-1)
        g_T = self._grad_T(p)
        if R_pp.dim() == 2:
            return q, p - tau * g_T @ R_pp  # R_pp symmetric
        return q, p - tau * (R_pp @ g_T.unsqueeze(-1)).squeeze(-1)

    def _leapfrog_step(
        self, q: torch.Tensor, p: torch.Tensor, u: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strang split: D(dt/2) ∘ Leapfrog(dt) ∘ D(dt/2). See ``StatePHGN._leapfrog_step``."""
        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, dt / 2)

        Bu = u @ self.get_b().T  # constant force on p (zero-order hold)
        p = p - (dt / 2) * self._grad_V(q) + (dt / 2) * Bu
        q = q + dt * self._grad_T(p)
        p = p - (dt / 2) * self._grad_V(q) + (dt / 2) * Bu

        if self._has_dissipation:
            q, p = self._dissipation_substep(q, p, dt / 2)
        return q, p

    # ── Public step ─────────────────────────────────────────────────────────

    @torch.enable_grad()
    def step(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        u: torch.Tensor,
        dt: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One integration step of dz/dt = (J − R) ∇H + control.

        Dispatches on self.integrator: 'rk4' (classic 4-stage, works for any
        structure) or 'leapfrog' (Strang-split symplectic Störmer-Verlet;
        requires separable H).
        """
        if dt is None:
            dt = self.dt
        if self.integrator == "leapfrog":
            return self._leapfrog_step(q, p, u, dt)
        return self._rk4_step(q, p, u, dt)


# ---------------------------------------------------------------------------
# WorldModel — autoencoder + dynamics, one checkpoint
# ---------------------------------------------------------------------------


class WorldModel(nn.Module):
    """LSTM autoencoder + port-Hamiltonian dynamics, saved/loaded as one file.

    ``dynamics`` is None after Phase 1 only; a complete world model has both.
    ``data_config`` records how the training data was collected (img_size,
    max_steps, epsilon, energy_k, damping, ...) so downstream consumers can
    reproduce matching episodes without out-of-band hyperparameters.
    """

    def __init__(
        self,
        autoencoder: TemporalAutoencoder,
        dynamics: HamiltonianFlowModel | None = None,
        data_config: dict | None = None,
    ):
        super().__init__()
        self.autoencoder = autoencoder
        self.dynamics = dynamics
        self.data_config = dict(data_config or {})

    @property
    def latent_dim(self) -> int:
        return self.autoencoder.latent_dim

    @torch.no_grad()
    def dream(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        n_context: int,
        n_steps: int | None = None,
    ) -> torch.Tensor:
        """Encode n_context frames, roll out dynamics, decode back to pixels.

        Pipeline per dreamed step k:
            u = actions[n_context - 1 + k]
            (q, p) = dynamics.controlled_step(q, p, u)
            h_pred = dynamics.decode(q, p)              [phi^{-1}]
            frame  = autoencoder.decode_latent(h_pred)  [f_psi → decoder]

        Args:
            frames:    (T+1, C, H, W) ground-truth frames (any device)
            actions:   (T,) actions
            n_context: frames fed to the LSTM encoder before dreaming
            n_steps:   rollout length; clipped to the available actions
                       (None = as far as the actions allow)

        Returns:
            (n, C, H, W) dreamed frames on CPU; n may be 0 if no actions remain.
        """
        if self.dynamics is None:
            raise RuntimeError("WorldModel has no dynamics — Phase 2 has not been trained.")
        device = next(self.autoencoder.parameters()).device

        ctx = frames[:n_context].unsqueeze(0).to(device)     # (1, n_context, C, H, W)
        mu_ctx, _ = self.autoencoder.encoder.forward_all(ctx)
        h = mu_ctx[:, -1]                                     # (1, latent_dim)
        q, p = self.dynamics.encode(h)

        max_steps = len(actions) - (n_context - 1)
        n = max_steps if n_steps is None else min(n_steps, max_steps)

        dreamed = []
        for k in range(max(n, 0)):
            u = actions[n_context - 1 + k].view(1, 1).to(device=device, dtype=torch.float32)
            q, p = self.dynamics.controlled_step(q, p, u)
            h_pred = self.dynamics.decode(q, p)
            dreamed.append(self.autoencoder.decode_latent(h_pred).squeeze(0).cpu())

        if not dreamed:
            C, H, W = frames.shape[1:]
            return torch.empty(0, C, H, W)
        return torch.stack(dreamed)

    @torch.no_grad()
    def dream_autoencoder_only(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        n_context: int,
        n_steps: int | None = None,
        max_context_len: int = 0,
    ) -> torch.Tensor:
        """Dynamics-free counterpart to ``dream()`` — no HamiltonianFlowModel needed.

        Rolls forward using only the autoencoder's own next_frame_decoder,
        re-encoding each predicted frame to get the next h (see
        ``TemporalAutoencoder.dream_frames``). Usable whenever
        ``self.dynamics is None`` (the autoencoder-only baseline), and also
        on a full model to see what the autoencoder alone would have
        predicted.

        Args:
            frames:    (T+1, C, H, W) ground-truth frames (any device)
            actions:   (T,) actions
            n_context: frames fed to the encoder before dreaming
            n_steps:   rollout length; clipped to the available actions
            max_context_len: sliding re-encode window (0 = full growing buffer)

        Returns:
            (n, C, H, W) dreamed frames on CPU; n may be 0 if no actions remain.
        """
        return self.autoencoder.dream_frames(
            context_frames=frames[:n_context],
            actions=actions,
            n_steps=n_steps,
            max_context_len=max_context_len,
        )

    def save(
        self,
        run_dir,
        stem: str,
        hparams: dict,
        metrics: dict,
        epoch: int,
    ) -> None:
        from hamilton_rl.checkpoint import save_world_model

        save_world_model(run_dir, stem, self, hparams, metrics, epoch)

    @classmethod
    def load(cls, path, device: torch.device | None = None) -> "WorldModel":
        from hamilton_rl.checkpoint import load_world_model

        return load_world_model(path, device)
