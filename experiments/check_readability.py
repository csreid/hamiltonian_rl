"""Can the stage-1 encoder read each position coordinate from a frame at all?

Supervised diagnostic for ``two_stage.py`` (uses ground truth, so it is not part
of the pipeline): trains the same ``FrameEncoder`` to regress every true
position coordinate from one rendered frame. Flat coordinates are regressed
standardised; angles as (cos θ, sin θ). Positions come from the env's
``sample_positions`` and are rendered on the fly, like jitter pairs.

If this can't get a coordinate right, contrastive stage 1 can't either and the
fix is in rendering/architecture (--img-size, the env's draw settings). If it
can, a stage-1 failure on that coordinate is the contrastive objective's.

Reported on a fixed held-out sample:
  flat coordinate j   r2_q<j>
  angle j             r2_q<j> of (cos, sin); err_rad_q<j> mean |angle error|;
                      err_mod_pi_rad_q<j> the same ignoring front/back (axis only);
                      flip_frac_q<j> fraction of errors > π/2. Small mod-π error
                      but large flip_frac = the body's orientation is readable
                      but not which end is the front.

Run (workstation):
    just run experiments/check_readability.py --env car --env-kw draw_scale=3
"""

from __future__ import annotations

import os
import sys

import click
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.envs import ENVS, make_env  # noqa: E402
from experiments.pendulum_two_stage import FrameEncoder  # noqa: E402
from experiments.two_stage import YamlMapping, wrap  # noqa: E402
from hamilton_rl.checkpoint import make_run_dir  # noqa: E402


def targets(q: torch.Tensor, periodic, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    cols = []
    for j, c in enumerate(periodic):
        cols += [torch.cos(q[:, j : j + 1]), torch.sin(q[:, j : j + 1])] if c else [(q[:, j : j + 1] - mean[j]) / std[j]]
    return torch.cat(cols, 1)


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(1.0 - ((y - yhat) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


@click.command()
@click.option("--env", "env_name", type=click.Choice(sorted(ENVS)), default="car", show_default=True)
@click.option("--env-kw", type=YamlMapping(), default="{}", show_default=True, help="e.g. draw_scale=3")
@click.option("--img-size", type=int, default=64, show_default=True)
@click.option("--pixel-noise", type=float, default=0.0, show_default=True)
@click.option("--steps", type=int, default=3000, show_default=True)
@click.option("--batch-size", type=int, default=256, show_default=True)
@click.option("--lr", type=float, default=1e-3, show_default=True)
@click.option("--n-eval", type=int, default=4096, show_default=True)
@click.option("--eval-every", type=int, default=250, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
def main(**kw):
    sys.stdout.reconfigure(line_buffering=True)
    env = make_env(kw["env_name"], **kw["env_kw"])
    kw["env_kw"] = env.params()
    torch.manual_seed(kw["seed"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(kw["seed"])
    per = env.periodic

    def frames(q):
        x = torch.cat([env.render(c.to(dev), kw["img_size"]) for c in q.split(2048)])
        return x + kw["pixel_noise"] * torch.randn_like(x) if kw["pixel_noise"] > 0 else x

    ref = env.sample_positions(8192, g)
    mean, std = ref.mean(0), ref.std(0).clamp_min(1e-6)
    q_eval = env.sample_positions(kw["n_eval"], torch.Generator().manual_seed(kw["seed"] + 999))
    y_eval = targets(q_eval, per, mean, std)

    n_out = sum(2 if c else 1 for c in per)
    enc = FrameEncoder(3, n_out, img_size=kw["img_size"]).to(dev)
    with torch.no_grad():
        enc.x_mean.copy_(frames(ref).mean(0))
    opt = torch.optim.AdamW(enc.parameters(), lr=kw["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, kw["steps"])

    @torch.no_grad()
    def evaluate() -> dict:
        enc.eval()
        yhat = torch.cat([enc(frames(c)).cpu() for c in q_eval.split(2048)]).numpy()
        enc.train()
        y, qn, out, col = y_eval.numpy(), q_eval.numpy(), {}, 0
        for j, c in enumerate(per):
            w = 2 if c else 1
            out[f"r2_q{j}"] = r2(y[:, col : col + w], yhat[:, col : col + w])
            if c:
                err = np.abs(wrap(np.arctan2(yhat[:, col + 1], yhat[:, col]) - qn[:, j]))
                out[f"err_rad_q{j}"] = float(err.mean())
                out[f"err_mod_pi_rad_q{j}"] = float(np.minimum(err, np.pi - err).mean())
                out[f"flip_frac_q{j}"] = float((err > np.pi / 2).mean())
            col += w
        return out

    rep = {}
    for step in tqdm(range(kw["steps"]), desc=f"Reading {env.name} coordinates", dynamic_ncols=True):
        q = env.sample_positions(kw["batch_size"], g)
        loss = F.mse_loss(enc(frames(q)), targets(q, per, mean, std).to(dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % kw["eval_every"] == 0 or step + 1 == kw["steps"]:
            rep = evaluate()
            tqdm.write(f"  step {step + 1}: loss {loss.item():.4f}  " + "  ".join(f"{k} {v:.4f}" for k, v in rep.items()))

    run_dir = make_run_dir(f"readability_{env.name}")
    (run_dir / "results.yaml").write_text(yaml.dump({"hparams": kw, "results": rep}, sort_keys=False))
    print("\nResults:\n" + yaml.dump(rep, sort_keys=False) + f"Wrote {run_dir}")


if __name__ == "__main__":
    main()
