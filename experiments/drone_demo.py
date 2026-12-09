"""Fly the drone env with the data-collection controller and write a gif of the
onboard camera next to the overview camera, plus an energy trace.

    PYTHONPATH=. uv run python experiments/drone_demo.py --out drone.gif

On a headless machine MuJoCo renders through EGL (MUJOCO_GL=egl, the default
set by data.drone); use MUJOCO_GL=osmesa if EGL is unavailable.
"""

from __future__ import annotations

import time

import click
import numpy as np
import torch
from PIL import Image

from data import drone as D


@click.command()
@click.option("--out", default="drone.gif", show_default=True)
@click.option("--steps", default=200, show_default=True)
@click.option("--img-size", default=64, show_default=True, help="FPV observation size (what models see)")
@click.option("--view-size", default=256, show_default=True, help="size of each panel in the gif")
@click.option("--seed", default=0, show_default=True)
def main(out: str, steps: int, img_size: int, view_size: int, seed: int) -> None:
    torch.manual_seed(seed)
    S, A = D.collect_controlled_rollouts(1, steps)
    q = S[0, :, :6].numpy()

    obs_r = D.DroneRenderer(img_size)
    t0 = time.time()
    fpv_obs = obs_r.render(q, "fpv")
    print(f"FPV {img_size}px: {len(q) / (time.time() - t0):.0f} frames/s")
    view_r = D.DroneRenderer(view_size)
    overview = view_r.render(q, "overview")
    fpv_big = view_r.render(q, "fpv")

    # panels: overview | full-res FPV | the model's img_size observation (nearest upscale)
    up = np.repeat(np.repeat(fpv_obs, view_size // img_size, 1), view_size // img_size, 2)
    frames = [Image.fromarray(np.concatenate([o, f, u], 1)) for o, f, u in zip(overview, fpv_big, up)]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(D._DT * 1000), loop=0)
    print(f"wrote {out} ({len(frames)} frames)")

    s = S[0].double()
    H = D.H_true(s[:, :3], s[:, 6:9], s[:, 9:])
    tilt = np.degrees(np.abs(q[:, 3:5]).max())
    print(f"energy {H.min():.2f}..{H.max():.2f}  max tilt {tilt:.1f}°  "
          f"xyz range {q[:, :3].min(0).round(2)}..{q[:, :3].max(0).round(2)}")
    obs_r.close()
    view_r.close()


if __name__ == "__main__":
    main()
