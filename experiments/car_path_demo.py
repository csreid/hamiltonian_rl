"""Draw a path; MPPI drives the car along it as fast as it can.

    PYTHONPATH=. uv run python experiments/car_path_demo.py                       # analytic model
    PYTHONPATH=. uv run python experiments/car_path_demo.py --model models/two_stage_car_encoded/<run>

Controls: drag with the left mouse button to draw a path (end it near its start
for a closed, timed loop). Space = drive it (then pause/resume playback),
R = replay, C = clear, M = switch planner model and re-drive (when a run is
loaded), Esc/Q = quit.

Driving is simulated to completion first (an open path to its end, a loop for
one lap, either capped at --max-time seconds), with a progress line while it
plans, then played back at real time regardless of how long planning took.

The world is always the true simulator (``data.car.analytic_car_step``). At
every step MPPI samples action sequences, imagines them through a planning
model, scores them, and applies only the first action (receding horizon):

  truth    the analytic car model, planning from the true state.
  learned  a ``two_stage.py`` run's stage-2 ``HamiltonianFlowModel``, which
           lives in the stage-1 chart. The planner sees pixels only: the
           current q̂ is the encoder's reading of the rendered frame, p̂ a
           backward difference of the last two q̂ (angle unwrapped), and the
           drawn path is moved into the chart by encoding renders of the car
           placed along it, heading along the path.

Cost per candidate: lateral deviation from the path (squared, in lane-widths),
an extra penalty for every step outside the lane, a reward for arc length
gained along the path by the end of the horizon, and a small action-smoothness
term. Arc length is measured in the planner's own coordinates and converted
to metres by the path's chart/world length ratio, so the same weights work
for both models. The nearest path point is searched in a window around the
current progress, so a self-crossing path can't be shortcut.

The planned mean trajectory is drawn in orange; in learned mode it is mapped
back to the screen by an affine fit between the path's chart and world points.
"""

from __future__ import annotations
from __future__ import annotations

import time
from pathlib import Path

import click
import numpy as np
import pygame
import torch

from data.car import _DT, CAR_LENGTH, CAR_WIDTH
from data.envs import make_env
from experiments.car_path_core import LearnedPlanner, PathFollower, Track, TruthPlanner, simulate as drive_offline

WINDOW = 700

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


@click.command()
@click.option("--model", "run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=None,
              help="A two_stage.py car run directory to plan with (default: analytic model only)")
@click.option("--horizon", type=int, default=30, show_default=True, help="Planning horizon (steps of 0.05 s)")
@click.option("--samples", type=int, default=512, show_default=True)
@click.option("--iterations", type=int, default=2, show_default=True)
@click.option("--noise", type=float, default=0.5, show_default=True, help="MPPI action noise std")
@click.option("--temperature", type=float, default=0.3, show_default=True, help="On std-normalised costs")
@click.option("--lane-width", type=float, default=0.3, show_default=True, help="Half-width of the lane (m)")
@click.option("--w-lateral", type=float, default=1.0, show_default=True)
@click.option("--w-off", type=float, default=20.0, show_default=True)
@click.option("--w-progress", type=float, default=10.0, show_default=True, help="Per metre of progress")
@click.option("--w-smooth", type=float, default=0.1, show_default=True)
@click.option("--max-time", type=float, default=60.0, show_default=True, help="Simulated-time cap per drive (s)")
@click.option("--seed", type=int, default=0, show_default=True)
def main(run_dir, **kw):
    torch.manual_seed(kw["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_kw = {}
    if run_dir is not None:
        env_kw = torch.load(run_dir / "dynamics.pt", map_location="cpu").get("env_kw", {})
    env = make_env("car", **env_kw)
    planners = [TruthPlanner(env, device)]
    if run_dir is not None:
        try:
            planners.append(LearnedPlanner(run_dir, env, device))
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="'--model'") from e
    which = len(planners) - 1  # start with the learned model when one is given

    pygame.init()
    screen = pygame.display.set_mode((WINDOW, WINDOW))
    pygame.display.set_caption("car path MPPI")
    font = pygame.font.SysFont("monospace", 15)
    clock = pygame.time.Clock()
    half = env.wall_L + env.margin
    scale = WINDOW / (2 * half)

    def to_screen(x, y):
        return int((x + half) * scale), int((half - y) * scale)

    def to_world(px, py):
        return px / scale - half, half - py / scale

    def draw_text(lines):
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, (0, 0, 0)), (8, 8 + 17 * i))

    def draw_background(track: Track | None, drawn):
        screen.fill((255, 255, 255))
        tl, br = to_screen(-env.wall_L, env.wall_L), to_screen(env.wall_L, -env.wall_L)
        pygame.draw.rect(screen, (150, 150, 150), (*tl, br[0] - tl[0], br[1] - tl[1]), 1)
        if track is not None:
            pts = [to_screen(*p) for p in track.world]
            pygame.draw.lines(screen, (225, 235, 250), track.closed, pts, max(1, int(2 * kw["lane_width"] * scale)))
            pygame.draw.lines(screen, (120, 150, 220), track.closed, pts, 2)
        elif len(drawn) > 1:
            pygame.draw.lines(screen, (120, 150, 220), False, [to_screen(*p) for p in drawn], 2)

    def draw_car(state):
        x, y, th = state[:3]
        c, s = np.cos(th), np.sin(th)
        hl, hw = CAR_LENGTH / 2, CAR_WIDTH / 2

        def corner(lx, ly):
            return to_screen(x + c * lx - s * ly, y + s * lx + c * ly)

        pygame.draw.polygon(screen, (30, 30, 180), [corner(hl, hw), corner(-hl, hw), corner(-hl, -hw), corner(hl, -hw)])
        f = hl * 0.3
        pygame.draw.polygon(screen, (200, 40, 40), [corner(hl, hw), corner(hl - f, hw), corner(hl - f, -hw), corner(hl, -hw)])

    def simulate(drawn) -> tuple[Track, list[dict]] | None:
        """Drive the whole path offline. Returns None if aborted (Esc, or window closed)."""
        planner = planners[which]
        track = Track(drawn)
        follower = PathFollower(planner, track, kw, device)
        t_wall = time.perf_counter()

        def progress(fl: PathFollower) -> bool:  # keep the window alive and show progress
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.event.post(ev)  # let the main loop see it and exit
                    return False
                if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                    return False
            draw_background(track, drawn)
            draw_car(fl.state)
            draw_text([f"driving with {planner.name}: {100 * fl.progress_frac():3.0f}%   "
                       f"sim {fl.steps * _DT:5.1f} s   wall {time.perf_counter() - t_wall:5.1f} s",
                       "esc: abort"])
            pygame.display.flip()
            return True

        frames = drive_offline(follower, kw["max_time"], progress)
        return None if not frames else (track, frames)

    drawn: list[tuple[float, float]] = []
    track: Track | None = None
    frames: list[dict] = []
    play_idx, playing, drawing = 0, False, False
    result_name = ""

    def drive():
        nonlocal track, frames, play_idx, playing, result_name
        if len(drawn) < 2:
            return
        out = simulate(drawn)
        if out is not None:
            track, frames = out
            play_idx, playing, result_name = 0, True, planners[which].name

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                drawn, track, frames, playing, drawing = [to_world(*ev.pos)], None, [], False, True
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                drawing = False
            elif ev.type == pygame.MOUSEMOTION and drawing:
                w = to_world(*ev.pos)
                if np.hypot(w[0] - drawn[-1][0], w[1] - drawn[-1][1]) > 0.05:
                    drawn.append(w)
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    if not frames:
                        drive()
                    elif play_idx >= len(frames) - 1:
                        play_idx, playing = 0, True
                    else:
                        playing = not playing
                elif ev.key == pygame.K_r and frames:
                    play_idx, playing = 0, True
                elif ev.key == pygame.K_c:
                    drawn, track, frames, playing = [], None, [], False
                elif ev.key == pygame.K_m and len(planners) > 1:
                    which = 1 - which
                    if drawn and len(drawn) > 1:
                        frames = []
                        drive()

        draw_background(track, drawn)
        if frames:
            fr = frames[play_idx]
            trail = [to_screen(*f["state"][:2]) for f in frames[max(0, play_idx - 400): play_idx + 1]]
            if len(trail) > 1:
                pygame.draw.lines(screen, (170, 170, 170), False, trail, 2)
            if fr["plan"] is not None and len(fr["plan"]) > 1:
                pygame.draw.lines(screen, (240, 140, 30), False, [to_screen(*p) for p in fr["plan"]], 2)
            draw_car(fr["state"])
            last = frames[-1]
            lines = [
                f"planner {result_name:8s} plan {fr['plan_ms']:5.0f} ms/step",
                f"t {fr['t']:6.2f} s   speed {fr['speed']:4.1f} m/s",
                f"off path {fr['dev']:4.2f} m",
            ]
            if track.closed:
                lines.append(f"lap: {last['laps'][0]:.2f} s" if last["laps"] else f"no lap in {last['t']:.1f} s")
            else:
                lines.append(f"finished in {last['t']:.2f} s" if last.get("finished") else f"not finished in {last['t']:.1f} s")
            if not playing:
                lines.append("paused (space)" if play_idx < len(frames) - 1 else "done: space/r replay, m switch planner")
            draw_text(lines)
            if playing:
                play_idx = min(play_idx + 1, len(frames) - 1)
                playing = play_idx < len(frames) - 1
        else:
            names = "/".join(pl.name for pl in planners)
            draw_text(["drag to draw a path (end near the start for a loop)",
                       f"space: drive   c: clear   m: switch planner ({names})   q: quit",
                       f"planner: {planners[which].name}"])

        pygame.display.flip()
        clock.tick(round(1 / _DT))  # playback at real time: one recorded step per frame

    pygame.quit()


if __name__ == "__main__":
    main()
