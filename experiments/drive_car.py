"""Drive the car env by hand to sanity-check its dynamics.

    PYTHONPATH=. uv run python experiments/drive_car.py

Controls: W/Up = throttle, S/Down = brake/reverse, A/Left = steer left,
D/Right = steer right, R = reset, Esc/Q = quit. Steering input is smoothed so
keyboard feels less binary. HUD shows speed, slip angle (angle between heading
and velocity — large means drifting) and energy.
"""

from __future__ import annotations

import numpy as np
import pygame
import torch

from data.car import _DT, CarPixelEnv, H_true, body_velocity

WINDOW = 700
STEER_RATE = 6.0  # full-lock per second when key held
STEER_RETURN = 8.0  # per second self-centering


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WINDOW, WINDOW))
    pygame.display.set_caption("car")
    font = pygame.font.SysFont("monospace", 16)
    clock = pygame.time.Clock()

    env = CarPixelEnv(img_size=64, render_px=WINDOW)
    env.reset()
    steer = 0.0
    trail: list[tuple[float, float]] = []
    scale = WINDOW / (2 * env.half_extent)

    def to_screen(x: float, y: float) -> tuple[int, int]:
        return int((x + env.half_extent) * scale), int((env.half_extent - y) * scale)

    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in (pygame.K_ESCAPE, pygame.K_q)):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                env.reset()
                trail.clear()
                steer = 0.0

        keys = pygame.key.get_pressed()
        throttle = float(keys[pygame.K_w] or keys[pygame.K_UP]) - float(keys[pygame.K_s] or keys[pygame.K_DOWN])
        target = float(keys[pygame.K_a] or keys[pygame.K_LEFT]) - float(keys[pygame.K_d] or keys[pygame.K_RIGHT])
        if target != 0.0:
            steer = float(np.clip(steer + target * STEER_RATE * _DT, -1.0, 1.0))
        else:
            steer = float(np.sign(steer) * max(0.0, abs(steer) - STEER_RETURN * _DT))

        env.step(np.array([throttle, steer], dtype=np.float32))

        # background + car from the env's own renderer (no obs downsample)
        frame = env._render_frame()  # (H, W, 3)
        screen.blit(pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2))), (0, 0))

        trail.append(to_screen(*env.state[:2]))
        trail[:] = trail[-200:]
        if len(trail) > 1:
            pygame.draw.lines(screen, (170, 170, 170), False, trail, 2)
        # arena boundary (where the wall starts engaging)
        tl, br = to_screen(-env.L, env.L), to_screen(env.L, -env.L)
        pygame.draw.rect(screen, (120, 120, 120), (*tl, br[0] - tl[0], br[1] - tl[1]), 1)

        q = torch.as_tensor(env.state[None, :3])
        p = torch.as_tensor(env.state[None, 3:])
        u, v, r = body_velocity(q, p)[0].tolist()
        speed = float(np.hypot(u, v))
        slip = float(np.degrees(np.arctan2(v, u))) if speed > 0.3 else 0.0
        lines = [
            f"speed {speed:5.2f}  yaw rate {r:5.2f}",
            f"slip angle {slip:6.1f} deg",
            f"throttle {throttle:+.0f}  steer {steer:+.2f}",
            f"H {H_true(q, p).item():6.2f}",
        ]
        for i, line in enumerate(lines):
            screen.blit(font.render(line, True, (0, 0, 0)), (8, 8 + 18 * i))

        pygame.display.flip()
        clock.tick(round(1 / _DT))  # real time: one env step per frame

    pygame.quit()


if __name__ == "__main__":
    main()
