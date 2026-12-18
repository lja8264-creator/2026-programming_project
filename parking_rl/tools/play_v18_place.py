#!/usr/bin/env python3
"""Interactive 2D sandbox: place the ego car anywhere with the mouse, then let the policy park.

EDIT mode (car placement)
  Left drag        : move car (rear axle follows mouse)
  Right drag       : rotate car toward mouse
  Wheel / A,D      : rotate 5 deg (Shift: 1 deg)
  Arrows           : nudge 0.1 m (Shift: 0.02 m)
  G                : toggle initial gear (R / D)
  B / Shift+B      : next / previous target bay
  S                : next neighbour-car scene variant
  Enter / Space    : RUN the policy from this pose
RUN mode
  Space            : pause / resume
  Backspace / Esc  : back to EDIT (same start pose)
  M                : toggle safety monitor
Q                  : quit
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from parking_v18.config import load_v18_config
from parking_v18.envs.gym_env import ParkingV18Env
from parking_v18.safety.monitor import SafetyMonitorConfig
from parking_v18.training.pure_sac_mastery_booster import DEFAULT_OPERATIONAL_SAFETY_CFG, MasteryProceduralSampler
from parking_v18.vehicle.kinematics import VehicleState

DEFAULT_CKPT = Path("runs/v18_autonomous_campaign_20261213/scratch_net512_3000k_seed_105.zip")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--bay", type=str, default="bay_20")
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    import pygame

    torch.set_num_threads(1)
    cfg = load_v18_config()
    model = SAC.load(str(args.ckpt), device="cpu")
    env = ParkingV18Env(cfg=cfg, render_mode="human", safety_config=SafetyMonitorConfig(enabled=False))
    lot, vp = env.sim.layout, env.sim.vehicle_params

    pool = MasteryProceduralSampler(tier_weights={"L3_oblique_aisle": 1.0}, scenes_per_bay=8)
    pool._ensure_scene_pool(np.random.default_rng(7), lot, vp)
    bays = [b.id for b in lot.selectable_rear_bays()]
    bay_i = bays.index(args.bay) if args.bay in bays else 0
    scene_i = 3  # flanking_clean by default

    def scene_now():
        variants = pool._scene_cache[bays[bay_i]]
        return variants[scene_i % len(variants)]

    def default_pose():
        bay = lot.bay_by_id(bays[bay_i]) if hasattr(lot, "bay_by_id") else next(b for b in lot.selectable_rear_bays() if b.id == bays[bay_i])
        gx, gy, gth = bay.goal_rear_axle_pose(vp)
        # 6 m out of the bay along its axis, car pointing along the aisle
        ah = bay.aisle_heading if bay.aisle_heading is not None else gth + math.pi / 2
        return [gx + 6.0 * math.cos(gth), gy + 6.0 * math.sin(gth), ah]

    pose = default_pose()
    gear = -1
    mode = "EDIT"
    paused = False
    use_sm = False
    drag = None
    last_result = ""
    tally = [0, 0]
    ended = False

    def place_only():
        # Show a candidate pose without env.reset (which refuses colliding starts).
        _, obs_t, sc = scene_now()
        st = VehicleState(x=pose[0], y=pose[1], theta=pose[2], v=0.0, delta=0.0, engaged_gear=gear)
        env.sim.scene, env.sim.target_bay_id, env.sim.state = sc, bays[bay_i], st
        env._trajectory_xy = [(st.x, st.y)]
        env._last_outcome = "running"
        env._last_verdict = sc.check_state(st)
        return sc, st

    def reset_env():
        _, obs_t, sc = scene_now()
        st = VehicleState(x=pose[0], y=pose[1], theta=pose[2], v=0.0, delta=0.0, engaged_gear=gear)
        obs, _ = env.reset(options={"target_bay_id": bays[bay_i], "initial_state": st, "extra_obstacles": obs_t, "scene": sc})
        return obs, sc, st

    obs, sc, st = reset_env()
    env.render()
    rend = env._renderer

    def fix_camera():
        gx, gy, _ = scene_now()[2].target_bay.goal_rear_axle_pose(vp)
        rend.cam_center_override = (gx, gy)

    def px_to_world(px, py):
        scale = min(rend.map_width_px, rend.height_px) / (2.0 * rend.view_radius_m)
        cx, cy = rend.cam_center_override
        return (cx + (px - 0.5 * rend.map_width_px) / scale, cy - (py - 0.5 * rend.height_px) / scale)

    fix_camera()
    running = True
    while running:
        t0 = time.perf_counter()
        dirty = False
        mods = pygame.key.get_mods()
        fine = bool(mods & pygame.KMOD_SHIFT)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_q:
                    running = False
                elif mode == "EDIT":
                    if k in (pygame.K_RETURN, pygame.K_SPACE):
                        if sc.check_state(st).violated:
                            last_result = "start collides - move it"
                        else:
                            obs, sc, st = reset_env()
                            mode, paused, ended = "RUN", False, False
                    elif k == pygame.K_g:
                        gear = -gear; dirty = True
                    elif k == pygame.K_b:
                        bay_i = (bay_i + (-1 if fine else 1)) % len(bays)
                        pose = default_pose(); fix_camera(); dirty = True
                    elif k == pygame.K_s:
                        scene_i += 1; dirty = True
                    elif k in (pygame.K_a, pygame.K_d):
                        pose[2] += math.radians(1 if fine else 5) * (1 if k == pygame.K_a else -1); dirty = True
                    elif k in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN):
                        d = 0.02 if fine else 0.1
                        pose[0] += d * ((k == pygame.K_RIGHT) - (k == pygame.K_LEFT))
                        pose[1] += d * ((k == pygame.K_UP) - (k == pygame.K_DOWN)); dirty = True
                else:
                    if k == pygame.K_SPACE and not ended:
                        paused = not paused
                    elif k in (pygame.K_BACKSPACE, pygame.K_ESCAPE):
                        mode = "EDIT"; dirty = True
                    elif k == pygame.K_m:
                        use_sm = not use_sm
                        env.safety_monitor.cfg = DEFAULT_OPERATIONAL_SAFETY_CFG if use_sm else SafetyMonitorConfig(enabled=False)
            elif mode == "EDIT" and ev.type == pygame.MOUSEBUTTONDOWN:
                if ev.button in (1, 3) and ev.pos[0] < rend.map_width_px:
                    drag = ev.button
                elif ev.button in (4, 5):
                    pose[2] += math.radians(1 if fine else 5) * (1 if ev.button == 4 else -1); dirty = True
            elif ev.type == pygame.MOUSEBUTTONUP:
                drag = None
            elif mode == "EDIT" and ev.type == pygame.MOUSEMOTION and drag:
                wx, wy = px_to_world(*ev.pos)
                if drag == 1:
                    pose[0], pose[1] = wx, wy
                else:
                    pose[2] = math.atan2(wy - pose[1], wx - pose[0])
                dirty = True

        sm_lbl = "ON" if use_sm else "OFF"
        if mode == "EDIT":
            if dirty:
                sc, st = place_only()
            verdict = sc.check_state(st)
            clr = float(sc.exact_clearance_m(st)) if not verdict.violated else 0.0
            ok = not verdict.violated
            hud = [
                ("[EDIT] place the car", (255, 230, 140), True),
                (f"Model : {args.ckpt.stem[:26]}", (235, 240, 250), False),
                (f"Bay   : {bays[bay_i]}  scene {scene_now()[0]}", (255, 230, 140), False),
                (f"Pose  : x {pose[0]:.2f} y {pose[1]:.2f} th {math.degrees(pose[2]):.0f}", (200, 225, 255), False),
                (f"Gear  : {'R' if gear < 0 else 'D'}", (200, 225, 255), False),
                (f"Clear : {clr:.2f} m" if ok else "Clear : COLLIDING", (120, 245, 165) if ok and clr >= 0.6 else (255, 200, 90) if ok else (255, 105, 105), True),
                (f"Last  : {last_result}", (235, 240, 250), False),
                (f"Tally : {tally[0]}/{tally[1]} ok", (120, 245, 165), False),
                ("LDrag move RDrag/Wheel/A,D rot", (180, 200, 230), False),
                ("Arrows nudge G gear B bay S scene", (180, 200, 230), False),
                ("Enter: RUN   Q: quit", (180, 200, 230), False),
            ]
            env.render(top_banner=("EDIT — drag the car, Enter to run", (255, 215, 95)), extra_hud_lines=hud)
        else:
            hud = [
                ("[RUN] policy driving", (130, 245, 195), True),
                (f"Bay   : {bays[bay_i]}", (255, 230, 140), False),
                (f"Steps : {env.sim.policy_steps}", (200, 225, 255), False),
                (f"Safety: {sm_lbl}", (190, 235, 255), False),
                (f"Tally : {tally[0]}/{tally[1]} ok", (120, 245, 165), False),
                ("SPC pause  Bksp edit  M safety", (180, 200, 230), False),
            ]
            if not paused:
                act, _ = model.predict(obs, deterministic=True)
                obs, _r, term, trunc, info = env.step(act)
                if term or trunc:
                    succ = bool(info.get("is_success", False))
                    tally[0] += int(succ); tally[1] += 1
                    last_result = f"{str(info.get('outcome', 'done')).upper()} @{env.sim.policy_steps}"
                    col = (95, 250, 150) if succ else (255, 105, 105)
                    env.render(top_banner=(f"END -> {last_result}  (Backspace: edit)", col), extra_hud_lines=hud)
                    paused = ended = True
                else:
                    env.render(top_banner=(f"RUN {bays[bay_i]}", (120, 245, 180)), extra_hud_lines=hud)
            elif not ended:
                env.render(top_banner=("PAUSED", (255, 215, 95)), extra_hud_lines=hud)
        time.sleep(max(0.0, 1.0 / max(5, args.fps) - (time.perf_counter() - t0)))
    env.close()


if __name__ == "__main__":
    main()
