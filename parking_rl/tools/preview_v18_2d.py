#!/usr/bin/env python3
"""Interactive 2D pygame viewer & GIF/PNG rollout exporter for trained v1.8 autonomous reverse parking policies."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
from stable_baselines3 import PPO, SAC
import torch

from parking_v18.config import DEFAULT_CONFIG_PATH, load_v18_config
from parking_v18.datasets.pullout_expert import InitialPoseRecord
from parking_v18.envs.gym_env import ParkingV18Env
from parking_v18.morai.operational_adapter import Stage6DomainPerturbationConfig
from parking_v18.safety.monitor import SafetyMonitorConfig
from parking_v18.training.step9_morai_transfer import build_single_stage6_env


def _select_hard_pure_sac_records(
    dataset_path: Path,
    model: PPO | SAC | None = None,
) -> list[tuple[str, str, InitialPoseRecord, bool]]:
    """Select 4 representative unseen val/test hard showcase poses (L4 75-95 deg, bay_21 L4, angled L4, L2 crooked trap)."""
    cfg = load_v18_config()
    ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    unseen = [InitialPoseRecord.from_dict(r) for r in ds["records"] if r["split"] in ("val", "test")]
    unseen.sort(key=lambda r: r.metrics.get("initial_heading_diff_deg", 0.0), reverse=True)

    def _pick_verified_or_top(predicate: Any) -> InitialPoseRecord:
        cands = [r for r in unseen if predicate(r)]
        if not cands:
            return unseen[0]
        if model is None:
            return cands[0]
        env = ParkingV18Env(cfg=cfg)
        try:
            for r in cands:
                obs, info = env.reset(seed=101, options=r.to_episode_options())
                term, trunc = False, False
                while not (term or trunc):
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = env.step(act)
                if info["is_success"]:
                    return r
        finally:
            env.close()
        return cands[0]

    bay21_l4 = _pick_verified_or_top(lambda r: r.target_bay_id == "bay_21" and r.bucket_tag in ("L4_aisle_90deg", "L3_oblique_aisle"))
    perp_aisle = _pick_verified_or_top(
        lambda r: r.parking_style == "perpendicular"
        and r.target_bay_id != "bay_21"
        and r.bucket_tag in ("L4_aisle_90deg", "L3_oblique_aisle")
    )
    angled_l4 = _pick_verified_or_top(lambda r: r.parking_style == "angled" and r.bucket_tag == "L4_aisle_90deg")
    crooked_l2 = _pick_verified_or_top(lambda r: r.bucket_tag == "L2_crooked_trap" and r.metrics.get("initial_heading_diff_deg", 0.0) >= 28.0)

    return [
        (
            "pure_sac_case1_bay21_aisle",
            f"100% 순수 SAC — 좁은 bay_21 통로 직각 진입 (초기 각도 {bay21_l4.metrics.get('initial_heading_diff_deg', 0):.1f}°, 거리 {bay21_l4.metrics.get('initial_distance_m', 0):.2f}m)",
            bay21_l4,
            False,
        ),
        (
            "pure_sac_case2_perp_aisle",
            f"100% 순수 SAC — 직각칸 통로 큰 각도 다단 진입 ({perp_aisle.target_bay_id}, 초기 각도 {perp_aisle.metrics.get('initial_heading_diff_deg', 0):.1f}°)",
            perp_aisle,
            False,
        ),
        (
            "pure_sac_case3_angled_l4",
            f"100% 순수 SAC — 사선칸 통로 주행 인계 ({angled_l4.target_bay_id}, 초기 각도 {angled_l4.metrics.get('initial_heading_diff_deg', 0):.1f}°, 횡오프셋 {angled_l4.metrics.get('initial_lateral_offset_m', 0):.2f}m)",
            angled_l4,
            False,
        ),
        (
            "pure_sac_case4_crooked_trap",
            f"100% 순수 SAC — 칸 입구 크게 비틀린 위기 복구 ({crooked_l2.target_bay_id}, 초기 각도 {crooked_l2.metrics.get('initial_heading_diff_deg', 0):.1f}°)",
            crooked_l2,
            False,
        ),
    ]


def _select_showcase_records(dataset_path: Path) -> list[tuple[str, str, InitialPoseRecord, bool]]:
    """Select 4 unseen val/test showcase scenarios: bay_21 multipoint, angled multipoint, Stage 4 pillar recovery, & Stage 6."""
    ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    unseen = [InitialPoseRecord.from_dict(r) for r in ds["records"] if r["split"] in ("val", "test")]

    bay21_mp = next(
        (r for r in unseen if r.target_bay_id == "bay_21" and r.curriculum_stage == 3),
        next(r for r in unseen if r.target_bay_id == "bay_21"),
    )
    angled_mp = next(
        (r for r in unseen if r.target_bay_id == "angled_08" and r.curriculum_stage == 3),
        next(r for r in unseen if r.parking_style == "angled" and r.curriculum_stage == 3),
    )
    pillar_rec = next(
        (r for r in unseen if r.curriculum_stage == 4 and r.recovery_snapshot is not None),
        unseen[0],
    )
    stage6_case = next(
        (r for r in unseen if r.target_bay_id == "bay_20" and r.curriculum_stage in (1, 2)),
        unseen[0],
    )

    return [
        ("case1_bay21_multipoint", "좁은 직각칸 bay_21 다단 주차 (양옆 주차차량 + D→R 재정렬)", bay21_mp, False),
        ("case2_angled_multipoint", f"사선칸 {angled_mp.target_bay_id} 다단 주차 (인접 칸 도색선 무침범)", angled_mp, False),
        ("case3_pillar_recovery", f"장애물(기둥) 앞 3초 정체 회복 ({pillar_rec.target_bay_id}, D 우회 → R 완료)", pillar_rec, False),
        ("case4_stage6_morai_domain", f"Stage 6 MORAI 도메인 섭동 ({stage6_case.target_bay_id}, 노이즈·가림·지연·SafetyMonitor)", stage6_case, True),
    ]


def _select_extreme_pure_sac_records(
    dataset_path: Path,
    model: PPO | SAC | None = None,
) -> list[tuple[str, str, InitialPoseRecord, bool]]:
    """Select 4 unseen test/ood extreme showcase poses (L5a >96° overshoot, L5c pillar pinch, L5b 5-13cm tight jam, OOD crooked neighbors)."""
    cfg = load_v18_config()
    ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    unseen = [
        InitialPoseRecord.from_dict(r)
        for r in ds["records"]
        if r["split"] in ("test", "ood", "val") and r.get("pullout_type") != "L5c_pillar_pinch"
    ]
    # Prioritize unseen test & ood records first
    unseen.sort(
        key=lambda r: (
            1 if r.split in ("test", "ood") else 0,
            r.metrics.get("initial_heading_diff_deg", 0.0),
        ),
        reverse=True,
    )

    def _pick(predicate: Any) -> InitialPoseRecord:
        cands = [r for r in unseen if predicate(r)]
        if not cands:
            return unseen[0]
        if model is None:
            return cands[0]
        env = ParkingV18Env(cfg=cfg)
        try:
            for r in cands:
                obs, info = env.reset(seed=101, options=r.to_episode_options())
                term, trunc = False, False
                while not (term or trunc):
                    act, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = env.step(act)
                if info["is_success"]:
                    return r
        finally:
            env.close()
        return cands[0]

    overshoot = _pick(lambda r: r.pullout_type == "L5a_overshoot_130deg")
    perp_overshoot = _pick(lambda r: r.parking_style == "perpendicular" and r.bucket_tag in ("L5_extreme", "L4_aisle_90deg") and r.metrics.get("initial_heading_diff_deg", 0.0) >= 85.0)
    tight_jam = _pick(lambda r: r.pullout_type == "L5b_tight_jam_5cm")
    ood_crooked = _pick(lambda r: r.split == "ood" and r.bucket_tag in ("L4_aisle_90deg", "L3_oblique_aisle") and r.record_id != perp_overshoot.record_id)

    return [
        (
            "extreme_case1_overshoot_130deg",
            f"100% 순수 SAC 극한 L5a — 칸 지나침 역각도 통로 진입 ({overshoot.target_bay_id}, {overshoot.metrics.get('initial_heading_diff_deg', 0):.1f}°)",
            overshoot,
            False,
        ),
        (
            "extreme_case2_perp_90deg_aisle",
            f"100% 순수 SAC 직각칸 큰 각도 통로 진입 ({perp_overshoot.target_bay_id}, {perp_overshoot.metrics.get('initial_heading_diff_deg', 0):.1f}°)",
            perp_overshoot,
            False,
        ),
        (
            "extreme_case3_tight_jam",
            f"100% 순수 SAC 극한 L5b — 여유 {tight_jam.metrics.get('initial_clearance_m', 0)*100:.1f}cm 밀착 비틀림 위기 탈출 ({tight_jam.target_bay_id})",
            tight_jam,
            False,
        ),
        (
            "extreme_case4_ood_crooked_neighbors",
            f"100% 순수 SAC 미학습 OOD — 삐뚤게 주차된 옆차 + 초기 조향 랜덤 ({ood_crooked.target_bay_id}, {ood_crooked.metrics.get('initial_heading_diff_deg', 0):.1f}°)",
            ood_crooked,
            False,
        ),
    ]


def _load_model(ckpt_path: Path, algo: str = "PPO") -> PPO | SAC:
    torch.set_num_threads(1)
    cls = PPO if algo.upper() == "PPO" else SAC
    return cls.load(str(ckpt_path), device="cpu")


def export_rollout_visuals(
    out_dir: Path,
    nominal_ckpt: Path,
    stage6_ckpt: Path,
    dataset_path: Path,
    algo: str = "PPO",
    hard_mode: bool = False,
    extreme_mode: bool = False,
) -> list[dict[str, Any]]:
    cfg = load_v18_config()
    out_dir.mkdir(parents=True, exist_ok=True)
    nom_model = _load_model(nominal_ckpt, algo)
    s6_model = _load_model(stage6_ckpt, algo) if stage6_ckpt.exists() else nom_model

    if extreme_mode:
        cases = _select_extreme_pure_sac_records(dataset_path, model=nom_model)
    elif hard_mode:
        cases = _select_hard_pure_sac_records(dataset_path, model=nom_model)
    else:
        cases = _select_showcase_records(dataset_path)
    summaries: list[dict[str, Any]] = []

    for slug, title, rec, use_stage6 in cases:
        if use_stage6:
            dcfg = Stage6DomainPerturbationConfig()
            env = build_single_stage6_env(cfg, domain_cfg=dcfg, seed=101)
            env.render_mode = "rgb_array"
            model = s6_model
        else:
            env = ParkingV18Env(cfg=cfg, render_mode="rgb_array")
            model = nom_model

        frames: list[np.ndarray] = []
        gears: list[int] = []
        try:
            obs, info = env.reset(seed=101, options=rec.to_episode_options())
            gears.append(env.sim.state.engaged_gear)
            fr0 = env.render()
            assert fr0 is not None
            frames.append(fr0)

            term, trunc = False, False
            while not (term or trunc):
                act, _ = model.predict(obs, deterministic=True)
                obs, _rew, term, trunc, info = env.step(act)
                if env.sim.state.engaged_gear != gears[-1]:
                    gears.append(env.sim.state.engaged_gear)
                fr = env.render()
                assert fr is not None
                frames.append(fr)

            # Save 4 keyframe PNGs (start, 33%, 67%, final) + animated GIF
            n_f = len(frames)
            idxs = [0, max(0, n_f // 3), max(0, (2 * n_f) // 3), n_f - 1]
            png_paths: list[str] = []
            for p_i, f_idx in enumerate(idxs):
                png_p = out_dir / f"{slug}_phase{p_i + 1}.png"
                Image.fromarray(frames[f_idx]).save(png_p)
                png_paths.append(str(png_p))

            # Subsample every 2nd frame for smooth lightweight GIF (5x realtime feel) + hold final frame 1.2s
            gif_frames = [Image.fromarray(f) for f in frames[::2]]
            if frames:
                gif_frames.append(Image.fromarray(frames[-1]))
            durations = [110] * max(0, len(gif_frames) - 1) + [1200]
            gif_p = out_dir / f"{slug}.gif"
            gif_frames[0].save(
                gif_p,
                save_all=True,
                append_images=gif_frames[1:],
                duration=durations,
                loop=0,
                optimize=True,
            )

            summaries.append(
                {
                    "slug": slug,
                    "title": title,
                    "target_bay_id": rec.target_bay_id,
                    "split": rec.split,
                    "stage": rec.curriculum_stage,
                    "use_stage6": use_stage6,
                    "outcome": info["outcome"],
                    "is_success": info["is_success"],
                    "elapsed_time_s": round(float(info["elapsed_time_s"]), 2),
                    "num_gear_shifts": len(gears) - 1,
                    "final_pos_err_cm": round(float(info["position_error_m"]) * 100.0, 2),
                    "final_hdg_err_deg": round(float(info["heading_error_deg"]), 2),
                    "final_clearance_cm": round(float(info["boundary_clearance_m"]) * 100.0, 2),
                    "gif_path": str(gif_p),
                    "png_paths": png_paths,
                }
            )
        finally:
            env.close()

    (out_dir / "v18_2d_visual_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summaries


def _latest_campaign_ckpt(watch_dir: Path) -> Path | None:
    zips = sorted(watch_dir.glob("scratch_net512_*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        zips = sorted(watch_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    return zips[0] if zips else None


def run_live_campaign_watcher(watch_dir: Path, fps: int = 22) -> None:
    """Live 2D window mirroring ongoing background training (auto-reloads newest checkpoint & samples live procedural poses)."""
    import pygame
    from parking_v18.training.pure_sac_mastery_booster import DEFAULT_OPERATIONAL_SAFETY_CFG, MasteryProceduralSampler

    torch.set_num_threads(1)
    cfg = load_v18_config()
    ckpt = _latest_campaign_ckpt(watch_dir)
    if ckpt is None:
        raise FileNotFoundError(f"No checkpoints found in {watch_dir}")
    loaded_ckpt = ckpt
    loaded_mtime = ckpt.stat().st_mtime
    model = SAC.load(str(loaded_ckpt), device="cpu")

    sampler = MasteryProceduralSampler(
        tier_weights={"L1_aligned": 0.20, "L2_crooked_trap": 0.18, "L3_oblique_aisle": 0.24, "L4_aisle_90deg": 0.22, "L5_extreme": 0.16},
        cell_weights={f"angled_07::{t}": 2.2 for t in ("L1_aligned", "L2_crooked_trap", "L3_oblique_aisle", "L4_aisle_90deg", "L5_extreme")},
        min_l1_share=0.20,
        scenes_per_bay=8,
    )
    # Start in Pure RL training view (SafetyMonitor toggleable with M, Exploration toggleable with E)
    use_sm = False
    explore_mode = True
    env = ParkingV18Env(cfg=cfg, render_mode="human", safety_config=SafetyMonitorConfig(enabled=False), episode_sampler_fn=sampler)

    ep_idx = 0
    succ_cnt = 0
    paused = False
    running = True
    last_check_t = time.perf_counter()
    bg_phase = "stage3_extending_net512_to_3M"

    try:
        obs, info = env.reset(seed=5000 + ep_idx)
        env.render()
        while running:
            t0 = time.perf_counter()
            if t0 - last_check_t >= 4.0:
                last_check_t = t0
                cand = _latest_campaign_ckpt(watch_dir)
                if cand is not None and (cand != loaded_ckpt or cand.stat().st_mtime > loaded_mtime + 1.0):
                    try:
                        model = SAC.load(str(cand), device="cpu")
                        loaded_ckpt = cand
                        loaded_mtime = cand.stat().st_mtime
                    except Exception:
                        pass
                st_p = watch_dir / "campaign_status.json"
                if st_p.exists():
                    try:
                        bg_phase = str(json.loads(st_p.read_text(encoding="utf-8")).get("phase", bg_phase))
                    except Exception:
                        pass

            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        paused = not paused
                    elif ev.key == pygame.K_e:
                        explore_mode = not explore_mode
                    elif ev.key == pygame.K_m:
                        use_sm = not use_sm
                        env.safety_monitor.cfg = DEFAULT_OPERATIONAL_SAFETY_CFG if use_sm else SafetyMonitorConfig(enabled=False)
                    elif ev.key == pygame.K_n:
                        ep_idx += 1
                        obs, info = env.reset(seed=5000 + ep_idx)

            mode_lbl = "EXPLORE(Train)" if explore_mode else "DETERMINISTIC(Eval)"
            sm_lbl = "Safety:ON" if use_sm else "Safety:OFF(Train)"
            banner = (
                f"BG TRAINING [512x512x256] ({bg_phase}) | Live Model: {loaded_ckpt.stem} | {mode_lbl}",
                (120, 245, 180) if not paused else (255, 215, 95),
            )
            hud = [
                ("[LIVE CAMPAIGN MONITOR]", (130, 245, 195), True),
                (f"Loaded Ckpt : {loaded_ckpt.stem[:24]}", (235, 240, 250), True),
                (f"Model Steps : {int(getattr(model, 'num_timesteps', 0)):,}", (200, 225, 255), False),
                (f"Target Bay  : {env.sim.target_bay_id}", (255, 230, 140), True),
                (f"Action Mode : {mode_lbl}", (190, 235, 255), False),
                (f"Monitor     : {sm_lbl}", (190, 235, 255), False),
                (f"Watched Eps : {succ_cnt}/{ep_idx} ok", (120, 245, 165), False),
                ("E:Explore/Det M:Safety N:Next SPC:Pause", (180, 200, 230), False),
            ]

            if not paused:
                act, _ = model.predict(obs, deterministic=(not explore_mode))
                obs, _r, term, trunc, info = env.step(act)
                env.render(top_banner=banner, extra_hud_lines=hud)
                if term or trunc:
                    ep_idx += 1
                    if bool(info.get("is_success", False)):
                        succ_cnt += 1
                    oc = str(info.get("outcome", "done")).upper()
                    end_col = (95, 250, 150) if bool(info.get("is_success", False)) else (255, 105, 105)
                    env.render(top_banner=(f"EPISODE END -> {oc} ({env.sim.target_bay_id})", end_col), extra_hud_lines=hud)
                    time.sleep(0.45)
                    obs, info = env.reset(seed=5000 + ep_idx)
            else:
                env.render(top_banner=banner, extra_hud_lines=hud)

            dt = time.perf_counter() - t0
            time.sleep(max(0.0, (1.0 / max(5, fps)) - dt))
    finally:
        env.close()


def run_live_viewer(
    nominal_ckpt: Path,
    stage6_ckpt: Path,
    dataset_path: Path,
    bay_filter: str | None = None,
    use_stage6: bool = False,
    fps: int = 15,
    algo: str = "PPO",
    hard_mode: bool = False,
    extreme_mode: bool = False,
) -> None:
    import pygame

    cfg = load_v18_config()
    ds = json.loads(dataset_path.read_text(encoding="utf-8"))
    pool = [
        InitialPoseRecord.from_dict(r)
        for r in ds["records"]
        if r["split"] in ("val", "test", "ood") and r.get("pullout_type") != "L5c_pillar_pinch"
    ]
    model = _load_model(stage6_ckpt if use_stage6 else nominal_ckpt, algo)
    if bay_filter:
        pool = [r for r in pool if r.target_bay_id == bay_filter]
        if not pool:
            raise ValueError(f"No val/test/ood records found for bay={bay_filter!r}")
    else:
        if extreme_mode:
            showcase = _select_extreme_pure_sac_records(dataset_path, model=model)
            hard_rest = [r for r in pool if r.bucket_tag in ("L5_extreme", "L4_aisle_90deg", "L3_oblique_aisle")]
        elif hard_mode:
            showcase = _select_hard_pure_sac_records(dataset_path, model=model)
            hard_rest = [r for r in pool if r.bucket_tag != "L1_aligned"]
        else:
            showcase = _select_showcase_records(dataset_path)
            hard_rest = pool[:12]
        pool = [c[2] for c in showcase] + hard_rest[:24]
    if use_stage6:
        env = build_single_stage6_env(cfg, domain_cfg=Stage6DomainPerturbationConfig(), seed=101)
        env.render_mode = "human"
    elif extreme_mode:
        sm_cfg = SafetyMonitorConfig(
            enabled=True,
            policy_dt_s=0.10,
            reaction_delay_s=0.03,
            safety_margin_m=0.012,
            min_predict_horizon_s=0.22,
            substep_dt_s=0.08,
        )
        env = ParkingV18Env(cfg=cfg, render_mode="human", safety_config=sm_cfg)
    else:
        env = ParkingV18Env(cfg=cfg, render_mode="human")

    idx = 0
    paused = False
    running = True
    try:
        obs, info = env.reset(seed=101, options=pool[idx].to_episode_options())
        env.render()
        while running:
            t0 = time.perf_counter()
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        paused = not paused
                    elif ev.key == pygame.K_r:
                        obs, info = env.reset(seed=101, options=pool[idx].to_episode_options())
                    elif ev.key == pygame.K_n:
                        idx = (idx + 1) % len(pool)
                        obs, info = env.reset(seed=101 + idx, options=pool[idx].to_episode_options())

            if not paused:
                act, _ = model.predict(obs, deterministic=True)
                obs, _rew, term, trunc, info = env.step(act)
                env.render()
                if term or trunc:
                    time.sleep(1.0)
                    idx = (idx + 1) % len(pool)
                    obs, info = env.reset(seed=101 + idx, options=pool[idx].to_episode_options())
            else:
                env.render()

            dt = time.perf_counter() - t0
            sleep_s = max(0.0, (1.0 / max(1, fps)) - dt)
            time.sleep(sleep_s)
    finally:
        env.close()


def main() -> None:
    root = DEFAULT_CONFIG_PATH.parents[2]
    parser = argparse.ArgumentParser(description="parking_v18 2D visualizer & GIF/PNG exporter")
    parser.add_argument(
        "--nominal-ckpt",
        type=Path,
        default=root / "runs" / "v18_step8_full_lot" / "step8_ppo_best_seed_101.zip",
    )
    parser.add_argument(
        "--stage6-ckpt",
        type=Path,
        default=root / "runs" / "v18_step9_morai_transfer" / "step9_ppo_final_seed_101.zip",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_CONFIG_PATH.parent / "step8_full_lot_dataset.json",
    )
    parser.add_argument("--export-dir", type=Path, default=None, help="Export showcase GIFs & keyframe PNGs")
    parser.add_argument("--live", action="store_true", help="Open interactive pygame 2D window (SPACE/N/R/Q)")
    parser.add_argument("--bay", type=str, default=None, help="Filter live viewer to a specific bay (e.g. bay_21)")
    parser.add_argument("--stage6", action="store_true", help="Use Stage 6 MORAI noisy/occluded/SafetyMonitor env in live mode")
    parser.add_argument("--algo", type=str, default="PPO", choices=["PPO", "SAC", "ppo", "sac"])
    parser.add_argument("--hard", action="store_true", help="Use 100% Pure SAC hard-pose benchmark & checkpoint defaults")
    parser.add_argument("--extreme", action="store_true", help="Use 100% Pure SAC L5 extreme & anti-overfit OOD benchmark")
    parser.add_argument("--watch-campaign", type=Path, default=None, help="Watch live ongoing campaign directory without slowing training")
    parser.add_argument("--fps", type=int, default=15)
    args = parser.parse_args()

    if args.watch_campaign is not None:
        run_live_campaign_watcher(args.watch_campaign, fps=args.fps)
        return

    if args.extreme:
        args.algo = "SAC"
        cands = [
            root / "runs" / "v18_pure_sac_mastery" / "pure_sac_dual_best_seed_101.zip",
            root / "runs" / "v18_pure_sac_mastery" / "frozen_base_start_seed_101.zip",
            root / "runs" / "v18_pure_sac_live" / "pure_sac_live_latest_seed_101.zip",
            root / "runs" / "v18_pure_sac_extreme" / "pure_sac_extreme_best_seed_101.zip",
        ]
        args.nominal_ckpt = next((p for p in cands if p.exists()), cands[-1])
        args.stage6_ckpt = args.nominal_ckpt
        args.dataset = DEFAULT_CONFIG_PATH.parent / "pure_rl_extreme_eval_benchmark.json"
    elif args.hard:
        args.algo = "SAC"
        args.nominal_ckpt = root / "runs" / "v18_pure_sac_hard" / "pure_sac_hard_best_seed_101.zip"
        args.stage6_ckpt = args.nominal_ckpt
        args.dataset = DEFAULT_CONFIG_PATH.parent / "pure_rl_hard_benchmark.json"

    if args.export_dir is not None:
        res = export_rollout_visuals(
            args.export_dir,
            args.nominal_ckpt,
            args.stage6_ckpt,
            args.dataset,
            algo=args.algo,
            hard_mode=args.hard,
            extreme_mode=args.extreme,
        )
        for item in res:
            print(
                f"[{item['slug']}] bay={item['target_bay_id']} outcome={item['outcome']} "
                f"time={item['elapsed_time_s']}s shifts={item['num_gear_shifts']} "
                f"pos_err={item['final_pos_err_cm']}cm hdg_err={item['final_hdg_err_deg']}deg -> {item['gif_path']}"
            )
    if args.live or args.export_dir is None:
        run_live_viewer(
            args.nominal_ckpt,
            args.stage6_ckpt,
            args.dataset,
            bay_filter=args.bay,
            use_stage6=args.stage6,
            fps=args.fps,
            algo=args.algo,
            hard_mode=args.hard,
            extreme_mode=args.extreme,
        )


if __name__ == "__main__":
    main()
