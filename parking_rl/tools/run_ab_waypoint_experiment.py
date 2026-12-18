#!/usr/bin/env python3
"""Isolated 1-variable Pure-SAC A/B experiment: Verified Trajectory Mid-Waypoint Snapshot Starts (15%).

Strict Scientific & v1.8 Guarantees:
  1. Zero Evaluation Leakage: VAL_79, TEST_80, OOD_158 (pure_rl_extreme_eval_benchmark.json) are NEVER
     read or used during snapshot generation or training.
  2. 100% Pure RL (0% BC, 0% Expert Actions): Planner/pilot actions are discarded after recording full
     physical & FSM snapshots (env.get_recovery_snapshot() per v1.8 Section 17.1: restores x, y, theta, v,
     delta, engaged_gear, GearFSMState, timers, and 5-step action history, zeroing ONLY elapsed_time_s).
  3. Single Variable Changed:
     - Control (A_control)        : 100% MasteryProceduralSampler
     - Candidate (B_waypoint_15%) : 85% MasteryProceduralSampler + 15% verified trajectory snapshots
     Both start from Model B (2,983,184 steps) + identical saved 1.7GB replay buffer, lr=5e-5, 160,000 steps.
"""
from __future__ import annotations

import argparse
import copy
import heapq
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch

from parking_v18.config import DEFAULT_CONFIG_PATH, load_v18_config
from parking_v18.datasets.pullout_expert import _to_goal_local, verify_pose_with_expert_pilot
from parking_v18.envs.core_sim import CoreParkingSimulator
from parking_v18.envs.gym_env import ParkingV18Env
from parking_v18.geometry.collision import TargetBayCollisionScene
from parking_v18.geometry.lot_map import ObstacleSpec, ParkingLotLayout
from parking_v18.safety.monitor import SafetyMonitorConfig
from parking_v18.training.pure_sac_extreme_generalization import (
    EXTREME_TIERS,
    _candidate_neighbor_bays,
    _spawn_safe_crooked_neighbor,
)
from parking_v18.training.pure_sac_mastery_booster import (
    DEFAULT_OPERATIONAL_SAFETY_CFG,
    MasteryProceduralSampler,
    _MixedSafetyEnvThunk,
    _eval_probe_chunk,
    sample_mastery_pose,
)
from parking_v18.training.reproducibility import save_model_with_metadata
from parking_v18.vehicle.kinematics import VehicleParams, VehicleState, wrap_angle

MACROS = [(av, ad) for av in (0.6, -0.6) for ad in (-1.0, -0.5, 0.0, 0.5, 1.0)]
HOLD_STEPS = 5


def _snap_sim(sim: CoreParkingSimulator) -> CoreParkingSimulator:
    memo = {
        id(sim.scene): sim.scene,
        id(sim.layout): sim.layout,
        id(sim.cfg): sim.cfg,
        id(sim._scene_cache): sim._scene_cache,
        id(sim.vehicle_params): sim.vehicle_params,
    }
    return copy.deepcopy(sim, memo)


def _extract_snapshots_from_actions(
    cfg: dict[str, Any],
    bay_id: str,
    init_state: VehicleState,
    obs_specs: tuple[ObstacleSpec, ...],
    actions: list[tuple[float, float]],
    num_slices: int = 8,
) -> list[dict[str, Any]] | None:
    """Replay actions in real ParkingV18Env, verify GT success, and extract full v1.8 Sec 17.1 snapshots."""
    env = ParkingV18Env(cfg=cfg, safety_config=SafetyMonitorConfig(enabled=False))
    try:
        env.reset(
            seed=101,
            options={
                "target_bay_id": bay_id,
                "initial_state": init_state.copy(),
                "extra_obstacles": obs_specs,
            },
        )
        all_snaps: list[dict[str, Any]] = [env.get_recovery_snapshot()]
        gear_flip_indices: list[int] = []
        prev_gear = env.sim.state.engaged_gear
        info: dict[str, Any] = {}
        for step_idx, act in enumerate(actions):
            _, _, term, trunc, info = env.step(act)
            if not (term or trunc):
                snap = env.get_recovery_snapshot()
                all_snaps.append(snap)
                if env.sim.state.engaged_gear != prev_gear:
                    gear_flip_indices.append(len(all_snaps) - 1)
                    prev_gear = env.sim.state.engaged_gear
            else:
                break
        if not bool(info.get("is_success", False)):
            return None
        usable_n = max(1, int(len(all_snaps) * 0.88))
        chosen_idx = set(np.linspace(0, usable_n - 1, num=min(num_slices, usable_n), dtype=int).tolist())
        # Always include states right around gear reversals (the exact post-pull-forward bridge states!)
        for g_idx in gear_flip_indices:
            for offset in (-2, 0, 2):
                cand_i = g_idx + offset
                if 0 <= cand_i < usable_n:
                    chosen_idx.add(cand_i)
        return [all_snaps[i] for i in sorted(chosen_idx)]
    finally:
        env.close()


def _solve_training_pose_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Worker: verify a fresh Model-B-failed training pose and extract full mid-trajectory snapshots."""
    torch.set_num_threads(1)
    cfg = load_v18_config()
    bid = str(job["target_bay_id"])
    tier = str(job["tier"])
    budget_s = float(job["budget_s"])
    st0 = VehicleState(**job["initial_state"])
    obs_t = tuple(
        ObstacleSpec(id=str(o["id"]), kind=str(o["kind"]), vertices=np.asarray(o["vertices"], dtype=np.float64))
        for o in job["extra_obstacles"]
    )
    t0 = time.time()
    pilot_sim = CoreParkingSimulator(cfg)

    # 1) Direct expert pilot check
    ok, acts, _ = verify_pose_with_expert_pilot(pilot_sim, bid, st0.copy(), extra_obstacles=obs_t)
    if ok:
        snaps = _extract_snapshots_from_actions(cfg, bid, st0, obs_t, [tuple(a) for a in acts])
        if snaps:
            return {
                "job_id": job["job_id"],
                "bay": bid,
                "tier": tier,
                "solved": True,
                "method": "pilot_direct",
                "elapsed_s": round(time.time() - t0, 2),
                "snapshots": snaps,
            }

    # 2) Macro best-first search in real CoreParkingSimulator
    root = CoreParkingSimulator(cfg)
    root.reset(bid, st0.copy(), extra_obstacles=obs_t)
    gx, gy, gth = root.goal_pose

    def h_fn(sim: CoreParkingSimulator) -> float:
        lx, ly, lth = _to_goal_local((gx, gy, gth), sim.state)
        return math.hypot(max(0.0, lx - 4.5), ly) + 1.5 * abs(wrap_angle(lth))

    def key_fn(sim: CoreParkingSimulator) -> tuple[int, ...]:
        s = sim.state
        c = sim.controller
        return (
            round(s.x / 0.2),
            round(s.y / 0.2),
            round(math.degrees(wrap_angle(s.theta)) / 7.5),
            int(s.engaged_gear),
            int(c.fsm_state),
            int(c.shift_target_gear),
            round(s.v * 4),
            round(math.degrees(s.delta) / 15),
        )

    cnt = 0
    heap: list[tuple[float, int, float, CoreParkingSimulator, list[tuple[float, float]]]] = [
        (h_fn(root), cnt, 0.0, root, [])
    ]
    seen = {key_fn(root)}
    pilot_tries = 1

    while heap and (time.time() - t0) < budget_s:
        _, _, g, node, prefix_acts = heapq.heappop(heap)
        lx, ly, lth = _to_goal_local((gx, gy, gth), node.state)
        if 0.3 <= lx <= 6.5 and abs(ly) <= 0.8 and abs(wrap_angle(lth)) <= 0.45 and pilot_tries < 60:
            pilot_tries += 1
            ok_p, acts_p, _ = verify_pose_with_expert_pilot(pilot_sim, bid, node.state.copy(), extra_obstacles=obs_t)
            if ok_p:
                full_acts = list(prefix_acts) + [tuple(a) for a in acts_p]
                snaps = _extract_snapshots_from_actions(cfg, bid, st0, obs_t, full_acts)
                if snaps:
                    return {
                        "job_id": job["job_id"],
                        "bay": bid,
                        "tier": tier,
                        "solved": True,
                        "method": "search+pilot",
                        "elapsed_s": round(time.time() - t0, 2),
                        "snapshots": snaps,
                    }

        for av, ad in MACROS:
            child = _snap_sim(node)
            dead, done_ok = False, False
            new_acts = list(prefix_acts)
            for _ in range(HOLD_STEPS):
                res = child.step((av, ad))
                new_acts.append((av, ad))
                if res.terminated or res.truncated:
                    dead = res.outcome != "success"
                    done_ok = res.outcome == "success"
                    break
            if done_ok:
                snaps = _extract_snapshots_from_actions(cfg, bid, st0, obs_t, new_acts)
                if snaps:
                    return {
                        "job_id": job["job_id"],
                        "bay": bid,
                        "tier": tier,
                        "solved": True,
                        "method": "search_only",
                        "elapsed_s": round(time.time() - t0, 2),
                        "snapshots": snaps,
                    }
            if dead or done_ok:
                continue
            k = key_fn(child)
            if k in seen:
                continue
            seen.add(k)
            cnt += 1
            g2 = g + HOLD_STEPS * 0.1
            heapq.heappush(heap, (0.25 * g2 + h_fn(child), cnt, g2, child, new_acts))

    return {
        "job_id": job["job_id"],
        "bay": bid,
        "tier": tier,
        "solved": False,
        "method": None,
        "elapsed_s": round(time.time() - t0, 2),
        "snapshots": [],
    }


def build_verified_training_trajectory_pool(
    cfg: dict[str, Any],
    model_b_path: Path,
    out_dir: Path,
    num_hard_candidates: int = 56,
    normal_budget_s: float = 60.0,
    l4_budget_s: float = 180.0,
    seed: int = 20261213,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly train-only verified trajectory snapshot pool (zero overlap with VAL/TEST/OOD)."""
    pool_path = out_dir / "verified_train_trajectories.json"
    summary_path = out_dir / "pool_generation_summary.json"
    if pool_path.exists() and summary_path.exists():
        print(f"[PoolGen] Reusing existing verified trajectory pool: {pool_path}", flush=True)
        return json.loads(pool_path.read_text()), json.loads(summary_path.read_text())

    t0 = time.perf_counter()
    trajectories: list[dict[str, Any]] = []

    # Part A: Replay train-only trajectories from step8_full_lot_dataset.json (strictly split=='train')
    step8_path = DEFAULT_CONFIG_PATH.parent / "step8_full_lot_dataset.json"
    step8_added = 0
    if step8_path.exists():
        step8 = json.loads(step8_path.read_text(encoding="utf-8"))
        for idx, r in enumerate(step8.get("records", [])):
            if r.get("split") != "train" or not r.get("expert_actions"):
                continue
            # focus on stage >= 2 (multipoint / crooked / recovery) plus some stage 1
            obs_t = tuple(
                ObstacleSpec(id=str(o["id"]), kind=str(o["kind"]), vertices=np.asarray(o["vertices"], dtype=np.float64))
                for o in r.get("extra_obstacles", [])
            )
            st0 = VehicleState(**r["initial_state"])
            acts = [(float(a[0]), float(a[1])) for a in r["expert_actions"]]
            snaps = _extract_snapshots_from_actions(cfg, str(r["target_bay_id"]), st0, obs_t, acts)
            if snaps:
                trajectories.append({
                    "source": "step8_train_split",
                    "bay": str(r["target_bay_id"]),
                    "tier": f"stage_{r.get('curriculum_stage', 2)}",
                    "snapshots": snaps,
                })
                step8_added += 1
    print(f"[PoolGen] Part A (step8 train-only split): verified {step8_added} trajectories", flush=True)

    # Part B: Mine fresh procedural poses (seed=20261213) where Model B FAILS, then solve in parallel!
    lot = ParkingLotLayout.load(cfg)
    vp = VehicleParams.from_config(cfg)
    rng = np.random.default_rng(seed)
    model_b = SAC.load(str(model_b_path), device="cpu")
    eval_env = ParkingV18Env(cfg=cfg, safety_config=SafetyMonitorConfig(enabled=False))

    bays = lot.selectable_rear_bays()
    target_tiers = [
        "L1_aligned",
        "L2_crooked_trap",
        "L3_oblique_aisle",
        "L3_oblique_aisle",
        "L4_aisle_90deg",
        "L4_aisle_90deg",
        "L5_extreme",
    ]
    hard_jobs: list[dict[str, Any]] = []
    attempts = 0
    while len(hard_jobs) < num_hard_candidates and attempts < num_hard_candidates * 18:
        attempts += 1
        # Ensure angled_07 and perpendicular bays get strong representation alongside all 17 bays
        if attempts % 5 == 0:
            bay = lot.get_bay("angled_07")
        else:
            bay = bays[attempts % len(bays)]
        tier = target_tiers[attempts % len(target_tiers)]
        nb_bays = _candidate_neighbor_bays(lot, bay)
        obs_list = [_spawn_safe_crooked_neighbor(b_nb, vp, rng, crooked=(attempts % 2 == 0), obs_tag=f"_ab{attempts}") for b_nb in nb_bays[:2]]
        obs_t = tuple(obs_list)
        sc = TargetBayCollisionScene(lot, bay.id, vp, extra_obstacles=obs_t)
        st, _, _ = sample_mastery_pose(sc, bay, vp, tier, rng)
        if st is None:
            continue

        obs, _ = eval_env.reset(seed=101, options={"target_bay_id": bay.id, "initial_state": st, "extra_obstacles": obs_t, "scene": sc})
        done = False
        info: dict[str, Any] = {}
        while not done:
            act, _ = model_b.predict(obs, deterministic=True)
            obs, _, term, trunc, info = eval_env.step(act)
            done = bool(term or trunc)
        if not bool(info.get("is_success", False)):
            bgt = l4_budget_s if tier == "L4_aisle_90deg" else normal_budget_s
            hard_jobs.append({
                "job_id": len(hard_jobs),
                "target_bay_id": bay.id,
                "tier": tier,
                "budget_s": bgt,
                "initial_state": st.to_dict(),
                "extra_obstacles": [{"id": o.id, "kind": o.kind, "vertices": o.vertices.tolist()} for o in obs_t],
            })
    eval_env.close()
    del model_b

    print(f"[PoolGen] Part B: mined {len(hard_jobs)} fresh Model-B-failed training starts; solving across 8 workers...", flush=True)
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=8)
    tier_attempts: dict[str, int] = {}
    tier_solved: dict[str, int] = {}
    hard_solved = 0
    try:
        for res in pool.imap_unordered(_solve_training_pose_worker, hard_jobs):
            t = res["tier"]
            tier_attempts[t] = tier_attempts.get(t, 0) + 1
            if res["solved"]:
                hard_solved += 1
                tier_solved[t] = tier_solved.get(t, 0) + 1
                trajectories.append({
                    "source": "fresh_hard_mined_train",
                    "bay": res["bay"],
                    "tier": t,
                    "method": res["method"],
                    "snapshots": res["snapshots"],
                })
            print(
                f"  [PoolGen job {res['job_id']:2d}] {res['bay']:9s} {t:16s} -> "
                f"{'SOLVED (' + str(res['method']) + ')' if res['solved'] else 'timeout'} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )
    finally:
        pool.terminate()
        pool.join()

    total_snaps = sum(len(tr["snapshots"]) for tr in trajectories)
    summary = {
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "step8_train_trajectories": step8_added,
        "fresh_hard_mined_attempted": len(hard_jobs),
        "fresh_hard_mined_solved": hard_solved,
        "fresh_hard_by_tier": {
            t: {"attempted": tier_attempts.get(t, 0), "solved": tier_solved.get(t, 0)}
            for t in sorted(tier_attempts)
        },
        "total_independent_trajectories": len(trajectories),
        "total_full_state_snapshots": total_snaps,
        "eval_benchmark_touched": False,
    }
    pool_path.write_text(json.dumps(trajectories, ensure_ascii=False), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[PoolGen DONE] {summary}", flush=True)
    return trajectories, summary


class WaypointAugmentedProceduralSampler:
    """Wraps MasteryProceduralSampler; with probability waypoint_prob returns a full v1.8 recovery_snapshot."""

    def __init__(
        self,
        base_sampler: MasteryProceduralSampler,
        trajectories: list[dict[str, Any]],
        waypoint_prob: float,
    ) -> None:
        self.base_sampler = base_sampler
        self.trajectories = trajectories
        self.waypoint_prob = float(waypoint_prob)
        # Prioritize fresh hard-mined Model-B-failed trajectories (70%) + step8 train multipoint trajectories (30%)
        self.hard_trajs = [t for t in trajectories if t["source"] == "fresh_hard_mined_train"]
        self.step8_trajs = [t for t in trajectories if t["source"] != "fresh_hard_mined_train"]

    def __call__(self, rng: np.random.Generator, lot: ParkingLotLayout, vp: VehicleParams) -> dict[str, Any]:
        if self.waypoint_prob > 0.0 and self.trajectories and float(rng.random()) < self.waypoint_prob:
            if self.hard_trajs and (not self.step8_trajs or float(rng.random()) < 0.70):
                tr = self.hard_trajs[int(rng.integers(len(self.hard_trajs)))]
            else:
                tr = self.step8_trajs[int(rng.integers(len(self.step8_trajs)))]
            snaps = tr["snapshots"]
            snap = snaps[int(rng.integers(len(snaps)))]
            return {"recovery_snapshot": snap, "reset_elapsed_time": True}
        return self.base_sampler(rng, lot, vp)


def _train_single_arm(
    arm_name: str,
    waypoint_prob: float,
    trajectories: list[dict[str, Any]],
    cfg: dict[str, Any],
    model_b_path: Path,
    rb_path: Path,
    out_dir: Path,
    train_steps: int,
    lr_val: float,
    seed: int,
) -> Path:
    t0 = time.perf_counter()
    base_sampler = MasteryProceduralSampler(
        tier_weights={
            "L1_aligned": 0.24,
            "L2_crooked_trap": 0.18,
            "L3_oblique_aisle": 0.20,
            "L4_aisle_90deg": 0.20,
            "L5_extreme": 0.18,
        },
        cell_weights=None,
        min_l1_share=0.24,
        scenes_per_bay=8,
    )
    sampler = WaypointAugmentedProceduralSampler(base_sampler, trajectories, waypoint_prob=waypoint_prob)
    off_cfg = SafetyMonitorConfig(enabled=False)
    thunks = [
        _MixedSafetyEnvThunk(copy.deepcopy(cfg), sampler, off_cfg, seed + i * 10007)
        for i in range(8)
    ]
    vec_env = SubprocVecEnv(thunks, start_method="spawn")
    try:
        torch.set_num_threads(4)
        sac = SAC.load(str(model_b_path), env=vec_env, device="cpu")
        sac.learning_rate = lr_val
        sac.lr_schedule = get_schedule_fn(lr_val)
        for opt in (sac.actor.optimizer, sac.critic.optimizer):
            for pg in opt.param_groups:
                pg["lr"] = lr_val
        if getattr(sac, "ent_coef_optimizer", None) is not None:
            for pg in sac.ent_coef_optimizer.param_groups:
                pg["lr"] = lr_val
        sac.train_freq = TrainFreq(2, TrainFrequencyUnit.STEP)
        sac.gradient_steps = 2
        sac.learning_starts = 0
        sac.set_random_seed(seed)

        if rb_path.exists():
            sac.load_replay_buffer(str(rb_path))

        # Short 200-vec-step fresh rollout before updates so _last_obs and fresh transitions are primed identically
        obs = vec_env.reset()
        for _ in range(200):
            act, _ = sac.predict(obs, deterministic=False)
            next_obs, rewards, dones, infos = vec_env.step(act)
            real_next = next_obs.copy()
            for idx, d_flag in enumerate(dones):
                if d_flag and "terminal_observation" in infos[idx]:
                    real_next[idx] = infos[idx]["terminal_observation"]
            sac.replay_buffer.add(obs, real_next, act, rewards, dones, infos)
            obs = next_obs
        sac._last_obs = obs

        print(
            f"[AB-Train | {arm_name}] waypoint_prob={waypoint_prob:.2f}, steps=+{train_steps:,}, lr={lr_val:.1e}, seed={seed}",
            flush=True,
        )
        sac.learn(total_timesteps=train_steps, reset_num_timesteps=False)
        ckpt_p, _ = save_model_with_metadata(
            model=sac,
            output_dir=out_dir,
            checkpoint_name=f"{arm_name}_seed_{seed}",
            cfg=cfg,
            algorithm="SAC",
            seed=seed,
            total_timesteps=int(sac.num_timesteps),
            dataset_split_info={
                "experiment": "v18_ab_verified_waypoint_starts",
                "arm": arm_name,
                "waypoint_prob": waypoint_prob,
                "bc_used": False,
                "expert_actions_used": False,
                "eval_leakage": False,
            },
            extra_notes={"wall_s": round(time.perf_counter() - t0, 2), "lr": lr_val, "added_steps": train_steps},
        )
        print(f"[AB-Train | {arm_name} DONE] saved {ckpt_p} in {time.perf_counter() - t0:.1f}s", flush=True)
        return ckpt_p
    finally:
        vec_env.close()


def _aggregate_eval_rows(eps: list[dict[str, Any]], use_safety_monitor: bool) -> dict[str, Any]:
    n = max(1, len(eps))
    succ = [x for x in eps if x["is_success"]]
    col = sum(
        1
        for x in eps
        if x["outcome"] in ("obstacle_collision", "other_bay_intrusion", "out_of_drivable", "forbidden_zone_intrusion")
    )
    ln = sum(1 for x in eps if x["outcome"] == "other_bay_intrusion")
    to = sum(1 for x in eps if x["outcome"] == "timeout")
    tier_rates: dict[str, float] = {}
    for t in EXTREME_TIERS:
        vals = [int(x["is_success"]) for x in eps if x["bucket_tag"] == t]
        tier_rates[t] = round(sum(vals) / len(vals), 4) if vals else 0.0
    per_bay: dict[str, list[int]] = {}
    for x in eps:
        per_bay.setdefault(x["target_bay_id"], []).append(int(x["is_success"]))
    return {
        "safety_monitor_enabled": use_safety_monitor,
        "num_episodes": len(eps),
        "success_count": len(succ),
        "overall_success_rate": round(len(succ) / n, 4),
        "collision_or_intrusion_rate": round(col / n, 4),
        "other_bay_intrusion_rate": round(ln / n, 4),
        "timeout_rate": round(to / n, 4),
        "mean_pos_err_cm_on_success": round(float(np.mean([x["pos_err_cm"] for x in succ])) if succ else 0.0, 2),
        "mean_hdg_err_deg_on_success": round(float(np.mean([x["hdg_err_deg"] for x in succ])) if succ else 0.0, 2),
        "mean_gear_shifts_on_success": round(float(np.mean([x["gear_shifts"] for x in succ])) if succ else 0.0, 2),
        "tier_success_rates": tier_rates,
        "per_bay_success_rates": {k: round(sum(v) / len(v), 4) for k, v in sorted(per_bay.items())},
    }


def _eval_split_safe(ckpt: Path, records: list[dict[str, Any]], cfg: dict[str, Any], use_sm: bool, pool: Any) -> list[dict[str, Any]]:
    workers = 8
    csz = int(math.ceil(len(records) / workers))
    tasks = [
        (str(ckpt), cfg, use_sm, records[i * csz : (i + 1) * csz])
        for i in range(workers)
        if records[i * csz : (i + 1) * csz]
    ]
    chunks = pool.map(_eval_probe_chunk, tasks)
    return [x for ch in chunks for x in ch]


def main() -> None:
    root = DEFAULT_CONFIG_PATH.parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-b",
        type=Path,
        default=root / "saved_releases" / "v18_pure_sac_20261212" / "checkpoints" / "pure_sac_model_B_precision_6cm_2.98M_seed_101.zip",
    )
    parser.add_argument(
        "--replay-buffer",
        type=Path,
        default=root / "runs" / "v18_pure_sac_mastery" / "pure_sac_dual_best_replay_buffer_seed_101.pkl",
    )
    parser.add_argument("--out-dir", type=Path, default=root / "runs" / "v18_ab_waypoint_starts_20261213")
    parser.add_argument("--steps", type=int, default=160_000)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--waypoint-prob", type=float, default=0.15)
    parser.add_argument("--hard-candidates", type=int, default=56)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(load_v18_config())
    cfg["training"]["sac"]["learning_rate"] = float(args.lr)
    cfg["training"]["sac"]["train_freq_steps"] = 2
    cfg["training"]["sac"]["gradient_steps"] = 2

    # Pre-register hypothesis and rejection criteria BEFORE running
    prereg = {
        "hypothesis": "Mixing 15% full-state snapshots from verified solvable training trajectories (with v1.8 Sec 17.1 FSM/timer restoration, 0% BC) bridges value propagation for multipoint pull-forward & narrow-bay entry.",
        "single_changed_variable": f"waypoint_snapshot_start_probability: 0.00 (A_control) vs {args.waypoint_prob:.2f} (B_candidate)",
        "adoption_criteria_stage1": {
            "val_plus_test_159_min_gain_episodes": 3,
            "max_ood_158_drop_episodes": 2,
            "max_l1_l2_drop_episodes": 2,
            "no_timeout_increase_vs_model_b": True,
        },
    }
    (args.out_dir / "preregistration.json").write_text(json.dumps(prereg, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Build verified training trajectory snapshot pool
    trajectories, pool_summary = build_verified_training_trajectory_pool(
        cfg=cfg,
        model_b_path=args.model_b,
        out_dir=args.out_dir,
        num_hard_candidates=args.hard_candidates,
    )

    # 2. Train Control (0%) and Candidate (15%) under identical setup
    ctrl_ckpt = _train_single_arm(
        arm_name="A_control_0pct",
        waypoint_prob=0.0,
        trajectories=trajectories,
        cfg=cfg,
        model_b_path=args.model_b,
        rb_path=args.replay_buffer,
        out_dir=args.out_dir,
        train_steps=args.steps,
        lr_val=args.lr,
        seed=args.seed,
    )
    cand_ckpt = _train_single_arm(
        arm_name="B_waypoint_15pct",
        waypoint_prob=args.waypoint_prob,
        trajectories=trajectories,
        cfg=cfg,
        model_b_path=args.model_b,
        rb_path=args.replay_buffer,
        out_dir=args.out_dir,
        train_steps=args.steps,
        lr_val=args.lr,
        seed=args.seed,
    )

    # 3. Evaluate Model B, Control, and Candidate on VAL_79, TEST_80, VAL+TEST_159, and OOD_158 (Raw & SafetyMonitor ON)
    bench = json.loads((DEFAULT_CONFIG_PATH.parent / "pure_rl_extreme_eval_benchmark.json").read_text(encoding="utf-8"))
    val_79 = [r for r in bench["records"] if r["split"] == "val" and r["pullout_type"] != "L5c_pillar_pinch"]
    test_80 = [r for r in bench["records"] if r["split"] == "test" and r["pullout_type"] != "L5c_pillar_pinch"]
    val_test_159 = val_79 + test_80
    ood_158 = [r for r in bench["records"] if r["split"] == "ood" and r["pullout_type"] != "L5c_pillar_pinch"]

    eval_table: dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    eval_pool = ctx.Pool(processes=8)
    try:
        for tag, ckpt in [("ModelB_base", args.model_b), ("A_control_0pct", ctrl_ckpt), ("B_waypoint_15pct", cand_ckpt)]:
            v_raw = _eval_split_safe(ckpt, val_79, cfg, False, eval_pool)
            t_raw = _eval_split_safe(ckpt, test_80, cfg, False, eval_pool)
            o_raw = _eval_split_safe(ckpt, ood_158, cfg, False, eval_pool)
            v_sm = _eval_split_safe(ckpt, val_79, cfg, True, eval_pool)
            t_sm = _eval_split_safe(ckpt, test_80, cfg, True, eval_pool)
            o_sm = _eval_split_safe(ckpt, ood_158, cfg, True, eval_pool)
            eval_table[tag] = {
                "VAL_TEST_159_raw": _aggregate_eval_rows(v_raw + t_raw, False),
                "VAL_TEST_159_safety_on": _aggregate_eval_rows(v_sm + t_sm, True),
                "VAL_79_raw": _aggregate_eval_rows(v_raw, False),
                "VAL_79_safety_on": _aggregate_eval_rows(v_sm, True),
                "TEST_80_raw": _aggregate_eval_rows(t_raw, False),
                "TEST_80_safety_on": _aggregate_eval_rows(t_sm, True),
                "OOD_158_raw": _aggregate_eval_rows(o_raw, False),
                "OOD_158_safety_on": _aggregate_eval_rows(o_sm, True),
            }
            r159 = eval_table[tag]["VAL_TEST_159_raw"]
            s159 = eval_table[tag]["VAL_TEST_159_safety_on"]
            sood = eval_table[tag]["OOD_158_safety_on"]
            print(
                f"[AB-Eval | {tag}] VAL+TEST_159: Raw={r159['success_count']}/159 ({r159['overall_success_rate']:.2%}) | "
                f"SafetyON={s159['success_count']}/159 ({s159['overall_success_rate']:.2%}, col={s159['collision_or_intrusion_rate']:.2%}) | "
                f"OOD_158_SafetyON={sood['success_count']}/158 ({sood['overall_success_rate']:.2%})",
                flush=True,
            )
    finally:
        eval_pool.terminate()
        eval_pool.join()

    report = {
        "preregistration": prereg,
        "pool_summary": pool_summary,
        "evaluation": eval_table,
    }
    rep_path = args.out_dir / "ab_waypoint_stage1_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[AB-Experiment FINISHED] Report saved to {rep_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
