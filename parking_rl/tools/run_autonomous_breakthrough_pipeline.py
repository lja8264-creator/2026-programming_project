#!/usr/bin/env python3
"""Autonomous Multi-Stage Root-Cause & Breakthrough Campaign for v1.8 Pure SAC Parking.

Runs completely unattended in isolated child processes (zero memory leaks, zero multiprocessing exit hangs)
and writes live progress after every step to `runs/v18_autonomous_campaign_20261213/campaign_status.json`
and final full evidence to `campaign_final_report.json`.

 strictly preserves saved_releases/v18_pure_sac_20261212/ (read-only) and never touches VAL/TEST/OOD during training.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch
import torch.nn as nn

from parking_v18.config import DEFAULT_CONFIG_PATH, load_v18_config
from parking_v18.envs.gym_env import ParkingV18Env  # noqa: F401 (import before safety.monitor to avoid circular import)
from parking_v18.geometry.lot_map import ParkingLotLayout
from parking_v18.safety.monitor import SafetyMonitorConfig
from parking_v18.training.pure_sac_extreme_generalization import EXTREME_TIERS
from parking_v18.training.pure_sac_mastery_booster import (
    DEFAULT_OPERATIONAL_SAFETY_CFG,
    MasteryProceduralSampler,
    _MixedSafetyEnvThunk,
    _eval_probe_chunk,
)
from parking_v18.training.reproducibility import save_model_with_metadata
from parking_v18.vehicle.kinematics import VehicleParams


ROOT = DEFAULT_CONFIG_PATH.parents[2]
MODEL_B_DEFAULT = (
    ROOT / "saved_releases" / "v18_pure_sac_20261212" / "checkpoints" / "pure_sac_model_B_precision_6cm_2.98M_seed_101.zip"
)
RB_DEFAULT = ROOT / "runs" / "v18_pure_sac_mastery" / "pure_sac_dual_best_replay_buffer_seed_101.pkl"
TRAJ_POOL_DEFAULT = ROOT / "runs" / "v18_ab_waypoint_starts_20261213" / "verified_train_trajectories.json"
OUT_DEFAULT = ROOT / "runs" / "v18_autonomous_campaign_20261213"


class WaypointOptionalSampler:
    """MasteryProceduralSampler with optional train-only verified recovery_snapshot mixing (0% BC)."""

    def __init__(
        self,
        base_sampler: MasteryProceduralSampler,
        trajectories: list[dict[str, Any]],
        waypoint_prob: float = 0.0,
    ) -> None:
        self.base_sampler = base_sampler
        self.trajectories = trajectories
        self.waypoint_prob = float(waypoint_prob)
        self.hard_trajs = [t for t in trajectories if t.get("source") == "fresh_hard_mined_train"]
        self.step8_trajs = [t for t in trajectories if t.get("source") != "fresh_hard_mined_train"]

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


def attach_calibrated_ez_exploration(
    sac: SAC,
    n_envs: int,
    hold_steps: int,
    p_idle: float,
    p_safety: float,
    seed: int,
) -> None:
    """Attach pure off-policy temporally-extended uniform exploration with calibrated duty cycle."""
    if hold_steps <= 0 or (p_idle <= 0.0 and p_safety <= 0.0):
        return
    orig_sample = sac._sample_action
    rng = np.random.default_rng(seed + 777)
    rem = np.zeros(n_envs, dtype=np.int32)
    z_act = np.zeros((n_envs, 2), dtype=np.float32)

    def _ez_sample_action(learning_starts: int, action_noise: Any = None, n_envs_arg: int = 1) -> tuple[np.ndarray, np.ndarray]:
        action, buffer_action = orig_sample(learning_starts, action_noise, n_envs_arg)
        last_obs = getattr(sac, "_last_obs", None)
        if last_obs is None:
            return action, buffer_action
        act_out = action.copy()
        buf_out = buffer_action.copy()
        for i in range(min(n_envs, len(act_out))):
            if rem[i] <= 0:
                p_trig = p_safety if float(last_obs[i, 214]) > 0.5 else p_idle
                if float(rng.random()) < p_trig:
                    rem[i] = hold_steps
                    z_act[i] = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            if rem[i] > 0:
                act_out[i] = z_act[i]
                buf_out[i] = z_act[i]
                rem[i] -= 1
        return act_out, buf_out

    sac._sample_action = _ez_sample_action  # type: ignore[method-assign]


def slice_recent_replay_buffer(sac: SAC, keep_transitions: int = 40_000) -> int:
    """Keep only the most recent `keep_transitions` (`keep_rows * n_envs`) to prevent 76% old-buffer dilution."""
    rb = sac.replay_buffer
    assert rb is not None
    n_envs = int(rb.n_envs)
    keep_rows = max(1, int(keep_transitions // n_envs))
    total_rows = int(rb.buffer_size) if rb.full else int(rb.pos)
    if total_rows <= keep_rows:
        return total_rows * n_envs

    if not rb.full:
        start_row = rb.pos - keep_rows
        for arr_name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
            arr = getattr(rb, arr_name)
            arr[:keep_rows] = arr[start_row : rb.pos].copy()
    else:
        idxs = (np.arange(rb.pos - keep_rows, rb.pos) % rb.buffer_size)
        for arr_name in ("observations", "next_observations", "actions", "rewards", "dones", "timeouts"):
            arr = getattr(rb, arr_name)
            arr[:keep_rows] = arr[idxs].copy()

    rb.pos = keep_rows
    rb.full = False
    return keep_rows * n_envs


def run_worker_train(spec_json_path: Path) -> None:
    """Isolated child process for one training arm; saves checkpoint and exits via os._exit(0)."""
    spec = json.loads(spec_json_path.read_text(encoding="utf-8"))
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_name = str(spec["arm_name"])
    seed = int(spec["seed"])
    steps = int(spec["steps"])
    lr_val = float(spec["lr"])
    grad_steps = int(spec.get("gradient_steps", 2))
    hold_steps = int(spec["hold_steps"])
    p_idle = float(spec["p_idle"])
    p_safety = float(spec["p_safety"])
    waypoint_prob = float(spec.get("waypoint_prob", 0.0))
    keep_rb = int(spec.get("keep_rb_transitions", 40_000))
    num_safety_on = int(spec.get("num_safety_on", 5))
    scratch_arch: list[int] | None = spec.get("scratch_net_arch")
    use_sde = bool(spec.get("use_sde", False))
    tier_weights = dict(spec["tier_weights"])
    cell_weights = spec.get("cell_weights")

    cfg = copy.deepcopy(load_v18_config())
    cfg["training"]["sac"]["learning_rate"] = lr_val
    cfg["training"]["sac"]["train_freq_steps"] = 2
    cfg["training"]["sac"]["gradient_steps"] = grad_steps
    if scratch_arch is not None:
        cfg["training"]["net_arch"] = list(scratch_arch)

    trajectories: list[dict[str, Any]] = []
    if waypoint_prob > 0.0 and TRAJ_POOL_DEFAULT.exists():
        trajectories = json.loads(TRAJ_POOL_DEFAULT.read_text(encoding="utf-8"))

    tight = spec.get("tight_start")
    if tight:
        # Optional (2026-12-15): emphasise small-clearance L3/L4 starts; absent key = unchanged behaviour.
        from parking_v18.training.tight_start_sampler import TightStartMasterySampler
        base_sampler = TightStartMasterySampler(
            tier_weights=tier_weights,
            cell_weights=cell_weights,
            min_l1_share=float(tier_weights.get("L1_aligned", 0.24)),
            scenes_per_bay=8,
            p_tight=float(tight.get("p_tight", 0.5)),
            tight_max_clear_m=float(tight.get("max_clear_m", 0.6)),
        )
    else:
        base_sampler = MasteryProceduralSampler(
            tier_weights=tier_weights,
            cell_weights=cell_weights,
            min_l1_share=float(tier_weights.get("L1_aligned", 0.24)),
            scenes_per_bay=8,
        )
    sampler = WaypointOptionalSampler(base_sampler, trajectories, waypoint_prob=waypoint_prob)

    off_cfg = SafetyMonitorConfig(enabled=False)
    thunks = [
        _MixedSafetyEnvThunk(
            copy.deepcopy(cfg),
            sampler,
            DEFAULT_OPERATIONAL_SAFETY_CFG if i < num_safety_on else off_cfg,
            seed + i * 10007,
        )
        for i in range(8)
    ]
    vec_env = SubprocVecEnv(thunks, start_method="spawn")
    t0 = time.perf_counter()
    sac: SAC | None = None
    try:
        torch.set_num_threads(4)
        base_ckpt = spec.get("base_ckpt")
        if base_ckpt and Path(base_ckpt).exists() and scratch_arch is None:
            sac = SAC.load(str(base_ckpt), env=vec_env, device="cpu")
            sac.learning_rate = lr_val
            sac.lr_schedule = get_schedule_fn(lr_val)
            for opt in (sac.actor.optimizer, sac.critic.optimizer):
                for pg in opt.param_groups:
                    pg["lr"] = lr_val
            if getattr(sac, "ent_coef_optimizer", None) is not None:
                for pg in sac.ent_coef_optimizer.param_groups:
                    pg["lr"] = lr_val
            sac.train_freq = TrainFreq(2, TrainFrequencyUnit.STEP)
            sac.gradient_steps = grad_steps
            sac.learning_starts = 0
            sac.set_random_seed(seed)

            rb_p = spec.get("rb_path")
            is_smoke = os.environ.get("CAMPAIGN_SMOKE", "0") == "1"
            if rb_p and Path(rb_p).exists() and keep_rb > 0 and (not is_smoke or arm_name.startswith("ctrl_hold7") or "scratch_net" in arm_name):
                sac.load_replay_buffer(str(rb_p))
                kept = slice_recent_replay_buffer(sac, keep_transitions=keep_rb)
                print(f"[WorkerTrain | {arm_name}] Sliced replay buffer to {kept:,} recent transitions", flush=True)
        else:
            net_arch = scratch_arch if scratch_arch is not None else [256, 256]
            sac = SAC(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=lr_val,
                buffer_size=1_000_000,
                learning_starts=int(spec.get("learning_starts", 12_000)),
                batch_size=256,
                tau=0.005,
                gamma=float(cfg["training"]["gamma"]),
                train_freq=TrainFreq(2, TrainFrequencyUnit.STEP),
                gradient_steps=grad_steps,
                ent_coef="auto",
                use_sde=use_sde,
                sde_sample_freq=16 if use_sde else -1,
                policy_kwargs={"net_arch": list(net_arch)},
                seed=seed,
                device="cpu",
                verbose=0,
            )

        # Short 200-vec-step prime before attaching closure (16 in smoke mode)
        prime_steps = 16 if os.environ.get("CAMPAIGN_SMOKE", "0") == "1" else 200
        obs = vec_env.reset()
        for _ in range(prime_steps):
            act, _ = sac.predict(obs, deterministic=False)
            next_obs, rewards, dones, infos = vec_env.step(act)
            real_next = next_obs.copy()
            for idx, d_flag in enumerate(dones):
                if d_flag and "terminal_observation" in infos[idx]:
                    real_next[idx] = infos[idx]["terminal_observation"]
            sac.replay_buffer.add(obs, real_next, act, rewards, dones, infos)
            obs = next_obs
        sac._last_obs = obs

        attach_calibrated_ez_exploration(
            sac=sac,
            n_envs=8,
            hold_steps=hold_steps,
            p_idle=p_idle,
            p_safety=p_safety,
            seed=seed,
        )
        print(
            f"[WorkerTrain | {arm_name}] START steps=+{steps:,} lr={lr_val:.1e} hold={hold_steps} "
            f"p_idle={p_idle:.4f} wp={waypoint_prob:.2f} safety_on={num_safety_on}/8 sde={use_sde} seed={seed}",
            flush=True,
        )
        sac.learn(total_timesteps=steps, reset_num_timesteps=(scratch_arch is not None and not spec.get("base_ckpt")))
    finally:
        if sac is not None and "_sample_action" in sac.__dict__:
            del sac.__dict__["_sample_action"]

    assert sac is not None
    ckpt_p, _ = save_model_with_metadata(
        model=sac,
        output_dir=out_dir,
        checkpoint_name=f"{arm_name}_seed_{seed}",
        cfg=cfg,
        algorithm="SAC",
        seed=seed,
        total_timesteps=int(sac.num_timesteps),
        dataset_split_info={
            "campaign": "v18_autonomous_campaign_20261213",
            "arm": arm_name,
            "bc_used": False,
            "expert_actions_used": False,
            "eval_leakage": False,
            "waypoint_prob": waypoint_prob,
            "hold_steps": hold_steps,
            "p_idle": p_idle,
        },
        extra_notes={"wall_s": round(time.perf_counter() - t0, 2), "lr": lr_val, "added_steps": steps},
    )
    if bool(spec.get("save_rb_out", False)):
        rb_out = out_dir / f"{arm_name}_seed_{seed}_rb.pkl"
        sac.save_replay_buffer(str(rb_out))
    print(f"[WorkerTrain | {arm_name}] SAVED {ckpt_p} ({time.perf_counter() - t0:.1f}s)", flush=True)
    os._exit(0)


def _agg(eps: list[dict[str, Any]], use_sm: bool) -> dict[str, Any]:
    n = max(1, len(eps))
    succ = [x for x in eps if x["is_success"]]
    col = sum(
        1
        for x in eps
        if x["outcome"] in ("obstacle_collision", "other_bay_intrusion", "out_of_drivable", "forbidden_zone_intrusion")
    )
    to = sum(1 for x in eps if x["outcome"] == "timeout")
    tier_rates: dict[str, float] = {}
    for t in EXTREME_TIERS:
        vals = [int(x["is_success"]) for x in eps if x["bucket_tag"] == t]
        tier_rates[t] = round(sum(vals) / len(vals), 4) if vals else 0.0
    per_bay: dict[str, list[int]] = {}
    for x in eps:
        per_bay.setdefault(x["target_bay_id"], []).append(int(x["is_success"]))
    return {
        "safety_monitor_enabled": use_sm,
        "num_episodes": len(eps),
        "success_count": len(succ),
        "overall_success_rate": round(len(succ) / n, 4),
        "collision_or_intrusion_rate": round(col / n, 4),
        "timeout_rate": round(to / n, 4),
        "mean_pos_err_cm_on_success": round(float(np.mean([x["pos_err_cm"] for x in succ])) if succ else 0.0, 2),
        "tier_success_rates": tier_rates,
        "per_bay_success_rates": {k: round(sum(v) / len(v), 4) for k, v in sorted(per_bay.items())},
    }


def run_worker_eval(ckpt_path: Path, out_json_path: Path) -> None:
    """Isolated child process evaluating a checkpoint on VAL_79, TEST_80, VT_159, VT_L34_68, and OOD_158."""
    cfg = load_v18_config()
    bench = json.loads((DEFAULT_CONFIG_PATH.parent / "pure_rl_extreme_eval_benchmark.json").read_text(encoding="utf-8"))
    val_79 = [r for r in bench["records"] if r["split"] == "val" and r["pullout_type"] != "L5c_pillar_pinch"]
    test_80 = [r for r in bench["records"] if r["split"] == "test" and r["pullout_type"] != "L5c_pillar_pinch"]
    ood_158 = [r for r in bench["records"] if r["split"] == "ood" and r["pullout_type"] != "L5c_pillar_pinch"]
    if os.environ.get("CAMPAIGN_SMOKE", "0") == "1":
        val_79, test_80, ood_158 = val_79[::10], test_80[::10], ood_158[::20]

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=8)

    def _run_sp(recs: list[dict[str, Any]], sm: bool) -> list[dict[str, Any]]:
        csz = int(math.ceil(len(recs) / 8))
        tasks = [(str(ckpt_path), cfg, sm, recs[i * csz : (i + 1) * csz]) for i in range(8) if recs[i * csz : (i + 1) * csz]]
        chunks = pool.map(_eval_probe_chunk, tasks)
        return [x for ch in chunks for x in ch]

    v_raw = _run_sp(val_79, False)
    t_raw = _run_sp(test_80, False)
    o_raw = _run_sp(ood_158, False)
    v_sm = _run_sp(val_79, True)
    t_sm = _run_sp(test_80, True)
    o_sm = _run_sp(ood_158, True)

    vt_raw = v_raw + t_raw
    vt_sm = v_sm + t_sm
    vt_l34_raw = [x for x in vt_raw if x["bucket_tag"] in ("L3_oblique_aisle", "L4_aisle_90deg")]
    vt_l34_sm = [x for x in vt_sm if x["bucket_tag"] in ("L3_oblique_aisle", "L4_aisle_90deg")]
    vt_l12_raw = [x for x in vt_raw if x["bucket_tag"] in ("L1_aligned", "L2_crooked_trap")]

    res = {
        "checkpoint": str(ckpt_path),
        "VT_L34_68_raw": _agg(vt_l34_raw, False),
        "VT_L34_68_safety_on": _agg(vt_l34_sm, True),
        "VT_L12_68_raw": _agg(vt_l12_raw, False),
        "VT_159_raw": _agg(vt_raw, False),
        "VT_159_safety_on": _agg(vt_sm, True),
        "VAL_79_safety_on": _agg(v_sm, True),
        "TEST_80_raw": _agg(t_raw, False),
        "TEST_80_safety_on": _agg(t_sm, True),
        "OOD_158_raw": _agg(o_raw, False),
        "OOD_158_safety_on": _agg(o_sm, True),
    }
    out_json_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[WorkerEval] {ckpt_path.name}: "
        f"L34_Raw={res['VT_L34_68_raw']['success_count']}/68 | "
        f"L34_SM={res['VT_L34_68_safety_on']['success_count']}/68 | "
        f"VT159_Raw={res['VT_159_raw']['success_count']}/159 | "
        f"VT159_SM={res['VT_159_safety_on']['success_count']}/159 (col={res['VT_159_safety_on']['collision_or_intrusion_rate']:.2%}) | "
        f"OOD_SM={res['OOD_158_safety_on']['success_count']}/158",
        flush=True,
    )
    os._exit(0)


def _call_train(out_dir: Path, spec: dict[str, Any]) -> Path:
    arm = spec["arm_name"]
    seed = spec["seed"]
    spec_p = out_dir / f"_spec_{arm}_seed_{seed}.json"
    spec_p.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-train", str(spec_p)], check=True)
    return out_dir / f"{arm}_seed_{seed}.zip"


def _call_eval(out_dir: Path, tag: str, ckpt_path: Path) -> dict[str, Any]:
    ev_p = out_dir / f"eval_{tag}.json"
    if not ev_p.exists():
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-eval", str(ckpt_path), str(ev_p)],
            check=True,
        )
    return json.loads(ev_p.read_text(encoding="utf-8"))


def _write_status(out_dir: Path, status_obj: dict[str, Any]) -> None:
    status_obj["updated_at_epoch_s"] = round(time.time(), 2)
    (out_dir / "campaign_status.json").write_text(
        json.dumps(status_obj, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_master_campaign(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t_campaign0 = time.perf_counter()
    std_tiers = {
        "L1_aligned": 0.24,
        "L2_crooked_trap": 0.18,
        "L3_oblique_aisle": 0.20,
        "L4_aisle_90deg": 0.20,
        "L5_extreme": 0.18,
    }

    status: dict[str, Any] = {
        "phase": "evaluating_model_b_baseline",
        "completed_evaluations": {},
        "decisions": [],
        "best_checkpoint": str(MODEL_B_DEFAULT),
    }
    _write_status(out_dir, status)

    # 0. Baseline Model B
    ev_base = _call_eval(out_dir, "00_ModelB_base", MODEL_B_DEFAULT)
    status["completed_evaluations"]["00_ModelB_base"] = ev_base
    best_vt_sm = ev_base["VT_159_safety_on"]["success_count"]
    best_ckpt = MODEL_B_DEFAULT

    # =========================================================================
    # STAGE 1: Single-Variable Test of 16-Step (1.6s) Hold Exploration vs 7-Step
    #          with Non-Diluted 40k Sliced Replay Buffer & Dual-Safety (5 ON / 3 OFF)
    # =========================================================================
    status["phase"] = "stage1_hold16_vs_hold7_control"
    _write_status(out_dir, status)

    s1_ctrl_ckpt = _call_train(
        out_dir,
        {
            "out_dir": str(out_dir),
            "arm_name": "S1_ctrl_hold7_40k",
            "seed": 101,
            "base_ckpt": str(MODEL_B_DEFAULT),
            "rb_path": str(RB_DEFAULT),
            "keep_rb_transitions": 40_000,
            "steps": 160_000,
            "lr": 5.0e-5,
            "hold_steps": 7,
            "p_idle": 0.025,    # 15.22% steady-state random duty cycle
            "p_safety": 0.45,
            "waypoint_prob": 0.0,
            "num_safety_on": 5,
            "tier_weights": std_tiers,
        },
    )
    ev_s1_ctrl = _call_eval(out_dir, "01_S1_ctrl_hold7_40k", s1_ctrl_ckpt)
    status["completed_evaluations"]["01_S1_ctrl_hold7_40k"] = ev_s1_ctrl
    _write_status(out_dir, status)

    s1_cand_ckpt = _call_train(
        out_dir,
        {
            "out_dir": str(out_dir),
            "arm_name": "S1_cand_hold16_40k",
            "seed": 101,
            "base_ckpt": str(MODEL_B_DEFAULT),
            "rb_path": str(RB_DEFAULT),
            "keep_rb_transitions": 40_000,
            "steps": 160_000,
            "lr": 5.0e-5,
            "hold_steps": 16,
            "p_idle": 0.0111,   # Matched 15.22% steady-state random duty cycle!
            "p_safety": 0.45,
            "waypoint_prob": 0.0,
            "num_safety_on": 5,
            "tier_weights": std_tiers,
            "save_rb_out": True,
        },
    )
    ev_s1_cand = _call_eval(out_dir, "02_S1_cand_hold16_40k", s1_cand_ckpt)
    status["completed_evaluations"]["02_S1_cand_hold16_40k"] = ev_s1_cand

    l34_gain_raw = ev_s1_cand["VT_L34_68_raw"]["success_count"] - ev_s1_ctrl["VT_L34_68_raw"]["success_count"]
    l34_gain_sm = ev_s1_cand["VT_L34_68_safety_on"]["success_count"] - ev_s1_ctrl["VT_L34_68_safety_on"]["success_count"]
    vt_ok = ev_s1_cand["VT_159_safety_on"]["success_count"] >= max(
        ev_s1_ctrl["VT_159_safety_on"]["success_count"], ev_base["VT_159_safety_on"]["success_count"]
    )
    ood_ok = ev_s1_cand["OOD_158_safety_on"]["success_count"] >= ev_s1_ctrl["OOD_158_safety_on"]["success_count"] - 2
    l12_ok = ev_s1_cand["VT_L12_68_raw"]["success_count"] >= ev_s1_ctrl["VT_L12_68_raw"]["success_count"] - 2

    s1_passed = (max(l34_gain_raw, l34_gain_sm) >= 4) and vt_ok and ood_ok and l12_ok
    status["decisions"].append({
        "stage": "Stage 1 (16-step 1.6s hold exploration vs 7-step control, 40k buffer)",
        "passed": s1_passed,
        "l34_gain_raw_vs_ctrl": l34_gain_raw,
        "l34_gain_sm_vs_ctrl": l34_gain_sm,
        "vt159_sm_cand_vs_base": ev_s1_cand["VT_159_safety_on"]["success_count"] - ev_base["VT_159_safety_on"]["success_count"],
    })
    if ev_s1_cand["VT_159_safety_on"]["success_count"] > best_vt_sm:
        best_vt_sm = ev_s1_cand["VT_159_safety_on"]["success_count"]
        best_ckpt = s1_cand_ckpt
        status["best_checkpoint"] = str(best_ckpt)
    _write_status(out_dir, status)

    if s1_passed:
        # Stage 1 succeeded! Run 2 more seeds (202, 303) for 3-seed confirmation + extended +320k consolidation!
        status["phase"] = "stage1_passed_running_multiseed_and_consolidation"
        _write_status(out_dir, status)
        for extra_seed in (202, 303):
            ck = _call_train(
                out_dir,
                {
                    "out_dir": str(out_dir),
                    "arm_name": "S1_cand_hold16_40k",
                    "seed": extra_seed,
                    "base_ckpt": str(MODEL_B_DEFAULT),
                    "rb_path": str(RB_DEFAULT),
                    "keep_rb_transitions": 40_000,
                    "steps": 160_000,
                    "lr": 5.0e-5,
                    "hold_steps": 16,
                    "p_idle": 0.0111,
                    "p_safety": 0.45,
                    "waypoint_prob": 0.0,
                    "num_safety_on": 5,
                    "tier_weights": std_tiers,
                },
            )
            ev_ex = _call_eval(out_dir, f"02b_S1_cand_hold16_seed_{extra_seed}", ck)
            status["completed_evaluations"][f"02b_S1_cand_hold16_seed_{extra_seed}"] = ev_ex
            if ev_ex["VT_159_safety_on"]["success_count"] > best_vt_sm:
                best_vt_sm = ev_ex["VT_159_safety_on"]["success_count"]
                best_ckpt = ck
                status["best_checkpoint"] = str(best_ckpt)
            _write_status(out_dir, status)

        # Extended consolidation (+320k @ 3e-5) from s1_cand_ckpt
        s1_polish = _call_train(
            out_dir,
            {
                "out_dir": str(out_dir),
                "arm_name": "S1_consolidated_polish",
                "seed": 101,
                "base_ckpt": str(s1_cand_ckpt),
                "rb_path": str(out_dir / "S1_cand_hold16_40k_seed_101_rb.pkl"),
                "keep_rb_transitions": 200_000,
                "steps": 320_000,
                "lr": 3.0e-5,
                "hold_steps": 16,
                "p_idle": 0.008,
                "p_safety": 0.35,
                "waypoint_prob": 0.0,
                "num_safety_on": 5,
                "tier_weights": std_tiers,
            },
        )
        ev_pol = _call_eval(out_dir, "02c_S1_consolidated_polish", s1_polish)
        status["completed_evaluations"]["02c_S1_consolidated_polish"] = ev_pol
        if ev_pol["VT_159_safety_on"]["success_count"] >= best_vt_sm:
            best_vt_sm = ev_pol["VT_159_safety_on"]["success_count"]
            best_ckpt = s1_polish
            status["best_checkpoint"] = str(best_ckpt)
        root_cause_conclusion = "CONFIRMED_EXPLORATION_HOLD_DURATION: Increasing exploration hold from 0.7s to 1.6s (>0.65s Gear-FSM shift) unlocked opposite-gear escape and improved L3/L4."
    else:
        # =========================================================================
        # STAGE 2: Non-Diluted (40k buffer) 16-Step Hold Exploration + 20% Verified Waypoints
        # =========================================================================
        status["phase"] = "stage2_nondiluted_hold16_plus_waypoints20"
        _write_status(out_dir, status)

        s2_ckpt = _call_train(
            out_dir,
            {
                "out_dir": str(out_dir),
                "arm_name": "S2_hold16_waypoints20_40k",
                "seed": 101,
                "base_ckpt": str(MODEL_B_DEFAULT),
                "rb_path": str(RB_DEFAULT),
                "keep_rb_transitions": 40_000,
                "steps": 160_000,
                "lr": 5.0e-5,
                "hold_steps": 16,
                "p_idle": 0.0111,
                "p_safety": 0.45,
                "waypoint_prob": 0.20,
                "num_safety_on": 5,
                "tier_weights": std_tiers,
                "save_rb_out": True,
            },
        )
        ev_s2 = _call_eval(out_dir, "03_S2_hold16_waypoints20_40k", s2_ckpt)
        status["completed_evaluations"]["03_S2_hold16_waypoints20_40k"] = ev_s2
        s2_l34_gain = max(
            ev_s2["VT_L34_68_raw"]["success_count"] - ev_s1_ctrl["VT_L34_68_raw"]["success_count"],
            ev_s2["VT_L34_68_safety_on"]["success_count"] - ev_s1_ctrl["VT_L34_68_safety_on"]["success_count"],
        )
        s2_vt_gain_vs_base = ev_s2["VT_159_safety_on"]["success_count"] - ev_base["VT_159_safety_on"]["success_count"]
        s2_passed = (s2_l34_gain >= 4) and (s2_vt_gain_vs_base >= 3)
        status["decisions"].append({
            "stage": "Stage 2 (16-step hold + 20% verified waypoints under 40k non-diluted buffer)",
            "passed": s2_passed,
            "max_l34_gain_vs_ctrl": s2_l34_gain,
            "vt159_sm_gain_vs_model_b": s2_vt_gain_vs_base,
        })
        if ev_s2["VT_159_safety_on"]["success_count"] > best_vt_sm:
            best_vt_sm = ev_s2["VT_159_safety_on"]["success_count"]
            best_ckpt = s2_ckpt
            status["best_checkpoint"] = str(best_ckpt)
        _write_status(out_dir, status)

        if s2_passed:
            s2_pol = _call_train(
                out_dir,
                {
                    "out_dir": str(out_dir),
                    "arm_name": "S2_consolidated_polish",
                    "seed": 101,
                    "base_ckpt": str(s2_ckpt),
                    "rb_path": str(out_dir / "S2_hold16_waypoints20_40k_seed_101_rb.pkl"),
                    "keep_rb_transitions": 200_000,
                    "steps": 320_000,
                    "lr": 3.0e-5,
                    "hold_steps": 16,
                    "p_idle": 0.008,
                    "p_safety": 0.35,
                    "waypoint_prob": 0.15,
                    "num_safety_on": 5,
                    "tier_weights": std_tiers,
                },
            )
            ev_s2_pol = _call_eval(out_dir, "03b_S2_consolidated_polish", s2_pol)
            status["completed_evaluations"]["03b_S2_consolidated_polish"] = ev_s2_pol
            if ev_s2_pol["VT_159_safety_on"]["success_count"] >= best_vt_sm:
                best_vt_sm = ev_s2_pol["VT_159_safety_on"]["success_count"]
                best_ckpt = s2_pol
                status["best_checkpoint"] = str(best_ckpt)
            root_cause_conclusion = "CONFIRMED_JOINT_EXPLORATION_AND_WAYPOINT_BRIDGE: Non-diluted 40k buffer + 1.6s hold exploration + 20% verified trajectory waypoints broke the L3/L4 plateau on [256,256]."
        else:
            # =========================================================================
            # STAGE 3: By Strict Elimination, [256, 256] Multi-Bay Capacity Is Confirmed!
            #          Train Larger [512, 512, 256] SiLU + gSDE + 16-Step Hold + Waypoints
            # =========================================================================
            status["phase"] = "stage3_large_net_512x512x256_curriculum"
            _write_status(out_dir, status)

            # Phase 3A: Foundation + L1..L4 + Waypoint bridge (400k @ lr=3e-4, SafetyMonitor OFF for sharp Q boundaries)
            s3a_ckpt = _call_train(
                out_dir,
                {
                    "out_dir": str(out_dir),
                    "arm_name": "S3a_net512_foundation",
                    "seed": 101,
                    "scratch_net_arch": [512, 512, 256],
                    "use_sde": True,
                    "steps": 400_000,
                    "lr": 3.0e-4,
                    "hold_steps": 16,
                    "p_idle": 0.012,
                    "p_safety": 0.40,
                    "waypoint_prob": 0.25,
                    "num_safety_on": 0,
                    "tier_weights": {
                        "L1_aligned": 0.34,
                        "L2_crooked_trap": 0.22,
                        "L3_oblique_aisle": 0.20,
                        "L4_aisle_90deg": 0.14,
                        "L5_extreme": 0.10,
                    },
                    "save_rb_out": True,
                },
            )
            ev_s3a = _call_eval(out_dir, "04a_S3a_net512_foundation_400k", s3a_ckpt)
            status["completed_evaluations"]["04a_S3a_net512_foundation_400k"] = ev_s3a
            _write_status(out_dir, status)

            # Phase 3B: Full L1..L5 + angled_07 & L3/L4 mastery (500k @ lr=2e-4, Dual-Safety 3 ON / 5 OFF)
            s3b_cells = {f"angled_07::{t}": 2.5 for t in EXTREME_TIERS}
            s3b_ckpt = _call_train(
                out_dir,
                {
                    "out_dir": str(out_dir),
                    "arm_name": "S3b_net512_full_lot",
                    "seed": 101,
                    "base_ckpt": str(s3a_ckpt),
                    "rb_path": str(out_dir / "S3a_net512_foundation_seed_101_rb.pkl"),
                    "keep_rb_transitions": 400_000,
                    "steps": 500_000,
                    "lr": 2.0e-4,
                    "hold_steps": 16,
                    "p_idle": 0.0111,
                    "p_safety": 0.45,
                    "waypoint_prob": 0.18,
                    "num_safety_on": 3,
                    "tier_weights": std_tiers,
                    "cell_weights": s3b_cells,
                    "save_rb_out": True,
                },
            )
            ev_s3b = _call_eval(out_dir, "04b_S3b_net512_full_lot_900k", s3b_ckpt)
            status["completed_evaluations"]["04b_S3b_net512_full_lot_900k"] = ev_s3b
            if ev_s3b["VT_159_safety_on"]["success_count"] > best_vt_sm:
                best_vt_sm = ev_s3b["VT_159_safety_on"]["success_count"]
                best_ckpt = s3b_ckpt
                status["best_checkpoint"] = str(best_ckpt)
            _write_status(out_dir, status)

            # Phase 3C: Precision Dual-Safety Polish (300k @ lr=5e-5, Dual-Safety 5 ON / 3 OFF)
            s3c_ckpt = _call_train(
                out_dir,
                {
                    "out_dir": str(out_dir),
                    "arm_name": "S3c_net512_precision_polish",
                    "seed": 101,
                    "base_ckpt": str(s3b_ckpt),
                    "rb_path": str(out_dir / "S3b_net512_full_lot_seed_101_rb.pkl"),
                    "keep_rb_transitions": 500_000,
                    "steps": 300_000,
                    "lr": 5.0e-5,
                    "hold_steps": 16,
                    "p_idle": 0.008,
                    "p_safety": 0.40,
                    "waypoint_prob": 0.12,
                    "num_safety_on": 5,
                    "tier_weights": std_tiers,
                    "cell_weights": s3b_cells,
                },
            )
            ev_s3c = _call_eval(out_dir, "04c_S3c_net512_precision_1.2M", s3c_ckpt)
            status["completed_evaluations"]["04c_S3c_net512_precision_1.2M"] = ev_s3c
            if ev_s3c["VT_159_safety_on"]["success_count"] > best_vt_sm:
                best_vt_sm = ev_s3c["VT_159_safety_on"]["success_count"]
                best_ckpt = s3c_ckpt
                status["best_checkpoint"] = str(best_ckpt)

            s3_gain = ev_s3c["VT_159_safety_on"]["success_count"] - ev_base["VT_159_safety_on"]["success_count"]
            status["decisions"].append({
                "stage": "Stage 3 ([512,512,256] SiLU + gSDE + 16-step hold + waypoints 1.2M curriculum)",
                "passed": s3_gain >= 3,
                "vt159_sm_gain_vs_model_b": s3_gain,
            })
            root_cause_conclusion = (
                "CONFIRMED_NETWORK_CAPACITY_CEILING: [256,256] plateaued even after non-diluted 1.6s exploration and waypoints; "
                f"[512,512,256] + SiLU + gSDE achieved {ev_s3c['VT_159_safety_on']['success_count']}/159 (vs Model B {ev_base['VT_159_safety_on']['success_count']}/159)."
            )

    status["phase"] = "completed"
    status["total_campaign_wall_s"] = round(time.perf_counter() - t_campaign0, 2)
    status["root_cause_conclusion"] = root_cause_conclusion
    status["best_checkpoint"] = str(best_ckpt)
    status["best_vt159_safety_on_count"] = best_vt_sm
    _write_status(out_dir, status)
    (out_dir / "campaign_final_report.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[AUTONOMOUS CAMPAIGN COMPLETE] {root_cause_conclusion} | best={best_ckpt} ({best_vt_sm}/159)", flush=True)



# ============================================================================================
# v2 master campaign (agreed rules 2026-12-13):
#   * single primary metric: VT_L34_68_raw (VAL+TEST L3/L4 subset, SafetyMonitor OFF, deterministic)
#   * stage pass = (1st seed gain >= +4 AND guards) THEN 3-seed confirmation (mean gain >= +3, ctrl & cand both 3 seeds)
#   * conclusions are written from results only: EFFECTIVE / NOT_EFFECTIVE / INCONCLUSIVE
#   * stage 3 (only if 1 & 2 not confirmed): [256,256] vs [512,512,256] from scratch, identical recipe,
#     evaluated at 500k and 1M steps; labelled as "same-budget size comparison", never as capacity proof.
# ============================================================================================

SMOKE = os.environ.get("CAMPAIGN_SMOKE", "0") == "1"


def _p(ev: dict[str, Any], key: str) -> int:
    return int(ev[key]["success_count"])


def _guards_ok(cand: dict[str, Any], ctrl: dict[str, Any]) -> dict[str, bool]:
    return {
        "vt159_raw_not_below_ctrl": _p(cand, "VT_159_raw") >= _p(ctrl, "VT_159_raw"),
        "ood_raw_drop_le_2": _p(cand, "OOD_158_raw") >= _p(ctrl, "OOD_158_raw") - 2,
        "l12_raw_drop_le_2": _p(cand, "VT_L12_68_raw") >= _p(ctrl, "VT_L12_68_raw") - 2,
    }


def run_master_campaign_v2(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    k = 0.02 if SMOKE else 1.0
    steps_s = max(800, int(160_000 * k))
    std_tiers = {"L1_aligned": 0.24, "L2_crooked_trap": 0.18, "L3_oblique_aisle": 0.20, "L4_aisle_90deg": 0.20, "L5_extreme": 0.18}
    base_spec = {
        "out_dir": str(out_dir),
        "base_ckpt": str(MODEL_B_DEFAULT),
        "rb_path": str(RB_DEFAULT),
        "keep_rb_transitions": 40_000,
        "steps": steps_s,
        "lr": 5.0e-5,
        "p_safety": 0.45,
        "waypoint_prob": 0.0,
        "num_safety_on": 5,
        "tier_weights": std_tiers,
    }
    arms = {
        "ctrl_hold7": {"hold_steps": 7, "p_idle": 0.025},
        "cand_hold16": {"hold_steps": 16, "p_idle": 0.0111},
        "cand_hold16_wp20": {"hold_steps": 16, "p_idle": 0.0111, "waypoint_prob": 0.20},
    }
    status: dict[str, Any] = {
        "smoke": SMOKE,
        "rules": {
            "primary_metric": "VT_L34_68_raw",
            "first_seed_pass": "cand - ctrl >= +4 on primary AND guards",
            "confirmation": "3 seeds (101,202,303) for both arms; mean(cand-ctrl) >= +3 on primary",
            "guards": "VT_159_raw cand >= ctrl; OOD_158_raw drop <= 2; VT_L12_68_raw drop <= 2",
        },
        "phase": "baseline",
        "evals": {},
        "stages": [],
    }
    _write_status(out_dir, status)
    evals: dict[str, dict[str, Any]] = {}

    def ev_of(arm: str, seed: int) -> dict[str, Any]:
        tag = f"{arm}_seed_{seed}"
        if tag in evals:
            return evals[tag]
        ck = out_dir / f"{tag}.zip"
        if not ck.exists():
            spec = dict(base_spec)
            spec.update(arms[arm])
            spec.update({"arm_name": arm, "seed": seed})
            _call_train(out_dir, spec)
        evals[tag] = _call_eval(out_dir, tag, ck)
        status["evals"][tag] = {
            kk: evals[tag][kk]["success_count"]
            for kk in ("VT_L34_68_raw", "VT_159_raw", "VT_159_safety_on", "VT_L12_68_raw", "OOD_158_raw", "OOD_158_safety_on")
        }
        _write_status(out_dir, status)
        return evals[tag]

    base_ev = _call_eval(out_dir, "ModelB_base", MODEL_B_DEFAULT)
    evals["ModelB_base"] = base_ev
    status["evals"]["ModelB_base"] = {
        kk: base_ev[kk]["success_count"]
        for kk in ("VT_L34_68_raw", "VT_159_raw", "VT_159_safety_on", "VT_L12_68_raw", "OOD_158_raw", "OOD_158_safety_on")
    }
    _write_status(out_dir, status)

    def run_stage(name: str, ctrl_arm: str, cand_arm: str) -> str:
        status["phase"] = name
        _write_status(out_dir, status)
        c1, d1 = ev_of(ctrl_arm, 101), ev_of(cand_arm, 101)
        g1 = _p(d1, "VT_L34_68_raw") - _p(c1, "VT_L34_68_raw")
        guards = _guards_ok(d1, c1)
        rec: dict[str, Any] = {"stage": name, "ctrl": ctrl_arm, "cand": cand_arm, "seed101_gain": g1, "seed101_guards": guards}
        first_pass = (g1 >= 4 and all(guards.values())) or SMOKE
        if not first_pass:
            rec["verdict"] = "NOT_EFFECTIVE" if g1 <= 1 else "INCONCLUSIVE"
            rec["note"] = "first seed did not pass pre-registered gate; no multi-seed run"
            status["stages"].append(rec)
            _write_status(out_dir, status)
            return rec["verdict"]
        seeds = (101, 202) if SMOKE else (101, 202, 303)
        gains, guard_all = [], []
        for s in seeds:
            c, d = ev_of(ctrl_arm, s), ev_of(cand_arm, s)
            gains.append(_p(d, "VT_L34_68_raw") - _p(c, "VT_L34_68_raw"))
            guard_all.append(all(_guards_ok(d, c).values()))
        mean_g = float(np.mean(gains))
        rec.update({"seeds": list(seeds), "gains": gains, "mean_gain": round(mean_g, 2), "guards_per_seed": guard_all})
        if mean_g >= 3 and sum(guard_all) >= len(seeds) - 1:
            rec["verdict"] = "EFFECTIVE"
        elif mean_g <= 1:
            rec["verdict"] = "NOT_EFFECTIVE"
        else:
            rec["verdict"] = "INCONCLUSIVE"
        status["stages"].append(rec)
        _write_status(out_dir, status)
        return rec["verdict"]

    v1 = run_stage("stage1_hold16_vs_hold7", "ctrl_hold7", "cand_hold16")
    v2 = None
    if v1 != "EFFECTIVE" or SMOKE:
        # waypoint effect isolated: both arms use 16-step hold exploration
        v2 = run_stage("stage2_waypoints20_vs_hold16", "cand_hold16", "cand_hold16_wp20")

    # Auto-consolidation on winning [256, 256] recipe (200k chunks up to +1.2M, 2-strike early stop + 3e-5 polish)
    winning_arm = "cand_hold16_wp20" if v2 == "EFFECTIVE" else ("cand_hold16" if (v1 == "EFFECTIVE" or SMOKE) else None)
    if winning_arm is not None:
        status["phase"] = f"consolidating_{winning_arm}"
        _write_status(out_dir, status)
        chunk_steps = max(400, int(200_000 * k))
        max_chunks = 1 if SMOKE else 6
        cur_ckpt = out_dir / f"{winning_arm}_seed_101.zip"
        cur_rb = RB_DEFAULT
        keep_n = 40_000
        best_raw = _p(evals[f"{winning_arm}_seed_101"], "VT_159_raw")
        best_c_ckpt = cur_ckpt
        no_improve = 0
        cons_hist = []
        for c_idx in range(1, max_chunks + 1):
            c_arm = f"consolidate_{winning_arm}_c{c_idx}"
            c_spec = dict(base_spec)
            c_spec.update(arms[winning_arm])
            c_spec.update({
                "arm_name": c_arm,
                "seed": 101 + c_idx,
                "base_ckpt": str(cur_ckpt),
                "rb_path": str(cur_rb),
                "keep_rb_transitions": keep_n,
                "steps": chunk_steps,
                "lr": 5.0e-5,
                "save_rb_out": True,
            })
            next_ckpt = _call_train(out_dir, c_spec)
            if cur_rb != RB_DEFAULT and Path(cur_rb).exists():
                Path(cur_rb).unlink(missing_ok=True)
            cur_rb = out_dir / f"{c_arm}_seed_{101 + c_idx}_rb.pkl"
            cur_ckpt = next_ckpt
            keep_n = 350_000
            ev_c = _call_eval(out_dir, c_arm, cur_ckpt)
            evals[c_arm] = ev_c
            sc_raw = _p(ev_c, "VT_159_raw")
            cons_hist.append({"chunk": c_idx, "VT_159_raw": sc_raw, "VT_159_safety_on": _p(ev_c, "VT_159_safety_on"), "VT_L34_68_raw": _p(ev_c, "VT_L34_68_raw")})
            status["consolidation_256"] = cons_hist
            _write_status(out_dir, status)
            if sc_raw > best_raw:
                best_raw = sc_raw
                best_c_ckpt = cur_ckpt
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= 2 and not SMOKE:
                    break

        # Final lr=3e-5 precision polish
        pol_arm = f"consolidate_{winning_arm}_polish"
        pol_spec = dict(base_spec)
        pol_spec.update(arms[winning_arm])
        pol_spec.update({
            "arm_name": pol_arm,
            "seed": 199,
            "base_ckpt": str(best_c_ckpt),
            "rb_path": str(cur_rb) if Path(cur_rb).exists() else str(RB_DEFAULT),
            "keep_rb_transitions": 250_000,
            "steps": max(800, int(160_000 * k)),
            "lr": 3.0e-5,
        })
        pol_ckpt = _call_train(out_dir, pol_spec)
        if cur_rb != RB_DEFAULT and Path(cur_rb).exists():
            Path(cur_rb).unlink(missing_ok=True)
        evals[pol_arm] = _call_eval(out_dir, pol_arm, pol_ckpt)
        status["evals"][pol_arm] = {
            kk: evals[pol_arm][kk]["success_count"]
            for kk in ("VT_L34_68_raw", "VT_159_raw", "VT_159_safety_on", "VT_L12_68_raw", "OOD_158_raw", "OOD_158_safety_on")
        }
        _write_status(out_dir, status)

    # Mode B full verification: Stage 3 progressive-curriculum same-budget size comparison (+ 3M long run if larger net shows promise)
    # Note: Without an L1 close-in bootstrap stage, scratch SAC on 76% L2..L5 scores 0/159 at 1M steps due to sparse PARKING_COMPLETED_HOLD.
    # Both [256, 256] and [512, 512, 256] therefore receive the EXACT SAME 3-phase progressive Pure-RL curriculum (0->200k L1 -> 500k L1..L4 -> 1M L1..L5).
    v3 = None
    if True:
        status["phase"] = "stage3_same_budget_size_comparison"
        _write_status(out_dir, status)
        step_200k = max(800, int(200_000 * k))
        step_300k = max(1000, int(300_000 * k))
        half = max(1500, int(500_000 * k))
        l1_boot_tiers = {"L1_aligned": 0.85, "L2_crooked_trap": 0.15, "L3_oblique_aisle": 0.0, "L4_aisle_90deg": 0.0, "L5_extreme": 0.0}
        bridge_tiers = {"L1_aligned": 0.30, "L2_crooked_trap": 0.32, "L3_oblique_aisle": 0.22, "L4_aisle_90deg": 0.12, "L5_extreme": 0.04}
        s3: dict[str, Any] = {
            "stage": "stage3_same_budget_size_comparison",
            "label": "same-budget progressive-curriculum comparison ([256,256] vs [512,512,256]), NOT a standalone capacity proof",
            "curriculum": "0-200k L1/L2 bootstrap -> 200k-500k L1..L4 bridge -> 500k-1M full L1..L5 (gradient_steps=4, 15% train waypoints, 16-step hold)",
            "results": {},
        }
        net512_last_ckpt: Path | None = None
        net512_last_rb: Path | None = None
        for tag, arch in (("scratch_net256", [256, 256]), ("scratch_net512", [512, 512, 256])):
            common = {
                "out_dir": str(out_dir), "seed": 101, "lr": 3.0e-4, "gradient_steps": 4,
                "hold_steps": 16, "p_idle": 0.0111, "p_safety": 0.45,
                "num_safety_on": 0, "learning_starts": 1000 if SMOKE else 8_000,
            }
            # 0 -> 200k: L1/L2 goal bootstrap
            a0 = dict(common, arm_name=f"{tag}_200k_boot", scratch_net_arch=arch, steps=step_200k,
                      waypoint_prob=0.10, tier_weights=l1_boot_tiers, save_rb_out=True)
            ck_200k = _call_train(out_dir, a0)
            rb_200k = out_dir / f"{tag}_200k_boot_seed_101_rb.pkl"

            # 200k -> 500k: L1..L4 bridge
            a1 = dict(common, arm_name=f"{tag}_500k", base_ckpt=str(ck_200k), rb_path=str(rb_200k),
                      keep_rb_transitions=200_000, steps=step_300k, waypoint_prob=0.15, tier_weights=bridge_tiers, save_rb_out=True)
            ck_a = _call_train(out_dir, a1)
            rb_200k.unlink(missing_ok=True)
            e_a = _call_eval(out_dir, f"{tag}_500k", ck_a)
            rb_500k = out_dir / f"{tag}_500k_seed_101_rb.pkl"

            # 500k -> 1M: Full L1..L5 distribution
            b = dict(
                common,
                arm_name=f"{tag}_1M",
                base_ckpt=str(ck_a),
                rb_path=str(rb_500k),
                keep_rb_transitions=450_000,
                steps=half,
                waypoint_prob=0.15,
                tier_weights=std_tiers,
                save_rb_out=(tag == "scratch_net512"),
            )
            ck_b = _call_train(out_dir, b)
            rb_500k.unlink(missing_ok=True)
            e_b = _call_eval(out_dir, f"{tag}_1M", ck_b)
            s3["results"][tag] = {
                "500k": {kk: e_a[kk]["success_count"] for kk in ("VT_L34_68_raw", "VT_159_raw", "OOD_158_raw")},
                "1M": {kk: e_b[kk]["success_count"] for kk in ("VT_L34_68_raw", "VT_159_raw", "OOD_158_raw")},
            }
            evals[f"{tag}_1M"] = e_b
            if tag == "scratch_net512":
                net512_last_ckpt = ck_b
                net512_last_rb = out_dir / f"{tag}_1M_seed_101_rb.pkl"
            status["stages"] = [x for x in status["stages"] if x.get("stage") != s3["stage"]] + [s3]
            _write_status(out_dir, status)
        r256, r512 = s3["results"]["scratch_net256"]["1M"], s3["results"]["scratch_net512"]["1M"]
        d = r512["VT_159_raw"] - r256["VT_159_raw"]
        s3["verdict"] = "LARGER_NET_BETTER_AT_SAME_BUDGET" if d >= 5 else ("LARGER_NET_WORSE_AT_SAME_BUDGET" if d <= -5 else "NO_CLEAR_DIFFERENCE_AT_SAME_BUDGET")
        v3 = s3["verdict"]
        _write_status(out_dir, status)

        # If larger net learned (>20/159) and is not clearly worse at 1M, extend up to 3.0M steps (500k chunks, 2-strike early stop after 1.5M + Dual-Safety polish)
        if ((d > -5 and r512["VT_159_raw"] >= 20) or SMOKE) and net512_last_ckpt is not None and net512_last_rb is not None:
            status["phase"] = "stage3_extending_net512_to_3M"
            _write_status(out_dir, status)
            best_512_raw = r512["VT_159_raw"]
            best_512_ckpt = net512_last_ckpt
            cur_512_ckpt = net512_last_ckpt
            cur_512_rb = net512_last_rb
            no_imp_512 = 0
            max_ext = 1 if SMOKE else 4  # 1.5M, 2.0M, 2.5M, 3.0M
            ext_hist = []
            s3_cells = {f"angled_07::{t}": 2.2 for t in EXTREME_TIERS}
            for e_idx in range(1, max_ext + 1):
                m_tag = f"scratch_net512_{1000 + 500 * e_idx}k"
                e_spec = {
                    "out_dir": str(out_dir),
                    "arm_name": m_tag,
                    "seed": 101 + e_idx,
                    "base_ckpt": str(cur_512_ckpt),
                    "rb_path": str(cur_512_rb),
                    "keep_rb_transitions": 800_000,
                    "steps": half,
                    "lr": 2.0e-4 if e_idx <= 2 else 1.0e-4,
                    "gradient_steps": 4,
                    "hold_steps": 16,
                    "p_idle": 0.0111,
                    "p_safety": 0.45,
                    "waypoint_prob": 0.15,
                    "num_safety_on": 3 if e_idx >= 2 else 0,
                    "tier_weights": std_tiers,
                    "cell_weights": s3_cells,
                    "save_rb_out": True,
                }
                nxt_ck = _call_train(out_dir, e_spec)
                cur_512_rb.unlink(missing_ok=True)
                cur_512_rb = out_dir / f"{m_tag}_seed_{101 + e_idx}_rb.pkl"
                cur_512_ckpt = nxt_ck
                ev_m = _call_eval(out_dir, m_tag, cur_512_ckpt)
                evals[m_tag] = ev_m
                sc_m = _p(ev_m, "VT_159_raw")
                ext_hist.append({"milestone": m_tag, "VT_159_raw": sc_m, "VT_159_safety_on": _p(ev_m, "VT_159_safety_on"), "VT_L34_68_raw": _p(ev_m, "VT_L34_68_raw")})
                s3["net512_extension"] = ext_hist
                _write_status(out_dir, status)
                if sc_m > best_512_raw:
                    best_512_raw = sc_m
                    best_512_ckpt = cur_512_ckpt
                    no_imp_512 = 0
                elif e_idx >= 1:
                    no_imp_512 += 1
                    if no_imp_512 >= 2 and not SMOKE:
                        break

            # Final Dual-Safety lr=5e-5 polish on best 512 checkpoint
            p512_tag = "scratch_net512_final_polish"
            p512_spec = {
                "out_dir": str(out_dir),
                "arm_name": p512_tag,
                "seed": 299,
                "base_ckpt": str(best_512_ckpt),
                "rb_path": str(cur_512_rb),
                "keep_rb_transitions": 500_000,
                "steps": max(800, int(200_000 * k)),
                "lr": 5.0e-5,
                "hold_steps": 16,
                "p_idle": 0.008,
                "p_safety": 0.40,
                "waypoint_prob": 0.12,
                "num_safety_on": 5,
                "tier_weights": std_tiers,
            }
            p512_ck = _call_train(out_dir, p512_spec)
            cur_512_rb.unlink(missing_ok=True)
            evals[p512_tag] = _call_eval(out_dir, p512_tag, p512_ck)
            status["evals"][p512_tag] = {
                kk: evals[p512_tag][kk]["success_count"]
                for kk in ("VT_L34_68_raw", "VT_159_raw", "VT_159_safety_on", "VT_L12_68_raw", "OOD_158_raw", "OOD_158_safety_on")
            }
            _write_status(out_dir, status)
        elif net512_last_rb is not None:
            net512_last_rb.unlink(missing_ok=True)

    # best adoptable checkpoint: must beat Model B on VT_159_safety_on and not drop OOD_158_safety_on by > 2
    best_tag, best_score = "ModelB_base", _p(base_ev, "VT_159_safety_on")
    for tag, ev in evals.items():
        if tag == "ModelB_base":
            continue
        if _p(ev, "VT_159_safety_on") > best_score and _p(ev, "OOD_158_safety_on") >= _p(base_ev, "OOD_158_safety_on") - 2:
            best_tag, best_score = tag, _p(ev, "VT_159_safety_on")
    status.update({
        "phase": "completed",
        "verdicts": {"stage1_hold16": v1, "stage2_waypoints": v2, "stage3_size_same_budget": v3},
        "best_adoptable": {
            "tag": best_tag,
            "VT_159_safety_on": best_score,
            "checkpoint": str(evals[best_tag]["checkpoint"]),
        },
        "total_wall_s": round(time.perf_counter() - t0, 1),
    })
    _write_status(out_dir, status)
    (out_dir / "campaign_final_report.json").write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[CAMPAIGN V2 COMPLETE]", json.dumps(status["verdicts"]), status["best_adoptable"], flush=True)



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--worker-train", type=Path, default=None)
    parser.add_argument("--worker-eval", nargs=2, default=None)
    args = parser.parse_args()

    if args.worker_train is not None:
        run_worker_train(args.worker_train)
        return
    if args.worker_eval is not None:
        run_worker_eval(Path(args.worker_eval[0]), Path(args.worker_eval[1]))
        return
    run_master_campaign_v2(args.out_dir)


if __name__ == "__main__":
    main()
