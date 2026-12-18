#!/usr/bin/env python3
"""Failure diagnosis for weak bay x L3/L4 cells + held-out weak-cell eval set.

1. Re-runs all benchmark L3/L4 records (val/test/ood, raw = no safety monitor) with a per-step trace.
2. Builds (once) a weak-cell eval set: WEAK_BAYS x (L3, L4) x N poses, drawn with a dedicated seed that
   no training run uses. It is for evaluation only and must never be fed to training.
3. Writes per-episode summaries + compact traces to JSON for offline classification.

Read-only with respect to checkpoints and training runs.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import SAC
import torch

from parking_v18.config import DEFAULT_CONFIG_PATH, load_v18_config
from parking_v18.envs.gym_env import ParkingV18Env
from parking_v18.geometry.collision import TargetBayCollisionScene
from parking_v18.geometry.lot_map import ObstacleSpec, ParkingLotLayout
from parking_v18.safety.monitor import SafetyMonitorConfig
from parking_v18.training.pure_sac_extreme_generalization import _candidate_neighbor_bays, _spawn_safe_crooked_neighbor
from parking_v18.training.pure_sac_mastery_booster import sample_mastery_pose
from parking_v18.vehicle.kinematics import VehicleParams, VehicleState

WEAK_BAYS = ("bay_17", "bay_19", "bay_20", "bay_21")
L34 = ("L3_oblique_aisle", "L4_aisle_90deg")
WEAKSET_SEED = 920_241_215  # dedicated eval-only seed


def build_weakset(n_per_cell: int) -> list[dict[str, Any]]:
    cfg = load_v18_config()
    lot = ParkingLotLayout.load(cfg)
    vp = VehicleParams.from_config(cfg)
    rng = np.random.default_rng(WEAKSET_SEED)
    bays = {b.id: b for b in lot.selectable_rear_bays()}
    recs: list[dict[str, Any]] = []
    for bid in WEAK_BAYS:
        bay = bays[bid]
        nb = _candidate_neighbor_bays(lot, bay)
        for tier in L34:
            made = 0
            tries = 0
            while made < n_per_cell and tries < n_per_cell * 20:
                tries += 1
                mode = made % 3  # cycle: empty / clean neighbours / crooked neighbours
                if mode == 0 or not nb:
                    obs = ()
                elif mode == 1:
                    obs = tuple(b.spawn_parked_vehicle(vp) for b in nb[:2])
                else:
                    obs = tuple(_spawn_safe_crooked_neighbor(b, vp, rng, crooked=True, obs_tag=f"_ws{made}") for b in nb[:2])
                sc = TargetBayCollisionScene(lot, bid, vp, extra_obstacles=obs)
                st, sub, met = sample_mastery_pose(sc, bay, vp, tier, rng)
                if st is None:
                    continue
                recs.append({
                    "record_id": f"weak_{bid}_{tier[:2]}_{made:03d}",
                    "split": "weakset",
                    "target_bay_id": bid,
                    "bucket_tag": tier,
                    "pullout_type": sub,
                    "scene_mode": ["empty", "clean_nb", "crooked_nb"][mode if nb else 0],
                    "initial_state": st.to_dict(),
                    "extra_obstacles": [{"id": o.id, "kind": o.kind, "vertices": o.vertices.tolist()} for o in obs],
                    "metrics": met,
                })
                made += 1
    return recs


def _run_chunk(args: tuple[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    ckpt, chunk = args
    torch.set_num_threads(1)
    cfg = load_v18_config()
    mdl = SAC.load(ckpt, device="cpu")
    env = ParkingV18Env(cfg=cfg, safety_config=SafetyMonitorConfig(enabled=False))
    lot = env.sim.layout
    vp = env.sim.vehicle_params
    out = []
    for raw in chunk:
        obs_specs = tuple(ObstacleSpec(id=str(o["id"]), kind=str(o["kind"]), vertices=np.asarray(o["vertices"], float))
                          for o in raw["extra_obstacles"])
        sc = TargetBayCollisionScene(lot, raw["target_bay_id"], vp, extra_obstacles=obs_specs)
        obs, info = env.reset(seed=101, options={"target_bay_id": raw["target_bay_id"],
                                                 "initial_state": VehicleState(**raw["initial_state"]),
                                                 "extra_obstacles": obs_specs, "scene": sc})
        term = trunc = False
        trace = []
        while not (term or trunc):
            act, _ = mdl.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            s = env.sim.state
            trace.append([round(float(s.x), 3), round(float(s.y), 3), round(float(s.theta), 4), round(float(s.v), 3),
                          int(s.engaged_gear), round(float(info.get("position_error_m", float("nan"))), 3),
                          round(float(info.get("heading_error_deg", float("nan"))), 2)])
        out.append({
            "record_id": raw.get("record_id"), "split": raw.get("split"), "target_bay_id": raw["target_bay_id"],
            "bucket_tag": raw["bucket_tag"], "pullout_type": raw.get("pullout_type"), "scene_mode": raw.get("scene_mode"),
            "is_success": bool(info["is_success"]), "outcome": str(info["outcome"]), "steps": len(trace),
            "pos_err_m": float(info["position_error_m"]), "hdg_err_deg": float(info["heading_error_deg"]),
            "initial_metrics": raw.get("metrics"), "trace": trace,
        })
    env.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weakset", type=Path, required=True, help="weak-cell eval set JSON (created if missing)")
    ap.add_argument("--n-per-cell", type=int, default=30)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--no-benchmark", action="store_true", help="only run the weak-cell set")
    a = ap.parse_args()

    if not a.weakset.exists():
        ws = build_weakset(a.n_per_cell)
        a.weakset.write_text(json.dumps({"seed": WEAKSET_SEED, "purpose": "EVAL ONLY - never train on these",
                                         "records": ws}, ensure_ascii=False))
        print(f"weakset created: {len(ws)} records -> {a.weakset}", flush=True)
    recs = json.loads(a.weakset.read_text())["records"]
    if not a.no_benchmark:
        bench = json.loads((DEFAULT_CONFIG_PATH.parent / "pure_rl_extreme_eval_benchmark.json").read_text())
        recs = [r for r in bench["records"] if r["bucket_tag"] in L34 and r["pullout_type"] != "L5c_pillar_pinch"] + recs

    n = max(1, a.procs * 4)
    chunks = [recs[i::n] for i in range(n)]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        res = [x for ch in pool.map(_run_chunk, [(str(a.ckpt), c) for c in chunks if c]) for x in ch]
    a.out.write_text(json.dumps({"checkpoint": str(a.ckpt), "episodes": res}, ensure_ascii=False))

    def rate(rows):
        return f"{sum(r['is_success'] for r in rows)}/{len(rows)}"
    for split in sorted({r["split"] for r in res}):
        rows = [r for r in res if r["split"] == split]
        print(f"[{split}] {rate(rows)}", flush=True)
        for bid in sorted({r["target_bay_id"] for r in rows}):
            br = [r for r in rows if r["target_bay_id"] == bid]
            if split == "weakset" or not all(r["is_success"] for r in br):
                print(f"   {bid}: {rate(br)}  " + " ".join(f"{t[:2]}={rate([r for r in br if r['bucket_tag'] == t])}" for t in L34),
                      flush=True)


if __name__ == "__main__":
    main()
