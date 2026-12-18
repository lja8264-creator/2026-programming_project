#!/usr/bin/env python3
"""Diagnostic (NOT for adoption): can the current [256,256] SAC learn L3/L4 aisle starts when trained on them alone?

Same conditions as A_control_0pct in v18_ab_waypoint_starts_20261213 (Model B start, same replay buffer,
lr=5e-5, +160k steps, seed 101, SafetyMonitor OFF in training). ONLY change: start distribution = L3/L4 only.
Interpretation is pre-registered in diag_preregistration.json.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

from parking_v18.config import DEFAULT_CONFIG_PATH, load_v18_config
from parking_v18.training.pure_sac_mastery_booster import MasteryProceduralSampler

ROOT = DEFAULT_CONFIG_PATH.parents[2]
AB_PATH = ROOT / "tools" / "run_ab_waypoint_experiment.py"
spec = importlib.util.spec_from_file_location("abx", AB_PATH)
abx = importlib.util.module_from_spec(spec)
sys.modules["abx"] = abx
spec.loader.exec_module(abx)

OUT = ROOT / "runs" / "v18_diag_l34_only_20261213"
MODEL_B = ROOT / "saved_releases" / "v18_pure_sac_20261212" / "checkpoints" / "pure_sac_model_B_precision_6cm_2.98M_seed_101.zip"
RB = ROOT / "runs" / "v18_pure_sac_mastery" / "pure_sac_dual_best_replay_buffer_seed_101.pkl"
CONTROL = ROOT / "runs" / "v18_ab_waypoint_starts_20261213" / "A_control_0pct_seed_101.zip"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(load_v18_config())
    cfg["training"]["sac"]["learning_rate"] = 5.0e-5
    cfg["training"]["sac"]["train_freq_steps"] = 2
    cfg["training"]["sac"]["gradient_steps"] = 2

    prereg = {
        "question": "Is L3/L4 failure a capacity limit, or interference from the mixed distribution?",
        "only_change_vs_A_control": "start distribution = L3_oblique_aisle 0.5 + L4_aisle_90deg 0.5 (no L1/L2/L5)",
        "primary_metric": "raw (SafetyMonitor OFF) success on VAL+TEST L3/L4 subset (fixed cases), vs Model B and A_control",
        "interpretation": {
            "big_gain (>= +8 cases on L3/L4 subset)": "current net CAN learn these; mixed-distribution interference / sampling is the bottleneck",
            "small_or_no_gain (<= +3)": "focus alone does not help -> exploration / observation more likely than capacity",
            "in_between": "inconclusive with 1 seed",
        },
        "adoption": "NEVER adopted (easy tiers expected to drop); diagnostic only",
    }
    (OUT / "diag_preregistration.json").write_text(json.dumps(prereg, indent=2, ensure_ascii=False), encoding="utf-8")

    # Patch the arm trainer's sampler to L3/L4-only by wrapping MasteryProceduralSampler construction
    orig_cls = abx.MasteryProceduralSampler

    def _l34_sampler(**kwargs):
        kwargs = dict(kwargs)
        kwargs["tier_weights"] = {
            "L1_aligned": 0.0,
            "L2_crooked_trap": 0.0,
            "L3_oblique_aisle": 0.5,
            "L4_aisle_90deg": 0.5,
            "L5_extreme": 0.0,
        }
        kwargs["min_l1_share"] = 0.0
        return orig_cls(**kwargs)

    abx.MasteryProceduralSampler = _l34_sampler  # type: ignore[assignment]
    ckpt = abx._train_single_arm(
        arm_name="DIAG_L34_only",
        waypoint_prob=0.0,
        trajectories=[],
        cfg=cfg,
        model_b_path=MODEL_B,
        rb_path=RB,
        out_dir=OUT,
        train_steps=160_000,
        lr_val=5.0e-5,
        seed=101,
    )
    abx.MasteryProceduralSampler = orig_cls  # type: ignore[assignment]

    bench = json.loads((DEFAULT_CONFIG_PATH.parent / "pure_rl_extreme_eval_benchmark.json").read_text(encoding="utf-8"))
    vt = [r for r in bench["records"] if r["split"] in ("val", "test") and r["pullout_type"] != "L5c_pillar_pinch"]
    vt_l34 = [r for r in vt if r["bucket_tag"] in ("L3_oblique_aisle", "L4_aisle_90deg")]
    ood = [r for r in bench["records"] if r["split"] == "ood" and r["pullout_type"] != "L5c_pillar_pinch"]

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=8)
    table = {}
    try:
        for tag, p in [("ModelB", MODEL_B), ("A_control_mixed", CONTROL), ("DIAG_L34_only", ckpt)]:
            rows_vt = abx._eval_split_safe(p, vt, cfg, False, pool)
            rows_ood = abx._eval_split_safe(p, ood, cfg, False, pool)
            l34_rows = [x for x in rows_vt if x["bucket_tag"] in ("L3_oblique_aisle", "L4_aisle_90deg")]
            table[tag] = {
                "VT_L34_raw": abx._aggregate_eval_rows(l34_rows, False),
                "VT_159_raw": abx._aggregate_eval_rows(rows_vt, False),
                "OOD_158_raw": abx._aggregate_eval_rows(rows_ood, False),
                "per_case_vt": [(x["target_bay_id"], x["bucket_tag"], bool(x["is_success"])) for x in rows_vt],
            }
            a = table[tag]
            print(
                f"[DIAG | {tag}] VT_L3L4 {a['VT_L34_raw']['success_count']}/{a['VT_L34_raw']['num_episodes']} | "
                f"VT_159 {a['VT_159_raw']['success_count']}/159 tiers={a['VT_159_raw']['tier_success_rates']} | "
                f"OOD {a['OOD_158_raw']['success_count']}/158",
                flush=True,
            )
    finally:
        pool.terminate()
        pool.join()

    (OUT / "diag_l34_report.json").write_text(json.dumps({"prereg": prereg, "eval": table}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("[DIAG DONE]", OUT / "diag_l34_report.json", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
