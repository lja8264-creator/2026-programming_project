"""Offline 16k validation for separate actor/critic gradient clipping."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch

from parking_rl.env import load_config
from parking_rl.fresh_multimap_training import assessment, curriculum_score, write_config
from parking_rl.guarded_ppo import actor_parameters
from parking_rl.learning import TrainingSession, fixed_cases, load_policy, save_bundle, train, write_json
from parking_rl.maneuver_monitor import decision as maneuver_decision, metrics as maneuver_metrics
from parking_rl.multimap_env import MultiMapParkingEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default="/home/a/morai_ws/rear_parking/runs/separate_grad_clip_20261130/val_16k_lr5e6")
    p.add_argument("--steps", type=int, default=16384)
    p.add_argument("--lr", type=float, default=5.0e-06)
    p.add_argument("--actor-clip", type=float, default=0.5)
    a = p.parse_args()

    proj = Path("/home/a/morai_ws/rear_parking/runs/unfreeze_entry_20261128/continuous_project")
    work = Path(a.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)

    cfg = load_config(proj / "config.yaml")
    manifests = json.loads((proj / "validation_manifests.json").read_text())
    src_bundle = proj / "continuous/round_304/final"
    anchor_metrics = dict(attempts=108, parallel_success=19, other_success=31, switches=267, ready_failures=0)

    start_bundle = work / "start_bundle"
    model, norm = load_policy(src_bundle, cfg)
    before_w = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
    for _, param in actor_parameters(model.policy):
        model.policy.optimizer.state.pop(param, None)
    assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in before_w.items())
    save_bundle(model, cfg, start_bundle, norm)
    if norm:
        norm.close()

    c = copy.deepcopy(cfg)
    c["training"]["learning_rate"] = float(a.lr)
    c["training"]["stability_guard"]["actor_max_grad_norm"] = float(a.actor_clip)
    c["training"]["stop_file"] = str(work / "STOP")
    c["training"]["seed"] += 113001
    c["training"]["evaluation_workers"] = 4
    write_config(work / "config.yaml", c)

    session = TrainingSession()
    try:
        report = train(c, work / "training", a.steps, manifests["2"], start_bundle, env_factory=MultiMapParkingEnv, session=session)
    finally:
        session.close()

    cand = work / "training/final"
    m1, n1 = load_policy(cand, c)
    drift = {}
    for label, prefix in [
        ("base_actor", ("mlp_extractor.policy_net.", "action_net.")),
        ("parallel_actor", ("parallel_actor.", "parallel_action_net.", "parallel_head.")),
        ("critics", ("mlp_extractor.value_net.", "value_net.", "parallel_critic.", "parallel_value_net.")),
    ]:
        ds, ns = [], []
        for k, v0 in before_w.items():
            if k.startswith(prefix):
                ds.append((m1.policy.state_dict()[k] - v0).norm().item())
                ns.append(v0.norm().item())
        drift[label] = round(100.0 * float(np.linalg.norm(ds)) / float(np.linalg.norm(ns)), 4)
    if n1:
        n1.close()

    lines = (work / "training/progress.csv").read_text().strip().splitlines()
    hdr = lines[0].split(",")
    kls, clips, fracs = [], [], []
    for row in lines[1:]:
        d = dict(zip(hdr, row.split(",")))
        if d.get("train/approx_kl"):
            kls.append(float(d["train/approx_kl"]))
            clips.append(float(d["train/clip_fraction"]))
            fracs.append(float(d["stability/actor_step_fraction"]))

    man_eval = assessment(cand, c, fixed_cases(c["training"]["maneuver_retention"]["manifest"]), work, workers=4)
    obs_m = maneuver_metrics(man_eval["episodes"])
    verdict = maneuver_decision(obs_m, anchor_metrics, c["training"]["maneuver_retention"])

    stage_eval = assessment(cand, c, fixed_cases(manifests["2"]), work, workers=4)
    score = curriculum_score(stage_eval)
    mix = c["multimap_training"]["entry_mix"]
    med_eval = assessment(cand, c, fixed_cases(mix["validation"]), work, workers=4)
    up_eval = assessment(cand, c, fixed_cases(mix["upper_middle_validation"]), work, workers=4)
    low_eval = assessment(cand, c, fixed_cases(mix["lower_middle_validation_by_level"][2]), work, workers=4)

    summary = dict(
        steps=report["environment_steps"],
        lr=a.lr,
        actor_clip=a.actor_clip,
        weight_drift_pct=drift,
        ppo_dynamics=dict(
            mean_approx_kl=float(np.mean(kls)),
            max_approx_kl=float(np.max(kls)),
            mean_clip_fraction=float(np.mean(clips)),
            mean_step_fraction=float(np.mean(fracs)),
        ),
        stability_guard=report["stability_guard"],
        maneuver_metrics=obs_m,
        maneuver_decision=verdict,
        stage_score=score,
        stage_oob=stage_eval["aggregate"]["out_of_bounds_rate"],
        stage_timeout=stage_eval["aggregate"]["timeout_rate"],
        stage_groups={k: round(v["clean_success_rate"], 3) for k, v in stage_eval["task_groups"].items()},
        stage_grp_oob={k: round(v["out_of_bounds_rate"], 3) for k, v in stage_eval["task_groups"].items()},
        stage_maps={k: round(v["clean_success_rate"], 3) for k, v in stage_eval["maps"].items()},
        medium_clean=med_eval["aggregate"]["clean_success_rate"],
        upper_middle_clean=up_eval["aggregate"]["clean_success_rate"],
        lower_middle_clean=low_eval["aggregate"]["clean_success_rate"],
        lower_middle_parallel=low_eval["task_groups"]["parallel"]["clean_success_rate"],
    )
    write_json(work / "validation_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
