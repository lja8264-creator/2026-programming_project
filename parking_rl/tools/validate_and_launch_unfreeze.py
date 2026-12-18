"""Validate unfrozen LR + relaxed switch-ratio settings and launch continuous project."""
import argparse
import copy
import json
import shutil
from pathlib import Path
import torch

from parking_rl.env import load_config
from parking_rl.fresh_multimap_training import assessment, curriculum_score, launch, write_config
from parking_rl.learning import TrainingSession, fixed_cases, load_policy, save_bundle, train, write_json
from parking_rl.maneuver_monitor import decision as maneuver_decision, metrics as maneuver_metrics
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.parallel_residual_policy import configure_base_actor_rate


OLD_PROJECT = Path("/home/a/morai_ws/rear_parking/runs/update_stability_20261125/continuous_project")
ANCHOR_BUNDLE = OLD_PROJECT / "continuous/round_2248/final"
ANCHOR_METRICS = dict(attempts=108, parallel_success=18, other_success=30, switches=216, ready_failures=0)


def build_tuned_config(source_config, launch_source, out_root, *, base_actor_rate=0.2, learning_rate=1.5e-05):
    c = copy.deepcopy(source_config)
    c["training"]["learning_rate"] = float(learning_rate)
    c["training"]["stability_guard"]["reference_stop_min_probability"] = 0.80
    rule = c["training"]["maneuver_retention"]
    rule.update(
        reference_bundle=str(launch_source),
        reference_metrics=dict(ANCHOR_METRICS),
        every_rounds=8,
        maximum_switch_ratio=1.25,
        learning_rate_backoff=dict(after_rejections=2, factor=0.5, minimum=5.0e-06),
        learning_rate_recovery=dict(after_acceptances=3, factor=1.25, maximum=float(learning_rate)),
    )
    c["multimap_training"]["start_stage"] = 2
    c["multimap_training"]["entry_mix_level"] = 0
    c["multimap_training"]["parallel_alignment_level"] = 2
    c["training"]["seed"] += 20261128
    c["training"]["stop_file"] = str(out_root / "STOP")
    return c


def prepare_launch_source(source_config, dest_dir, base_actor_rate=0.33):
    model, norm = load_policy(ANCHOR_BUNDLE, source_config)
    try:
        before = {k: v.detach().clone() for k, v in model.policy.state_dict().items()}
        configure_base_actor_rate(model, base_actor_rate)
        assert all(torch.equal(v, model.policy.state_dict()[k]) for k, v in before.items())
        cfg = copy.deepcopy(source_config)
        cfg["training"]["policy_kwargs"] = dict(
            cfg["training"].get("policy_kwargs", {}), parallel_spec=model.policy.parallel_spec
        )
        save_bundle(model, cfg, dest_dir, norm)
        return model.policy.parallel_spec
    finally:
        if norm:
            norm.close()


def run_validation(work_dir: Path, steps: int = 16384, base_actor_rate: float = 0.2, learning_rate: float = 1.5e-05):
    work_dir.mkdir(parents=True, exist_ok=True)
    source_cfg = load_config(OLD_PROJECT / "config.yaml")
    manifests = json.loads((OLD_PROJECT / "validation_manifests.json").read_text())

    launch_source = work_dir / "launch_source"
    if not (launch_source / "metadata.json").exists():
        parallel_spec = prepare_launch_source(source_cfg, launch_source, base_actor_rate=base_actor_rate)
    else:
        m, n = load_policy(launch_source, source_cfg)
        parallel_spec = m.policy.parallel_spec
        if n:
            n.close()

    c = build_tuned_config(source_cfg, launch_source, work_dir, base_actor_rate=base_actor_rate, learning_rate=learning_rate)
    c["training"]["policy_kwargs"] = dict(c["training"].get("policy_kwargs", {}), parallel_spec=parallel_spec)
    write_config(work_dir / "config.yaml", c)

    train_dir = work_dir / "training"
    session = TrainingSession()
    try:
        report = train(c, train_dir, steps, manifests["2"], launch_source, env_factory=MultiMapParkingEnv, session=session)
    finally:
        session.close()

    cand = train_dir / "final"
    workers = int(c["training"].get("evaluation_workers", 8))

    maneuver_eval = assessment(cand, c, fixed_cases(c["training"]["maneuver_retention"]["manifest"]), work_dir, workers=workers)
    obs_metrics = maneuver_metrics(maneuver_eval["episodes"])
    verdict = maneuver_decision(obs_metrics, ANCHOR_METRICS, c["training"]["maneuver_retention"])

    stage_eval = assessment(cand, c, fixed_cases(manifests["2"]), work_dir, workers=workers)
    stage_score = curriculum_score(stage_eval)

    mix = c["multimap_training"]["entry_mix"]
    medium_eval = assessment(cand, c, fixed_cases(mix["validation"]), work_dir, workers=workers)
    upper_eval = assessment(cand, c, fixed_cases(mix["upper_middle_validation"]), work_dir, workers=workers)
    lower_eval = assessment(cand, c, fixed_cases(mix["lower_middle_validation_by_level"][2]), work_dir, workers=workers)

    summary = dict(
        steps=report["environment_steps"],
        stability_guard=report["stability_guard"],
        maneuver_metrics=obs_metrics,
        maneuver_decision=verdict,
        stage_score=stage_score,
        stage_aggregate=stage_eval["aggregate"],
        stage_styles={k: v["clean_success_rate"] for k, v in stage_eval.get("styles", {}).items()},
        stage_groups={k: v["clean_success_rate"] for k, v in stage_eval.get("task_groups", {}).items()},
        medium_clean=medium_eval["aggregate"]["clean_success_rate"],
        medium_groups={k: v["clean_success_rate"] for k, v in medium_eval.get("task_groups", {}).items()},
        upper_middle_clean=upper_eval["aggregate"]["clean_success_rate"],
        upper_middle_groups={k: v["clean_success_rate"] for k, v in upper_eval.get("task_groups", {}).items()},
        lower_middle_clean=lower_eval["aggregate"]["clean_success_rate"],
        lower_middle_parallel=lower_eval["task_groups"]["parallel"]["clean_success_rate"],
        candidate=str(cand),
    )
    write_json(work_dir / "validation_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def launch_continuous(work_dir: Path, project_dir: Path, use_validated_candidate: bool = True, base_actor_rate: float = 0.2, learning_rate: float = 1.5e-05):
    old_status = json.loads((OLD_PROJECT / "continuous/auto_status.json").read_text())
    if old_status.get("phase") != "stopped":
        raise RuntimeError(f"Old project is not stopped yet: phase={old_status.get('phase')}")

    summary = json.loads((work_dir / "validation_summary.json").read_text())
    source_cfg = load_config(OLD_PROJECT / "config.yaml")

    project_dir.mkdir(parents=True, exist_ok=False)
    launch_source = project_dir / "launch_source"

    if use_validated_candidate and summary["maneuver_decision"]["retained"]:
        shutil.copytree(Path(summary["candidate"]), launch_source)
        m, n = load_policy(launch_source, source_cfg)
        parallel_spec = m.policy.parallel_spec
        if n:
            n.close()
        ref_metrics = summary["maneuver_metrics"] if summary["maneuver_decision"]["promote"] else dict(ANCHOR_METRICS)
    else:
        parallel_spec = prepare_launch_source(source_cfg, launch_source, base_actor_rate=base_actor_rate)
        ref_metrics = dict(ANCHOR_METRICS)

    c = build_tuned_config(source_cfg, launch_source, project_dir / "continuous", base_actor_rate=base_actor_rate, learning_rate=learning_rate)
    c["training"]["policy_kwargs"] = dict(c["training"].get("policy_kwargs", {}), parallel_spec=parallel_spec)
    c["training"]["maneuver_retention"]["reference_metrics"] = ref_metrics

    old_steps = int(json.loads((Path(old_status["resume"]) / "metadata.json").read_text())["timesteps"])
    cand_steps = int(json.loads((launch_source / "metadata.json").read_text())["timesteps"])
    c["training"]["resume_timestep_floor"] = max(old_steps, cand_steps)
    write_config(project_dir / "config.yaml", c)

    for name in ("legacy_config.yaml", "legacy_reference.json", "validation_manifests.json"):
        shutil.copy2(OLD_PROJECT / name, project_dir / name)

    write_json(
        project_dir / "pilot_comparison.json",
        dict(
            source_validation=str(work_dir / "validation_summary.json"),
            selected=str(launch_source),
            baseline_anchor=ANCHOR_METRICS,
            validation_metrics=summary["maneuver_metrics"],
            reason="Unfroze LR (3e-5, base_actor_lr_scale=0.33), enabled opt-in LR recovery, relaxed switch ratio to 1.25, and raised stop probe confidence threshold to 0.80",
            physics_and_success_rules_unchanged=True,
        ),
    )

    controller = project_dir / "continuous"
    controller.mkdir()
    write_json(
        controller / "auto_status.json",
        dict(
            phase="prepared",
            resume=str(launch_source),
            profile=2,
            history=[],
            stage_best={},
            parallel_alignment_level=2,
            entry_mix_level=0,
            effective_learning_rate=float(learning_rate),
        ),
    )
    launch(project_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work-dir", default="/home/a/morai_ws/rear_parking/runs/unfreeze_entry_20261128/validation_16k")
    p.add_argument("--project-dir", default="/home/a/morai_ws/rear_parking/runs/unfreeze_entry_20261128/continuous_project")
    p.add_argument("--steps", type=int, default=16384)
    p.add_argument("--learning-rate", type=float, default=1.5e-05)
    p.add_argument("--base-actor-rate", type=float, default=0.2)
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--launch", action="store_true")
    a = p.parse_args()
    work_dir = Path(a.work_dir).resolve()
    if a.validate_only or not a.launch:
        run_validation(work_dir, steps=a.steps, base_actor_rate=a.base_actor_rate, learning_rate=a.learning_rate)
    if a.launch:
        launch_continuous(work_dir, Path(a.project_dir).resolve(), base_actor_rate=a.base_actor_rate, learning_rate=a.learning_rate)


if __name__ == "__main__":
    main()
