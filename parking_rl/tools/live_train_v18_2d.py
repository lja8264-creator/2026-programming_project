#!/usr/bin/env python3
"""Real-time 2D visual 100% Pure SAC trainer (1 live rendered env + 7 parallel SubprocVecEnv workers = 8 envs).

Lets the user watch genuine online SAC exploration, failures, recoveries, and live neural-network gradient updates
in a 2D pygame window on DISPLAY=:1 without sacrificing 8-worker training throughput!

Hotkeys in the 2D window:
  T       : Toggle Watch Mode (every step rendered @ ~25 FPS) <-> Turbo Mode (render every 10th step, max speed)
  SPACE   : Pause / Resume training
  N       : Reset rendered Env 0 to a fresh procedural extreme pose
  S       : Immediately save checkpoint
  Q / ESC : Save latest checkpoint and exit cleanly
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnv
import torch

from parking_v18.config import DEFAULT_CONFIG_PATH, load_v18_config
from parking_v18.envs.gym_env import ParkingV18Env
from parking_v18.safety.monitor import SafetyMonitorConfig
from parking_v18.training.pure_sac_extreme_generalization import EXTREME_TIERS
from parking_v18.training.pure_sac_mastery_booster import (
    DEFAULT_OPERATIONAL_SAFETY_CFG,
    MasteryProceduralSampler,
    _MixedSafetyEnvThunk,
)
from parking_v18.training.reproducibility import save_model_with_metadata
from parking_v18.training.sb3_factory import create_sac_model


class HybridLiveVecEnv(VecEnv):
    """8-env Dual-Safety VecEnv: Env 0 is local rendered (SafetyMonitor ON), Envs 1..7 run in SubprocVecEnv (4 ON + 3 OFF)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        sampler: Callable[..., dict[str, Any]],
        num_envs: int = 8,
        num_safety_on: int = 5,
        seed: int = 101,
        render_mode: str = "human",
    ) -> None:
        if num_envs < 2:
            raise ValueError("HybridLiveVecEnv requires num_envs >= 2")
        self.cfg = cfg
        live_safety = DEFAULT_OPERATIONAL_SAFETY_CFG if num_safety_on >= 1 else SafetyMonitorConfig(enabled=False)
        self.live_env = ParkingV18Env(
            cfg=cfg,
            safety_config=live_safety,
            render_mode=render_mode,
            episode_sampler_fn=sampler,
        )
        bg_on = max(0, int(num_safety_on) - 1)
        off_cfg = SafetyMonitorConfig(enabled=False)
        thunks = []
        for idx in range(num_envs - 1):
            scfg = DEFAULT_OPERATIONAL_SAFETY_CFG if idx < bg_on else off_cfg
            thunks.append(_MixedSafetyEnvThunk(copy.deepcopy(cfg), sampler, scfg, seed + 100 + idx * 10007))
        self.bg_vec_env = SubprocVecEnv(thunks, start_method="spawn")
        super().__init__(
            num_envs=num_envs,
            observation_space=self.live_env.observation_space,
            action_space=self.live_env.action_space,
        )
        self._seed0 = int(seed)
        self._reset_count0 = 0
        self._pending_action0: np.ndarray | None = None
        self.last_terminal_frame_hook: Callable[[dict[str, Any]], None] | None = None
        self._ep0_start_time = time.perf_counter()
        self._ep0_return = 0.0
        self._ep0_len = 0

    def reset(self) -> np.ndarray:
        bg_obs = self.bg_vec_env.reset()
        obs0, _ = self.live_env.reset(seed=self._seed0 + self._reset_count0)
        self._reset_count0 += 1
        self._ep0_start_time = time.perf_counter()
        self._ep0_return = 0.0
        self._ep0_len = 0
        return np.vstack([obs0[None, :], bg_obs]).astype(np.float32, copy=False)

    def force_reset_live_env(self) -> np.ndarray:
        obs0, _ = self.live_env.reset(seed=self._seed0 + 100_000 + self._reset_count0)
        self._reset_count0 += 1
        self._ep0_start_time = time.perf_counter()
        self._ep0_return = 0.0
        self._ep0_len = 0
        return obs0

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_action0 = np.asarray(actions[0], dtype=np.float32).copy()
        self.bg_vec_env.step_async(actions[1:])

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        assert self._pending_action0 is not None
        # Step live_env concurrently while the 7 background subprocesses execute physics!
        obs0, rew0, term0, trunc0, info0 = self.live_env.step(self._pending_action0)
        self._ep0_return += float(rew0)
        self._ep0_len += 1
        done0 = bool(term0 or trunc0)

        if done0:
            info0 = dict(info0)
            info0["terminal_observation"] = obs0.copy()
            info0["TimeLimit.truncated"] = bool(trunc0 and not term0)
            info0["episode"] = {
                "r": round(self._ep0_return, 4),
                "l": int(self._ep0_len),
                "t": round(time.perf_counter() - self._ep0_start_time, 3),
            }
            if self.last_terminal_frame_hook is not None:
                self.last_terminal_frame_hook(info0)
            obs0, _ = self.live_env.reset(seed=self._seed0 + self._reset_count0)
            self._reset_count0 += 1
            self._ep0_start_time = time.perf_counter()
            self._ep0_return = 0.0
            self._ep0_len = 0

        bg_obs, bg_rews, bg_dones, bg_infos = self.bg_vec_env.step_wait()

        obs_all = np.vstack([obs0[None, :], bg_obs]).astype(np.float32, copy=False)
        rews_all = np.concatenate([[np.float32(rew0)], bg_rews.astype(np.float32, copy=False)])
        dones_all = np.concatenate([[done0], bg_dones.astype(bool, copy=False)])
        infos_all = [info0, *list(bg_infos)]
        return obs_all, rews_all, dones_all, infos_all

    def close(self) -> None:
        self.live_env.close()
        self.bg_vec_env.close()

    def get_attr(self, attr_name: str, indices: Any = None) -> list[Any]:
        return [getattr(self.live_env, attr_name)]

    def set_attr(self, attr_name: str, value: Any, indices: Any = None) -> None:
        setattr(self.live_env, attr_name, value)

    def env_method(self, method_name: str, *method_args: Any, indices: Any = None, **method_kwargs: Any) -> list[Any]:
        fn = getattr(self.live_env, method_name)
        return [fn(*method_args, **method_kwargs)]

    def env_is_wrapped(self, wrapper_class: type[gym.Wrapper], indices: Any = None) -> list[bool]:
        return [False] * self.num_envs

    def seed(self, seed: int | None = None) -> list[int | None]:
        if seed is not None:
            self._seed0 = int(seed)
        return [self._seed0]


class LiveVisualTrainingCallback(BaseCallback):
    """Renders Env 0 + live SAC training metrics on DISPLAY=:1 and handles user keyboard controls."""

    def __init__(
        self,
        hybrid_env: HybridLiveVecEnv,
        out_dir: Path,
        cfg: dict[str, Any],
        seed: int,
        target_fps: int = 28,
        turbo: bool = False,
        save_every_steps: int = 16_000,
        screenshot_path: Path | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.hybrid_env = hybrid_env
        self.out_dir = out_dir
        self.cfg = cfg
        self.seed = seed
        self.target_fps = max(5, int(target_fps))
        self.turbo = bool(turbo)
        self.paused = False
        self.save_every_steps = int(save_every_steps)
        self.screenshot_path = screenshot_path
        self._screenshot_saved = False

        self.recent_succ: deque[int] = deque(maxlen=100)
        self.recent_col: deque[int] = deque(maxlen=100)
        self.recent_intrusion: deque[int] = deque(maxlen=100)
        self.recent_ret: deque[float] = deque(maxlen=100)
        self.episodes_done = 0
        self.env0_episodes_done = 0
        best_meta = out_dir / f"pure_sac_live_best_seed_{seed}.metadata.json"
        init_best = -1.0
        if best_meta.exists():
            try:
                m_obj = json.loads(best_meta.read_text(encoding="utf-8"))
                init_best = float(m_obj.get("extra", {}).get("recent_100_success_rate", -1.0))
            except Exception:
                init_best = -1.0
        self.best_rolling_succ = init_best
        self._t_start = time.perf_counter()
        self._steps_at_start: int | None = None
        self._last_save_steps = 0
        self._vec_step_counter = 0
        self._user_quit = False

        self.hybrid_env.last_terminal_frame_hook = self._on_env0_episode_end

    def _build_hud(self, override_outcome_banner: str | None = None) -> tuple[tuple[str, tuple[int, int, int]], list[tuple[str, tuple[int, int, int], bool]]]:
        assert self.model is not None
        total_steps = int(self.model.num_timesteps)
        if self._steps_at_start is None:
            self._steps_at_start = total_steps
        elapsed = max(1e-3, time.perf_counter() - self._t_start)
        sps = (total_steps - self._steps_at_start) / elapsed

        succ_rate = (100.0 * sum(self.recent_succ) / len(self.recent_succ)) if self.recent_succ else 0.0
        col_rate = (100.0 * sum(self.recent_col) / len(self.recent_col)) if self.recent_col else 0.0
        intr_rate = (100.0 * sum(self.recent_intrusion) / len(self.recent_intrusion)) if self.recent_intrusion else 0.0

        lg = getattr(self.model, "_logger", None)
        log_vals = (getattr(lg, "name_to_value", {}) or {}) if lg is not None else {}
        actor_loss = float(log_vals.get("train/actor_loss", 0.0))
        critic_loss = float(log_vals.get("train/critic_loss", 0.0))
        ent_coef = float(log_vals.get("train/ent_coef", 0.0))
        buf_sz = (
            int(self.model.replay_buffer.size()) * int(self.model.n_envs)
            if getattr(self.model, "replay_buffer", None) is not None
            else 0
        )

        mode_str = "PAUSED" if self.paused else ("TURBO 10x" if self.turbo else "LIVE")
        if override_outcome_banner:
            b_col = (95, 250, 150) if "SUCCESS" in override_outcome_banner else (255, 95, 95)
            banner = (f"PURE SAC [{mode_str}] | {override_outcome_banner}", b_col)
        else:
            b_col = (255, 210, 90) if self.paused else ((120, 245, 175) if not self.turbo else (130, 210, 255))
            banner = (
                f"LIVE PURE SAC [{mode_str}] | Step: {total_steps:,} ({sps:4.0f}/s) | 100Ep: {succ_rate:4.1f}%",
                b_col,
            )

        hud: list[tuple[str, tuple[int, int, int], bool]] = [
            ("[LIVE SAC LEARNING]", (130, 245, 195), True),
            (f"Total Step : {total_steps:,}", (235, 240, 250), True),
            (f"Throughput : {sps:5.0f} st/s (8 envs)", (200, 225, 255), False),
            (f"Episodes   : {self.episodes_done:,} (Win#{self.env0_episodes_done})", (220, 225, 235), False),
            (f"100-Ep Suc : {succ_rate:5.1f} %", (110, 245, 155), True),
            (f"100-Ep Col : {col_rate:5.1f} % (Ln {intr_rate:4.1f}%)", (255, 165, 140), False),
            (f"Buffer     : {buf_sz:,} / 1,000,000", (210, 220, 235), False),
            (f"Act / Crit : {actor_loss:+6.2f} / {critic_loss:6.2f}", (210, 220, 235), False),
            (f"Ent Alpha  : {ent_coef:7.4f}", (210, 220, 235), False),
            ("T:Turbo SPC:Pause N:Next S:Save", (180, 200, 230), False),
        ]
        return banner, hud

    def _on_env0_episode_end(self, info0: dict[str, Any]) -> None:
        self.env0_episodes_done += 1
        if self.turbo or getattr(self, "model", None) is None or self.hybrid_env.live_env.render_mode != "human":
            return
        outcome = str(info0.get("outcome", "done")).upper()
        banner, hud = self._build_hud(override_outcome_banner=f"EPISODE END -> {outcome}")
        self.hybrid_env.live_env.render(top_banner=banner, extra_hud_lines=hud)
        time.sleep(0.28)

    def _save_snapshot(self, tag: str) -> Path:
        assert self.model is not None
        ckpt_p, _ = save_model_with_metadata(
            model=self.model,
            output_dir=self.out_dir,
            checkpoint_name=f"pure_sac_live_{tag}_seed_{self.seed}",
            cfg=self.cfg,
            algorithm="SAC",
            seed=self.seed,
            total_timesteps=int(self.model.num_timesteps),
            dataset_split_info={
                "mode": "live_visual_procedural_pure_sac",
                "bc_used": False,
                "expert_actions_used": False,
            },
            extra_notes={
                "episodes_done": self.episodes_done,
                "recent_100_success_rate": round(sum(self.recent_succ) / max(1, len(self.recent_succ)), 4),
                "recent_100_collision_rate": round(sum(self.recent_col) / max(1, len(self.recent_col)), 4),
            },
        )
        status = {
            "updated_at_epoch_s": round(time.time(), 2),
            "total_timesteps": int(self.model.num_timesteps),
            "session_episodes_done": self.episodes_done,
            "recent_100_success_rate": round(sum(self.recent_succ) / max(1, len(self.recent_succ)), 4),
            "recent_100_collision_rate": round(sum(self.recent_col) / max(1, len(self.recent_col)), 4),
            "recent_100_other_bay_intrusion_rate": round(
                sum(self.recent_intrusion) / max(1, len(self.recent_intrusion)), 4
            ),
            "latest_checkpoint": str(ckpt_p),
        }
        (self.out_dir / "live_training_status.json").write_text(
            json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return ckpt_p

    def _process_events(self) -> bool:
        if self.hybrid_env.live_env.render_mode != "human":
            return True
        import pygame

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self._user_quit = True
                return False
            if ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    self._user_quit = True
                    return False
                if ev.key == pygame.K_t:
                    self.turbo = not self.turbo
                elif ev.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif ev.key == pygame.K_n:
                    obs0 = self.hybrid_env.force_reset_live_env()
                    if self.model is not None and getattr(self.model, "_last_obs", None) is not None:
                        self.model._last_obs[0] = obs0
                elif ev.key == pygame.K_s:
                    self._save_snapshot("manual")
        return True

    def _on_step(self) -> bool:
        assert self.model is not None
        t_frame0 = time.perf_counter()
        self._vec_step_counter += 1

        dones = self.locals.get("dones", [])
        infos = self.locals.get("infos", [])
        for done_flag, inf in zip(dones, infos):
            if done_flag:
                self.episodes_done += 1
                oc = str(inf.get("outcome", ""))
                is_suc = 1 if bool(inf.get("is_success", False)) else 0
                is_col = 1 if oc in (
                    "obstacle_collision",
                    "other_bay_intrusion",
                    "out_of_drivable",
                    "forbidden_zone_intrusion",
                ) else 0
                self.recent_succ.append(is_suc)
                self.recent_col.append(is_col)
                self.recent_intrusion.append(1 if oc == "other_bay_intrusion" else 0)
                if "episode" in inf:
                    self.recent_ret.append(float(inf["episode"]["r"]))

        total_steps = int(self.model.num_timesteps)
        if self._last_save_steps == 0:
            self._last_save_steps = total_steps
        if total_steps - self._last_save_steps >= self.save_every_steps:
            self._last_save_steps = total_steps
            self._save_snapshot("latest")
            if len(self.recent_succ) >= 60:
                cur_rate = sum(self.recent_succ) / len(self.recent_succ)
                if cur_rate > self.best_rolling_succ:
                    self.best_rolling_succ = cur_rate
                    self._save_snapshot("best")

        render_stride = 10 if self.turbo else 1
        if self._vec_step_counter % render_stride == 0:
            if not self._process_events():
                self._save_snapshot("latest")
                return False

            while self.paused:
                banner, hud = self._build_hud()
                self.hybrid_env.live_env.render(top_banner=banner, extra_hud_lines=hud)
                time.sleep(0.05)
                if not self._process_events():
                    self._save_snapshot("latest")
                    return False

            banner, hud = self._build_hud()
            rgb = self.hybrid_env.live_env.render(top_banner=banner, extra_hud_lines=hud)
            if (
                self.screenshot_path is not None
                and not self._screenshot_saved
                and self._vec_step_counter >= 18
                and rgb is not None
            ):
                from PIL import Image

                self.screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(self.screenshot_path)
                self._screenshot_saved = True

            if not self.turbo and self.hybrid_env.live_env.render_mode == "human":
                dt = time.perf_counter() - t_frame0
                sleep_s = max(0.0, (1.0 / self.target_fps) - dt)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

        return True


def _prefill_hybrid_buffer(sac: SAC, vec_steps: int = 320, cb: LiveVisualTrainingCallback | None = None) -> int:
    assert sac.env is not None
    obs = sac.env.reset()
    added = 0
    for i in range(vec_steps):
        act, _ = sac.predict(obs, deterministic=False)
        next_obs, rewards, dones, infos = sac.env.step(act)
        real_next = next_obs.copy()
        for idx, done_flag in enumerate(dones):
            if done_flag and "terminal_observation" in infos[idx]:
                real_next[idx] = infos[idx]["terminal_observation"]
        sac.replay_buffer.add(obs, real_next, act, rewards, dones, infos)
        obs = next_obs
        added += int(sac.n_envs)
        if cb is not None and i % 4 == 0:
            banner = (
                f"WARMING REPLAY BUFFER ({added:,} transitions collected) — Starting Gradient Updates Shortly...",
                (130, 215, 255),
            )
            cb.hybrid_env.live_env.render(top_banner=banner, extra_hud_lines=[("[BUFFER WARMUP]", (130, 215, 255), True)])
    sac._last_obs = obs
    return added


def main() -> None:
    root = DEFAULT_CONFIG_PATH.parents[2]
    default_ckpt = root / "saved_releases" / "v18_pure_sac_20261212" / "checkpoints" / "pure_sac_model_B_precision_6cm_2.98M_seed_101.zip"
    if not default_ckpt.exists():
        default_ckpt = root / "runs" / "v18_pure_sac_mastery" / "pure_sac_dual_best_seed_101.zip"
    if not default_ckpt.exists():
        default_ckpt = root / "runs" / "v18_pure_sac_live" / "pure_sac_live_latest_seed_101.zip"

    default_rb = root / "runs" / "v18_pure_sac_mastery" / "pure_sac_dual_best_replay_buffer_seed_101.pkl"

    parser = argparse.ArgumentParser(description="Live 2D visual 100% Pure SAC Dual-Safety trainer")
    parser.add_argument("--base-ckpt", "--resume", dest="base_ckpt", type=Path, default=default_ckpt)
    parser.add_argument("--replay-buffer", type=Path, default=default_rb)
    parser.add_argument("--no-replay-buffer", action="store_true", help="Skip loading saved replay buffer")
    parser.add_argument("--output-dir", type=Path, default=root / "runs" / "v18_pure_sac_resume_20261213")
    parser.add_argument("--steps", type=int, default=2_000_000, help="Additional timesteps to train from checkpoint")
    parser.add_argument("--total-steps", type=int, default=None, help="Optional absolute cumulative timestep target")
    parser.add_argument("--lr", type=float, default=1.0e-4, help="SAC learning rate (default 1e-4 for precision+generalization)")
    parser.add_argument("--gradient-steps", type=int, default=2)
    parser.add_argument(
        "--num-safety-on",
        type=int,
        default=0,
        help="Workers with PredictiveSafetyMonitor ON during training (default 0 so car never sits brake-locked for 90s and learns true -100 boundaries)",
    )
    parser.add_argument("--fps", type=int, default=28)
    parser.add_argument("--turbo", action="store_true", help="Start in 10x Turbo mode (toggle anytime with T)")
    parser.add_argument("--headless-test", action="store_true", help="Run offscreen rgb_array smoke test")
    parser.add_argument("--screenshot", type=Path, default=None, help="Save a frame PNG of the live training HUD")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    torch.set_num_threads(4)
    cfg = load_v18_config()
    sac_cfg = copy.deepcopy(cfg)
    sac_cfg["training"]["sac"]["learning_rate"] = float(args.lr)
    sac_cfg["training"]["sac"]["train_freq_steps"] = 2
    sac_cfg["training"]["sac"]["gradient_steps"] = int(args.gradient_steps)

    # Balanced L1..L5 procedural diversity + smooth 3-rung throat bridge for angled_07 & L3/L4 aisle turns!
    tier_weights = {
        "L1_aligned": 0.22,
        "L2_crooked_trap": 0.18,
        "L3_oblique_aisle": 0.22,
        "L4_aisle_90deg": 0.20,
        "L5_extreme": 0.18,
    }
    cell_weights: dict[str, float] = {}
    for t in EXTREME_TIERS:
        cell_weights[f"angled_07::{t}"] = 4.0 if t in ("L1_aligned", "L2_crooked_trap") else 2.6
    for bid in ("angled_10", "bay_19", "bay_20", "angled_01", "angled_06"):
        for t in ("L3_oblique_aisle", "L4_aisle_90deg", "L5_extreme"):
            cell_weights[f"{bid}::{t}"] = 2.0

    sampler = MasteryProceduralSampler(
        tier_weights=tier_weights,
        cell_weights=cell_weights,
        min_l1_share=0.22,
        scenes_per_bay=8,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    render_mode = "rgb_array" if args.headless_test else "human"
    hybrid_env = HybridLiveVecEnv(
        cfg=sac_cfg,
        sampler=sampler,
        num_envs=8,
        num_safety_on=args.num_safety_on,
        seed=args.seed + 13000,
        render_mode=render_mode,
    )

    try:
        loaded_rb = False
        if args.base_ckpt.exists():
            sac = SAC.load(str(args.base_ckpt), env=hybrid_env, device="cpu")
            lr_val = float(args.lr)
            sac.learning_rate = lr_val
            sac.lr_schedule = get_schedule_fn(lr_val)
            for opt in (sac.actor.optimizer, sac.critic.optimizer):
                for pg in opt.param_groups:
                    pg["lr"] = lr_val
            if getattr(sac, "ent_coef_optimizer", None) is not None:
                for pg in sac.ent_coef_optimizer.param_groups:
                    pg["lr"] = lr_val
            sac.train_freq = TrainFreq(2, TrainFrequencyUnit.STEP)
            sac.gradient_steps = int(args.gradient_steps)
            sac.learning_starts = 0
            if (
                not args.no_replay_buffer
                and not args.headless_test
                and args.replay_buffer is not None
                and args.replay_buffer.exists()
            ):
                if render_mode == "human":
                    hybrid_env.live_env.reset(seed=args.seed)
                    hybrid_env.live_env.render(
                        top_banner=("LOADING 1.7GB REPLAY BUFFER FROM DISK (~8s) — PLEASE WAIT...", (255, 215, 110)),
                        extra_hud_lines=[("[LOADING BUFFER]", (255, 215, 110), True)],
                    )
                print(f"[LiveTrain] Loading saved replay buffer: {args.replay_buffer}", flush=True)
                sac.load_replay_buffer(str(args.replay_buffer))
                loaded_rb = True
                print(f"[LiveTrain] Loaded replay buffer transitions: {int(sac.replay_buffer.size()) * int(sac.n_envs):,}", flush=True)
        else:
            sac = create_sac_model(hybrid_env, cfg=sac_cfg, seed=args.seed)

        cb = LiveVisualTrainingCallback(
            hybrid_env=hybrid_env,
            out_dir=args.output_dir,
            cfg=sac_cfg,
            seed=args.seed,
            target_fps=args.fps,
            turbo=args.turbo,
            save_every_steps=16_000,
            screenshot_path=args.screenshot,
        )
        cb.model = sac
        if args.headless_test:
            prefill_n = 24
        elif loaded_rb:
            prefill_n = 120
        else:
            prefill_n = 1600
        _prefill_hybrid_buffer(sac, vec_steps=prefill_n, cb=cb)

        start_steps = int(sac.num_timesteps)
        if args.total_steps is not None and int(args.total_steps) > start_steps:
            learn_steps = int(args.total_steps) - start_steps
        else:
            learn_steps = int(args.steps)
        print(
            f"[LiveTrain] Resuming Pure SAC from {start_steps:,} (+{learn_steps:,} steps -> {start_steps + learn_steps:,}, "
            f"lr={args.lr:.2e}, safety_on={args.num_safety_on}/8)",
            flush=True,
        )
        sac.learn(total_timesteps=learn_steps, callback=cb, reset_num_timesteps=False)
        cb._save_snapshot("latest")
    finally:
        hybrid_env.close()


if __name__ == "__main__":
    main()
