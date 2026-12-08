from __future__ import annotations

import warnings
from math import isclose

import torch
from rsl_rl.runners import OnPolicyRunner


from unitree_rl_lab.tasks.locomotion.mdp.curriculums import (
    active_command_curriculum_axes,
    command_curriculum_log,
    get_command_curriculum_state,
    get_push_curriculum_state,
    get_terrain_fall_history,
    set_terrain_fall_history,
    push_curriculum_log,
    set_command_curriculum_state,
    set_push_curriculum_state,
    terrain_levels_tracking,
)
from unitree_rl_lab.utils.action_noise import ActionStdBounds, reduce_action_std_once


class CurriculumOnPolicyRunner(OnPolicyRunner):
    """Persist velocity ranges and curriculum terrain assignments with checkpoints."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._action_std_bounds = None
        self._action_std_adjustment = None
        bounds = self.cfg.get("action_std_bounds")
        if bounds is not None:
            self._action_std_bounds = ActionStdBounds(self.alg, *bounds)
            # A fresh run already starts at the configured smaller std. Mark it
            # so that its first resume does not shrink the distribution again.
            self._action_std_adjustment = {
                "version": 1, "applied": True, "origin": "fresh_initialization",
                "initial_std": self.cfg["policy"]["init_noise_std"],
            }

    def _log_action_noise(self, iteration):
        bounds = getattr(self, "_action_std_bounds", None)
        if bounds is None or self.writer is None:
            return
        values = bounds.values().cpu()
        self.writer.add_scalar("Policy/min_noise_std", values.min().item(), iteration)
        self.writer.add_scalar("Policy/max_noise_std", values.max().item(), iteration)
        self.writer.add_scalar("Policy/current_mean_noise_std", values.mean().item(), iteration)
        self.writer.add_scalar("Policy/entropy_coef", self.alg.entropy_coef, iteration)
        for index, value in enumerate(values.tolist()):
            self.writer.add_scalar(f"Policy/noise_std/action_{index:02d}", value, iteration)

    def _get_manager_env(self):
        return self.env.unwrapped

    def _velocity_command(self):
        manager = getattr(self._get_manager_env(), "command_manager", None)
        if manager is not None and "base_velocity" in manager.active_terms:
            return manager.get_term("base_velocity")
        return None

    def _terrain_importer(self):
        env = self._get_manager_env()
        term = getattr(getattr(env.cfg, "curriculum", None), "terrain_levels", None)
        if getattr(term, "func", None) is terrain_levels_tracking:
            terrain = env.scene.terrain
            if terrain is not None and terrain.terrain_origins is not None:
                return terrain
        return None

    def _has_command_curriculum(self):
        return hasattr(getattr(self._velocity_command(), "cfg", None), "limit_ranges") and bool(
            active_command_curriculum_axes(self._get_manager_env())
        )

    def _has_push_curriculum(self):
        manager = getattr(self._get_manager_env(), "curriculum_manager", None)
        return manager is not None and "push_levels" in manager.active_terms

    def command_ranges(self):
        if self._has_command_curriculum():
            return self._velocity_command().cfg.ranges.to_dict()
        return None

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        self._log_action_noise(locs["it"])
        terrain = self._terrain_importer()
        if terrain is None:
            return super().log(locs, width, pad)

        # RSL-RL averages reset-time extras. Report a single end-of-iteration
        # curriculum snapshot, at the same point as the checkpoint save.
        snapshot = {"Curriculum/terrain_levels": terrain.terrain_levels.float().mean().item()}
        if self._has_command_curriculum():
            snapshot.update(command_curriculum_log(self._get_manager_env()))
        if self._has_push_curriculum():
            push_log = push_curriculum_log(self._get_manager_env())
            snapshot.update({f"Curriculum/push_levels/{key}": value for key, value in push_log.items()})
        prefixes = ("Curriculum/lin_vel_cmd_levels/", "Curriculum/ang_vel_cmd_levels/")
        ep_infos = [
            {key: value for key, value in info.items() if key not in snapshot and not key.startswith(prefixes)}
            for info in locs["ep_infos"]
        ] or [{}]
        ep_infos[0].update(snapshot)
        super().log({**locs, "ep_infos": ep_infos}, width, pad)

    def save(self, path: str, infos=None):
        checkpoint_infos = {} if infos is None else dict(infos)
        adjustment = getattr(self, "_action_std_adjustment", None)
        if adjustment is not None:
            checkpoint_infos["action_std_adjustment"] = dict(adjustment)
        bounds = getattr(self, "_action_std_bounds", None)
        if bounds is not None:
            checkpoint_infos["action_std_bounds"] = [bounds.minimum, bounds.maximum]
        if self._has_command_curriculum():
            checkpoint_infos["command_curriculum_state"] = get_command_curriculum_state(self._get_manager_env())
        if self._has_push_curriculum():
            push_state = get_push_curriculum_state(self._get_manager_env())
            push_state.pop("full_since")
            checkpoint_infos["push_curriculum_state"] = push_state
        terrain = self._terrain_importer()
        if terrain is not None:
            checkpoint_infos["terrain_curriculum_state"] = {
                "layout": terrain.cfg.terrain_generator.to_dict(),
                "levels": terrain.terrain_levels.cpu().clone(),
                "types": terrain.terrain_types.cpu().clone(),
            }
            fall_history = get_terrain_fall_history(self._get_manager_env())
            if fall_history is not None:
                checkpoint_infos["terrain_curriculum_state"]["fall_history"] = fall_history
        super().save(path, checkpoint_infos)

    def _restore_terrain(self, terrain, state: dict) -> bool:
        levels = torch.as_tensor(state["levels"], dtype=torch.long, device=terrain.terrain_levels.device)
        types = torch.as_tensor(state["types"], dtype=torch.long, device=terrain.terrain_types.device)
        rows, cols = terrain.terrain_origins.shape[:2]
        if (
            state["layout"] != terrain.cfg.terrain_generator.to_dict()
            or levels.shape != terrain.terrain_levels.shape
            or types.shape != terrain.terrain_types.shape
            or not ((levels >= 0) & (levels < rows)).all().item()
            or not ((types >= 0) & (types < cols)).all().item()
        ):
            warnings.warn(
                "Cannot restore terrain levels because the terrain layout or environment count differs. "
                "Using the initial terrain assignments.",
                stacklevel=2,
            )
            return False
        terrain.terrain_levels.copy_(levels)
        terrain.terrain_types.copy_(types)
        terrain.env_origins.copy_(terrain.terrain_origins[levels, types])
        env = self._get_manager_env()
        term = env.cfg.curriculum.terrain_levels
        if term.params.get("fall_demotion_rate", 0.0) > 0:
            restored = "fall_history" in state and set_terrain_fall_history(
                env, state["fall_history"], term.params.get("fall_rate_window", 10))
            if not restored:
                if hasattr(env, "_unitree_terrain_fall_history"):
                    del env._unitree_terrain_fall_history
                if "fall_history" in state:
                    warnings.warn("Cannot restore terrain fall windows; starting with a fresh fall allowance.", stacklevel=2)
        return True

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        if load_optimizer and getattr(self.alg, "schedule", None) == "adaptive":
            # PPO's adaptive scheduler uses a separate scalar from the optimizer.
            self.alg.learning_rate = float(self.alg.optimizer.param_groups[0]["lr"])
        saved = infos if isinstance(infos, dict) else {}
        bounds = getattr(self, "_action_std_bounds", None)
        if bounds is not None:
            bounds.validate()
            self._action_std_adjustment = reduce_action_std_once(
                self.alg, self.cfg.get("resume_action_std_scale", 1.0),
                saved.get("action_std_adjustment"),
            )
            bounds.project()
            values = bounds.values()
            print(
                "[INFO] Action std after load: "
                f"min={values.min().item():.4f}, mean={values.mean().item():.4f}, "
                f"max={values.max().item():.4f}; bounds=[{bounds.minimum}, {bounds.maximum}]"
            )
        terrain = self._terrain_importer()
        terrain_restored = False
        if terrain is not None:
            if "terrain_curriculum_state" in saved:
                terrain_restored = self._restore_terrain(terrain, saved["terrain_curriculum_state"])
            else:
                warnings.warn("Checkpoint has no terrain curriculum state. Using initial terrain assignments.", stacklevel=2)
        command_restored = False
        if self._has_command_curriculum():
            if "command_curriculum_state" in saved:
                set_command_curriculum_state(self._get_manager_env(), saved["command_curriculum_state"])
                command_restored = True
            else:
                warnings.warn("Checkpoint has no command curriculum state. Using initial velocity ranges.", stacklevel=2)
        if self._has_push_curriculum():
            push_state = saved.get("push_curriculum_state", {})
            if push_state.get("level") == 0:
                # Pending zero-push batches belong to the exact restored velocity range.
                old_ranges = saved.get("command_curriculum_state", {})
                ranges = self._velocity_command().cfg.ranges
                if any(
                    axis not in old_ranges
                    or any(
                        not isclose(a, b, rel_tol=0.0, abs_tol=1e-7)
                        for a, b in zip(old_ranges[axis], getattr(ranges, axis))
                    )
                    for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
                ):
                    push_state = {}
            set_push_curriculum_state(self._get_manager_env(), push_state)
        # Reset physical state at the restored origins and start a fresh first command segment.
        if terrain_restored or command_restored:
            self.env.reset()
        return infos
