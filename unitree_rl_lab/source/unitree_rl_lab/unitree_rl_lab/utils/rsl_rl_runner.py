from __future__ import annotations

import warnings

import torch
from rsl_rl.runners import OnPolicyRunner

from unitree_rl_lab.tasks.locomotion.mdp.curriculums import (
    get_command_curriculum_state,
    set_command_curriculum_state,
)


class CurriculumOnPolicyRunner(OnPolicyRunner):
    """Persist velocity ranges and H1 terrain assignments with checkpoints."""

    def _get_manager_env(self):
        return self.env.unwrapped

    def _velocity_command(self):
        manager = getattr(self._get_manager_env(), "command_manager", None)
        if manager is not None and "base_velocity" in manager.active_terms:
            return manager.get_term("base_velocity")
        return None

    def _terrain_importer(self):
        if hasattr(getattr(self._velocity_command(), "cfg", None), "segment_durations_s"):
            terrain = self._get_manager_env().scene.terrain
            if terrain is not None and terrain.terrain_origins is not None:
                return terrain
        return None

    def save(self, path: str, infos=None):
        checkpoint_infos = {} if infos is None else dict(infos)
        if hasattr(getattr(self._velocity_command(), "cfg", None), "limit_ranges"):
            checkpoint_infos["command_curriculum_state"] = get_command_curriculum_state(self._get_manager_env())
        terrain = self._terrain_importer()
        if terrain is not None:
            checkpoint_infos["terrain_curriculum_state"] = {
                "layout": terrain.cfg.terrain_generator.to_dict(),
                "levels": terrain.terrain_levels.cpu().clone(),
                "types": terrain.terrain_types.cpu().clone(),
            }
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
        return True

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        if not isinstance(infos, dict):
            return infos
        terrain = self._terrain_importer()
        terrain_restored = (
            terrain is not None and "terrain_curriculum_state" in infos
            and self._restore_terrain(terrain, infos["terrain_curriculum_state"])
        )
        command_restored = (
            "command_curriculum_state" in infos
            and hasattr(getattr(self._velocity_command(), "cfg", None), "limit_ranges")
        )
        if command_restored:
            set_command_curriculum_state(
                self._get_manager_env(), infos["command_curriculum_state"], resample=terrain is None
            )
        # Reset physical state at the restored origins and start a fresh first command segment.
        if terrain_restored or (terrain is not None and command_restored):
            self.env.reset()
        return infos
