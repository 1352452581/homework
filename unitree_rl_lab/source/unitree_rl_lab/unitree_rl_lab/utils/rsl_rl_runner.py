from __future__ import annotations

from rsl_rl.runners import OnPolicyRunner

from unitree_rl_lab.tasks.locomotion.mdp.curriculums import (
    get_command_curriculum_state,
    set_command_curriculum_state,
)


class CurriculumOnPolicyRunner(OnPolicyRunner):
    """RSL-RL runner that persists the mutable velocity curriculum with checkpoints."""

    def _get_manager_env(self):
        return self.env.unwrapped

    def save(self, path: str, infos=None):
        checkpoint_infos = {} if infos is None else dict(infos)
        checkpoint_infos["command_curriculum_state"] = get_command_curriculum_state(self._get_manager_env())
        super().save(path, checkpoint_infos)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)
        if isinstance(infos, dict) and "command_curriculum_state" in infos:
            set_command_curriculum_state(self._get_manager_env(), infos["command_curriculum_state"])
        return infos
