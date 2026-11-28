"""CPU tests for multi-level pushes and legacy checkpoint restoration."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion"
spec = importlib.util.spec_from_file_location("push_curriculum_under_test", TASK / "mdp/curriculums.py")
mdp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdp)


def make_env():
    limits = dict(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-0.2, 0.2))
    command = SimpleNamespace(cfg=SimpleNamespace(
        ranges=SimpleNamespace(**limits), limit_ranges=SimpleNamespace(**limits)
    ))
    return SimpleNamespace(
        common_step_counter=0, num_envs=1024, device="cpu",
        episode_length_buf=torch.full((1024,), 1000, dtype=torch.long),
        reset_buf=torch.ones(1024, dtype=torch.bool),
        termination_manager=SimpleNamespace(terminated=torch.zeros(1024, dtype=torch.bool)),
        command_manager=SimpleNamespace(get_term=lambda name: command),
    )


class PushCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.env = make_env()
        mdp.set_push_curriculum_state(self.env, {})

    def batch(self, falls=0):
        self.env.common_step_counter += 1000
        self.env.episode_length_buf[:] = 1000
        self.env.termination_manager.terminated[:] = False
        self.env.termination_manager.terminated[:falls] = True
        return mdp.push_levels(self.env, slice(None))

    def test_three_stable_batches_per_level_and_cap(self):
        self.assertEqual(mdp.get_push_velocity_limit(self.env), 0.0)
        for level, limit in enumerate((0.15, 0.25, 0.35, 0.5), start=1):
            for streak in (1, 2):
                log = self.batch()
                self.assertEqual(log["level"], level - 1)
                self.assertEqual(log["stable_batches"], streak)
            log = self.batch()
            self.assertEqual(log["level"], level)
            self.assertEqual(log["stable_batches"], 0)
            self.assertEqual(log["velocity_limit"], limit)
            self.assertEqual(mdp.get_push_velocity_limit(self.env), limit)
        for _ in range(5):
            log = self.batch()
            self.assertEqual(log["level"], 4)
            self.assertEqual(log["stable_batches"], 0)

    def test_failed_batch_resets_streak_without_downgrade(self):
        mdp.set_push_curriculum_state(self.env, {"level": 2})
        self.batch()
        self.batch()
        log = self.batch(falls=31)  # 31/1024 exceeds 3%.
        self.assertEqual(log["level"], 2)
        self.assertEqual(log["stable_batches"], 0)
        self.assertGreater(log["fall_rate"], 0.03)
        self.assertEqual(self.batch(falls=30)["stable_batches"], 1)

    def test_initial_enable_requires_full_velocity_ranges(self):
        command = self.env.command_manager.get_term("base_velocity")
        command.cfg.ranges.lin_vel_x = (-0.1, 0.1)
        for _ in range(4):
            log = self.batch()
            self.assertEqual(log["level"], 0)
            self.assertEqual(log["stable_batches"], 0)
            self.assertEqual(log["episodes_in_batch"], 0)
        command.cfg.ranges.lin_vel_x = command.cfg.limit_ranges.lin_vel_x
        self.assertEqual(self.batch()["episodes_in_batch"], 0)  # Old-range episodes excluded.
        self.assertEqual(self.batch()["stable_batches"], 1)

    def test_episodes_straddling_upgrade_do_not_count_at_new_level(self):
        mdp.set_push_curriculum_state(self.env, {"level": 1, "stable_batches": 2})
        self.assertEqual(self.batch()["level"], 2)
        self.env.common_step_counter += 10
        self.env.episode_length_buf[:] = 1000
        log = mdp.push_levels(self.env, slice(None))
        self.assertEqual(log["episodes_in_batch"], 0)
        self.assertEqual(log["stable_batches"], 0)
        self.env.episode_length_buf[:] = 10
        log = mdp.push_levels(self.env, slice(None))
        self.assertEqual(log["stable_batches"], 1)

    def test_partial_batches_and_explicit_reset_filter(self):
        self.env.common_step_counter = 1000
        self.env.reset_buf[512:] = False
        log = mdp.push_levels(self.env, slice(None))
        self.assertEqual(log["episodes_in_batch"], 512)
        self.assertEqual(log["stable_batches"], 0)
        self.env.common_step_counter += 1000
        self.env.reset_buf[:512] = False
        self.env.reset_buf[512:] = True
        log = mdp.push_levels(self.env, slice(None))
        self.assertEqual(log["stable_batches"], 1)
        self.env.episode_length_buf[:] = 0
        self.assertEqual(mdp.push_levels(self.env, slice(None))["episodes_in_batch"], 0)

    def test_legacy_level_one_checkpoint_keeps_strength_and_statistics(self):
        saved = dict(level=1, stable_batches=0, episodes=70, falls=0, fall_rate=0.0097465887)
        mdp.set_push_curriculum_state(self.env, saved)
        state = mdp.get_push_curriculum_state(self.env)
        for key, value in saved.items():
            self.assertEqual(state[key], value)
        self.assertEqual(state["full_since"], 0)
        self.assertEqual(mdp.get_push_velocity_limit(self.env), 0.15)
        for _ in range(3):
            self.batch()
        self.assertEqual(mdp.get_push_curriculum_state(self.env)["level"], 2)

    def test_resume_higher_level_rebases_clock_and_preserves_progress(self):
        self.env.common_step_counter = 5000
        mdp.set_push_curriculum_state(self.env, {
            "level": 3, "stable_batches": 2, "episodes": 10,
            "falls": 0, "fall_rate": 0.01, "full_since": 900000,
        })
        state = mdp.get_push_curriculum_state(self.env)
        self.assertEqual(state["full_since"], 5000)
        self.assertEqual(state["stable_batches"], 2)
        self.assertEqual(mdp.get_push_velocity_limit(self.env), 0.35)
        self.assertEqual(self.batch()["level"], 4)

    def test_active_level_survives_narrower_command_ranges(self):
        self.env.command_manager.get_term("base_velocity").cfg.ranges.lin_vel_x = (-0.1, 0.1)
        mdp.set_push_curriculum_state(self.env, {"level": 2})
        self.assertEqual(mdp.get_push_velocity_limit(self.env), 0.25)
        self.assertEqual(self.batch()["stable_batches"], 1)

    def test_invalid_level_rejected(self):
        for level in (-1, 5):
            with self.assertRaises(ValueError):
                mdp.set_push_curriculum_state(self.env, {"level": level})

    def test_event_uses_actual_curriculum_strength(self):
        tree = ast.parse((TASK / "robots/g1/29dof/velocity_env_cfg.py").read_text())
        event = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name == "push_robot_by_velocity_curriculum")
        calls = []
        api = SimpleNamespace(
            get_push_velocity_limit=mdp.get_push_velocity_limit,
            push_by_setting_velocity=lambda env, ids, **kw: calls.append(kw),
        )
        namespace = {"mdp": api}
        exec(compile(ast.Module(body=[event], type_ignores=[]), "event", "exec"), namespace)
        for level, limit in enumerate((0.0, 0.15, 0.25, 0.35, 0.5)):
            mdp.set_push_curriculum_state(self.env, {"level": level})
            calls.clear()
            namespace["push_robot_by_velocity_curriculum"](self.env, torch.tensor([0]))
            if level == 0:
                self.assertEqual(calls, [])
            else:
                self.assertEqual(calls[0]["velocity_range"], {"x": (-limit, limit), "y": (-limit, limit)})


if __name__ == "__main__":
    unittest.main()
