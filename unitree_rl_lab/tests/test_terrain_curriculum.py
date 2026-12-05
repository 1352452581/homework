"""Real curriculum decisions on batched CPU error/termination data."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion'
spec = importlib.util.spec_from_file_location('terrain_curriculum_under_test', TASK / 'mdp/curriculums.py')
mdp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mdp)


class TerrainCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.active = torch.tensor([[100., 100.]])
        self.target = torch.tensor([[20., 10.]])  # Mean XY .2 m/s, yaw .1 rad/s.
        self.error = torch.tensor([[16., 30.]])  # Mean errors .16 m/s, .30 rad/s.
        self.command = SimpleNamespace(active_steps=self.active, active_target_sum=self.target,
                                       active_error_sum=self.error,
                                       record_episode_end=lambda ids: None)
        self.decisions = None
        terrain = SimpleNamespace(terrain_levels=torch.tensor([0]), update_env_origins=self.update)
        self.env = SimpleNamespace(num_envs=1, device='cpu', step_dt=.02, common_step_counter=1000,
                                   episode_length_buf=torch.tensor([1000]), reset_buf=torch.tensor([True]),
                                   scene=SimpleNamespace(terrain=terrain),
                                   command_manager=SimpleNamespace(get_term=lambda name: self.command),
                                   termination_manager=SimpleNamespace(terminated=torch.tensor([False]),
                                                                       time_outs=torch.tensor([True])))

    def update(self, ids, up, down):
        self.decisions = (ids.clone(), up.clone(), down.clone())
        self.assertFalse((up & down).any())

    def run_curriculum(self, **kw):
        self.decisions = None
        mdp.terrain_levels_tracking(self.env, slice(None), **kw)
        return self.decisions

    def test_new_g1_thresholds_promote_previously_rejected_episode(self):
        self.assertFalse(self.run_curriculum()[1].item())
        self.assertTrue(self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)[1].item())

    def test_excess_error_and_falls_still_demote(self):
        self.error[:] = torch.tensor([[23., 36.]])  # Existing demotion thresholds .22/.35.
        _, up, down = self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)
        self.assertFalse(up.item())
        self.assertTrue(down.item())
        self.error.zero_()
        self.env.termination_manager.terminated[:] = True
        _, up, down = self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)
        self.assertFalse(up.item())
        self.assertTrue(down.item())

    def test_stationary_policy_cannot_promote_from_translation_command(self):
        self.active[:, 1] = 0
        self.error[:, 0] = self.target[:, 0]
        _, up, _ = self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)
        self.assertFalse(up.item())

    def test_all_active_axes_must_pass_and_inactive_axes_are_ignored(self):
        self.error[:] = torch.tensor([[17., 36.]])
        self.assertFalse(self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)[1].item())
        self.active[:, 1] = 99  # Less than original two-second active-command requirement.
        self.assertTrue(self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)[1].item())
        self.active.zero_()
        self.assertFalse(self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)[1].item())

    def test_timeout_required_and_explicit_resets_do_not_promote(self):
        self.env.termination_manager.time_outs[:] = False
        self.assertFalse(self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)[1].item())
        self.env.reset_buf[:] = False
        self.assertIsNone(self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35))
        self.env.reset_buf[:] = True
        self.env.episode_length_buf.zero_()
        self.assertIsNone(self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35))

    def test_error_between_promotion_and_demotion_keeps_level(self):
        self.error[:] = torch.tensor([[20., 34.]])
        _, up, down = self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.35)
        self.assertFalse(up.item())
        self.assertFalse(down.item())

    def test_parameters_cannot_overlap_demotion_or_allow_stationary_tracking(self):
        for ratio, floor in ((1., .35), (0., .35), (.9, .36), (.9, -.01)):
            with self.assertRaises(ValueError):
                self.run_curriculum(tracking_error_ratio=ratio, yaw_error_floor=floor)

    def test_only_g1_config_opts_into_relaxed_thresholds(self):
        cfg = ast.parse((TASK / 'robots/g1/29dof/velocity_env_cfg.py').read_text())
        cls = next(n for n in cfg.body if isinstance(n, ast.ClassDef) and n.name == 'CurriculumCfg')
        term = next(n.value for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == 'terrain_levels')
        params = ast.literal_eval(next(k.value for k in term.keywords if k.arg == 'params'))
        self.assertEqual(params, dict(tracking_error_ratio=.9, yaw_error_floor=.35))
        h1 = ast.parse((TASK / 'robots/h1/velocity_env_cfg.py').read_text())
        cls = next(n for n in h1.body if isinstance(n, ast.ClassDef) and n.name == 'CurriculumCfg')
        term = next(n.value for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == 'terrain_levels')
        self.assertFalse(any(k.arg == 'params' for k in term.keywords))


if __name__ == '__main__':
    unittest.main()
