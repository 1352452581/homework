"""Real curriculum decisions on batched CPU error/termination data."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import warnings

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

    def relaxed(self):
        return self.run_curriculum(tracking_error_ratio=.9, yaw_error_floor=.45,
                                   yaw_demotion_floor=.5, fall_demotion_rate=.1,
                                   fall_rate_window=10)

    def test_relaxed_yaw_thresholds_have_a_neutral_band_and_exact_boundaries(self):
        for error, up, down in ((45., True, False), (45.01, False, False),
                                (47.5, False, False), (50., False, False), (50.01, False, True)):
            self.error[:, 1] = error
            _, actual_up, actual_down = self.relaxed()
            self.assertEqual(actual_up.item(), up)
            self.assertEqual(actual_down.item(), down)

    def test_first_fall_holds_and_second_demotes_even_if_timeout_coincides(self):
        self.env.termination_manager.terminated[:] = True
        self.error.fill_(1000.)
        for expected_down in (False, True):
            _, up, down = self.relaxed()
            self.assertFalse(up.item())
            self.assertEqual(down.item(), expected_down)

    def test_old_falls_expire_from_the_ten_episode_window(self):
        self.error[:, 1] = 47.5  # Hold on successful episodes; no level change.
        for fall in (True, *([False] * 9), True):
            self.env.termination_manager.terminated[:] = fall
            _, up, down = self.relaxed()
            self.assertFalse(up.item())
            self.assertFalse(down.item())
        self.env.termination_manager.terminated[:] = True
        self.assertTrue(self.relaxed()[2].item())

    def test_level_change_clears_only_the_old_level_fall_budget(self):
        terrain = self.env.scene.terrain
        terrain.terrain_levels[:] = 2
        def actual_update(ids, up, down):
            self.update(ids, up, down)
            terrain.terrain_levels[ids] += up.long() - down.long()
            terrain.terrain_levels.clamp_min_(0)
        terrain.update_env_origins = actual_update
        self.env.termination_manager.terminated[:] = True
        for _ in range(2):
            self.relaxed()
        self.assertEqual(terrain.terrain_levels.item(), 1)
        state = mdp.get_terrain_fall_history(self.env)
        self.assertEqual(state['count'].item(), 0)
        self.assertEqual(state['history'].sum().item(), 0)
        self.assertFalse(self.relaxed()[2].item())
        self.env.termination_manager.terminated[:] = False
        for _ in range(8):
            self.assertFalse(self.relaxed()[1].item())
        self.assertTrue(self.relaxed()[1].item())
        self.assertEqual(terrain.terrain_levels.item(), 2)
        self.assertEqual(mdp.get_terrain_fall_history(self.env)['count'].item(), 0)

    def test_frequent_failures_cannot_upgrade_on_one_lucky_success(self):
        self.env.termination_manager.terminated[:] = True
        self.relaxed()
        self.env.termination_manager.terminated[:] = False
        for _ in range(8):
            _, up, down = self.relaxed()
            self.assertFalse(up.item())
            self.assertFalse(down.item())
        self.assertTrue(self.relaxed()[1].item())  # 1 fall + 9 clean episodes = 10%.

    def test_checkpoint_roundtrip_retains_fall_budget_and_normal_tensors(self):
        self.env.termination_manager.terminated[:] = True
        with torch.inference_mode():
            self.relaxed()
        state = mdp.get_terrain_fall_history(self.env)
        self.assertFalse(torch.is_inference(self.env._unitree_terrain_fall_history['history']))
        del self.env._unitree_terrain_fall_history
        self.assertTrue(mdp.set_terrain_fall_history(self.env, state, 10))
        self.assertFalse(torch.is_inference(self.env._unitree_terrain_fall_history['history']))
        self.assertTrue(self.relaxed()[2].item())
        self.assertFalse(mdp.set_terrain_fall_history(self.env, state, 5))
        self.assertFalse(mdp.set_terrain_fall_history(self.env, {}, 10))
        state['levels'][:] = 8
        self.assertFalse(mdp.set_terrain_fall_history(self.env, state, 10))

    def test_production_runner_saves_and_restores_the_fall_window(self):
        source = ROOT / "source/unitree_rl_lab/unitree_rl_lab/utils/rsl_rl_runner.py"
        cls = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == "CurriculumOnPolicyRunner")
        class Base:
            def save(self, path, infos):
                self.saved = infos
        ns = {"OnPolicyRunner": Base, "torch": torch, "warnings": warnings,
              "terrain_levels_tracking": mdp.terrain_levels_tracking,
              "get_terrain_fall_history": mdp.get_terrain_fall_history,
              "set_terrain_fall_history": mdp.set_terrain_fall_history}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), "runner", "exec"), ns)
        runner = object.__new__(ns["CurriculumOnPolicyRunner"])
        runner.env = SimpleNamespace(unwrapped=self.env)
        self.env.command_manager.active_terms = ["base_velocity"]
        self.env.cfg = SimpleNamespace(curriculum=SimpleNamespace(terrain_levels=SimpleNamespace(
            func=mdp.terrain_levels_tracking, params={"fall_demotion_rate": .1, "fall_rate_window": 10})))
        terrain = self.env.scene.terrain
        terrain.cfg = SimpleNamespace(terrain_generator=SimpleNamespace(to_dict=lambda: {}))
        terrain.terrain_origins = torch.zeros(3, 1, 3)
        terrain.terrain_types = torch.zeros(1, dtype=torch.long)
        terrain.env_origins = torch.zeros(1, 3)
        terrain.terrain_levels.fill_(2)
        self.env.termination_manager.terminated[:] = True
        self.relaxed()
        runner.save("unused")
        saved = runner.saved["terrain_curriculum_state"]
        self.assertEqual(saved["fall_history"]["history"].sum().item(), 1)
        del self.env._unitree_terrain_fall_history
        terrain.terrain_levels.zero_()
        self.assertTrue(runner._restore_terrain(terrain, saved))
        self.assertEqual(terrain.terrain_levels.item(), 2)
        self.assertTrue(self.relaxed()[2].item())
        legacy = {key: value for key, value in saved.items() if key != "fall_history"}
        self.assertTrue(runner._restore_terrain(terrain, legacy))
        self.assertFalse(hasattr(self.env, "_unitree_terrain_fall_history"))
        self.assertFalse(self.relaxed()[2].item())

    def test_fall_windows_are_independent_for_asynchronous_environments(self):
        self.env.num_envs = 2
        self.env.episode_length_buf = torch.tensor([1000, 1000])
        self.env.reset_buf = torch.tensor([True, True])
        self.env.scene.terrain.terrain_levels = torch.zeros(2, dtype=torch.long)
        for name in ('active_steps', 'active_target_sum', 'active_error_sum'):
            setattr(self.command, name, getattr(self.command, name).repeat(2, 1))
        self.env.termination_manager.terminated = torch.tensor([True, True])
        self.env.termination_manager.time_outs = torch.tensor([True, True])
        for _ in range(2):
            mdp.terrain_levels_tracking(self.env, torch.tensor([0]), .9, .45, .5, .1, 10)
        self.assertTrue(self.decisions[2].item())
        mdp.terrain_levels_tracking(self.env, torch.tensor([1]), .9, .45, .5, .1, 10)
        self.assertFalse(self.decisions[2].item())
        self.assertEqual(mdp.get_terrain_fall_history(self.env)['count'].tolist(), [2, 1])

    def test_relaxation_keeps_translation_and_nonfall_promotion_requirements(self):
        self.active[:, 1] = 0
        self.error[:, 0] = self.target[:, 0]  # Motionless policy under a translation target.
        self.assertFalse(self.relaxed()[1].item())
        self.active.zero_()
        self.error.zero_()
        self.assertFalse(self.relaxed()[1].item())
        self.active.fill_(100)
        self.env.termination_manager.terminated[:] = True
        self.assertFalse(self.relaxed()[1].item())

    def test_invalid_new_thresholds_are_rejected(self):
        for kwargs in ({'yaw_error_floor': .5, 'yaw_demotion_floor': .4},
                       {'yaw_demotion_floor': float('inf')}, {'fall_demotion_rate': 1.},
                       {'fall_demotion_rate': -.1}, {'fall_demotion_rate': float('nan')},
                       {'fall_rate_window': 0}, {'fall_rate_window': 1.5}, {'fall_rate_window': True}):
            with self.assertRaises(ValueError):
                self.run_curriculum(**kwargs)

    def test_only_g1_config_opts_into_relaxed_thresholds(self):
        cfg = ast.parse((TASK / 'robots/g1/29dof/velocity_env_cfg.py').read_text())
        cls = next(n for n in cfg.body if isinstance(n, ast.ClassDef) and n.name == 'CurriculumCfg')
        term = next(n.value for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == 'terrain_levels')
        params = ast.literal_eval(next(k.value for k in term.keywords if k.arg == 'params'))
        self.assertEqual(params, dict(tracking_error_ratio=.9, yaw_error_floor=.45,
                                      yaw_demotion_floor=.5, fall_demotion_rate=.1,
                                      fall_rate_window=10))
        h1 = ast.parse((TASK / 'robots/h1/velocity_env_cfg.py').read_text())
        cls = next(n for n in h1.body if isinstance(n, ast.ClassDef) and n.name == 'CurriculumCfg')
        term = next(n.value for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == 'terrain_levels')
        self.assertFalse(any(k.arg == 'params' for k in term.keywords))


if __name__ == '__main__':
    unittest.main()
