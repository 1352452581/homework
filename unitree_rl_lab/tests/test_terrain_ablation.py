"""Check paired command sampling and pre-reset ablation accounting on CPU."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('terrain_ablation', ROOT / 'scripts/rsl_rl/diagnose_terrain_ablation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AblationTests(unittest.TestCase):
    def command(self):
        return SimpleNamespace(
            device='cpu', cfg=SimpleNamespace(segment_durations_s=(5, 5, 10), rel_standing_envs=.2,
                ranges=SimpleNamespace(lin_vel_x=(-.5, 1.), lin_vel_y=(-.3, .3), ang_vel_z=(-.2, .2))),
            command_counter=torch.zeros(4, dtype=torch.long), vel_command_b=torch.zeros(4, 3),
            is_standing_env=torch.zeros(4, dtype=torch.bool), is_heading_env=torch.ones(4, dtype=torch.bool))

    def test_command_targets_are_independent_of_policy_rng_and_partial_resets(self):
        a, b = self.command(), self.command()
        module.attach_command_tape(a, 4, 8, 42)
        torch.rand(10000)
        module.attach_command_tape(b, 4, 8, 42)
        ids = torch.arange(4)
        for segment in range(3):
            a.command_counter.fill_(segment); b.command_counter.fill_(segment)
            a._resample_command(ids); b._resample_command(ids)
            self.assertTrue(torch.equal(a.vel_command_b, b.vel_command_b))
        a.command_counter[0] = 0
        a._resample_command(torch.tensor([0]))
        a.command_counter[0] = 1
        a._resample_command(torch.tensor([0]))
        # A different environment is still on its matching first episode/segment.
        a.command_counter[1] = 0; b.command_counter[1] = 0
        a._resample_command(torch.tensor([1])); b._resample_command(torch.tensor([1]))
        self.assertTrue(torch.equal(a.vel_command_b[1], b.vel_command_b[1]))

    def test_summary_uses_completed_episodes_and_actual_upgrade_requests(self):
        trace = torch.zeros(2, 2, len(module.COLUMNS))
        trace[..., 0] = .1; trace[..., 1] = .2; trace[..., 2] = .3
        episodes = [dict(env_id=0, episode_index=0, steps=2, terminated=False, time_out=True,
                         vx_error_sum=.2, vy_error_sum=.4, wz_error_sum=.6,
                         upgrade_requested=True, downgrade_requested=False,
                         xy_pass=True, yaw_pass=True, any_active=True),
                    dict(env_id=1, episode_index=0, steps=1, terminated=True, time_out=False,
                         vx_error_sum=.1, vy_error_sum=.2, wz_error_sum=.3,
                         upgrade_requested=False, downgrade_requested=True,
                         xy_pass=True, yaw_pass=False, any_active=True)]
        result = module.summarize(trace, episodes, torch.tensor([0, 0]), torch.tensor([1, 0]))
        self.assertEqual(result['finished_episodes'], 2)
        self.assertEqual(result['fall_rate'], .5)
        self.assertEqual(result['unfinished_samples'], 1)
        self.assertEqual(result['unfinished_episodes'], 1)
        self.assertEqual(result['upgrade_events'], 1)
        self.assertEqual(result['upgrade_rate'], .5)
        self.assertEqual(result['rejected_yaw'], 0)  # Falls are separate from timeout rejections.
        self.assertAlmostEqual(result['wz']['mae'], .3, places=6)
        self.assertEqual(result['first_episode_same_initial_terrain']['episodes'], 2)
        self.assertEqual(result['final_mean_level'], .5)

    def test_recorder_keeps_terminal_error_before_reset_and_observes_real_level_change(self):
        data = SimpleNamespace(root_ang_vel_b=torch.zeros(2, 3), root_lin_vel_w=torch.zeros(2, 3))
        terrain = SimpleNamespace(terrain_levels=torch.tensor([0, 0]))
        command = SimpleNamespace(active_steps=torch.tensor([[100., 100.], [100., 100.]]),
                                  active_error_sum=torch.tensor([[5., 10.], [5., 40.]]),
                                  active_target_sum=torch.tensor([[20., 10.], [20., 10.]]))
        class Scene(dict):
            pass
        scene = Scene(robot=SimpleNamespace(data=data)); scene.terrain = terrain
        env = SimpleNamespace(num_envs=2, device='cpu', step_dt=.02, scene=scene,
            cfg=SimpleNamespace(curriculum=SimpleNamespace(terrain_levels=SimpleNamespace(
                params={'tracking_error_ratio': .9, 'yaw_error_floor': .35}))),
            command_manager=SimpleNamespace(get_command=lambda name:torch.zeros(2, 3), get_term=lambda name:command),
            termination_manager=SimpleNamespace(terminated=torch.tensor([False, False]), time_outs=torch.tensor([True, True])),
            reset_buf=torch.tensor([True, True]))
        recorder = module.Recorder(env, lambda robot:torch.tensor([[.1, .2], [.3, .4]]))
        recorder.enabled = True
        recorder.sample()
        def original(ids, up, down):
            terrain.terrain_levels[ids] += up.long() - down.long()
            terrain.terrain_levels.clamp_min_(0)
        recorder.terrain_update(original, torch.arange(2), torch.tensor([True, False]), torch.tensor([False, True]))
        self.assertEqual(len(recorder.episodes), 2)
        self.assertAlmostEqual(recorder.episodes[0]['vx_error_sum'], .1, places=6)
        self.assertEqual(recorder.episodes[0]['level_after'], 1)
        self.assertFalse(recorder.episodes[1]['yaw_pass'])
        self.assertFalse(recorder.pending)
        self.assertTrue((recorder.steps == 0).all())


if __name__ == '__main__':
    unittest.main()
