"""CPU checks of stop boundaries, command targets, and selected-joint costs."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
MDP = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp"


def entity(name, **kwargs):
    return SimpleNamespace(name=name, joint_ids=slice(None), body_ids=slice(None), **kwargs)


class CommandBase:
    def _update_command(self):
        # IsaacLab performs heading correction before honoring standing samples.
        self.vel_command_b[self.is_standing_env] = 0.0


def load_production_logic():
    command_tree = ast.parse((MDP / "commands/velocity_command.py").read_text())
    reward_tree = ast.parse((MDP / "rewards.py").read_text())
    names = {"is_standing_command", "EpisodeVelocityCommand", "stand_still", "stand_joint_vel_l2",
             "stand_feet_vel_l2", "track_lin_vel_xy_yaw_frame_dynamic_std_exp"}
    nodes = [node for tree in (command_tree, reward_tree) for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    ns = {"torch": torch, "SceneEntityCfg": entity, "UniformVelocityCommand": CommandBase,
          "planar_velocity_in_yaw_frame": lambda asset, ids=slice(None): asset.data.root_lin_vel_w[ids, :2]}
    source = "from __future__ import annotations\n" + ast.unparse(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(source, "production_stopping_logic", "exec"), ns)
    return SimpleNamespace(**{name: ns[name] for name in names})


logic = load_production_logic()


class StopCommandTests(unittest.TestCase):
    def test_strict_threshold_includes_yaw_and_planar_norm(self):
        commands = torch.tensor([
            [0, 0, 0], [.069, 0, -.069], [.049, .049, .069],
            [.07, 0, 0], [-.07, 0, 0], [0, 0, .07], [0, 0, -.07],
            [.05, .05, 0], [0, 0, .1],
        ])
        expected = torch.tensor([True, True, True, False, False, False, False, False, False])
        self.assertTrue(torch.equal(logic.is_standing_command(commands, .07), expected))

    def command_term(self, threshold=.07):
        term = object.__new__(logic.EpisodeVelocityCommand)
        term.cfg = SimpleNamespace(standing_threshold=threshold, track_xy_in_yaw_frame=False)
        term.vel_command_b = torch.tensor([[.049, .049, .069], [.07, 0, 0], [0, 0, -.07], [.2, 0, 0]])
        term.is_standing_env = torch.tensor([False, False, False, True])
        return term

    def test_commands_snap_to_exact_zero_and_preserve_active_turns(self):
        term = self.command_term()
        original = term.vel_command_b.clone()
        term._update_command()
        self.assertTrue((term.vel_command_b[[0, 3]] == 0).all())
        self.assertTrue(torch.equal(term.vel_command_b[1:3], original[1:3]))

    def test_tasks_without_opt_in_keep_their_commands(self):
        term = self.command_term(None)
        original = term.vel_command_b.clone()
        term._update_command()
        self.assertTrue(torch.equal(term.vel_command_b[:3], original[:3]))
        self.assertTrue((term.vel_command_b[3] == 0).all())

    def test_metrics_use_same_boundary_and_do_not_count_a_step_twice(self):
        term = self.command_term()
        term.vel_command_b = torch.tensor([[0, 0, 0], [.07, 0, 0], [0, 0, -.07], [.05, .05, 0]])
        term.command = term.vel_command_b
        term._env = SimpleNamespace(episode_length_buf=torch.ones(4, dtype=torch.long))
        term._sample_count = torch.zeros(4)
        term._metric_scale = 500
        term.robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.zeros(4, 3),
                                                         root_ang_vel_b=torch.zeros(4, 3)))
        term.metrics = {key: torch.zeros(4) for key in ("error_vel_xy", "error_vel_yaw")}
        term.active_steps = torch.zeros(4, 2)
        term.active_target_sum = torch.zeros(4, 2)
        term.active_error_sum = torch.zeros(4, 2)
        term._update_metrics()
        self.assertTrue(torch.equal(term.active_steps, torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 0.]])))
        before = term.active_steps.clone()
        term._update_metrics()
        self.assertTrue(torch.equal(term.active_steps, before))


class StopCostTests(unittest.TestCase):
    def setUp(self):
        self.command = torch.zeros(2, 3)
        self.data = SimpleNamespace(
            joint_pos=torch.zeros(2, 4), default_joint_pos=torch.zeros(2, 4), joint_vel=torch.zeros(2, 4),
            body_link_lin_vel_w=torch.zeros(2, 2, 3), body_link_ang_vel_w=torch.zeros(2, 2, 3),
            root_lin_vel_w=torch.zeros(2, 3),
        )
        self.env = SimpleNamespace(scene={"robot": SimpleNamespace(data=self.data)},
                                   command_manager=SimpleNamespace(get_command=lambda name: self.command))
        self.joints = SimpleNamespace(name="robot", joint_ids=[0, 2])
        self.feet = SimpleNamespace(name="robot", body_ids=[0, 1])

    def costs(self):
        return [logic.stand_still(self.env, asset_cfg=self.joints, command_threshold=.07),
                logic.stand_joint_vel_l2(self.env, asset_cfg=self.joints),
                logic.stand_feet_vel_l2(self.env, asset_cfg=self.feet)]

    def test_pose_cost_selects_leg_joints_and_uses_default_pose(self):
        self.data.default_joint_pos[:, 0] = -.2
        self.data.joint_pos.copy_(self.data.default_joint_pos)
        self.data.joint_pos[:, 1] = 2.0  # An unselected arm must not affect the cost.
        self.assertTrue((self.costs()[0] == 0).all())
        self.data.joint_pos[:, 0] += .1
        small = self.costs()[0]
        self.data.joint_pos[:, 0] += .1
        self.assertTrue(torch.allclose(self.costs()[0], 2 * small))

    def test_joint_motion_cost_is_continuous_and_respects_selection(self):
        self.data.joint_vel[:, 1] = 20
        self.assertTrue((self.costs()[1] == 0).all())
        self.data.joint_vel[:, 2] = .5
        small = self.costs()[1]
        self.data.joint_vel[:, 2] = 1
        self.assertTrue(torch.allclose(self.costs()[1], 4 * small))

    def test_foot_cost_covers_airborne_foot_and_angular_motion(self):
        # No contact sensor is supplied: a lifted foot must still incur motion cost.
        self.data.body_link_lin_vel_w[:, 1, 2] = .1
        linear = self.costs()[2]
        self.assertTrue((linear > 0).all())
        self.data.body_link_ang_vel_w[:, 1, 0] = .6
        self.assertTrue(torch.allclose(self.costs()[2], 2 * linear))

    def test_costs_switch_off_for_walking_and_turning_at_boundary(self):
        self.data.joint_pos.fill_(.3)
        self.data.joint_vel.fill_(1)
        self.data.body_link_lin_vel_w.fill_(.1)
        self.assertTrue(all((cost > 0).all() for cost in self.costs()))
        for command in ([.07, 0, 0], [0, 0, -.07], [.05, .05, 0]):
            self.command[:] = self.command.new_tensor(command)
            self.assertTrue(all((cost == 0).all() for cost in self.costs()))

    def test_zero_tracking_still_prefers_stationary_base(self):
        self.data.root_lin_vel_w[1, 0] = .1
        reward = logic.track_lin_vel_xy_yaw_frame_dynamic_std_exp(
            self.env, "base_velocity", .5, .35, progress_weight=.5, command_threshold=.07)
        self.assertEqual(reward[0].item(), 1.0)
        self.assertGreater(reward[0].item(), reward[1].item())


class G1StopConfigTests(unittest.TestCase):
    def test_all_g1_stop_rewards_share_threshold_and_have_negative_cost_weights(self):
        tree = ast.parse((MDP.parent / "robots/g1/29dof/velocity_env_cfg.py").read_text())
        names = {"G1_FEET", "G1_STOP_THRESHOLD", "G1_LEG_JOINTS", "qualified_foot_params", "CommandsCfg", "RewardsCfg"}
        nodes = [node for node in tree.body if (
            isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names
        ) or isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        ns = {"G1_FIXSTAND_POSE": {}, "configclass": lambda cls: cls, "SceneEntityCfg": lambda name, **kw: SimpleNamespace(name=name, **kw),
              "RewTerm": lambda **kw: SimpleNamespace(**kw)}
        # Let unrelated reward functions be symbolic, while evaluating real config expressions.
        class Mdp:
            def __getattr__(self, name):
                if name.endswith("Cfg"):
                    return lambda **kw: SimpleNamespace(**kw)
                return name
        mdp = Mdp()
        mdp.UniformLevelVelocityCommandCfg = SimpleNamespace(Ranges=lambda **kw: SimpleNamespace(**kw))
        ns.update(mdp=mdp)
        import math
        ns["math"] = math
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "g1_stop_config", "exec"), ns)
        command = ns["CommandsCfg"].base_velocity
        self.assertEqual(command.rel_standing_envs, .2)
        self.assertEqual(command.rel_pure_turn_envs, .15)
        self.assertEqual(command.pure_turn_yaw_range, (.07, .2))
        self.assertEqual(command.standing_threshold, .07)
        cfg = ns["RewardsCfg"]
        for name in ("gait", "prolonged_support", "feet_clearance", "stand_still", "stand_joint_vel", "stand_feet_vel"):
            term = getattr(cfg, name)
            self.assertEqual(term.params["command_threshold"], command.standing_threshold)
            if name.startswith("stand_"):
                self.assertLess(term.weight, 0)
        self.assertEqual(cfg.feet_clearance.params["stand_progress_weight"], .5)
        deployed = yaml.safe_load((ROOT / "deploy/robots/g1_29dof/config/policy/velocity/my_policy/params/deploy.yaml").read_text())
        self.assertEqual(deployed["commands"]["base_velocity"]["standing_threshold"], command.standing_threshold)


if __name__ == "__main__":
    unittest.main()
