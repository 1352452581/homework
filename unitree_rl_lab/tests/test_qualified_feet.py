"""CPU regression tests for foot reward exploits; no Isaac Sim launch required.

Only scene access and IsaacLab's manager base are stubbed. The production reward
class runs on real torch tensors, including batched state and partial resets.
"""
import ast
import importlib.util
import inspect
import math
import xml.etree.ElementTree as ET
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
MDP = ROOT / "source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp"


class ManagerTermBase:
    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env


def load_reward():
    managers = ModuleType("isaaclab.managers")
    managers.ManagerTermBase = ManagerTermBase
    managers.SceneEntityCfg = SimpleNamespace
    commands = ModuleType("_foot_tests.commands.velocity_command")
    commands.planar_velocity_in_yaw_frame = lambda asset: asset.data.root_lin_vel_w[:, :2]
    command_tree = ast.parse((MDP / "commands/velocity_command.py").read_text())
    stop = next(node for node in command_tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "is_standing_command")
    stop_globals = {"torch": torch}
    exec(compile(ast.Module(body=[stop], type_ignores=[]), "stop_predicate", "exec"), stop_globals)
    commands.is_standing_command = stop_globals["is_standing_command"]
    rewards = ModuleType("_foot_tests.rewards")
    # Run the repository's actual terrain sampler and quaternion rotation.
    math_module = ModuleType("isaaclab.utils.math")
    math_tree = ast.parse((ROOT.parent / "IsaacLab/source/isaaclab/isaaclab/utils/math.py").read_text())
    quat = next(node for node in math_tree.body if isinstance(node, ast.FunctionDef) and node.name == "quat_apply")
    quat.decorator_list = []
    exec(compile(ast.Module(body=[quat], type_ignores=[]), "isaaclab_math", "exec"),
         {"torch": torch}, namespace := {})
    math_module.quat_apply = namespace["quat_apply"]
    ground_tree = ast.parse((MDP / "rewards.py").read_text())
    ground = next(node for node in ground_tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "_ground_height_at")
    ground_globals = {"torch": torch, "ManagerBasedRLEnv": object, "SceneEntityCfg": SimpleNamespace}
    exec(compile(ast.Module(body=[ground], type_ignores=[]), "ground_sampler", "exec"), ground_globals)
    rewards._ground_height_at = ground_globals["_ground_height_at"]
    spec = importlib.util.spec_from_file_location("_foot_tests.qualified_feet", MDP / "qualified_feet.py")
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {
        "isaaclab.managers": managers,
        "isaaclab.utils.math": math_module,
        "_foot_tests.commands.velocity_command": commands,
        "_foot_tests.rewards": rewards,
    }):
        spec.loader.exec_module(module)
    return module


foot_module = load_reward()
QualifiedFootReward = foot_module.QualifiedFootReward


class Scene(dict):
    @property
    def sensors(self):
        return self


class FootRewardTests(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(
            current_contact_time=torch.ones(2, 2), net_forces_w=torch.zeros(2, 2, 3)
        )
        self.data.net_forces_w_history = torch.zeros(2, 4, 2, 3)
        self.data.net_forces_w_history[..., 2] = 100.0
        self.robot = SimpleNamespace(
            body_pos_w=torch.zeros(2, 2, 3), root_lin_vel_w=torch.zeros(2, 3),
            root_ang_vel_b=torch.zeros(2, 3),
        )
        self.robot.body_pos_w[..., 2] = 0.035
        self.robot.body_link_pos_w = self.robot.body_pos_w
        self.robot.body_link_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(2, 2, 1)
        self.robot.body_link_lin_vel_w = torch.zeros(2, 2, 3)
        self.robot.body_link_ang_vel_w = torch.zeros(2, 2, 3)
        scan_xy = torch.cartesian_prod(torch.linspace(-1, 1, 21), torch.linspace(-1, 1, 21))
        self.ground_hits = torch.cat((scan_xy, torch.zeros(len(scan_xy), 1)), dim=1).repeat(2, 1, 1)
        self.command = torch.tensor([[0.5, 0.0, 0.0]]).repeat(2, 1)
        self.env = SimpleNamespace(
            num_envs=2, device="cpu", step_dt=0.02, common_step_counter=0,
            cfg=SimpleNamespace(decimation=4),
            episode_length_buf=torch.zeros(2, dtype=torch.long),
            scene=Scene(robot=SimpleNamespace(data=self.robot),
                        contact=SimpleNamespace(data=self.data, cfg=SimpleNamespace(history_length=4))),
            command_manager=SimpleNamespace(get_command=lambda name: self.command),
            extras={"log": {}},
        )
        self.env.scene["ground"] = SimpleNamespace(data=SimpleNamespace(ray_hits_w=self.ground_hits))
        self.env.scene.env_origins = torch.zeros(2, 3)
        self.params = dict(
            sensor_cfg=SimpleNamespace(name="contact", body_ids=[0, 1]),
            asset_cfg=SimpleNamespace(name="robot", body_ids=[0, 1]),
            terrain_sensor_cfg=SimpleNamespace(name="ground"),
        )
        self.gait_mode = "phase"
        self.stand_progress_weight = 0.0
        self.command_threshold = 0.03
        self.terms = {
            mode: QualifiedFootReward(SimpleNamespace(params={**self.params, "mode": mode}), self.env)
            for mode in ("clearance", "gait", "prolonged_support")
        }
        self.robot.root_lin_vel_w[:, 0] = 0.5
        self.data.net_forces_w[..., 2] = 100.0

    def step(self, steps=1):
        for _ in range(steps):
            self.env.common_step_counter += 1
            self.env.episode_length_buf += 1
            self.result = {
                mode: term(self.env, mode=mode, gait_mode=self.gait_mode,
                           stand_progress_weight=self.stand_progress_weight,
                           command_threshold=self.command_threshold, **self.params)
                for mode, term in self.terms.items()
            }
        return self.result

    def lift(self, height=0.1):
        self.data.current_contact_time[:, 1] = 0.0
        self.data.net_forces_w[:, 1, 2] = 0.0
        self.robot.body_pos_w[:, 1, 2] = height

    def land(self, force=100.0):
        self.data.current_contact_time[:, 1] = 0.02
        self.data.net_forces_w[:, 1, 2] = force
        self.robot.body_pos_w[:, 1, 2] = 0.035

    def test_taps_do_not_replenish_clearance_or_reset_penalty(self):
        self.step(6)
        self.lift()
        self.assertTrue((self.step(6)["clearance"] > 0).all())
        for _ in range(6):
            self.lift()
            self.step(8)
            self.land()
            self.step()
        self.lift()
        result = self.step()
        self.assertTrue((result["clearance"] == 0).all())
        self.assertTrue((self.terms["clearance"].air_age[:, 1] > 0.45).all())
        self.assertTrue((self.terms["prolonged_support"].phase_time[:, 1] > 0.6).all())
        self.assertTrue((result["prolonged_support"] > 0).all())

    def test_sustained_light_contact_does_not_rearm(self):
        self.step(6)
        self.lift()
        self.step(30)
        self.land(force=5.0)
        self.step(10)
        self.lift()
        self.assertTrue((self.step(6)["clearance"] == 0).all())

    def test_landing_qualifies_at_008_seconds(self):
        # The control step is 0.02 s: three loaded steps are insufficient;
        # the fourth qualifies the landing and replenishes the swing budget.
        self.step(4)
        self.lift()
        self.step(30)
        self.land()
        self.step(3)
        for term in self.terms.values():
            self.assertFalse(term.stance[:, 1].any())
            self.assertTrue((term.air_age[:, 1] > 0.45).all())
        self.step()
        for term in self.terms.values():
            self.assertTrue(term.stance[:, 1].all())
            self.assertTrue((term.air_age[:, 1] == 0).all())
        self.lift()
        self.assertTrue((self.step(5)["clearance"] > 0).all())

    def test_valid_landing_rearms_next_swing(self):
        self.step(6)
        self.lift()
        self.step(30)
        self.land()
        self.step(6)
        self.assertTrue(self.terms["clearance"].stance.all())
        self.lift()
        self.assertTrue((self.step(6)["clearance"] > 0).all())

    def test_shallow_hops_do_not_reset_stance_clock(self):
        self.step(6)
        for _ in range(6):
            self.lift(height=0.01)
            self.step(6)
            self.land()
            self.step()
        term = self.terms["prolonged_support"]
        self.assertTrue(term.stance.all())
        self.assertTrue((term.phase_time > 0.6).all())
        self.assertTrue((self.result["prolonged_support"] > 0).all())

    def test_stationary_wrong_direction_and_partial_progress(self):
        self.step(6)
        self.lift(height=0.185)  # 0.15 m sole clearance plus 0.035 m link offset.
        self.robot.root_lin_vel_w.zero_()
        self.assertTrue((self.step(6)["clearance"] == 0).all())
        self.robot.root_lin_vel_w[:, 0] = -0.5
        self.assertTrue((self.step()["clearance"] == 0).all())
        self.robot.root_lin_vel_w[:, 0] = 0.25
        self.assertTrue(torch.allclose(self.step()["clearance"], torch.full((2,), 0.5)))

    def test_gait_scores_and_yaw_only_progress(self):
        term = self.terms["gait"]
        self.env.episode_length_buf[:] = 5  # left stance, right swing
        term._last_step = self.env.common_step_counter
        term.stance[:] = torch.tensor([True, False])
        self.assertTrue((term(self.env, mode="gait", **self.params) == 2).all())
        self.robot.root_lin_vel_w.zero_()
        self.assertTrue((term(self.env, mode="gait", **self.params) == 0).all())
        term.stance[:] = torch.tensor([False, True])
        self.assertTrue((term(self.env, mode="gait", **self.params) == -2).all())
        term.stance[:] = True
        self.assertTrue((term(self.env, mode="gait", **self.params) == 0).all())
        term.stance[:] = torch.tensor([True, False])
        self.command[:] = torch.tensor([0.0, 0.0, 0.5])
        self.robot.root_ang_vel_b[:, 2] = 0.5
        self.assertTrue((term(self.env, mode="gait", **self.params) == 2).all())

    def test_penalty_cap_standing_gate_and_partial_reset(self):
        self.step(100)
        self.assertTrue(torch.allclose(self.result["prolonged_support"], torch.full((2,), 1.2)))
        self.command.zero_()
        result = self.step()
        self.assertTrue((result["clearance"] == 1).all())
        self.assertTrue((result["gait"] == 0).all())
        self.assertTrue((result["prolonged_support"] == 0).all())
        for term in self.terms.values():
            before = term.phase_time[1].clone()
            term.reset(torch.tensor([0]))
            self.assertTrue((term.phase_time[0] == 0).all())
            self.assertTrue(torch.equal(term.phase_time[1], before))
            self.assertFalse(term.armed[0].any())
            term.reset()
            self.assertTrue((term.phase_time == 0).all())
            self.assertTrue((term.flat_load_time == 0).all())
            self.assertTrue((term.last_swing_foot == -1).all())
            self.assertFalse(term.alternating_swing.any())

    def test_g1_config_parameters_match_manager_signature(self):
        # Check the real config expressions without importing Isaac Sim.
        tree = ast.parse((MDP.parent / "robots/g1/29dof/velocity_env_cfg.py").read_text())
        helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == "qualified_foot_params")
        namespace = {"SceneEntityCfg": lambda name, **kw: SimpleNamespace(name=name, **kw),
                     "G1_FEET": ("left_ankle_roll_link", "right_ankle_roll_link"),
                     "G1_STOP_THRESHOLD": 0.07}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), "config", "exec"), namespace)
        rewards = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RewardsCfg")
        modes = []
        for node in rewards.body:
            if not isinstance(node, ast.Assign) or node.targets[0].id not in (
                "gait", "feet_clearance", "prolonged_support"
            ):
                continue
            call = node.value
            func = next(kw.value for kw in call.keywords if kw.arg == "func")
            self.assertEqual(func.attr, "QualifiedFootReward")
            expr = next(kw.value for kw in call.keywords if kw.arg == "params")
            params = eval(compile(ast.Expression(expr), "config", "eval"), namespace)
            inspect.signature(QualifiedFootReward.__call__).bind(None, self.env, **params)
            self.assertEqual(params["min_stance_time"], 0.08)
            if params["mode"] == "gait":
                self.assertEqual(params["gait_mode"], "alternating")
            modes.append(params["mode"])
        self.assertEqual(set(modes), set(self.terms))

    def test_zero_command_requires_sustained_double_support(self):
        self.command.zero_()
        self.assertTrue((self.step(3)["clearance"] == 0).all())
        self.assertTrue((self.step()["clearance"] == 1).all())
        self.lift()
        # Even before the delayed stance label changes, actual liftoff removes credit.
        self.assertTrue((self.step()["clearance"] == 0).all())
        self.land()
        self.assertTrue((self.step(3)["clearance"] == 0).all())
        self.assertTrue((self.step()["clearance"] == 1).all())
        self.land(force=5.0)
        self.assertTrue((self.step()["clearance"] == 0).all())

    def test_zero_command_rejects_sliding_and_rocking(self):
        self.command.zero_()
        self.step(4)
        self.robot.body_link_lin_vel_w[:, 1, 0] = 0.1
        self.assertTrue((self.step()["clearance"] == 0).all())
        self.robot.body_link_lin_vel_w.zero_()
        self.robot.body_link_ang_vel_w[:, 1, 1] = 0.5
        self.assertTrue((self.step()["clearance"] == 0).all())
        self.robot.body_link_ang_vel_w.zero_()
        self.assertTrue((self.step()["clearance"] == 1).all())

    def test_progressive_standing_rewards_partial_support_and_loading(self):
        self.command.zero_()
        self.stand_progress_weight = 0.5
        self.data.net_forces_w[:, 1, 2] = 0.0
        single_support = self.step(4)["clearance"].clone()
        self.data.net_forces_w[:, 1, 2] = 15.0
        partial_load = self.step()["clearance"].clone()
        self.data.net_forces_w[:, 1, 2] = 29.0
        near_load = self.step()["clearance"].clone()
        self.assertTrue((single_support > 0).all())
        self.assertTrue((partial_load > single_support).all())
        self.assertTrue((near_load > partial_load).all())
        self.assertTrue((near_load < 1).all())
        self.data.net_forces_w[:, 1, 2] = 100.0
        self.assertTrue((self.step(4)["clearance"] == 1).all())

    def test_progressive_standing_rewards_deceleration_before_strict_success(self):
        self.command.zero_()
        self.stand_progress_weight = 0.5
        self.step(4)
        values = []
        for speed in (0.15, 0.08, 0.051):
            self.robot.body_link_lin_vel_w[:, 1, 0] = speed
            values.append(self.step()["clearance"].clone())
        self.assertTrue((values[0] > 0).all())
        self.assertTrue((values[1] > values[0]).all())
        self.assertTrue((values[2] > values[1]).all())
        self.assertTrue((values[2] < 1).all())
        # Partial credit must not inflate the strict success diagnostic.
        self.terms["clearance"].reset()
        self.assertAlmostEqual(self.env.extras["log"]["Gait/standing_success_fraction"].item(), 1 / 7)

    def test_progressive_standing_does_not_reward_flight(self):
        self.command.zero_()
        self.stand_progress_weight = 0.5
        self.data.current_contact_time.zero_()
        self.data.net_forces_w.zero_()
        self.robot.body_pos_w[..., 2] = 0.2
        self.assertTrue((self.step(6)["clearance"] == 0).all())

    def test_progressive_standing_rewards_contact_settling(self):
        self.command.zero_()
        self.stand_progress_weight = 0.5
        values = []
        for age in (0.02, 0.04, 0.06):
            self.data.current_contact_time.fill_(age)
            values.append(self.step()["clearance"].clone())
        self.assertTrue((values[0] > 0).all())
        self.assertTrue((values[1] > values[0]).all())
        self.assertTrue((values[2] > values[1]).all())

    def test_g1_stop_boundary_and_turning_do_not_conflict_with_foot_rewards(self):
        self.stand_progress_weight = 0.5
        self.command_threshold = 0.07
        self.command[:] = self.command.new_tensor([0.049, 0.049, 0.069])
        self.assertTrue((self.step(4)["clearance"] == 1).all())
        self.assertTrue((self.result["gait"] == 0).all())
        for command in ([0.07, 0, 0], [0, 0, 0.07], [0, 0, -0.07], [0.05, 0.05, 0]):
            self.command[:] = self.command.new_tensor(command)
            self.assertTrue((self.step()["clearance"] == 0).all())

    def tilt_feet(self, angle, axis=1):
        quat = self.robot.body_link_quat_w
        quat.zero_()
        quat[..., 0] = math.cos(angle / 2)
        quat[..., axis + 1] = math.sin(angle / 2)
        # Place the lowest sphere onto flat ground, leaving the other edge raised.
        centers = self.robot.body_pos_w.new_tensor(foot_module.G1_SOLE_CONTACT_POINTS).repeat(2, 2, 1, 1)
        rotated = foot_module.quat_apply(quat.unsqueeze(2).expand(2, 2, 4, 4), centers)
        self.robot.body_pos_w[..., 2] = foot_module.G1_SOLE_CONTACT_RADIUS - rotated[..., 2].amin(dim=-1)

    def edge_penalty(self):
        return foot_module.loaded_foot_edge_penalty(self.env, **self.params)

    def test_loaded_edges_penalize_toe_heel_and_side_support(self):
        self.assertTrue((self.edge_penalty() == 0).all())
        for angle, axis in ((0.3, 1), (-0.3, 1), (0.6, 0)):
            self.tilt_feet(angle, axis)
            self.assertTrue((self.edge_penalty() > 0).all())
            self.assertTrue((self.edge_penalty() <= 2).all())
        self.data.current_contact_time.zero_()
        self.data.net_forces_w.zero_()
        self.assertTrue((self.edge_penalty() == 0).all())

    def test_zero_command_rejects_tip_support(self):
        self.command.zero_()
        self.tilt_feet(0.3)
        self.assertTrue((self.step(4)["clearance"] == 0).all())
        self.tilt_feet(0.0)
        self.assertTrue((self.step(3)["clearance"] == 0).all())
        self.assertTrue((self.step()["clearance"] == 1).all())

    def test_flat_support_follows_sloped_terrain(self):
        slope = 0.15
        self.ground_hits[..., 2] = slope * self.ground_hits[..., 0]
        angle = -math.atan(slope)
        quat = self.robot.body_link_quat_w
        quat[..., 0] = math.cos(angle / 2)
        quat[..., 2] = math.sin(angle / 2)
        # Place each sphere bottom on z = slope*x, up to scan discretization.
        self.robot.body_pos_w[..., 2] = 0.03 * math.sqrt(1 + slope**2) + 0.005
        self.assertTrue((self.edge_penalty() == 0).all())
        self.command.zero_()
        self.assertTrue((self.step(4)["clearance"] == 1).all())

    def test_sole_geometry_matches_active_urdf(self):
        path = ROOT.parent / "unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf"
        robot = ET.parse(path).getroot()
        for name in ("left_ankle_roll_link", "right_ankle_roll_link"):
            collisions = robot.find(f"link[@name='{name}']").findall("collision")
            centers = tuple(tuple(float(v) for v in node.find("origin").attrib["xyz"].split())
                            for node in collisions)
            self.assertEqual(centers, foot_module.G1_SOLE_CONTACT_POINTS)
            for node in collisions:
                self.assertEqual(float(node.find("geometry/sphere").attrib["radius"]),
                                 foot_module.G1_SOLE_CONTACT_RADIUS)

    def test_flat_support_config_matches_function_signature(self):
        tree = ast.parse((MDP.parent / "robots/g1/29dof/velocity_env_cfg.py").read_text())
        rewards = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RewardsCfg")
        node = next(n for n in rewards.body if isinstance(n, ast.Assign)
                    and n.targets[0].id == "feet_flat_support")
        keywords = {kw.arg: kw.value for kw in node.value.keywords}
        self.assertEqual(keywords["func"].attr, "loaded_foot_edge_penalty")
        self.assertLess(ast.literal_eval(keywords["weight"]), 0)
        params = eval(compile(ast.Expression(keywords["params"]), "config", "eval"),
                      {"SceneEntityCfg": lambda name, **kw: SimpleNamespace(name=name, **kw),
                       "G1_FEET": ("left_ankle_roll_link", "right_ankle_roll_link"),
                     "G1_STOP_THRESHOLD": 0.07})
        inspect.signature(foot_module.loaded_foot_edge_penalty).bind(self.env, **params)

    def set_foot(self, foot, touching):
        self.data.current_contact_time[:, foot] = 0.02 if touching else 0.0
        self.data.net_forces_w[:, foot, 2] = 100.0 if touching else 0.0
        self.robot.body_pos_w[:, foot, 2] = 0.035 if touching else 0.1

    def test_alternating_gait_accepts_either_initial_foot_and_ignores_clock(self):
        self.gait_mode = "alternating"
        self.step(4)
        self.set_foot(1, False)
        self.assertTrue((self.step(5)["gait"] == 2).all())
        # Changing an unobserved episode phase must not alter contact-based credit.
        self.env.episode_length_buf += 137
        self.assertTrue((self.step()["gait"] == 2).all())
        self.set_foot(1, True)
        self.step(4)
        self.set_foot(0, False)
        self.assertTrue((self.step(5)["gait"] == 2).all())
        self.assertTrue((self.terms["gait"].last_swing_foot == 0).all())

    def test_alternating_gait_rejects_repeated_same_foot(self):
        self.gait_mode = "alternating"
        self.step(4)
        self.lift()
        self.assertTrue((self.step(5)["gait"] == 2).all())
        self.land()
        self.step(4)
        self.lift()
        self.assertTrue((self.step(5)["gait"] == -2).all())
        self.land()
        self.step(4)
        self.set_foot(0, False)
        self.assertTrue((self.step(5)["gait"] == 2).all())

    def test_alternating_gait_rejects_flight_and_prolonged_swing(self):
        self.gait_mode = "alternating"
        self.step(4)
        self.lift()
        self.step(5)
        self.assertTrue((self.step(20)["gait"] == 0).all())
        self.set_foot(0, False)
        self.assertTrue((self.step()["gait"] == -2).all())
        self.command.zero_()
        self.assertTrue((self.step()["gait"] == 0).all())

    def test_toe_landing_cannot_replenish_clearance_budget(self):
        self.step(4)
        self.lift()
        self.step(30)
        self.land()
        self.tilt_feet(0.3)
        # Keep the left supporting foot flat; only the landing foot is on its toe.
        self.robot.body_link_quat_w[:, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        self.robot.body_pos_w[:, 0, 2] = 0.035
        self.step(8)
        self.assertTrue((self.terms["clearance"].air_age[:, 1] > 0.45).all())
        self.assertTrue((self.terms["clearance"].flat_load_time[:, 1] == 0).all())
        self.lift()
        self.assertTrue((self.step(5)["clearance"] == 0).all())
        self.land()
        self.tilt_feet(0.0)
        self.step(4)
        self.lift()
        self.assertTrue((self.step(5)["clearance"] > 0).all())

    def test_alternating_gait_needs_flat_support_and_respects_progress(self):
        self.gait_mode = "alternating"
        self.step(4)
        self.lift()
        self.robot.root_lin_vel_w.zero_()
        self.assertTrue((self.step(5)["gait"] == 0).all())
        self.robot.root_lin_vel_w[:, 0] = 0.5
        self.assertTrue((self.step()["gait"] == 2).all())
        self.tilt_feet(0.3)
        self.assertTrue((self.step()["gait"] == 0).all())

    def test_standing_resets_alternation_and_logs_diagnostics(self):
        self.gait_mode = "alternating"
        self.step(4)
        self.lift()
        self.step(5)
        self.land()
        self.command.zero_()
        self.step(4)
        self.assertTrue((self.terms["gait"].last_swing_foot == -1).all())
        for term in self.terms.values():
            term.reset()
        self.assertAlmostEqual(self.env.extras["log"]["Gait/standing_success_fraction"].item(), 0.25)
        self.assertEqual(self.env.extras["log"]["Gait/flat_loaded_fraction"].item(), 1.0)
        for value in self.env.extras["log"].values():
            self.assertTrue(torch.isfinite(value).all())
        self.command[:, 0] = 0.5
        self.step(4)
        self.lift()
        self.assertTrue((self.step(5)["gait"] == 2).all())

    def test_diagnostics_survive_log_replacement_and_partial_reset(self):
        self.step(4)
        self.env.extras["log"] = {}
        term = self.terms["clearance"]
        term.reset(torch.tensor([0]))
        self.assertEqual(self.env.extras["log"]["Gait/flat_loaded_fraction"].item(), 1.0)
        total, count = term._diagnostics["Gait/flat_loaded_fraction"]
        self.assertEqual(count[0].item(), 0.0)
        self.assertGreater(count[1].item(), 0.0)
        self.env.extras["log"] = {}
        term.reset(torch.tensor([1]))
        self.assertEqual(self.env.extras["log"]["Gait/flat_loaded_fraction"].item(), 1.0)

    def test_low_ankle_lift_does_not_count_as_real_clearance(self):
        self.gait_mode = "alternating"
        self.step(4)
        self.lift(height=0.045)  # Actual sole clearance is only 0.010 m.
        result = self.step(5)
        self.assertTrue((result["gait"] == 0).all())
        self.assertTrue((result["clearance"] == 0).all())
        self.assertTrue(self.terms["gait"].stance.all())
        self.lift(height=0.076)  # Actual sole clearance exceeds 0.040 m.
        self.assertTrue((self.step(5)["gait"] > 0).all())

    def test_toe_down_swing_cannot_receive_target_height_credit(self):
        self.gait_mode = "alternating"
        self.step(4)
        self.lift(height=0.1)
        self.robot.body_link_quat_w[:, 1, 0] = math.cos(0.4 / 2)
        self.robot.body_link_quat_w[:, 1, 2] = math.sin(0.4 / 2)
        result = self.step(5)
        self.assertTrue((result["gait"] == 0).all())
        self.assertTrue((result["clearance"] == 0).all())
        self.robot.body_link_quat_w[:, 1] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        self.lift(height=0.185)
        result = self.step(5)
        self.assertTrue((result["gait"] == 2).all())
        self.assertTrue(torch.allclose(result["clearance"], torch.ones(2)))

    def test_clearance_reward_peaks_at_15cm_sole_clearance(self):
        self.step(4)
        scores = []
        for clearance in (0.10, 0.15, 0.20):
            self.lift(height=clearance + 0.035)
            scores.append(self.step(5)["clearance"].clone())
        self.assertTrue(torch.allclose(scores[1], torch.ones(2), atol=1e-6))
        self.assertTrue((scores[1] > scores[0]).all())
        self.assertTrue((scores[1] > scores[2]).all())

    def test_15cm_target_is_relative_to_local_ground_not_world(self):
        self.ground_hits[..., 2] = 0.1
        self.robot.body_pos_w[..., 2] = 0.135
        self.step(4)
        self.lift(height=0.285)  # 10 cm ground + 15 cm clearance + 3.5 cm link offset.
        self.assertTrue(torch.allclose(self.step(5)["clearance"], torch.ones(2), atol=1e-6))

    def test_flight_penalty_detects_hop_between_control_samples(self):
        history = self.data.net_forces_w_history
        func = foot_module.feet_flight_penalty
        self.assertTrue((func(self.env, self.params["sensor_cfg"]) == 0).all())
        history[:, 2] = 0.0  # One physics sample was airborne; latest sample landed.
        self.assertTrue((self.data.current_contact_time > 0).all())
        self.assertTrue((func(self.env, self.params["sensor_cfg"]) == 0.25).all())
        self.command.zero_()  # Standing commands must not exempt hops.
        self.assertTrue((func(self.env, self.params["sensor_cfg"]) == 0.25).all())
        history.zero_()
        self.assertTrue((func(self.env, self.params["sensor_cfg"]) == 1).all())
        history[:, :, 0, 2] = 100.0  # Continuous single-foot support is allowed.
        self.assertTrue((func(self.env, self.params["sensor_cfg"]) == 0).all())

    def test_flight_history_covers_entire_control_interval(self):
        sensor = self.env.scene.sensors["contact"]
        sensor.cfg.history_length = 3
        with self.assertRaises(ValueError):
            foot_module.feet_flight_penalty(self.env, self.params["sensor_cfg"])

    def test_flight_config_and_real_clearance_target(self):
        tree = ast.parse((MDP.parent / "robots/g1/29dof/velocity_env_cfg.py").read_text())
        rewards = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RewardsCfg")
        flight = next(n.value for n in rewards.body if isinstance(n, ast.Assign)
                      and n.targets[0].id == "feet_flight")
        keys = {kw.arg: kw.value for kw in flight.keywords}
        self.assertEqual(keys["func"].attr, "feet_flight_penalty")
        self.assertEqual(ast.literal_eval(keys["weight"]), -2.0)
        params = eval(compile(ast.Expression(keys["params"]), "config", "eval"),
                      {"SceneEntityCfg": lambda name, **kw: SimpleNamespace(name=name, **kw),
                       "G1_FEET": ("left_ankle_roll_link", "right_ankle_roll_link"),
                     "G1_STOP_THRESHOLD": 0.07})
        inspect.signature(foot_module.feet_flight_penalty).bind(self.env, **params)
        clearance = next(n.value for n in rewards.body if isinstance(n, ast.Assign)
                         and n.targets[0].id == "feet_clearance")
        params = next(kw.value for kw in clearance.keywords if kw.arg == "params")
        target = next(v for k, v in zip(params.keys, params.values)
                      if isinstance(k, ast.Constant) and k.value == "target_height")
        self.assertEqual(ast.literal_eval(target), 0.15)

    def test_multiple_reads_do_not_advance_clocks(self):
        self.step(6)
        term = self.terms["clearance"]
        before = term.phase_time.clone()
        term(self.env, mode="clearance", **self.params)
        self.assertTrue(torch.equal(term.phase_time, before))


if __name__ == "__main__":
    unittest.main()
