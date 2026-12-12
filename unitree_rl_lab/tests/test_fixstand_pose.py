"""Named FixStand target and stop-gating regression checks without Isaac Sim."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'source/unitree_rl_lab/unitree_rl_lab'
spec=importlib.util.spec_from_file_location('fixstand_loader',PACKAGE/'utils/fixstand_pose.py')
loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)
asset_tree=ast.parse((PACKAGE/'assets/robots/unitree.py').read_text())
asset=next(n.value for n in asset_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='UNITREE_G1_29DOF_CFG' for t in n.targets))
SDK=ast.literal_eval(next(k.value for k in asset.keywords if k.arg=='joint_sdk_names'))
POSE=loader.load_fixstand_pose(SDK)

class FixStandTests(unittest.TestCase):
    def test_pose_matches_deployment_by_sdk_name(self):
        config=yaml.safe_load((ROOT/'deploy/robots/g1_29dof/config/config.yaml').read_text())
        self.assertEqual(list(POSE.values()),config['FSM']['FixStand']['qs'][-1])
        self.assertEqual(len(POSE),29)
        self.assertEqual(POSE['left_shoulder_pitch_joint'],0)
        self.assertEqual(POSE['right_shoulder_pitch_joint'],0)

    def test_reordered_articulation_exact_pose_costs_zero_and_yaw_turn_is_not_standing(self):
        names=list(reversed(SDK))
        tree=ast.parse((PACKAGE/'tasks/locomotion/mdp/rewards.py').read_text())
        reward=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stand_still')
        ctree=ast.parse((PACKAGE/'tasks/locomotion/mdp/commands/velocity_command.py').read_text())
        stop=next(n for n in ctree.body if isinstance(n,ast.FunctionDef) and n.name=='is_standing_command')
        ns={'torch':torch,'SceneEntityCfg':lambda name:SimpleNamespace(name=name)}
        exec('from __future__ import annotations\n'+ast.unparse(ast.Module(body=[stop,reward,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='joint_deviation_with_standing_target')],type_ignores=[])),ns)
        q=torch.tensor([[POSE[n] for n in names]])
        command=torch.zeros(1,3)
        env=SimpleNamespace(scene={'robot':SimpleNamespace(data=SimpleNamespace(joint_pos=q,joint_names=names,default_joint_pos=q+.3))},command_manager=SimpleNamespace(get_command=lambda name:command))
        cfg=SimpleNamespace(name='robot',joint_ids=slice(None))
        cost=lambda:ns['stand_still'](env,asset_cfg=cfg,command_threshold=.07,target_joint_positions=POSE)
        self.assertEqual(cost().item(),0)
        self.assertEqual(ns['joint_deviation_with_standing_target'](env,cfg,POSE).item(),0)
        q[0,names.index('left_shoulder_pitch_joint')]+=.3
        self.assertAlmostEqual(cost().item(),.3,places=6)
        command[0,2]=.2
        self.assertFalse(ns['is_standing_command'](command,.07).item())
        self.assertEqual(cost().item(),0)

if __name__=='__main__':unittest.main()
