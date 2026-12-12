"""Resolve the deployment FixStand pose by SDK joint name, not actor ordering."""
from pathlib import Path
import math
import yaml


def load_fixstand_pose(joint_sdk_names):
    root = next((p for p in Path(__file__).resolve().parents
                 if (p / 'deploy/robots/g1_29dof/config/config.yaml').is_file()), None)
    if root is None:
        raise FileNotFoundError('G1 FixStand deployment config is required to construct the standing target')
    path = root / 'deploy/robots/g1_29dof/config/config.yaml'
    config = yaml.safe_load(path.read_text())
    target = config['FSM']['FixStand']['qs'][-1]
    if len(target) != len(joint_sdk_names) or len(set(joint_sdk_names)) != len(target):
        raise ValueError('FixStand target must match the unique SDK joint names')
    if not all(math.isfinite(float(q)) for q in target):
        raise ValueError('FixStand target must contain finite joint positions')
    return dict(zip(joint_sdk_names, map(float, target)))
