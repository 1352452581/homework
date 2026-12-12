from __future__ import annotations

import torch
from typing import TYPE_CHECKING

try:
    from isaaclab.utils.math import quat_apply_inverse
except ImportError:
    from isaaclab.utils.math import quat_rotate_inverse as quat_apply_inverse
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply

from .commands.velocity_command import is_standing_command, planar_velocity_in_yaw_frame

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_lin_vel_xy_yaw_frame_dynamic_std_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    high_speed_std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    progress_weight: float = 0.0,
    command_threshold: float = 0.03,
) -> torch.Tensor:
    """Tighten XY tracking tolerance linearly from 0.2 to 0.5 m/s."""
    asset: RigidObject = env.scene[asset_cfg.name]
    target_xy = env.command_manager.get_command(command_name)[:, :2]
    target_speed = torch.linalg.vector_norm(target_xy, dim=1)
    speed_fraction = ((target_speed - 0.2) / (0.5 - 0.2)).clamp(0.0, 1.0)
    dynamic_std = std + speed_fraction * (high_speed_std - std)

    actual_xy = planar_velocity_in_yaw_frame(asset)
    target_speed_sq = target_speed.square()
    error_sq = (target_xy - actual_xy).square().sum(dim=1)
    tracking = torch.exp(-error_sq / dynamic_std.square())
    if progress_weight == 0.0:
        return tracking

    # Credit the requested-direction component up to the commanded speed.
    progress = (actual_xy * target_xy).sum(dim=1) / target_speed_sq.clamp_min(command_threshold**2)
    moving_reward = torch.lerp(tracking, progress.clamp(0.0, 1.0), progress_weight)
    return torch.where(target_speed >= command_threshold, moving_reward, tracking)


def loaded_foot_slip(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_offset: tuple[float, float, float],
    force_threshold: float,
) -> torch.Tensor:
    """Penalize horizontal velocity at the sole center while the foot bears load."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    quat = data.body_link_quat_w[:, ids]
    offset = quat_apply(quat, quat.new_tensor(sole_offset).expand(*quat.shape[:-1], 3))
    sole_pos = data.body_link_pos_w[:, ids] + offset
    com_to_sole = sole_pos - data.body_com_pos_w[:, ids]
    sole_vel = data.body_com_lin_vel_w[:, ids] + torch.cross(
        data.body_com_ang_vel_w[:, ids], com_to_sole, dim=-1
    )
    sensor = env.scene.sensors[sensor_cfg.name].data
    loaded = sensor.net_forces_w[:, sensor_cfg.body_ids, 2] > force_threshold
    return (sole_vel[..., :2].norm(dim=-1) * loaded).sum(dim=1)


def ground_contact_slip(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_names: tuple[str, ...],
    force_threshold: float,
) -> torch.Tensor:
    """Penalize contact-centroid slip, scaling linearly up to full weight at force_threshold."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.body_ids
    sensors = [env.scene.sensors[name].data for name in sensor_names]
    points = torch.cat([sensor.contact_pos_w for sensor in sensors], dim=1)
    force = torch.cat([sensor.force_matrix_w for sensor in sensors], dim=1)
    vertical_force = force[..., 2]
    valid = torch.isfinite(points).all(dim=-1) & torch.isfinite(vertical_force)
    load_weight = torch.where(valid, (vertical_force / force_threshold).clamp(0.0, 1.0), 0.0)
    displacement = torch.where(valid.unsqueeze(-1), points - data.body_com_pos_w[:, ids, None], 0.0)
    omega = data.body_com_ang_vel_w[:, ids, None].expand_as(displacement)
    velocity = data.body_com_lin_vel_w[:, ids, None] + torch.cross(omega, displacement, dim=-1)
    return (velocity[..., :2].norm(dim=-1) * load_weight).sum(dim=(1, 2))


def yaw_rate_error_l2(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Penalize yaw drift even when the exponential tracking reward is near zero."""
    target = env.command_manager.get_command(command_name)[:, 2]
    return (env.scene["robot"].data.root_ang_vel_b[:, 2] - target).square()


"""
Joint penalties.
"""


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize the energy used by the robot's joints."""
    asset: Articulation = env.scene[asset_cfg.name]

    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def stand_still(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_threshold: float = 0.1,
    target_joint_positions: dict[str, float] | None = None,
) -> torch.Tensor:
    """Selected-joint standing pose cost, optionally against an explicit named pose."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    target = data.default_joint_pos[:, ids]
    if target_joint_positions is not None:
        # Named lookup handles the different SDK and Isaac articulation orders.
        indices = list(range(data.joint_pos.shape[1]))[ids] if isinstance(ids, slice) else ids
        names = [data.joint_names[i] for i in indices]
        missing = set(names) - target_joint_positions.keys()
        if missing:
            raise ValueError(f"Standing target missing joints: {sorted(missing)}")
        target = data.joint_pos.new_tensor([target_joint_positions[name] for name in names])[None, :]
    deviation = data.joint_pos[:, ids] - target
    stopped = is_standing_command(env.command_manager.get_command(command_name), command_threshold)
    return deviation.abs().sum(dim=1) * stopped



def joint_deviation_with_standing_target(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_joint_positions: dict[str, float],
    command_name: str = "base_velocity",
    command_threshold: float = 0.07,
) -> torch.Tensor:
    """Use the motion reference while moving and FixStand while stopped."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    motion_cost = (data.joint_pos[:, ids] - data.default_joint_pos[:, ids]).abs().sum(dim=1)
    stopped = is_standing_command(env.command_manager.get_command(command_name), command_threshold)
    standing_cost = stand_still(env, command_name, asset_cfg, command_threshold, target_joint_positions)
    return torch.where(stopped, standing_cost, motion_cost)


def stand_joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.07,
) -> torch.Tensor:
    """Selected-joint motion cost during stops, including the final swing."""
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    stopped = is_standing_command(env.command_manager.get_command(command_name), command_threshold)
    return velocity.square().sum(dim=1) * stopped


def stand_feet_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    command_threshold: float = 0.07,
    linear_scale: float = 0.1,
    angular_scale: float = 0.6,
) -> torch.Tensor:
    """Normalized foot motion cost, without a contact mask so lifted feet also count."""
    data = env.scene[asset_cfg.name].data
    linear = data.body_link_lin_vel_w[:, asset_cfg.body_ids] / linear_scale
    angular = data.body_link_ang_vel_w[:, asset_cfg.body_ids] / angular_scale
    cost = (linear.square().sum(dim=-1) + angular.square().sum(dim=-1)).mean(dim=1)
    stopped = is_standing_command(env.command_manager.get_command(command_name), command_threshold)
    return cost * stopped


"""
Robot.
"""


def orientation_l2(
    env: ManagerBasedRLEnv, desired_gravity: list[float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward the agent for aligning its gravity with the desired gravity vector using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]

    desired_gravity = torch.tensor(desired_gravity, device=env.device)
    cos_dist = torch.sum(asset.data.projected_gravity_b * desired_gravity, dim=-1)  # cosine distance
    normalized = 0.5 * cos_dist + 0.5  # map from [-1, 1] to [0, 1]
    return torch.square(normalized)


def upward(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    reward = torch.square(1 - asset.data.projected_gravity_b[:, 2])
    return reward


def joint_position_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, stand_still_scale: float, velocity_threshold: float
) -> torch.Tensor:
    """Penalize joint position error from default on the articulation."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = torch.linalg.norm(env.command_manager.get_command("base_velocity"), dim=1)
    body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    reward = torch.linalg.norm((asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    return torch.where(torch.logical_or(cmd > 0.0, body_vel > velocity_threshold), reward, stand_still_scale * reward)


"""
Feet rewards.
"""


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    # Penalize feet hitting vertical surfaces
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward


def feet_height_body(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    tanh_mult: float,
) -> torch.Tensor:
    """Reward the swinging feet for clearing a specified height off the ground"""
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footpos_translated = asset.data.body_pos_w[:, asset_cfg.body_ids, :] - asset.data.root_pos_w[:, :].unsqueeze(1)
    footpos_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    cur_footvel_translated = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] - asset.data.root_lin_vel_w[
        :, :
    ].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(env.num_envs, len(asset_cfg.body_ids), 3, device=env.device)
    for i in range(len(asset_cfg.body_ids)):
        footpos_in_body_frame[:, i, :] = quat_apply_inverse(asset.data.root_quat_w, cur_footpos_translated[:, i, :])
        footvel_in_body_frame[:, i, :] = quat_apply_inverse(asset.data.root_quat_w, cur_footvel_translated[:, i, :])
    foot_z_target_error = torch.square(footpos_in_body_frame[:, :, 2] - target_height).view(env.num_envs, -1)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(footvel_in_body_frame[:, :, :2], dim=2))
    reward = torch.sum(foot_z_target_error * foot_velocity_tanh, dim=1)
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    reward *= torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    return reward


def _ground_height_at(env: ManagerBasedRLEnv, positions: torch.Tensor, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Read the ground height from the closest valid scan point to each world position."""
    hits = env.scene[sensor_cfg.name].data.ray_hits_w
    distances = (positions[:, :, None, :2] - hits[:, None, :, :2]).square().sum(dim=-1)
    valid = torch.isfinite(hits).all(dim=-1)
    nearest = distances.masked_fill(~valid[:, None, :], torch.inf).argmin(dim=-1)
    height = hits[..., 2].gather(1, nearest)
    return torch.where(valid.any(dim=1, keepdim=True), height, env.scene.env_origins[:, 2:3])


def root_clearance_below_minimum(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    root_pos = env.scene[asset_cfg.name].data.root_pos_w
    ground_height = _ground_height_at(env, root_pos[:, None, :], sensor_cfg).squeeze(1)
    return root_pos[:, 2] - ground_height < minimum_height


def foot_clearance_reward(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    target_height: float,
    std: float,
    terrain_sensor_cfg: SceneEntityCfg | None = None,
    require_single_support: bool = False,
    command_name: str | None = None,
    command_threshold: float = 0.1,
    max_swing_time: float | None = None,
) -> torch.Tensor:
    """Reward non-contact feet for reaching a target clearance height.

    The reward is evaluated only for feet that are currently in swing. This prevents
    stance feet from contributing a clearance reward and avoids the previous
    velocity-gated formulation, which returned its maximum value when a foot was
    motionless at any height. If a command name is supplied, skip near-standing commands.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]

    foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    foot_height = foot_pos[..., 2]
    if terrain_sensor_cfg is not None:
        foot_height = foot_height - _ground_height_at(env, foot_pos, terrain_sensor_cfg)
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    is_swing = ~is_contact

    normalized_height_error = (foot_height - target_height) / std
    height_reward = torch.exp(-0.5 * torch.square(normalized_height_error))
    if max_swing_time is not None:
        # A foot held in the air indefinitely must not keep collecting clearance reward.
        air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
        is_swing = is_swing & (air_time <= max_swing_time)
    swing_reward = height_reward * is_swing.float()

    swing_count = is_swing.sum(dim=1)
    reward = swing_reward.sum(dim=1) / swing_count.clamp_min(1)
    if require_single_support:
        reward = reward * (is_contact.sum(dim=1) == 1)
    if command_name is not None:
        cmd_norm = torch.linalg.vector_norm(env.command_manager.get_command(command_name), dim=1)
        reward = reward * (cmd_norm > command_threshold)
    return reward


def feet_too_near(
    env: ManagerBasedRLEnv, threshold: float = 0.2, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
    return (threshold - distance).clamp(min=0)


def feet_contact_without_cmd(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_name: str = "base_velocity"
) -> torch.Tensor:
    """
    Reward for feet contact when the command is zero.
    """
    # asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    command_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
    reward = torch.sum(is_contact, dim=-1).float()
    return reward * (command_norm < 0.1)


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize variance in the amount of time each foot spends in the air/on the ground relative to each other"""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    # compute the reward
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )


"""
Feet Gait rewards.
"""


def prolonged_foot_support(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    max_duration: float,
    command_threshold: float = 0.03,
) -> torch.Tensor:
    """Penalize feet that never leave stance or never finish swing while commanded to move."""
    data = env.scene.sensors[sensor_cfg.name].data
    duration = torch.maximum(
        data.current_air_time[:, sensor_cfg.body_ids], data.current_contact_time[:, sensor_cfg.body_ids]
    )
    moving = env.command_manager.get_command(command_name).norm(dim=1) > command_threshold
    return (duration - max_duration).clamp(0.0, max_duration).sum(dim=1) * moving


def feet_gait(
    env: ManagerBasedRLEnv,
    period: float,
    offset: list[float],
    sensor_cfg: SceneEntityCfg,
    threshold: float = 0.5,
    command_name=None,
    penalize_mismatch: bool = False,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0

    global_phase = ((env.episode_length_buf * env.step_dt) % period / period).unsqueeze(1)
    phases = []
    for offset_ in offset:
        phase = (global_phase + offset_) % 1.0
        phases.append(phase)
    leg_phase = torch.cat(phases, dim=-1)

    reward = torch.zeros(env.num_envs, dtype=torch.float, device=env.device)
    for i in range(len(sensor_cfg.body_ids)):
        is_stance = leg_phase[:, i] < threshold
        reward += ~(is_stance ^ is_contact[:, i])

    if penalize_mismatch:
        # +2 for both feet matching; 0 for one; -2 for neither.
        reward = 2.0 * reward - len(sensor_cfg.body_ids)

    if command_name is not None:
        cmd_norm = torch.norm(env.command_manager.get_command(command_name), dim=1)
        reward *= cmd_norm > command_threshold
    return reward


"""
Other rewards.
"""


def joint_mirror(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    if not hasattr(env, "joint_mirror_joints_cache") or env.joint_mirror_joints_cache is None:
        # Cache joint positions for all pairs
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair] for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    # Iterate over all joint pairs
    for joint_pair in env.joint_mirror_joints_cache:
        # Calculate the difference for each pair and add to the total reward
        reward += torch.sum(
            torch.square(asset.data.joint_pos[:, joint_pair[0][0]] - asset.data.joint_pos[:, joint_pair[1][0]]),
            dim=-1,
        )
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    return reward
