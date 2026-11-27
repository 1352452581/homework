"""Foot rewards with sustained load transfer and swing qualification."""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply

from .commands.velocity_command import planar_velocity_in_yaw_frame
from .rewards import _ground_height_at


# Sphere centers and radius from the G1 29-DOF rev 1.0 foot collision model.
G1_SOLE_CONTACT_POINTS = (
    (-0.05, 0.025, -0.03),
    (-0.05, -0.025, -0.03),
    (0.12, 0.03, -0.03),
    (0.12, -0.03, -0.03),
)
G1_SOLE_CONTACT_RADIUS = 0.005


def foot_sole_clearances(
    env,
    asset_cfg: SceneEntityCfg,
    terrain_sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Ground clearance of the four collision spheres, ordered heel then toe.

    Rotate sphere centers in the link frame, then subtract their radius along
    world Z. Sample terrain separately beneath every center to accommodate slopes.
    These are geometric clearances, not measurements of individual contact loads.
    """
    data = env.scene[asset_cfg.name].data
    positions = data.body_link_pos_w[:, asset_cfg.body_ids]
    quats = data.body_link_quat_w[:, asset_cfg.body_ids]
    offsets = positions.new_tensor(G1_SOLE_CONTACT_POINTS).expand(*positions.shape[:2], 4, 3)
    rotations = quats.unsqueeze(-2).expand(*quats.shape[:2], 4, 4)
    centers = positions.unsqueeze(-2) + quat_apply(rotations, offsets)
    ground = _ground_height_at(env, centers.flatten(1, 2), terrain_sensor_cfg).view(centers.shape[:-1])
    return centers[..., 2] - G1_SOLE_CONTACT_RADIUS - ground


def loaded_foot_edge_penalty(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    terrain_sensor_cfg: SceneEntityCfg,
    load_force: float = 30.0,
    clearance_tolerance: float = 0.015,
    clearance_scale: float = 0.05,
) -> torch.Tensor:
    """Penalize an elevated heel/toe/side edge only while a foot bears load.

    Allow small terrain/contact errors, then ramp to a bounded cost per foot.
    Airborne swing feet contribute zero, regardless of their orientation.
    """
    clearances = foot_sole_clearances(env, asset_cfg, terrain_sensor_cfg)
    sensor = env.scene.sensors[sensor_cfg.name].data
    loaded = (sensor.current_contact_time[:, sensor_cfg.body_ids] > 0.0) & (
        sensor.net_forces_w[:, sensor_cfg.body_ids, 2] >= load_force
    )
    edge_gap = (clearances.amax(dim=-1) - clearance_tolerance).clamp_min(0.0)
    return ((edge_gap / clearance_scale).clamp(max=1.0) * loaded).sum(dim=1)


class QualifiedFootReward(ManagerTermBase):
    """Keep per-foot clocks across brief taps; reset state through RewardManager.

    Each reward term owns identical state and updates it once per control step.
    A stance needs sustained vertical load, and a swing needs sustained clearance.
    Only a qualified transition resets the prolonged-phase clock. Clearance has
    a separate air-age budget that only a qualified landing can replenish.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.params["mode"] not in ("gait", "clearance", "prolonged_support"):
            raise ValueError("Unknown qualified foot reward mode")
        body_ids = cfg.params["sensor_cfg"].body_ids
        asset_ids = cfg.params["asset_cfg"].body_ids
        if len(body_ids) != 2 or len(asset_ids) != 2:
            raise ValueError("QualifiedFootReward requires two feet in matching left/right order")
        shape = (env.num_envs, 2)
        self.stance = torch.ones(shape, dtype=torch.bool, device=env.device)
        self.armed = torch.zeros_like(self.stance)
        self.load_time = torch.zeros(shape, device=env.device)
        self.lift_time = torch.zeros_like(self.load_time)
        self.phase_time = torch.zeros_like(self.load_time)
        self.air_age = torch.zeros_like(self.load_time)
        self._last_step = None

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.stance[ids] = True
        self.armed[ids] = False
        for clock in (self.load_time, self.lift_time, self.phase_time, self.air_age):
            clock[ids] = 0.0

    def __call__(
        self,
        env,
        mode: str,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        terrain_sensor_cfg: SceneEntityCfg,
        command_name: str = "base_velocity",
        command_threshold: float = 0.03,
        load_force: float = 30.0,
        min_stance_time: float = 0.08,
        min_swing_time: float = 0.10,
        min_clearance: float = 0.04,
        max_swing_time: float = 0.45,
        max_duration: float = 0.6,
        period: float = 0.8,
        offset: tuple[float, float] = (0.0, 0.5),
        threshold: float = 0.55,
        target_height: float = 0.1,
        std: float = 0.05,
        stand_max_foot_speed: float = 0.05,
        stand_max_foot_ang_speed: float = 0.3,
        stand_sole_tolerance: float = 0.015,
    ) -> torch.Tensor:
        sensor = env.scene.sensors[sensor_cfg.name].data
        asset = env.scene[asset_cfg.name]
        positions = asset.data.body_pos_w[:, asset_cfg.body_ids]
        height = positions[..., 2] - _ground_height_at(env, positions, terrain_sensor_cfg)
        # Any physical touch suppresses clearance reward, but only sustained load
        # replenishes its budget. A lightly touching foot cannot count as swing.
        touching = sensor.current_contact_time[:, sensor_cfg.body_ids] > 0.0
        loaded = touching & (sensor.net_forces_w[:, sensor_cfg.body_ids, 2] >= load_force)
        lifted = ~touching & (height >= min_clearance)
        if self._last_step != env.common_step_counter:
            dt = env.step_dt
            self.load_time = torch.where(loaded, self.load_time + dt, 0.0)
            self.lift_time = torch.where(lifted, self.lift_time + dt, 0.0)
            stable_load = self.load_time >= min_stance_time - 1e-6
            stable_lift = self.lift_time >= min_swing_time - 1e-6
            transition = (self.stance & stable_lift) | (~self.stance & stable_load)
            self.phase_time = torch.where(transition, 0.0, self.phase_time + dt)
            self.stance = torch.where(transition, ~self.stance, self.stance)
            self.armed |= stable_load
            self.air_age = torch.where(stable_load, 0.0, self.air_age + dt)
            self._last_step = env.common_step_counter

        command = env.command_manager.get_command(command_name)
        moving = command.norm(dim=1) > command_threshold
        # Translation commands require actual translation. For pure turns, use
        # signed yaw progress instead. Wrong-direction motion earns no credit.
        target_sq = command[:, :2].square().sum(dim=1)
        xy_progress = (planar_velocity_in_yaw_frame(asset) * command[:, :2]).sum(dim=1)
        xy_progress = xy_progress / target_sq.clamp_min(command_threshold**2)
        yaw_progress = asset.data.root_ang_vel_b[:, 2] * command[:, 2]
        yaw_progress = yaw_progress / command[:, 2].square().clamp_min(command_threshold**2)
        progress = torch.where(target_sq > command_threshold**2, xy_progress, yaw_progress).clamp(0.0, 1.0)

        if mode == "prolonged_support":
            return (self.phase_time - max_duration).clamp(0.0, max_duration).sum(dim=1) * moving
        if mode == "gait":
            phase = env.episode_length_buf[:, None] * env.step_dt / period
            expected_stance = (phase + phase.new_tensor(offset)) % 1.0 < threshold
            score = 2.0 * (expected_stance == self.stance).float().sum(dim=1) - 2.0
            # Preserve negative mismatch feedback even when the robot is stuck.
            return torch.where(score > 0.0, score * progress, score) * moving

        eligible = lifted & ~self.stance & self.armed & (self.air_age <= max_swing_time + 1e-6)
        height_reward = torch.exp(-0.5 * ((height - target_height) / std).square())
        reward = (height_reward * eligible).sum(dim=1) / eligible.sum(dim=1).clamp_min(1)
        # The other foot must actually bear load, not merely retain a stance label.
        single_support = (self.stance & loaded).sum(dim=1) == 1
        moving_reward = reward * single_support * progress

        # In the command deadband, reward sustained, quiet double support.
        # Re-check current load and its uninterrupted timer rather than trusting
        # the hysteretic stance label, which briefly persists after liftoff.
        stable_support = self.stance & loaded & (self.load_time >= min_stance_time - 1e-6)
        foot_speed = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids].norm(dim=-1)
        foot_ang_speed = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids].norm(dim=-1)
        quiet = (foot_speed <= stand_max_foot_speed) & (foot_ang_speed <= stand_max_foot_ang_speed)
        sole_gap = foot_sole_clearances(env, asset_cfg, terrain_sensor_cfg).amax(dim=-1)
        flat_support = sole_gap <= stand_sole_tolerance
        standing_reward = (stable_support & quiet & flat_support).all(dim=1).float()
        return torch.where(moving, moving_reward, standing_reward)
