from __future__ import annotations

from dataclasses import MISSING

import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat


def is_standing_command(command: torch.Tensor, threshold: float) -> torch.Tensor:
    """Stop only when both planar speed and absolute yaw rate are strictly below threshold."""
    return (command[:, :2].norm(dim=1) < threshold) & (command[:, 2].abs() < threshold)


def planar_velocity_in_yaw_frame(asset, env_ids=slice(None)) -> torch.Tensor:
    """Return ground-plane base velocity expressed in the robot heading frame."""
    rotation = yaw_quat(asset.data.root_quat_w[env_ids])
    return quat_apply_inverse(rotation, asset.data.root_lin_vel_w[env_ids])[:, :2]


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING


class EpisodeVelocityCommand(UniformVelocityCommand):
    """Sample commands at fixed step boundaries within each episode."""

    def __init__(self, cfg: EpisodeVelocityCommandCfg, env):
        super().__init__(cfg, env)
        if not cfg.segment_durations_s or any(duration <= 0 for duration in cfg.segment_durations_s):
            raise ValueError("Velocity command segments must have positive durations.")
        duration_steps = [round(duration / env.step_dt) for duration in cfg.segment_durations_s]
        if any(
            steps < 1 or abs(duration - steps * env.step_dt) > 1e-6
            for duration, steps in zip(cfg.segment_durations_s, duration_steps)
        ) or sum(duration_steps) != env.max_episode_length:
            raise ValueError("Velocity command segments must align with the control step and fill one episode.")
        self._boundaries = torch.tensor(duration_steps, device=self.device).cumsum(0)
        self._metric_scale = max(duration_steps)
        self._sample_count = torch.zeros(self.num_envs, device=self.device)
        # Columns are planar translation and yaw. Track active commands separately from standing.
        self.active_steps = torch.zeros(self.num_envs, 2, device=self.device)
        self.active_target_sum = torch.zeros_like(self.active_steps)
        self.active_error_sum = torch.zeros_like(self.active_steps)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._sample_count[env_ids] = 0
        self.active_steps[env_ids] = 0
        self.active_target_sum[env_ids] = 0
        self.active_error_sum[env_ids] = 0
        extras = super().reset(env_ids)
        self._update_command()
        return extras

    def _resample(self, env_ids):
        # CommandTerm.reset may pass a slice. Count the reset command as the first segment.
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(env_ids):
            self._resample_command(env_ids)
            self.command_counter[env_ids] += 1

    def compute(self, dt: float):
        episode_steps = self._env.episode_length_buf
        self._update_metrics()
        # The manager has already reset any finished environments. No command is sent at t=20.
        segment = (self.command_counter - 1).clamp(min=0, max=len(self._boundaries) - 1)
        end_step = self._boundaries[segment]
        switch = (episode_steps == end_step) & (segment < len(self._boundaries) - 1)
        self._resample(switch.nonzero(as_tuple=True)[0])
        segment = (self.command_counter - 1).clamp(min=0, max=len(self._boundaries) - 1)
        self.time_left[:] = (self._boundaries[segment] - episode_steps).clamp_min(0) * dt
        self._update_command()

    def _update_command(self):
        super()._update_command()
        if self.cfg.standing_threshold is not None:
            # Feed the same exact-zero target to the actor, rewards, and metrics.
            stopped = is_standing_command(self.vel_command_b, self.cfg.standing_threshold)
            self.vel_command_b[stopped] = 0.0

    def record_episode_end(self, env_ids):
        """Record the final step before the curriculum reads and resets the metrics."""
        self._update_metrics(env_ids)

    def _update_metrics(self, env_ids=slice(None)):
        # Record each step at most once and skip environments that just reset.
        sampled = self._sample_count[env_ids] < self._env.episode_length_buf[env_ids]
        self._sample_count[env_ids] += sampled
        current_command = self.command[env_ids]
        target_xy = current_command[:, :2].norm(dim=1)
        target_yaw = current_command[:, 2].abs()
        if self.cfg.track_xy_in_yaw_frame:
            actual_xy = planar_velocity_in_yaw_frame(self.robot, env_ids)
        else:
            actual_xy = self.robot.data.root_lin_vel_b[env_ids, :2]
        error_xy = (current_command[:, :2] - actual_xy).norm(dim=1)
        error_yaw = (current_command[:, 2] - self.robot.data.root_ang_vel_b[env_ids, 2]).abs()
        self.metrics["error_vel_xy"][env_ids] += torch.where(sampled, error_xy, 0.0) / self._metric_scale
        self.metrics["error_vel_yaw"][env_ids] += torch.where(sampled, error_yaw, 0.0) / self._metric_scale
        threshold = self.cfg.standing_threshold if self.cfg.standing_threshold is not None else 0.03
        active_xy = sampled & (target_xy >= threshold)
        active_yaw = sampled & (target_yaw >= threshold)
        active = torch.stack((active_xy, active_yaw), dim=1)
        targets = torch.stack((target_xy, target_yaw), dim=1)
        errors = torch.stack((error_xy, error_yaw), dim=1)
        self.active_steps[env_ids] += active
        self.active_target_sum[env_ids] += torch.where(active, targets, 0.0)
        self.active_error_sum[env_ids] += torch.where(active, errors, 0.0)

    def mean_tracking_error(self, metric_name, env_ids):
        self.record_episode_end(env_ids)
        return self.metrics[metric_name][env_ids] * self._metric_scale / self._sample_count[env_ids].clamp_min(1)


@configclass
class EpisodeVelocityCommandCfg(UniformLevelVelocityCommandCfg):
    class_type: type = EpisodeVelocityCommand
    track_xy_in_yaw_frame: bool = False
    # Opt in per robot; None preserves command handling for existing tasks.
    standing_threshold: float | None = None
    segment_durations_s: tuple[float, ...] = (5.0, 5.0, 10.0)
