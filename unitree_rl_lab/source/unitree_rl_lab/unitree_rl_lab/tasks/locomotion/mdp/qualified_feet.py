"""Foot rewards with sustained load transfer and swing qualification."""
from __future__ import annotations

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply

from .commands.velocity_command import is_standing_command, planar_velocity_in_yaw_frame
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


def feet_flight_penalty(
    env,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Fraction of physics samples with neither foot in ground contact.

    The contact history must cover every physics step in one control interval.
    This detects short hops that land before the policy's next reward evaluation,
    independently of clearance, qualified stance clocks, and command direction.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    expected_samples = env.cfg.decimation
    if sensor.cfg.history_length < expected_samples:
        raise ValueError("Flight penalty requires contact history_length >= control decimation")
    forces = sensor.data.net_forces_w_history[:, :expected_samples, sensor_cfg.body_ids, :]
    contact = forces.norm(dim=-1) > force_threshold
    return (~contact.any(dim=-1)).float().mean(dim=1)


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
    a separate air-age budget that only sustained flat loading can replenish.
    The G1 config uses observed contact alternation; clock-based gait matching
    remains available for other callers through gait_mode="phase".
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
        self.flat_load_time = torch.zeros_like(self.load_time)
        self.lift_time = torch.zeros_like(self.load_time)
        self.phase_time = torch.zeros_like(self.load_time)
        self.air_age = torch.zeros_like(self.load_time)
        self.last_swing_foot = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self.alternating_swing = torch.zeros_like(self.stance)
        self._last_step = None
        self._diagnostics = {}
        self._diagnostic_steps = {}

    def _record_diagnostic(self, name, numerator, denominator):
        """Accumulate per-environment ratios, logging completed episodes at reset."""
        if self._diagnostic_steps.get(name) == self._env.common_step_counter:
            return
        if name not in self._diagnostics:
            self._diagnostics[name] = (torch.zeros_like(numerator, dtype=torch.float),
                                       torch.zeros_like(denominator, dtype=torch.float))
        total, count = self._diagnostics[name]
        total += numerator.detach()
        count += denominator.detach()
        self._diagnostic_steps[name] = self._env.common_step_counter

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # Reward computation precedes environment resets. Publish here because
        # ManagerBasedRLEnv replaces extras["log"] before resetting reward terms.
        for name, (total, count) in self._diagnostics.items():
            if hasattr(self._env, "extras"):
                self._env.extras.setdefault("log", {})[name] = (
                    total[ids].sum() / count[ids].sum().clamp_min(1)
                ).detach()
            total[ids] = 0.0
            count[ids] = 0.0
        self.stance[ids] = True
        self.armed[ids] = False
        self.last_swing_foot[ids] = -1
        self.alternating_swing[ids] = False
        for clock in (self.load_time, self.flat_load_time, self.lift_time, self.phase_time, self.air_age):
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
        gait_mode: str = "phase",
        target_height: float = 0.15,
        std: float = 0.05,
        stand_max_foot_speed: float = 0.05,
        stand_max_foot_ang_speed: float = 0.3,
        stand_sole_tolerance: float = 0.015,
        stand_progress_weight: float = 0.0,
    ) -> torch.Tensor:
        sensor = env.scene.sensors[sensor_cfg.name].data
        asset = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        moving = ~is_standing_command(command, command_threshold)
        sole_clearances = foot_sole_clearances(env, asset_cfg, terrain_sensor_cfg)
        # Use the lowest collision-sphere surface, not the ankle link origin.
        # This also prevents a raised ankle with a hanging toe earning full credit.
        height = sole_clearances.amin(dim=-1)
        # Any physical touch suppresses clearance reward, but only sustained load
        # replenishes its budget. A lightly touching foot cannot count as swing.
        touching = sensor.current_contact_time[:, sensor_cfg.body_ids] > 0.0
        loaded = touching & (sensor.net_forces_w[:, sensor_cfg.body_ids, 2] >= load_force)
        lifted = ~touching & (height >= min_clearance)
        sole_gap = sole_clearances.amax(dim=-1)
        flat_loaded = loaded & (sole_gap <= stand_sole_tolerance)
        if self._last_step != env.common_step_counter:
            dt = env.step_dt
            self.load_time = torch.where(loaded, self.load_time + dt, 0.0)
            self.flat_load_time = torch.where(flat_loaded, self.flat_load_time + dt, 0.0)
            self.lift_time = torch.where(lifted, self.lift_time + dt, 0.0)
            stable_load = self.load_time >= min_stance_time - 1e-6
            stable_lift = self.lift_time >= min_swing_time - 1e-6
            stable_flat_load = self.flat_load_time >= min_stance_time - 1e-6
            new_swing = self.stance & stable_lift
            transition = new_swing | (~self.stance & stable_load)
            self.phase_time = torch.where(transition, 0.0, self.phase_time + dt)
            self.stance = torch.where(transition, ~self.stance, self.stance)
            # A toe-only landing still counts as physical contact, but cannot
            # replenish clearance credit. Flat loading must be uninterrupted.
            self.armed |= stable_flat_load
            self.air_age = torch.where(stable_flat_load, 0.0, self.air_age + dt)

            # Track actual left/right swing onsets instead of an unobserved clock.
            # A repeated same-foot swing earns no alternating gait credit.
            one_new_swing = new_swing.sum(dim=1) == 1
            foot = new_swing.long().argmax(dim=1)
            alternating = (self.last_swing_foot < 0) | (foot != self.last_swing_foot)
            valid = one_new_swing & alternating
            self.alternating_swing = torch.where(new_swing, valid[:, None], self.alternating_swing)
            self.alternating_swing &= ~stable_load
            self.last_swing_foot = torch.where(one_new_swing, foot, self.last_swing_foot)
            stopped = ~moving & stable_flat_load.all(dim=1)
            self.last_swing_foot[stopped] = -1
            self.alternating_swing[stopped] = False
            self._last_step = env.common_step_counter

        stable_flat_load = self.flat_load_time >= min_stance_time - 1e-6
        # Translation commands require actual translation. For pure turns, use
        # signed yaw progress instead. Wrong-direction motion earns no credit.
        target_sq = command[:, :2].square().sum(dim=1)
        xy_progress = (planar_velocity_in_yaw_frame(asset) * command[:, :2]).sum(dim=1)
        xy_progress = xy_progress / target_sq.clamp_min(command_threshold**2)
        yaw_progress = asset.data.root_ang_vel_b[:, 2] * command[:, 2]
        yaw_progress = yaw_progress / command[:, 2].square().clamp_min(command_threshold**2)
        progress = torch.where(target_sq >= command_threshold**2, xy_progress, yaw_progress).clamp(0.0, 1.0)

        if mode == "prolonged_support":
            return (self.phase_time - max_duration).clamp(0.0, max_duration).sum(dim=1) * moving
        if mode == "gait":
            if gait_mode == "alternating":
                single_support = self.stance.sum(dim=1) == 1
                flat_support = (self.stance & stable_flat_load & loaded).sum(dim=1) == 1
                swing = ~self.stance & lifted
                timely = self.armed & (self.air_age <= max_swing_time + 1e-6)
                good = (swing & self.alternating_swing & timely).any(dim=1) & single_support & flat_support
                repeated = (swing & ~self.alternating_swing).any(dim=1) & single_support
                flight = ~touching.any(dim=1)
                score = 2.0 * good.float() - 2.0 * (repeated | flight).float()
                self._record_diagnostic(
                    "Gait/alternating_support_fraction", (good & moving).float(),
                    (single_support & moving).float(),
                )
            elif gait_mode == "phase":
                phase = env.episode_length_buf[:, None] * env.step_dt / period
                expected_stance = (phase + phase.new_tensor(offset)) % 1.0 < threshold
                score = 2.0 * (expected_stance == self.stance).float().sum(dim=1) - 2.0
            else:
                raise ValueError(f"Unknown gait_mode: {gait_mode}")
            # Preserve negative feedback even when the robot is stuck.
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
        stable_support = self.stance & loaded & stable_flat_load
        foot_speed = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids].norm(dim=-1)
        foot_ang_speed = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids].norm(dim=-1)
        quiet = (foot_speed <= stand_max_foot_speed) & (foot_ang_speed <= stand_max_foot_ang_speed)
        flat_support = sole_gap <= stand_sole_tolerance
        standing_success = (stable_support & quiet & flat_support).all(dim=1).float()
        # Preserve the strict success bonus, while offering credit during landing
        # and deceleration. Each foot earns its own bounded, continuous score.
        contact_age = sensor.current_contact_time[:, sensor_cfg.body_ids]
        support = (sensor.net_forces_w[:, sensor_cfg.body_ids, 2] / load_force).clamp(0.0, 1.0)
        support = support * (contact_age / min_stance_time).clamp(0.0, 1.0)
        stillness = torch.exp(
            -(foot_speed / stand_max_foot_speed).square()
            -(foot_ang_speed / stand_max_foot_ang_speed).square()
        )
        flatness = torch.exp(-(sole_gap.clamp_min(0.0) / stand_sole_tolerance).square())
        progressive = (support * stillness * flatness).mean(dim=1)
        # Keep a fully quiet, qualified stance at 1 and all feedback in [0, 1].
        progressive = torch.maximum(progressive, standing_success)
        standing_reward = (1.0 - stand_progress_weight) * standing_success + stand_progress_weight * progressive
        self._record_diagnostic("Gait/flat_loaded_fraction", flat_loaded.sum(dim=1), loaded.sum(dim=1))
        self._record_diagnostic(
            "Gait/mean_loaded_edge_gap", (sole_gap.clamp_min(0.0) * loaded).sum(dim=1), loaded.sum(dim=1),
        )
        self._record_diagnostic(
            "Gait/standing_success_fraction", standing_success * ~moving, (~moving).float(),
        )
        self._record_diagnostic(
            "Gait/standing_progress", progressive * ~moving, (~moving).float(),
        )
        return torch.where(moving, moving_reward, standing_reward)
