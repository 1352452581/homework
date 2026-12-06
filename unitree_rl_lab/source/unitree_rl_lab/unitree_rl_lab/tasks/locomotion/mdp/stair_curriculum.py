"""A-F stair curriculum inside the original mixed-terrain velocity task."""
from __future__ import annotations

import copy
import math
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from ..stair_training import STAGES, stage_geometry
from .commands.velocity_command import EpisodeVelocityCommand
from .curriculums import _completed_env_ids, terrain_levels_tracking


def stair_env_mask(env):
    """Dedicated legacy fixtures default to all stairs; mixed tasks list columns."""
    columns = getattr(getattr(env, "cfg", None), "stair_terrain_columns", None)
    if columns is None:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    types = env.scene.terrain.terrain_types
    return torch.isin(types, torch.as_tensor(columns, device=env.device, dtype=types.dtype))


def mixed_terrain_time_out(env, normal_duration_s: float = 20.0, stair_duration_s: float = 40.0):
    duration = torch.where(stair_env_mask(env), stair_duration_s, normal_duration_s)
    return env.episode_length_buf >= torch.round(duration / env.step_dt).long()


def reset_base_with_stair_spawn(env, env_ids, pose_range: dict, velocity_range: dict, asset_cfg=None):
    from isaaclab.envs.mdp.events import reset_root_state_uniform
    params = {"pose_range": pose_range, "velocity_range": velocity_range}
    if asset_cfg is not None:
        params["asset_cfg"] = asset_cfg
    ids = torch.arange(env.num_envs, device=env.device)[env_ids] if isinstance(env_ids, slice) else torch.as_tensor(env_ids, device=env.device)
    mask = stair_env_mask(env)[ids]
    if (~mask).any():
        reset_root_state_uniform(env, ids[~mask], **params)
    if mask.any():
        stair_ids = ids[mask]
        backward = torch.rand(len(stair_ids), device=env.device) < 0.5
        tolerance = getattr(env.cfg, "stair_spawn_yaw_tolerance", math.pi / 4)
        for group, center in ((~backward, 0.0), (backward, math.pi)):
            if group.any():
                stair_params = {**params, "pose_range": {
                    "x": (-.1, .1), "y": (-.1, .1),
                    "yaw": (center - tolerance, center + tolerance),
                }}
                reset_root_state_uniform(env, stair_ids[group], **stair_params)


def stair_velocity_in_heading_frame(quat_w, speed):
    """World +X stair traversal expressed in the robot's yaw frame (wxyz quaternion)."""
    w, x, y, z = quat_w.unbind(dim=-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    command = torch.zeros(quat_w.shape[0], 3, device=quat_w.device, dtype=quat_w.dtype)
    command[:, 0] = speed * torch.cos(yaw)
    command[:, 1] = -speed * torch.sin(yaw)
    return command


def stair_motion_protocol(env):
    cfg = getattr(env, "cfg", None)
    return {"speed": getattr(cfg, "stair_speed", 0.7),
            "spawn_yaw_tolerance": getattr(cfg, "stair_spawn_yaw_tolerance", math.pi / 4),
            "facing": "forward_or_backward_equal_probability",
            "translation": "world_positive_x"}


def course_geometry(env):
    cache = getattr(env, "_stair_geometry_table", None)
    if cache is None:
        seed = env.scene.terrain.cfg.terrain_generator.seed
        seed = 42 if seed is None else int(seed)
        columns = range(env.scene.terrain.terrain_origins.shape[1])
        rows = [[stage_geometry(level, col, seed) for col in columns] for level in range(len(STAGES))]
        cache = {key: torch.tensor([[row[col][key] for col in columns] for row in rows], device=env.device)
                 for key in ("height", "steps", "tread", "goal_x", "last_edge_x", "spawn_z", "goal_z")}
        cache["direction"] = torch.tensor([[0 if row[col]["direction"] == "up" else 1 for col in columns]
                                           for row in rows], device=env.device)
        env._stair_geometry_table = cache
    terrain = env.scene.terrain
    return {key: values[terrain.terrain_levels, terrain.terrain_types] for key, values in cache.items()}


class StairTrainingVelocityCommand(EpisodeVelocityCommand):
    """Keep normal commands; stairs traverse at fixed speed facing either way, then stop."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Retain the original 10s metric scale for normal 5/5/10s commands.
        # Curriculum means still divide by the actual observed step count.
        if getattr(getattr(env, "cfg", None), "stair_terrain_columns", None) is not None:
            self._metric_scale = round(10.0 / env.step_dt)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        mask = stair_env_mask(self._env)
        if not hasattr(self, "_stair_speed"):
            self._stair_speed = torch.zeros(self.num_envs, device=self.device)
        stair_ids = env_ids[mask[env_ids]]
        # Segment changes at 5/10/20s must not restart a stair traversal or undo STOP.
        first = self.command_counter[stair_ids] == 0
        first_ids = stair_ids[first]
        if len(first_ids):
            self._stair_speed[first_ids] = getattr(self._env.cfg, "stair_speed", 0.7)
            if hasattr(self._env, "_stair_stop_mask"):
                self._env._stair_stop_mask[first_ids] = False
        self.is_standing_env[stair_ids] = False
        self.is_heading_env[stair_ids] = False
        self.vel_command_b[stair_ids] = stair_velocity_in_heading_frame(
            self._env.scene["robot"].data.root_quat_w[stair_ids], self._stair_speed[stair_ids])

    def _update_command(self):
        super()._update_command()
        env = self._env
        mask = stair_env_mask(env)
        if hasattr(self, "_stair_speed"):
            self.vel_command_b[mask] = stair_velocity_in_heading_frame(
                env.scene["robot"].data.root_quat_w[mask], self._stair_speed[mask])
        if not hasattr(env, "_stair_stop_mask"):
            env._stair_stop_mask = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        g = course_geometry(env)
        root = env.scene["robot"].data.root_pos_w
        relative_x = root[:, 0] - env.scene.env_origins[:, 0]
        arrived = mask & (relative_x >= g["goal_x"] - 1.5) & ((root[:, 1] - env.scene.env_origins[:, 1]).abs() < 0.6)
        env._stair_stop_mask |= arrived
        self.vel_command_b[env._stair_stop_mask & mask] = 0.0


class StairTraversalSuccess(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.hold = torch.zeros(env.num_envs, device=env.device)
        self.platform_hold = torch.zeros_like(self.hold)
        self.platform_stance = torch.zeros(env.num_envs, 2, device=env.device)
        self.platform_qualified = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=env.device)
        self.air_gap = torch.zeros_like(self.hold)
        self.arrival_elapsed = torch.zeros_like(self.hold)
        self.arrived_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.traversed_seen = torch.zeros_like(self.arrived_seen)
        self.strict_seen = torch.zeros_like(self.arrived_seen)
        env._stair_episode_status = {"arrived": self.arrived_seen, "traversed": self.traversed_seen,
                                     "strict_stand": self.strict_seen}
        self.visited = torch.zeros(env.num_envs, 4, dtype=torch.bool, device=env.device)
        self._last_step = None
        self.value = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.hold[ids] = 0.0
        for name in ("platform_hold", "platform_stance", "air_gap", "arrival_elapsed"):
            getattr(self, name)[ids] = 0.0
        for name in ("platform_qualified", "arrived_seen", "traversed_seen", "strict_seen"):
            getattr(self, name)[ids] = False
        self.visited[ids] = False
        self.value[ids] = False
        if hasattr(self._env, "_stair_stop_mask"):
            self._env._stair_stop_mask[ids] = False

    def __call__(self, env, asset_cfg: SceneEntityCfg,
                 ground_sensors: tuple[str, str] = ("left_ground_contact", "right_ground_contact"),
                 hold_time: float = 0.5, load_force: float = 30.0,
                 success_mode: str = "strict_stand", platform_hold_time: float = 0.6,
                 min_platform_stance: float = 0.08, settle_time: float = 2.0):
        if self._last_step == env.common_step_counter:
            return self.value.clone()
        g = course_geometry(env)
        terrain = env.scene.terrain
        data = env.scene[asset_cfg.name].data
        root = data.root_pos_w
        feet = data.body_link_pos_w[:, asset_cfg.body_ids]
        centers = torch.cat([env.scene.sensors[n].data.contact_pos_w for n in ground_sensors], dim=1)[:, :, 0]
        forces = torch.cat([env.scene.sensors[n].data.force_matrix_w for n in ground_sensors], dim=1)[:, :, 0, 2]
        loaded = torch.isfinite(centers).all(dim=-1) & (forces >= load_force)
        z_delta = centers[..., 2] - terrain.env_origins[:, 2:3]
        sign = torch.where(g["direction"] == 0, 1.0, -1.0)
        riser = torch.round(torch.nan_to_num(z_delta) * sign[:, None] / g["height"][:, None]).long()
        for index in range(4):
            valid_height = (z_delta - sign[:, None] * (index + 1) * g["height"][:, None]).abs() < 0.02
            self.visited[:, index] |= ((riser == index + 1) & loaded & valid_height).any(dim=1)
        required = torch.arange(4, device=env.device)[None] < g["steps"][:, None]
        all_risers = (self.visited | ~required).all(dim=1)
        goal_world_z = terrain.env_origins[:, 2] + g["goal_z"] - g["spawn_z"]
        # Both actual ground contacts must lie on the destination platform.
        goal_contacts = loaded.all(dim=1) & ((centers[..., 2] - goal_world_z[:, None]).abs() < 0.02).all(dim=1)
        root_x = root[:, 0] - terrain.env_origins[:, 0] + 1.5
        feet_x = feet[..., 0] - terrain.env_origins[:, 0:1] + 1.5
        # Braking may move the body a little behind the point that issued STOP.
        # Accept that hysteresis only while both feet and the root stay safely
        # inside the actual landing, never back on the staircase.
        stop_requested = getattr(env, "_stair_stop_mask", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
        reached_goal = (root_x >= g["goal_x"]) | stop_requested
        on_platform = (root_x >= g["last_edge_x"] + 0.3) & (root_x <= g["last_edge_x"] + 1.7)
        feet_on_platform = ((feet_x > g["last_edge_x"][:, None] + 0.1)
                            & (feet_x < g["last_edge_x"][:, None] + 1.9)).all(dim=1)
        landed = reached_goal & on_platform & feet_on_platform
        quiet = (data.root_lin_vel_w[:, :2].norm(dim=1) < 0.15) & (data.root_ang_vel_b.norm(dim=1) < 0.4)
        upright = -data.projected_gravity_b[:, 2] > 0.94
        within_lane = (root[:, 1] - terrain.env_origins[:, 1]).abs() < 0.6
        body_height = root[:, 2] - goal_world_z
        standing_height = (body_height >= 0.6) & (body_height <= 1.0)
        stable = stair_env_mask(env) & all_risers & goal_contacts & landed & quiet & upright & within_lane & standing_height
        self.hold = torch.where(stable, self.hold + env.step_dt, 0.0)
        strict_stand = self.hold >= hold_time - 1e-6
        self.strict_seen |= strict_stand
        mask = stair_env_mask(env)
        self.arrived_seen |= mask & all_risers & landed
        self.arrival_elapsed = torch.where(self.arrived_seen, self.arrival_elapsed + env.step_dt, 0.0)
        # Traversal tolerates alternating foot support and angular jitter. It still
        # requires a real landing, low body speed, upright posture and both feet
        # independently bearing weight for >=80ms within one safe platform dwell.
        platform_contacts = loaded & ((centers[..., 2] - goal_world_z[:, None]).abs() < 0.02)
        self.air_gap = torch.where(platform_contacts.any(dim=1), 0.0, self.air_gap + env.step_dt)
        balanced = (mask & all_risers & landed & upright & within_lane & standing_height
                    & (data.root_lin_vel_w[:, :2].norm(dim=1) < 0.30) & (self.air_gap <= 0.06 + 1e-6))
        self.platform_hold = torch.where(balanced, self.platform_hold + env.step_dt, 0.0)
        self.platform_stance = torch.where(platform_contacts & balanced[:, None],
                                           self.platform_stance + env.step_dt, 0.0)
        self.platform_qualified &= balanced[:, None]
        self.platform_qualified |= self.platform_stance >= min_platform_stance - 1e-6
        traversed = ((self.platform_hold >= platform_hold_time - 1e-6)
                     & self.platform_qualified.all(dim=1))
        self.traversed_seen |= traversed
        if success_mode == "strict_stand":
            self.value = strict_stand
        elif success_mode == "traversal":
            self.value = traversed & (self.arrival_elapsed >= settle_time - 1e-5)
        else:
            raise ValueError("success_mode must be strict_stand or traversal")
        self._last_step = env.common_step_counter
        return self.value.clone()


def stair_out_of_course(env):
    root = env.scene["robot"].data.root_pos_w
    relative = root[:, :2] - env.scene.env_origins[:, :2]
    return stair_env_mask(env) & ((relative[:, 0] < -1.2) | (relative[:, 0] > 8.2) | (relative[:, 1].abs() > 2.5))


def stair_success_bonus(env):
    # Fixed accumulated bonus on the success step; RewardManager multiplies dt.
    success = env.termination_manager.get_term("stair_success") & ~env.termination_manager.terminated
    return success.float() / env.step_dt


def _fresh_stats():
    return {key: [0.0, 0.0] for key in ("episodes", "successes", "failures", "xy_error", "yaw_error", "arrivals", "traversals", "strict_stands")}


def get_stair_course_state(env):
    if not hasattr(env, "_stair_course_state"):
        env._stair_course_state = {"version": 1, "evaluation_protocol": 2, "motion_protocol": stair_motion_protocol(env), "level": 0, "stable_batches": 0, "bad_batches": 0,
                                   "stats": _fresh_stats(), "last_success_rate": [0., 0.],
                                   "last_failure_rate": [0., 0.], "last_xy_error": [0., 0.],
                                   "last_yaw_error": [0., 0.], "last_arrival_rate": [0., 0.],
                                   "last_traversal_rate": [0., 0.], "last_strict_stand_rate": [0., 0.], "last_batch_available": [False, False], "last_evaluated_level": -1}
    return copy.deepcopy(env._stair_course_state)


def set_stair_course_state(env, saved):
    if saved.get("version") != 1 or not 0 <= saved.get("level", -1) < len(STAGES):
        raise ValueError("Unsupported stair course checkpoint state")
    state = copy.deepcopy(saved)
    protocol = stair_motion_protocol(env)
    if state.get("motion_protocol") != protocol or state.get("evaluation_protocol") != 2:
        # Keep the mastered geometry stage, but never promote on old slow/forward-only batches.
        state.update(evaluation_protocol=2, motion_protocol=protocol, stable_batches=0, bad_batches=0, stats=_fresh_stats(),
                     last_success_rate=[0., 0.], last_failure_rate=[0., 0.], last_xy_error=[0., 0.],
                     last_yaw_error=[0., 0.], last_arrival_rate=[0., 0.], last_traversal_rate=[0., 0.],
                     last_strict_stand_rate=[0., 0.], last_batch_available=[False, False], last_evaluated_level=-1)
    env._stair_course_state = state
    level = state["level"]
    terrain = env.scene.terrain
    terrain.terrain_levels[stair_env_mask(env)] = level
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]


def stair_course_log(env):
    state = get_stair_course_state(env)
    stage = STAGES[state["level"]]
    log = {"speed": stair_motion_protocol(env)["speed"],
           "spawn_yaw_tolerance_degrees": math.degrees(stair_motion_protocol(env)["spawn_yaw_tolerance"]),
           "level": state["level"], "max_level": len(STAGES)-1,
           "phase_index": ord(stage.phase)-ord("A"), "steps": stage.steps,
           "height_min": stage.height_min, "height_max": stage.height_max, "tread_depth": stage.tread,
           "stable_batches": state["stable_batches"], "bad_batches": state["bad_batches"],
           "last_evaluated_level": state.get("last_evaluated_level", -1)}
    for i, name in enumerate(("up", "down")):
        log[f"{name}/episodes_in_batch"] = state["stats"]["episodes"][i]
        available = state["last_batch_available"][i] and state.get("last_evaluated_level", -1) == state["level"]
        log[f"{name}/batch_available"] = int(available)
        for key in ("success_rate", "failure_rate", "xy_error", "yaw_error", "arrival_rate", "traversal_rate", "strict_stand_rate"):
            log[f"{name}/{key}"] = state[f"last_{key}"][i] if available else 0.0
    # Actual seeded geometry, not only the sampling range.
    seed = env.scene.terrain.cfg.terrain_generator.seed
    seed = 42 if seed is None else int(seed)
    log["final_stage_mastered"] = int(state["level"] == len(STAGES)-1 and state["stable_batches"] >= 3)
    for col in getattr(getattr(env, "cfg", None), "stair_terrain_columns", range(env.scene.terrain.terrain_origins.shape[1])):
        log[f"column{col}/actual_riser_height"] = stage_geometry(state["level"], col, seed)["height"]
    return log


def stair_levels_progression(env, env_ids, min_episodes_per_direction: int = 256,
                             required_success_rate: float = 0.8, max_failure_rate: float = 0.1,
                             max_xy_error: float = 0.2, max_yaw_error: float = 0.50,
                             required_batches: int = 3, tracking_error_ratio: float = 0.9,
                             yaw_error_floor: float = 0.50, yaw_demotion_floor: float = 0.60):
    """Stage mastery requires actual traversal success, separately for up/down."""
    state = get_stair_course_state(env)
    ids = _completed_env_ids(env, env_ids)
    stair_mask = stair_env_mask(env)
    terrain = env.scene.terrain
    normal_ids = ids[~stair_mask[ids]]
    if normal_ids.numel():
        terrain_levels_tracking(env, normal_ids, tracking_error_ratio, yaw_error_floor, yaw_demotion_floor)
    ids = ids[stair_mask[ids] & (terrain.terrain_levels[ids] == state["level"])]
    if len(ids):
        command = env.command_manager.get_term("base_velocity")
        xy = command.mean_tracking_error("error_vel_xy", ids)
        yaw = command.mean_tracking_error("error_vel_yaw", ids)
        failed = env.termination_manager.terminated[ids]
        success = env.termination_manager.get_term("stair_success")[ids] & ~failed
        status = getattr(env, "_stair_episode_status", {})
        arrivals = status.get("arrived", env.termination_manager.get_term("stair_success"))[ids]
        traversals = status.get("traversed", env.termination_manager.get_term("stair_success"))[ids]
        strict_stands = status.get("strict_stand", env.termination_manager.get_term("stair_success"))[ids]
        directions = course_geometry(env)["direction"][ids]
        for direction in (0, 1):
            mask = directions == direction
            for key, value in (("episodes", mask.sum()), ("successes", success[mask].sum()),
                               ("failures", failed[mask].sum()), ("arrivals", arrivals[mask].sum()),
                               ("traversals", traversals[mask].sum()), ("strict_stands", strict_stands[mask].sum()),
                               ("xy_error", xy[mask].sum()),
                               ("yaw_error", yaw[mask].sum())):
                state["stats"][key][direction] += float(value.item())
    stage = STAGES[state["level"]]
    required = [0, 1] if stage.direction == "both" else [0 if stage.direction == "up" else 1]
    if all(state["stats"]["episodes"][i] >= min_episodes_per_direction for i in required):
        state["last_evaluated_level"] = state["level"]
        for i in required:
            n = state["stats"]["episodes"][i]
            for metric, field in (("success_rate", "successes"), ("failure_rate", "failures"),
                                  ("xy_error", "xy_error"), ("yaw_error", "yaw_error"),
                                  ("arrival_rate", "arrivals"), ("traversal_rate", "traversals"),
                                  ("strict_stand_rate", "strict_stands")):
                state[f"last_{metric}"][i] = state["stats"][field][i] / n
            state["last_batch_available"][i] = True
        good = all(state["last_success_rate"][i] >= required_success_rate
                   and state["last_failure_rate"][i] <= max_failure_rate
                   and state["last_xy_error"][i] <= max_xy_error
                   and state["last_yaw_error"][i] <= max_yaw_error for i in required)
        bad = any(state["last_success_rate"][i] < .4 or state["last_failure_rate"][i] > .3 for i in required)
        state["stable_batches"] = min(required_batches, state["stable_batches"] + 1) if good else 0
        state["bad_batches"] = min(2, state["bad_batches"] + 1) if bad else 0
        state["stats"] = _fresh_stats()
        if state["stable_batches"] >= required_batches and state["level"] < len(STAGES)-1:
            state["level"] += 1
            state["stable_batches"] = state["bad_batches"] = 0
        elif state["bad_batches"] >= 2 and state["level"] > 0:
            state["level"] -= 1
            state["stable_batches"] = state["bad_batches"] = 0
    env._stair_course_state = state
    # Never teleport running episodes when the global stage changes. They reset
    # normally; their old-stage results are excluded from new-stage statistics.
    reset_ids = _completed_env_ids(env, env_ids)
    reset_ids = reset_ids[stair_mask[reset_ids]]
    terrain.terrain_levels[reset_ids] = state["level"]
    terrain.env_origins[reset_ids] = terrain.terrain_origins[
        terrain.terrain_levels[reset_ids], terrain.terrain_types[reset_ids]]
    return stair_course_log(env)
