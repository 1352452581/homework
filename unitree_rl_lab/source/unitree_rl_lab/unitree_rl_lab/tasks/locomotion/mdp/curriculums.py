from __future__ import annotations

from collections.abc import Sequence
from math import isclose, isfinite
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_CURRICULUM_STATE_ATTR = "_unitree_velocity_curriculum_state"
_MIN_EPISODES_PER_UPDATE = 1024
_FALL_RATE_THRESHOLD = 0.10
_TRACKING_REWARD_RATIO = 0.80
_VELOCITY_ERROR_RATIO = 0.35
# Per-axis world-frame velocity increments (m/s), including disabled level 0.
_PUSH_VELOCITY_LIMITS = (0.0, 0.15, 0.25, 0.35, 0.50)
_PUSH_STABLE_BATCHES = 3
_PUSH_FALL_RATE_THRESHOLD = 0.03
_COMMAND_AXES = {
    "lin": ("lin_vel_cmd_levels", ("lin_vel_x", "lin_vel_y")),
    "ang": ("ang_vel_cmd_levels", ("ang_vel_z",)),
}


def active_command_curriculum_axes(env: ManagerBasedRLEnv) -> tuple[str, ...]:
    manager = getattr(env, "curriculum_manager", None)
    terms = manager.active_terms if manager is not None else ()
    return tuple(axis for axis, (term, _) in _COMMAND_AXES.items() if term in terms)


def _as_env_ids(env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice) -> torch.Tensor:
    """Convert the manager's reset indices to a device-local tensor."""
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def _new_stats() -> dict[str, float]:
    return {
        "episodes": 0.0,
        "reward_sum": 0.0,
        "tracking_error_sum": 0.0,
        "fall_sum": 0.0,
        "last_reward": 0.0,
        "last_tracking_error": 0.0,
        "last_fall_rate": 0.0,
    }


def _get_state(env: ManagerBasedRLEnv) -> dict:
    """Create the in-memory state once and return it for all curriculum terms."""
    state = getattr(env, _CURRICULUM_STATE_ATTR, None)
    if state is None:
        command_term = env.command_manager.get_term("base_velocity")
        ranges = command_term.cfg.ranges
        state = {
            "lin_vel_x": [float(ranges.lin_vel_x[0]), float(ranges.lin_vel_x[1])],
            "lin_vel_y": [float(ranges.lin_vel_y[0]), float(ranges.lin_vel_y[1])],
            "ang_vel_z": [float(ranges.ang_vel_z[0]), float(ranges.ang_vel_z[1])],
            "lin_update_count": 0,
            "ang_update_count": 0,
            "lin_stats": _new_stats(),
            "ang_stats": _new_stats(),
        }
        setattr(env, _CURRICULUM_STATE_ATTR, state)
    return state


def get_lin_vel_curriculum_update_count(env: ManagerBasedRLEnv) -> int:
    """Return the number of successful linear command range expansions."""
    return int(_get_state(env)["lin_update_count"])


def get_command_curriculum_state(env: ManagerBasedRLEnv) -> dict:
    """Take a checkpoint-safe snapshot of the enabled command curricula."""
    state = _get_state(env)
    cfg = env.command_manager.get_term("base_velocity").cfg
    saved = {"limit_ranges": {}, "track_xy_in_yaw_frame": getattr(cfg, "track_xy_in_yaw_frame", False)}
    for axis in active_command_curriculum_axes(env):
        _, names = _COMMAND_AXES[axis]
        for name in names:
            saved[name] = list(getattr(cfg.ranges, name))
            saved["limit_ranges"][name] = list(getattr(cfg.limit_ranges, name))
        saved[f"{axis}_update_count"] = int(state[f"{axis}_update_count"])
        saved[f"{axis}_stats"] = dict(state[f"{axis}_stats"])
    return saved


def set_command_curriculum_state(env: ManagerBasedRLEnv, saved_state: dict) -> None:
    """Restore enabled axes within the current configuration's limits."""
    state = _get_state(env)
    command_term = env.command_manager.get_term("base_velocity")
    for axis in active_command_curriculum_axes(env):
        _, names = _COMMAND_AXES[axis]
        range_changed = False
        for name in names:
            if name not in saved_state:
                continue
            lower, upper = getattr(command_term.cfg.limit_ranges, name)
            original = [float(value) for value in saved_state[name]]
            values = sorted(max(lower, min(upper, value)) for value in original)
            range_changed |= any(not isclose(a, b, rel_tol=0.0, abs_tol=1e-7) for a, b in zip(original, values))
            _apply_range_to_cfg(command_term, state, name, *values)

        count_name = f"{axis}_update_count"
        stats_name = f"{axis}_stats"
        state[count_name] = int(saved_state.get(count_name, state[count_name]))
        if isinstance(saved_state.get(stats_name), dict):
            state[stats_name].update({key: float(value) for key, value in saved_state[stats_name].items()})
        frame_changed = axis == "lin" and saved_state.get("track_xy_in_yaw_frame", False) != getattr(
            command_term.cfg, "track_xy_in_yaw_frame", False
        )
        if range_changed or frame_changed:
            # Keep the last reported batch, but discard pending samples from the old setup.
            for key in ("episodes", "reward_sum", "tracking_error_sum", "fall_sum"):
                state[stats_name][key] = 0.0


def _apply_range_to_cfg(command_term, state: dict, name: str, lower: float, upper: float) -> None:
    values = [float(lower), float(upper)]
    state[name] = values
    setattr(command_term.cfg.ranges, name, values)


def _curriculum_log(state: dict, axis: str) -> dict[str, float]:
    stats = state[f"{axis}_stats"]
    log = {
        "update_count": state[f"{axis}_update_count"],
        "mean_tracking_reward": stats["last_reward"],
        "mean_tracking_error": stats["last_tracking_error"],
        "fall_rate": stats["last_fall_rate"],
    }
    for name in _COMMAND_AXES[axis][1]:
        log[f"{name}_min"], log[f"{name}_max"] = state[name]
    return log


def command_curriculum_log(env: ManagerBasedRLEnv) -> dict[str, float]:
    """Use the same state for the iteration log and the checkpoint."""
    state = get_command_curriculum_state(env)
    return {
        f"Curriculum/{_COMMAND_AXES[axis][0]}/{name}": value
        for axis in active_command_curriculum_axes(env)
        for name, value in _curriculum_log(state, axis).items()
    }


def _completed_env_ids(env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice) -> torch.Tensor:
    ids = _as_env_ids(env, env_ids)
    if env.common_step_counter == 0:
        return ids[:0]
    # Explicit resets (including resume) must not count as completed episodes.
    finished = env.reset_buf[ids] & (env.episode_length_buf[ids] > 0)
    return ids[finished]


def _update_axis(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | slice,
    *,
    axis: str,
    reward_term_name: str,
    metric_name: str,
    range_names: tuple[str, ...],
) -> dict[str, float]:
    state = _get_state(env)
    stats = state[f"{axis}_stats"]
    ids = _completed_env_ids(env, env_ids)
    if ids.numel() > 0:
        command_term = env.command_manager.get_term("base_velocity")
        reward_sum = env.reward_manager._episode_sums[reward_term_name][ids]
        episode_reward = reward_sum / env.max_episode_length_s

        if hasattr(command_term, "mean_tracking_error"):
            tracking_error = command_term.mean_tracking_error(metric_name, ids)
        else:
            command_count = command_term.command_counter[ids].to(dtype=torch.float32).clamp_min(1.0)
            tracking_error = command_term.metrics[metric_name][ids] / command_count
        fall_rate = env.termination_manager.terminated[ids].to(dtype=torch.float32)

        stats["episodes"] += float(ids.numel())
        stats["reward_sum"] += float(episode_reward.sum().item())
        stats["tracking_error_sum"] += float(tracking_error.sum().item())
        stats["fall_sum"] += float(fall_rate.sum().item())

    if stats["episodes"] >= _MIN_EPISODES_PER_UPDATE:
        episode_count = stats["episodes"]
        mean_reward = stats["reward_sum"] / episode_count
        mean_error = stats["tracking_error_sum"] / episode_count
        mean_fall_rate = stats["fall_sum"] / episode_count

        stats["last_reward"] = mean_reward
        stats["last_tracking_error"] = mean_error
        stats["last_fall_rate"] = mean_fall_rate

        ranges = env.command_manager.get_term("base_velocity").cfg.ranges
        # Match the XY vector norm (or yaw absolute error) used by the metrics.
        max_speed = sum(max(abs(v) for v in getattr(ranges, name)) ** 2 for name in range_names) ** 0.5
        error_threshold = _VELOCITY_ERROR_RATIO * max_speed
        error_ok = mean_error <= error_threshold or isclose(mean_error, error_threshold, abs_tol=1e-8)
        ready = error_ok and mean_fall_rate < _FALL_RATE_THRESHOLD
        # Linear tracking uses a command-dependent std, so its reward is logged only.
        if ready and axis == "ang":
            reward_weight = float(env.reward_manager.get_term_cfg(reward_term_name).weight)
            ready = mean_reward > reward_weight * _TRACKING_REWARD_RATIO

        if ready:
            command_term = env.command_manager.get_term("base_velocity")
            limits = command_term.cfg.limit_ranges
            changed = False
            for range_name in range_names:
                lower, upper = getattr(command_term.cfg.ranges, range_name)
                min_limit, max_limit = getattr(limits, range_name)
                new_lower, new_upper = max(min_limit, lower - 0.1), min(max_limit, upper + 0.1)
                _apply_range_to_cfg(command_term, state, range_name, new_lower, new_upper)
                changed |= new_lower < lower - 1e-7 or new_upper > upper + 1e-7
            if changed:
                state[f"{axis}_update_count"] += 1

        stats["episodes"] = 0.0
        stats["reward_sum"] = 0.0
        stats["tracking_error_sum"] = 0.0
        stats["fall_sum"] = 0.0

    return _curriculum_log(state, axis)


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> dict[str, float]:
    """Increase linear command ranges only after a stable batch of episodes."""
    return _update_axis(
        env,
        env_ids,
        axis="lin",
        reward_term_name=reward_term_name,
        metric_name="error_vel_xy",
        range_names=("lin_vel_x", "lin_vel_y"),
    )


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> dict[str, float]:
    """Increase angular command range only after a stable batch of episodes."""
    return _update_axis(
        env,
        env_ids,
        axis="ang",
        reward_term_name=reward_term_name,
        metric_name="error_vel_yaw",
        range_names=("ang_vel_z",),
    )


def _velocity_at_limits(env: ManagerBasedRLEnv) -> bool:
    cfg = env.command_manager.get_term("base_velocity").cfg
    return all(
        isclose(value, limit, rel_tol=0.0, abs_tol=1e-7)
        for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
        for value, limit in zip(getattr(cfg.ranges, axis), getattr(cfg.limit_ranges, axis))
    )


def get_push_curriculum_state(env: ManagerBasedRLEnv) -> dict:
    if not hasattr(env, "_push_curriculum_state"):
        set_push_curriculum_state(env, {})
    return dict(env._push_curriculum_state)


def set_push_curriculum_state(env: ManagerBasedRLEnv, saved: dict) -> None:
    state = dict(level=0, stable_batches=0, episodes=0, falls=0, fall_rate=0.0, full_since=None)
    level = int(saved.get("level", 0))
    if not 0 <= level < len(_PUSH_VELOCITY_LIMITS):
        raise ValueError(f"Invalid push curriculum level {level}")
    if level > 0 or _velocity_at_limits(env):
        for key in ("stable_batches", "episodes", "falls", "fall_rate"):
            if key in saved:
                state[key] = saved[key]
        state["level"] = level
        # Old level-1 checkpoints retain the same 0.15 m/s disturbance. Higher
        # levels now restore as well; never reuse a saved process-local step clock.
        state["full_since"] = env.common_step_counter
    if level == len(_PUSH_VELOCITY_LIMITS) - 1:
        state["stable_batches"] = 0
    env._push_curriculum_state = state


def get_push_velocity_limit(env: ManagerBasedRLEnv) -> float:
    """Return the per-axis velocity increment limit for the active push level."""
    return _PUSH_VELOCITY_LIMITS[get_push_curriculum_state(env)["level"]]


def push_curriculum_log(env: ManagerBasedRLEnv) -> dict:
    state = get_push_curriculum_state(env)
    return {
        **{key: state[key] for key in ("level", "stable_batches", "fall_rate")},
        "velocity_limit": _PUSH_VELOCITY_LIMITS[state["level"]],
        "max_level": len(_PUSH_VELOCITY_LIMITS) - 1,
        "episodes_in_batch": state["episodes"],
    }


def push_levels(env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice) -> dict:
    """Increase push strength after three stable batches; cap at the final level.

    Full command ranges are required to enable the initial disturbance. At each
    level, count only complete episodes started under that level's conditions.
    A failed batch clears the consecutive success count without downgrading.
    """
    state = get_push_curriculum_state(env)
    ids = _completed_env_ids(env, env_ids)
    if state["level"] == 0:
        if not _velocity_at_limits(env):
            state.update(full_since=None, episodes=0, falls=0, stable_batches=0, fall_rate=0.0)
            ids = ids[:0]
        else:
            if state["full_since"] is None:
                state["full_since"] = env.common_step_counter
    if state["full_since"] is not None:
        # Count only episodes started under the current speed and push conditions.
        elapsed = env.common_step_counter - state["full_since"]
        ids = ids[env.episode_length_buf[ids] <= elapsed]
    if ids.numel():
        state["episodes"] += ids.numel()
        state["falls"] += int(env.termination_manager.terminated[ids].sum().item())
    if state["episodes"] >= _MIN_EPISODES_PER_UPDATE:
        state["fall_rate"] = state["falls"] / state["episodes"]
        state.update(episodes=0, falls=0)
        if state["level"] < len(_PUSH_VELOCITY_LIMITS) - 1:
            state["stable_batches"] = (
                state["stable_batches"] + 1 if state["fall_rate"] <= _PUSH_FALL_RATE_THRESHOLD else 0
            )
            if state["stable_batches"] >= _PUSH_STABLE_BATCHES:
                state.update(level=state["level"] + 1, stable_batches=0, full_since=env.common_step_counter)
    env._push_curriculum_state = state
    return push_curriculum_log(env)



def _terrain_fall_history(env, window_size):
    state = getattr(env, "_unitree_terrain_fall_history", None)
    if state is None or state["window_size"] != window_size:
        # Resets run under inference_mode, but checkpointing runs outside it.
        with torch.inference_mode(False):
            state = {
                "version": 1, "window_size": window_size,
                "history": torch.zeros(env.num_envs, window_size, dtype=torch.bool, device=env.device),
                "position": torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
                "count": torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
                "levels": env.scene.terrain.terrain_levels.detach().clone(),
            }
        env._unitree_terrain_fall_history = state
    return state


def _sync_terrain_fall_levels(env, state, ids):
    levels = env.scene.terrain.terrain_levels[ids]
    changed = ids[state["levels"][ids] != levels]
    if changed.numel():
        state["history"][changed] = False
        state["position"][changed] = 0
        state["count"][changed] = 0
        state["levels"][changed] = env.scene.terrain.terrain_levels[changed]


def get_terrain_fall_history(env):
    """Small checkpoint snapshot of current-level fall windows, if enabled."""
    state = getattr(env, "_unitree_terrain_fall_history", None)
    if state is None:
        return None
    with torch.inference_mode(False):
        return {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
                for key, value in state.items()}


def set_terrain_fall_history(env, saved, window_size):
    """Restore matching windows; legacy/mismatched checkpoints start fresh."""
    if not isinstance(saved, dict) or saved.get("version") != 1 or saved.get("window_size") != window_size:
        return False
    try:
        with torch.inference_mode(False):
            history = torch.as_tensor(saved["history"], device=env.device, dtype=torch.bool).clone()
            arrays = {key: torch.as_tensor(saved[key], device=env.device, dtype=torch.long).clone()
                      for key in ("position", "count", "levels")}
        if history.shape != (env.num_envs, window_size) or any(v.shape != (env.num_envs,) for v in arrays.values()):
            return False
        if not ((arrays["position"] >= 0) & (arrays["position"] < window_size)).all().item():
            return False
        if not ((arrays["count"] >= 0) & (arrays["count"] <= window_size)).all().item():
            return False
        if (history.sum(dim=1) > arrays["count"]).any().item():
            return False
        if not torch.equal(arrays["levels"], env.scene.terrain.terrain_levels):
            return False
    except (KeyError, TypeError, ValueError, RuntimeError):
        return False
    env._unitree_terrain_fall_history = {
        "version": 1, "window_size": window_size, "history": history, **arrays,
    }
    return True


def terrain_levels_tracking(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | slice,
    tracking_error_ratio: float = 0.7,
    yaw_error_floor: float = 0.25,
    yaw_demotion_floor: float = 0.35,
    fall_demotion_rate: float = 0.0,
    fall_rate_window: int = 10,
) -> torch.Tensor:
    """Promote successful tracking; allow per-robot yaw hysteresis/fall tolerance.

    A positive fall_demotion_rate tolerates floor(rate * window) failures in
    each environment's last window episodes at its CURRENT terrain level.
    This fixed allowance also applies during window warmup. Falling episodes
    never promote. Successful episodes can promote once the observed fall
    fraction is <= the rate. Changing levels clears that environment's history.
    Defaults preserve the original immediate-fall demotion for other robots.
    """
    if not 0.0 < tracking_error_ratio < 1.0:
        raise ValueError("Terrain tracking_error_ratio must be in (0, 1)")
    if not (isfinite(yaw_error_floor) and isfinite(yaw_demotion_floor)
            and 0.0 <= yaw_error_floor <= yaw_demotion_floor):
        raise ValueError("Terrain yaw floors must be finite and satisfy 0 <= promotion <= demotion")
    if not 0.0 <= fall_demotion_rate < 1.0:
        raise ValueError("Terrain fall_demotion_rate must be in [0, 1)")
    if not isinstance(fall_rate_window, int) or isinstance(fall_rate_window, bool) or fall_rate_window < 1:
        raise ValueError("Terrain fall_rate_window must be a positive integer")
    terrain = env.scene.terrain
    ids = _completed_env_ids(env, env_ids)
    if ids.numel() > 0:
        command = env.command_manager.get_term("base_velocity")
        command.record_episode_end(ids)
        active_steps = command.active_steps[ids]
        active = active_steps >= round(2.0 / env.step_dt)
        error_sum = command.active_error_sum[ids]
        target_sum = command.active_target_sum[ids]
        good_limit = tracking_error_ratio * target_sum
        poor_limit = 1.1 * target_sum
        # Convert the yaw tolerance floors in rad/s to cumulative error limits.
        good_limit[:, 1] = torch.maximum(good_limit[:, 1], yaw_error_floor * active_steps[:, 1])
        poor_limit[:, 1] = torch.maximum(poor_limit[:, 1], yaw_demotion_floor * active_steps[:, 1])
        terminated = env.termination_manager.terminated[ids]
        timed_out = env.termination_manager.time_outs[ids]
        good = active.any(dim=1) & ((error_sum <= good_limit) | ~active).all(dim=1)
        poor = ((error_sum > poor_limit) & active).any(dim=1)
        move_up = timed_out & ~terminated & good
        fall_history = None
        fall_demotion = terminated
        if fall_demotion_rate > 0.0:
            fall_history = _terrain_fall_history(env, fall_rate_window)
            _sync_terrain_fall_levels(env, fall_history, ids)
            fall_history["history"][ids, fall_history["position"][ids]] = terminated
            fall_history["position"][ids] = (fall_history["position"][ids] + 1) % fall_rate_window
            fall_history["count"][ids] = (fall_history["count"][ids] + 1).clamp_max(fall_rate_window)
            allowed_falls = int(fall_demotion_rate * fall_rate_window + 1e-9)
            fall_count = fall_history["history"][ids].sum(dim=1)
            fall_demotion = terminated & (fall_count > allowed_falls)
            # Tolerance must not let a frequently failing policy climb on an
            # occasional lucky timeout. Warmup holds its level until enough
            # successful episodes bring its observed fall fraction below the cap.
            stable = fall_count <= fall_demotion_rate * fall_history["count"][ids] + 1e-6
            move_up &= stable
        # If termination and timeout coincide, use the fall policy only.
        move_down = fall_demotion | (timed_out & ~terminated & poor)
        terrain.update_env_origins(ids, move_up, move_down)
        if fall_history is not None:
            _sync_terrain_fall_levels(env, fall_history, ids)
    return terrain.terrain_levels.float().mean()
