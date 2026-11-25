from __future__ import annotations

from collections.abc import Sequence
from math import isclose
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_CURRICULUM_STATE_ATTR = "_unitree_velocity_curriculum_state"
_MIN_EPISODES_PER_UPDATE = 1024
_FALL_RATE_THRESHOLD = 0.10
_TRACKING_REWARD_RATIO = 0.80
_LIN_VEL_ERROR_THRESHOLD = 0.25
_ANG_VEL_ERROR_THRESHOLD = 0.50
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
    saved = {"limit_ranges": {}}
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
        if range_changed:
            # Keep the last reported batch, but discard pending samples from a different range.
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
    error_threshold: float,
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

        ready = mean_error < error_threshold and mean_fall_rate < _FALL_RATE_THRESHOLD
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
        error_threshold=_LIN_VEL_ERROR_THRESHOLD,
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
        error_threshold=_ANG_VEL_ERROR_THRESHOLD,
    )


def terrain_levels_tracking(env: ManagerBasedRLEnv, env_ids: Sequence[int] | slice) -> torch.Tensor:
    """Change terrain after an episode based on tracking each active command."""
    terrain = env.scene.terrain
    ids = _completed_env_ids(env, env_ids)
    if ids.numel() > 0:
        command = env.command_manager.get_term("base_velocity")
        command.record_episode_end(ids)
        active_steps = command.active_steps[ids]
        active = active_steps >= round(2.0 / env.step_dt)
        error_sum = command.active_error_sum[ids]
        target_sum = command.active_target_sum[ids]
        good_limit = 0.7 * target_sum
        poor_limit = 1.1 * target_sum
        # Convert the yaw tolerance floors in rad/s to cumulative error limits.
        good_limit[:, 1] = torch.maximum(good_limit[:, 1], 0.25 * active_steps[:, 1])
        poor_limit[:, 1] = torch.maximum(poor_limit[:, 1], 0.35 * active_steps[:, 1])
        terminated = env.termination_manager.terminated[ids]
        timed_out = env.termination_manager.time_outs[ids]
        good = active.any(dim=1) & ((error_sum <= good_limit) | ~active).all(dim=1)
        poor = ((error_sum > poor_limit) & active).any(dim=1)
        move_up = timed_out & ~terminated & good
        move_down = terminated | (timed_out & poor)
        terrain.update_env_origins(ids, move_up, move_down)
    return terrain.terrain_levels.float().mean()
