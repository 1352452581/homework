from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_CURRICULUM_STATE_ATTR = "_unitree_velocity_curriculum_state"
_MIN_EPISODES_PER_UPDATE = 1024
_FALL_RATE_THRESHOLD = 0.10
_TRACKING_REWARD_RATIO = 0.80
_LIN_VEL_ERROR_THRESHOLD = 0.25
_ANG_VEL_ERROR_THRESHOLD = 0.50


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


def get_command_curriculum_state(env: ManagerBasedRLEnv) -> dict:
    """Return a checkpoint-safe copy of the command curriculum state."""
    state = _get_state(env)
    return {
        "lin_vel_x": list(state["lin_vel_x"]),
        "lin_vel_y": list(state["lin_vel_y"]),
        "ang_vel_z": list(state["ang_vel_z"]),
        "lin_update_count": int(state["lin_update_count"]),
        "ang_update_count": int(state["ang_update_count"]),
        "lin_stats": dict(state["lin_stats"]),
        "ang_stats": dict(state["ang_stats"]),
    }


def set_command_curriculum_state(env: ManagerBasedRLEnv, saved_state: dict, *, resample: bool = True) -> None:
    """Restore command ranges and counters before resumed learning starts."""
    state = _get_state(env)
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limits = command_term.cfg.limit_ranges

    for name, lower, upper in (
        ("lin_vel_x", limits.lin_vel_x[0], limits.lin_vel_x[1]),
        ("lin_vel_y", limits.lin_vel_y[0], limits.lin_vel_y[1]),
        ("ang_vel_z", limits.ang_vel_z[0], limits.ang_vel_z[1]),
    ):
        if name not in saved_state or len(saved_state[name]) != 2:
            continue
        values = [max(float(lower), min(float(upper), float(value))) for value in saved_state[name]]
        values.sort()
        state[name] = values
        setattr(ranges, name, values)

    # The environment performs an initial reset before the runner loads the
    # checkpoint. Resample immediately so the first resumed commands use the
    # restored ranges instead of the configuration defaults.
    if resample:
        all_env_ids = torch.arange(env.num_envs, device=env.device)
        command_term._resample(all_env_ids)

    state["lin_update_count"] = int(saved_state.get("lin_update_count", state["lin_update_count"]))
    state["ang_update_count"] = int(saved_state.get("ang_update_count", state["ang_update_count"]))
    for stats_name in ("lin_stats", "ang_stats"):
        if isinstance(saved_state.get(stats_name), dict):
            state[stats_name].update({key: float(value) for key, value in saved_state[stats_name].items()})


def _apply_range_to_cfg(command_term, state: dict, name: str, lower: float, upper: float) -> None:
    values = [float(lower), float(upper)]
    state[name] = values
    setattr(command_term.cfg.ranges, name, values)


def _curriculum_log(state: dict, stats_name: str) -> dict[str, torch.Tensor]:
    stats = state[stats_name]
    return {
        "lin_vel_x_min": torch.tensor(state["lin_vel_x"][0]),
        "lin_vel_x_max": torch.tensor(state["lin_vel_x"][1]),
        "lin_vel_y_min": torch.tensor(state["lin_vel_y"][0]),
        "lin_vel_y_max": torch.tensor(state["lin_vel_y"][1]),
        "ang_vel_z_min": torch.tensor(state["ang_vel_z"][0]),
        "ang_vel_z_max": torch.tensor(state["ang_vel_z"][1]),
        "update_count": torch.tensor(
            state["lin_update_count"] if stats_name == "lin_stats" else state["ang_update_count"],
            dtype=torch.float32,
        ),
        "mean_tracking_reward": torch.tensor(stats["last_reward"], dtype=torch.float32),
        "mean_tracking_error": torch.tensor(stats["last_tracking_error"], dtype=torch.float32),
        "fall_rate": torch.tensor(stats["last_fall_rate"], dtype=torch.float32),
    }


def _update_axis(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int] | slice,
    *,
    axis: str,
    reward_term_name: str,
    metric_name: str,
    range_names: tuple[str, ...],
    error_threshold: float,
) -> dict[str, torch.Tensor]:
    state = _get_state(env)
    stats = state[f"{axis}_stats"]
    ids = _as_env_ids(env, env_ids)

    # The first reset happens before any episode has produced statistics.
    if env.common_step_counter > 0 and ids.numel() > 0:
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
            for range_name in range_names:
                current = getattr(command_term.cfg.ranges, range_name)
                limit = getattr(limits, range_name)
                new_range = torch.clamp(
                    torch.tensor(current, device=env.device) + torch.tensor([-0.1, 0.1], device=env.device),
                    float(limit[0]),
                    float(limit[1]),
                ).tolist()
                _apply_range_to_cfg(command_term, state, range_name, new_range[0], new_range[1])
            state[f"{axis}_update_count"] += 1

        stats["episodes"] = 0.0
        stats["reward_sum"] = 0.0
        stats["tracking_error_sum"] = 0.0
        stats["fall_sum"] = 0.0

    return _curriculum_log(state, f"{axis}_stats")


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> dict[str, torch.Tensor]:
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
) -> dict[str, torch.Tensor]:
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
    ids = _as_env_ids(env, env_ids)
    # Manager resets at startup and after checkpoint restoration are not completed episodes.
    if env.common_step_counter > 0 and ids.numel() > 0:
        command = env.command_manager.get_term("base_velocity")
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
