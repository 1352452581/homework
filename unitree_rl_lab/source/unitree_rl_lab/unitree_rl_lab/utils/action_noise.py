"""Checkpoint-aware exploration control with consistent PPO likelihoods."""
from __future__ import annotations

import math
import torch


def reduce_action_std_once(algorithm, scale: float, previous: dict | None = None) -> dict:
    """Change only the distribution parameter and discard its old optimizer state.

    Policy/critic means and all other optimizer slots are left intact. A saved
    marker prevents multiplying by scale again at every restart. Learning remains
    free to adjust std afterwards; this is not a clamp or entropy modification.
    """
    if not 0.0 < scale <= 1.0:
        raise ValueError("resume_action_std_scale must be in (0,1]")
    if previous and previous.get("applied"):
        return dict(previous)
    if scale == 1.0:
        # Disabled scaling must also preserve the checkpoint's optimizer state.
        return {"version": 1, "applied": False, "scale": 1.0,
                "noise_optimizer_state_cleared": False}
    policy = getattr(algorithm, "policy", None)
    if policy is None:
        policy = getattr(algorithm, "actor_critic", None)
    if policy is None:
        raise ValueError("Cannot find the action distribution policy")
    kind = getattr(policy, "noise_std_type", "scalar")
    name = "log_std" if kind == "log" else "std"
    parameter = getattr(policy, name, None)
    if not isinstance(parameter, torch.nn.Parameter):
        raise ValueError(f"Expected learnable {name} parameter")
    before = parameter.detach().exp() if kind == "log" else parameter.detach().clone()
    if not torch.isfinite(before).all() or not (before > 0).all():
        raise ValueError("Action std must be finite and strictly positive")
    with torch.no_grad():
        if kind == "log":
            parameter.add_(math.log(scale))
        else:
            parameter.mul_(scale)
    optimizer = getattr(algorithm, "optimizer", None)
    cleared = optimizer is not None and optimizer.state.pop(parameter, None) is not None
    return {"version": 1, "applied": True, "scale": scale, "parameter": name,
            "mean_std_before": before.mean().item(), "mean_std_after": before.mean().item() * scale,
            "noise_optimizer_state_cleared": cleared}


class ActionStdBounds:
    """Project the learned std after every optimizer step, including PPO minibatches.

    The actual Normal distribution uses the projected parameter in both rollout
    and likelihood evaluation. No sampled actions or distribution outputs are
    clipped, so PPO continues to evaluate the distribution it sampled from.
    """

    def __init__(self, algorithm, minimum: float, maximum: float):
        if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 < minimum < maximum):
            raise ValueError("Action std bounds must be finite and satisfy 0 < min < max")
        policy = getattr(algorithm, "policy", None)
        if policy is None:
            policy = getattr(algorithm, "actor_critic", None)
        self.kind = getattr(policy, "noise_std_type", "scalar")
        if self.kind not in ("scalar", "log"):
            raise ValueError(f"Unsupported action std type: {self.kind}")
        self.parameter = getattr(policy, "log_std" if self.kind == "log" else "std", None)
        if not isinstance(self.parameter, torch.nn.Parameter):
            raise ValueError("Action std bounds require a learnable std or log_std parameter")
        self.optimizer = algorithm.optimizer
        self.minimum, self.maximum = minimum, maximum
        self.lower = math.log(minimum) if self.kind == "log" else minimum
        self.upper = math.log(maximum) if self.kind == "log" else maximum
        self.validate()
        self.project()
        self._hook = self.optimizer.register_step_post_hook(self._after_step)

    def values(self):
        parameter = self.parameter.detach()
        return parameter.exp() if self.kind == "log" else parameter

    def validate(self):
        values = self.values()
        if not torch.isfinite(values).all() or not (values > 0).all():
            raise ValueError("Action std must be finite and strictly positive")

    @torch.no_grad()
    def project(self):
        parameter = self.parameter
        outside = (parameter < self.lower) | (parameter > self.upper)
        parameter.clamp_(self.lower, self.upper)
        # Remove stale Adam momentum only at projected coordinates. Keep all
        # actor/critic slots, and moments of unconstrained std coordinates.
        state = self.optimizer.state.get(parameter, {})
        for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
            value = state.get(name)
            if value is not None:
                value.masked_fill_(outside, 0.0)

    def _after_step(self, optimizer, args, kwargs):
        self.project()
