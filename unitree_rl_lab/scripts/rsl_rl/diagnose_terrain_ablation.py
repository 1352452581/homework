"""Four-condition frozen-policy evaluation with real terrain curriculum decisions."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import time
from types import MethodType


COLUMNS = ["abs_error_vx", "abs_error_vy", "abs_error_wz", "abs_vertical_velocity",
           "cmd_vx", "cmd_vy", "cmd_wz", "actual_vx", "actual_vy", "actual_wz",
           "actual_vz", "terminated", "time_out", "terrain_level"]
MODES = [("train_like", True, True), ("no_sampling", False, True),
         ("no_push", True, False), ("both_off", False, False)]


def summarize(trace, episodes, initial_levels, final_levels):
    import torch
    result = {}
    for index, name in enumerate(("vx", "vy", "wz", "vertical_speed")):
        values = trace[..., index].flatten().double()
        result[name] = {"mae": values.mean().item(), "rmse": values.square().mean().sqrt().item(),
                        "p95": torch.quantile(values, .95).item()}
    finished = len(episodes)
    decisions = [ep for ep in episodes if "upgrade_requested" in ep]
    failures = sum(ep["terminated"] for ep in episodes)
    upgraded = sum(ep["upgrade_requested"] for ep in decisions)
    downgraded = sum(ep["downgrade_requested"] for ep in decisions)
    eligible = [ep for ep in decisions if ep["time_out"] and not ep["terminated"]]
    completed_steps = [0] * trace.shape[1]
    for episode in episodes:
        completed_steps[episode["env_id"]] += episode["steps"]
    result.update(
        total_samples=int(trace.shape[0] * trace.shape[1]), finished_episodes=finished,
        falls=failures, fall_rate=failures / finished if finished else None,
        unfinished_episodes=sum(steps < trace.shape[0] for steps in completed_steps),
        unfinished_samples=int(trace.shape[0] * trace.shape[1]) - sum(completed_steps),
        curriculum_decisions=len(decisions),
        upgrade_events=upgraded, downgrade_events=downgraded,
        upgrade_rate=upgraded / len(decisions) if decisions else None,
        downgrade_rate=downgraded / len(decisions) if decisions else None,
        ever_upgraded_envs=len({ep["env_id"] for ep in decisions if ep["upgrade_requested"]}),
        eligible_nonfall_timeouts=len(eligible),
        rejected_yaw=sum(not ep["yaw_pass"] for ep in eligible),
        rejected_xy=sum(not ep["xy_pass"] for ep in eligible),
        rejected_no_active_command=sum(not ep["any_active"] for ep in eligible),
        initial_mean_level=initial_levels.float().mean().item(),
        final_mean_level=final_levels.float().mean().item(),
        initial_level_histogram=torch.bincount(initial_levels.cpu(), minlength=9).tolist(),
        final_level_histogram=torch.bincount(final_levels.cpu(), minlength=9).tolist(),
    )
    if episodes:
        sample_count = sum(ep["steps"] for ep in episodes)
        result["completed_episode_sample_mae"] = {
            name: sum(ep[f"{name}_error_sum"] for ep in episodes) / sample_count
            for name in ("vx", "vy", "wz")}
    first = [ep for ep in episodes if ep["episode_index"] == 0]
    if first:
        samples = sum(ep["steps"] for ep in first)
        result["first_episode_same_initial_terrain"] = {
            "episodes": len(first), "falls": sum(ep["terminated"] for ep in first),
            "fall_rate": sum(ep["terminated"] for ep in first) / len(first),
            "upgrade_events": sum(ep.get("upgrade_requested", False) for ep in first),
            **{f"{name}_mae": sum(ep[f"{name}_error_sum"] for ep in first) / samples
               for name in ("vx", "vy", "wz")}}
    return result


class Recorder:
    def __init__(self, env, planar_velocity):
        import torch
        self.env, self.planar_velocity = env, planar_velocity
        self.trace, self.episodes, self.pending = [], [], {}
        self.error_sum = torch.zeros(env.num_envs, 3, device=env.device)
        self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.episode_count = torch.zeros_like(self.steps)
        self.enabled = False

    def sample(self):
        import torch
        if not self.enabled:
            return
        env = self.env
        data = env.scene["robot"].data
        command = env.command_manager.get_command("base_velocity")
        actual_xy = self.planar_velocity(env.scene["robot"])
        actual = torch.cat((actual_xy, data.root_ang_vel_b[:, 2:3]), dim=1)
        error = (actual - command).abs()
        vertical = data.root_lin_vel_w[:, 2:3]
        frame = torch.cat((error, vertical.abs(), command, actual, vertical,
                           env.termination_manager.terminated[:, None].float(),
                           env.termination_manager.time_outs[:, None].float(),
                           env.scene.terrain.terrain_levels[:, None].float()), dim=1)
        self.trace.append(frame.cpu())
        self.error_sum += error
        self.steps += 1
        ids = env.reset_buf.nonzero(as_tuple=True)[0]
        for env_id in ids.tolist():
            self.pending[env_id] = len(self.episodes)
            self.episodes.append({
                "env_id": env_id, "episode_index": int(self.episode_count[env_id]),
                "steps": int(self.steps[env_id]),
                "terminated": bool(env.termination_manager.terminated[env_id]),
                "time_out": bool(env.termination_manager.time_outs[env_id]),
                **{f"{name}_error_sum": float(self.error_sum[env_id, index])
                   for index, name in enumerate(("vx", "vy", "wz"))}})
        self.episode_count[ids] += 1
        self.error_sum[ids] = 0
        self.steps[ids] = 0

    def terrain_update(self, original, ids, up, down):
        import torch
        env = self.env
        terrain = env.scene.terrain
        before = terrain.terrain_levels[ids].clone()
        command = env.command_manager.get_term("base_velocity")
        steps = command.active_steps[ids]
        active = steps >= round(2.0 / env.step_dt)
        error = command.active_error_sum[ids]
        target = command.active_target_sum[ids]
        params = env.cfg.curriculum.terrain_levels.params
        limit = params.get("tracking_error_ratio", .7) * target
        limit[:, 1] = torch.maximum(limit[:, 1], params.get("yaw_error_floor", .25) * steps[:, 1])
        passes = (error <= limit) | ~active
        original(ids, up, down)
        if not self.enabled:
            return
        for row, env_id in enumerate(ids.tolist()):
            pending = self.pending.pop(env_id, None)
            if pending is None:
                raise RuntimeError("Curriculum decision without its pre-reset episode record")
            self.episodes[pending].update(
                upgrade_requested=bool(up[row]), downgrade_requested=bool(down[row]),
                level_before=int(before[row]), level_after=int(terrain.terrain_levels[env_id]),
                xy_pass=bool(passes[row, 0]), yaw_pass=bool(passes[row, 1]),
                any_active=bool(active[row].any()),
                active_xy_steps=int(steps[row, 0]), active_yaw_steps=int(steps[row, 1]),
                active_xy_mae=float(error[row, 0] / steps[row, 0].clamp_min(1)),
                active_yaw_mae=float(error[row, 1] / steps[row, 1].clamp_min(1)))


def record(env):
    import torch
    recorder = getattr(env, "_terrain_ablation_recorder", None)
    if recorder is not None:
        recorder.sample()
    return torch.zeros(env.num_envs, device=env.device)


def attach_command_tape(command, num_envs, max_steps, seed):
    """Independent RNG keeps env/episode/segment command targets paired across modes."""
    import torch
    generator = torch.Generator(device="cpu").manual_seed(seed)
    segments = len(command.cfg.segment_durations_s)
    tape = torch.rand(num_envs, max_steps + 1, segments, 3, generator=generator)
    for axis, name in enumerate(("lin_vel_x", "lin_vel_y", "ang_vel_z")):
        low, high = getattr(command.cfg.ranges, name)
        tape[..., axis] = low + (high - low) * tape[..., axis]
    standing = torch.rand(num_envs, max_steps + 1, segments, generator=generator) < command.cfg.rel_standing_envs
    tape[standing] = 0
    tape, standing = tape.to(command.device), standing.to(command.device)
    episode = torch.full((num_envs,), -1, dtype=torch.long, device=command.device)

    def resample(self, ids):
        segment = self.command_counter[ids]
        first = segment == 0
        episode[ids[first]] += 1
        if (episode[ids] < 0).any() or (segment >= segments).any():
            raise RuntimeError("Command tape episode/segment mismatch")
        self.vel_command_b[ids] = tape[ids, episode[ids], segment]
        self.is_standing_env[ids] = standing[ids, episode[ids], segment]
        self.is_heading_env[ids] = False

    command._resample_command = MethodType(resample, command)


def evaluate(args, app):
    import gymnasium as gym
    import torch
    import yaml
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab.managers import RewardTermCfg
    from isaaclab.terrains.height_field import HfTerrainBaseCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    import isaaclab_tasks  # noqa: F401
    import unitree_rl_lab.tasks  # noqa: F401
    from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
    from unitree_rl_lab.tasks.locomotion.mdp.commands.velocity_command import planar_velocity_in_yaw_frame
    from unitree_rl_lab.tasks.locomotion.mdp.curriculums import set_push_curriculum_state

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists() and not args.resume:
        raise ValueError("Output already contains results; use --resume for remaining conditions")
    source = Path(args.checkpoint).resolve()
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    saved = checkpoint["infos"]["command_curriculum_state"]
    terrain_saved = checkpoint["infos"]["terrain_curriculum_state"]
    push_saved = checkpoint["infos"].get("push_curriculum_state", {})
    report = {
        "checkpoint": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "checkpoint_iteration": checkpoint.get("iter"), "seed": args.seed,
        "evaluation_action_std_scale": args.action_std_scale,
        "evaluation_action_std_bounds": ([args.action_std_min, args.action_std_max]
                                         if args.action_std_min is not None else None),
        "environments_per_mode": args.num_envs, "steps_per_mode": args.steps,
        "protocol": "Frozen weights; paired env/episode/segment commands; identical initial terrain assignments; "
                    "actual terrain curriculum enabled; action sampling and external pushes form a 2x2 comparison. "
                    "Observation noise and startup randomization remain enabled in all groups. "
                    "Velocity/push curriculum levels are frozen at checkpoint difficulty. "
                    "Resets and subsequent noise realizations can diverge after different outcomes.",
        "fall_definition": "terminated episodes / all completed episodes; unfinished tails excluded from this denominator",
        "error_definition": "All pre-reset physics-end samples, including transitions and failed episodes. "
                            "vx/vy in yaw frame; wz about body Z. Vertical speed is auxiliary, not a commanded DOF.",
        "push_state": push_saved, "columns": COLUMNS, "modes": {},
    }
    if args.resume and (output / "results.json").exists():
        prior = json.loads((output / "results.json").read_text())
        for key in ("sha256", "seed", "environments_per_mode", "steps_per_mode"):
            if prior[key] != report[key]:
                raise ValueError(f"Cannot resume incompatible evaluation: {key}")
        if prior.get("evaluation_action_std_scale", 1.0) != args.action_std_scale:
            raise ValueError("Cannot resume with a different action std scale")
        if prior.get("evaluation_action_std_bounds") != report["evaluation_action_std_bounds"]:
            raise ValueError("Cannot resume with different action std bounds")
        report = prior
    selected = torch.linspace(0, len(terrain_saved["levels"]) - 1, args.num_envs).round().long()
    report["source_environment_indices"] = selected.tolist()
    report["source_ranges"] = {name: saved[name] for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}
    (output / "manifest.json").write_text(json.dumps(
        {key: value for key, value in report.items() if key != "modes"}, ensure_ascii=False, indent=2))
    for name, sample, push in MODES:
        if args.mode != "all" and args.mode != name:
            continue
        if name in report["modes"]:
            continue
        started = time.monotonic()
        print("START_MODE", name, flush=True)
        cfg = parse_env_cfg("Unitree-G1-29dof-Velocity", device=args.device, num_envs=args.num_envs)
        cfg.seed = args.seed
        cfg.commands.base_velocity.debug_vis = False
        for axis in ("lin_vel_x", "lin_vel_y", "ang_vel_z"):
            setattr(cfg.commands.base_velocity.ranges, axis, tuple(saved[axis]))
        cfg.curriculum.lin_vel_cmd_levels = None
        cfg.curriculum.ang_vel_cmd_levels = None
        cfg.curriculum.push_levels = None
        cfg.observations.policy.enable_corruption = True
        if not push:
            cfg.events.push_robot = None
        cfg.rewards.terrain_ablation_record = RewardTermCfg(func=record, weight=1.0)
        generator = cfg.scene.terrain.terrain_generator
        # TerrainGenerator fills these inherited fields at runtime before checkpointing.
        for sub in generator.sub_terrains.values():
            sub.size = generator.size
            if isinstance(sub, HfTerrainBaseCfg):
                sub.horizontal_scale = generator.horizontal_scale
                sub.vertical_scale = generator.vertical_scale
                sub.slope_threshold = generator.slope_threshold
        if generator.to_dict() != terrain_saved["layout"]:
            current = cfg.scene.terrain.terrain_generator.to_dict()
            differences = {key: {"current": str(current.get(key)), "saved": str(terrain_saved["layout"].get(key))}
                           for key in set(current) | set(terrain_saved["layout"])
                           if current.get(key) != terrain_saved["layout"].get(key)}
            raise ValueError("Terrain configuration mismatch: " + json.dumps(differences))
        env = gym.make("Unitree-G1-29dof-Velocity", cfg=cfg)
        base = env.unwrapped
        terrain = base.scene.terrain
        terrain.terrain_levels.copy_(torch.as_tensor(terrain_saved["levels"])[selected].to(base.device))
        terrain.terrain_types.copy_(torch.as_tensor(terrain_saved["types"])[selected].to(base.device))
        terrain.env_origins.copy_(terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
        initial_levels = terrain.terrain_levels.cpu().clone()
        set_push_curriculum_state(base, push_saved)
        command = base.command_manager.get_term("base_velocity")
        attach_command_tape(command, args.num_envs, args.steps, args.seed + 173)
        recorder = Recorder(base, planar_velocity_in_yaw_frame)
        base._terrain_ablation_recorder = recorder
        original_update = terrain.update_env_origins
        terrain.update_env_origins = lambda ids, up, down: recorder.terrain_update(original_update, ids, up, down)
        wrapped = RslRlVecEnvWrapper(env)
        class AgentLoader(yaml.SafeLoader):
            pass
        AgentLoader.add_constructor("tag:yaml.org,2002:python/tuple",
                                    lambda loader, node: tuple(loader.construct_sequence(node)))
        agent = yaml.load((source.parent / "params/agent.yaml").read_text(), Loader=AgentLoader)
        agent["device"] = args.device
        runner = OnPolicyRunner(wrapped, agent, log_dir=None, device=args.device)
        runner.load(str(source), load_optimizer=False)
        policy = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic
        policy.eval()
        noise_parameter = policy.log_std if getattr(policy, "noise_std_type", "scalar") == "log" else policy.std
        with torch.no_grad():
            noise_before = (noise_parameter.exp() if getattr(policy, "noise_std_type", "scalar") == "log"
                            else noise_parameter).clone()
            noise_after = noise_before * args.action_std_scale
            if args.action_std_min is not None:
                noise_after = noise_after.clamp(args.action_std_min, args.action_std_max)
            if getattr(policy, "noise_std_type", "scalar") == "log":
                noise_parameter.copy_(noise_after.log())
            else:
                noise_parameter.copy_(noise_after)
        print("EVALUATION_NOISE", "before_mean", noise_before.mean().item(),
              "after_mean", noise_after.mean().item(), "after_max", noise_after.max().item(), flush=True)
        obs = wrapped.get_observations()
        if isinstance(obs, tuple):
            obs = obs[0]
        recorder.enabled = True
        with torch.inference_mode():
            for step in range(args.steps):
                actions = policy.act(obs) if sample else policy.act_inference(obs)
                obs, _, _, _ = wrapped.step(actions)
                if (step + 1) % 250 == 0:
                    print("PROGRESS", name, step + 1, "finished", len(recorder.episodes),
                          "falls", sum(e["terminated"] for e in recorder.episodes), flush=True)
        recorder.enabled = False
        trace = torch.stack(recorder.trace)
        final_levels = terrain.terrain_levels.cpu().clone()
        result = summarize(trace, recorder.episodes, initial_levels, final_levels)
        result.update(sampled_actions=sample, push_enabled=push, observation_noise=True,
                      unfinished_episodes=int((recorder.steps > 0).sum()),
                      unfinished_samples=int(recorder.steps.sum()),
                      duration_seconds=time.monotonic() - started,
                      simulated_seconds_per_env=args.steps * base.step_dt,
                      action_std_before={"mean": noise_before.mean().item(), "min": noise_before.min().item(),
                                         "max": noise_before.max().item()},
                      action_std_after={"mean": noise_after.mean().item(), "min": noise_after.min().item(),
                                        "max": noise_after.max().item()})
        if result["curriculum_decisions"] != result["finished_episodes"]:
            raise RuntimeError("Some completed episodes lack actual curriculum decisions")
        report["modes"][name] = result
        torch.save({"trace": trace, "episodes": recorder.episodes, "columns": COLUMNS,
                    "initial_levels": initial_levels, "final_levels": final_levels}, output / f"{name}.pt")
        with (output / f"{name}_episodes.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(recorder.episodes[0]) if recorder.episodes else [])
            writer.writeheader()
            writer.writerows(recorder.episodes)
        (output / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print("RESULT", name, json.dumps(result), flush=True)
        terrain.update_env_origins = original_update
        del base._terrain_ablation_recorder
        wrapped.close()
        del original_update, policy, runner, wrapped, env, base, recorder, terrain, command, trace
        gc.collect()
        torch.cuda.empty_cache()
    with (output / "summary.csv").open("w", newline="") as file:
        fields = ["mode", "vx_mae_mps", "vy_mae_mps", "wz_mae_radps", "vertical_speed_mae_mps",
                  "finished_episodes", "falls", "fall_rate", "upgrade_events", "upgrade_rate",
                  "downgrade_events", "downgrade_rate", "ever_upgraded_envs", "initial_mean_level", "final_mean_level",
                  "rejected_xy", "rejected_yaw", "rejected_no_active_command"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, result in report["modes"].items():
            row = {key: result[key] for key in fields if key in result}
            row.update(mode=name, vx_mae_mps=result["vx"]["mae"], vy_mae_mps=result["vy"]["mae"],
                       wz_mae_radps=result["wz"]["mae"], vertical_speed_mae_mps=result["vertical_speed"]["mae"])
            writer.writerow(row)
    status = "TERRAIN_ABLATION_COMPLETE" if len(report["modes"]) == len(MODES) else "CONDITION_COMPLETE"
    print(status, output, flush=True)


def run_all_subprocesses(args):
    """Isolate simulator lifetimes; recreating a scene in one Kit process can stall."""
    import subprocess
    import sys
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    results_path = output / "results.json"
    if results_path.exists():
        if not args.resume:
            raise ValueError("Output already contains results; use --resume")
        prior = json.loads(results_path.read_text())
        if prior.get("evaluation_action_std_scale", 1.0) != args.action_std_scale:
            raise ValueError("Cannot resume with a different action std scale")
        expected_bounds = [args.action_std_min, args.action_std_max] if args.action_std_min is not None else None
        if prior.get("evaluation_action_std_bounds") != expected_bounds:
            raise ValueError("Cannot resume with different action std bounds")
        expected = {"sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                    "seed": args.seed, "environments_per_mode": args.num_envs, "steps_per_mode": args.steps}
        for key, value in expected.items():
            if prior[key] != value:
                raise ValueError(f"Cannot resume incompatible evaluation: {key}")
    for name, _, _ in MODES:
        if results_path.exists() and name in json.loads(results_path.read_text())["modes"]:
            continue
        command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--mode", name]
        if results_path.exists() and "--resume" not in command:
            command.append("--resume")
        print("DISPATCH", name, flush=True)
        with (output / f"run_{name}.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if not results_path.exists() or name not in json.loads(results_path.read_text())["modes"]:
            raise RuntimeError(f"Condition {name} produced no completed result; inspect run_{name}.log")
        print("CONDITION_COMPLETE", name, flush=True)
    print("TERRAIN_ABLATION_COMPLETE", output, flush=True)


if __name__ == "__main__":
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["all"] + [mode[0] for mode in MODES], default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--action_std_scale", type=float, default=1.0)
    parser.add_argument("--action_std_min", type=float)
    parser.add_argument("--action_std_max", type=float)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 4 or args.steps < 1000:
        parser.error("Use at least four environments and one full episode (1000 steps)")
    if not 0 < args.action_std_scale <= 1:
        parser.error("Action std scale must be in (0, 1]")
    if (args.action_std_min is None) != (args.action_std_max is None):
        parser.error("Set both action std bounds together")
    if args.action_std_min is not None and not 0 < args.action_std_min < args.action_std_max:
        parser.error("Action std bounds must satisfy 0 < minimum < maximum")
    if args.mode == "all":
        run_all_subprocesses(args)
    else:
        app = AppLauncher(args).app
        try:
            evaluate(args, app)
        except Exception:
            import traceback
            import sys
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            raise
        finally:
            app.close()
