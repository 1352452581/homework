"""Controlled inference rollouts for yaw-error attribution; no training updates."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--num_envs', type=int, default=64)
parser.add_argument('--steps', type=int, default=1000)
parser.add_argument('--mode', choices=['train_like','mean_actions','no_observation_noise','no_push','clean','no_arm_sampling'], default='train_like')
from isaaclab.app import AppLauncher
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
source, output = Path(args.checkpoint).resolve(), Path(args.output).resolve()
if args.num_envs < 4 or args.steps < 1:
    parser.error('Require num_envs>=4 and steps>=1')
if not source.is_file():
    parser.error('Checkpoint does not exist')
if output.exists():
    parser.error('Choose a new output directory')
app = AppLauncher(args).app

import gymnasium as gym
import torch
import yaml
from rsl_rl.runners import OnPolicyRunner
from isaaclab.managers import RewardTermCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks
import unitree_rl_lab.tasks
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
from unitree_rl_lab.tasks.locomotion.mdp.curriculums import set_push_curriculum_state


class Recorder:
    def __init__(self, env, arm_ids):
        self.env = env
        self.arm_ids = arm_ids
        self.frames = []
        self.episodes = []
        self.total = torch.zeros(env.num_envs, 3, device=env.device)

    def sample(self):
        env = self.env
        data = env.scene['robot'].data
        command = env.command_manager.get_command('base_velocity')
        error = (data.root_ang_vel_b[:, 2] - command[:, 2]).abs()
        # body Z versus world Z; they differ when roll/pitch are large.
        tilt = torch.acos((-data.projected_gravity_b[:, 2]).clamp(-1, 1))
        since_switch = (env.episode_length_buf - 1).clone()
        since_switch = torch.where(since_switch >= 500, since_switch - 500,
                                  torch.where(since_switch >= 250, since_switch - 250, since_switch))
        arms = data.joint_vel[:, self.arm_ids].square().mean(dim=1).sqrt()
        self.frames.append(torch.stack((error, command[:, 2], data.root_ang_vel_b[:, 2],
            data.root_ang_vel_w[:, 2], tilt, since_switch * env.step_dt,
            env.termination_manager.terminated.float(), command[:, :2].norm(dim=1),
            data.root_lin_vel_b[:, :2].norm(dim=1), arms,
            env.episode_length_buf.float(), env.reset_buf.float()), dim=-1).cpu())
        self.total[:, 0] += error
        self.total[:, 1] += 1
        self.total[:, 2] += (data.root_ang_vel_w[:, 2] - command[:, 2]).abs()
        ids = env.reset_buf.nonzero(as_tuple=True)[0]
        if len(ids):
            term = env.command_manager.get_term('base_velocity')
            metric = term.mean_tracking_error('error_vel_yaw', ids)
            for i, measured in zip(ids.tolist(), metric.tolist()):
                self.episodes.append({'env_id':i, 'steps':int(self.total[i,1]),
                    'direct_mae':(self.total[i,0]/self.total[i,1]).item(),
                    'logged_mae':measured, 'world_z_mae':(self.total[i,2]/self.total[i,1]).item(),
                    'terminated':bool(env.termination_manager.terminated[i])})
            self.total[ids] = 0


def record(env):
    if hasattr(env, '_yaw_recorder'):
        env._yaw_recorder.sample()
    return torch.zeros(env.num_envs, device=env.device)


def summarize(trace, episodes):
    error = trace[...,0]
    alive_tilt = trace[...,4] < 0.35
    steady = trace[...,5] >= 2
    masks = {'all':torch.ones_like(error,dtype=torch.bool), 'upright':alive_tilt,
             'upright_steady':alive_tilt & steady, 'transition_first_2s':~steady,
             'tilted_over_20deg':~alive_tilt,
             'zero_yaw_command':trace[...,1].abs()<0.03,
             'active_yaw_command':trace[...,1].abs()>=0.03}
    out={}
    for name, mask in masks.items():
        v=error[mask]
        out[name]={'samples':len(v), 'mae':v.mean().item() if len(v) else None,
                   'p95':torch.quantile(v,.95).item() if len(v) else None,
                   'error_integral_share':v.sum().item()/error.sum().item() if error.sum()>0 else 0}
    out['finished_episodes']=len(episodes)
    out['fall_fraction_finished']=sum(r['terminated'] for r in episodes)/len(episodes) if episodes else None
    out['episode_equal_mae']=sum(r['direct_mae'] for r in episodes)/len(episodes) if episodes else None
    out['metric_max_absolute_disagreement']=max((abs(r['direct_mae']-r['logged_mae']) for r in episodes), default=None)
    out['body_vs_world_z_mae']=(trace[...,2]-trace[...,3]).abs().mean().item()
    # Reporting signed mean distinguishes directional drift from alternating wobble.
    signed=trace[...,2]-trace[...,1]
    out['signed_error_mean']=signed.mean().item()
    out['actual_yaw_abs_mean']=trace[...,2].abs().mean().item()
    return out


def main():
    output.mkdir(parents=True)
    checkpoint=torch.load(source,map_location='cpu',weights_only=False)
    saved=checkpoint['infos']['command_curriculum_state']
    push=checkpoint['infos'].get('push_curriculum_state',{})
    modes=[('train_like',True,True,True),('mean_actions',False,True,True),
           ('no_observation_noise',True,False,True),('no_push',True,True,False),
           ('clean',False,False,False),('no_arm_sampling',True,True,True)]
    modes=[item for item in modes if item[0] == args.mode]
    report={'checkpoint':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'ranges':{k:saved[k] for k in ('lin_vel_x','lin_vel_y','ang_vel_z')},
            'push_state':push,'seed':42,'steps_per_mode':args.steps,
            'protocol':'same seed and startup distributions; random training commands/reset; level0 non-stair terrains; independent per-mode recreation; inference only',
            'columns':['yaw_abs_error','yaw_command','actual_body_wz','actual_world_wz','tilt_rad',
                       'time_since_command_switch','terminated','xy_command_norm','xy_actual_norm',
                       'arm_joint_velocity_rms','episode_step','reset'], 'modes':{}}
    for name,sample,noise,push_enabled in modes:
        print('START_MODE',name,flush=True)
        cfg=parse_env_cfg('Unitree-G1-29dof-Velocity',device=args.device,num_envs=args.num_envs)
        cfg.seed=42
        generator=cfg.scene.terrain.terrain_generator
        generator.sub_terrains={k:v for k,v in generator.sub_terrains.items() if 'stairs' not in k}
        generator.num_cols=len(generator.sub_terrains)
        generator.num_rows=9
        generator.curriculum=True
        for sub in generator.sub_terrains.values():sub.proportion=1/len(generator.sub_terrains)
        cfg.scene.terrain.max_init_terrain_level=0
        cfg.curriculum={}
        if name == 'no_arm_sampling' and cfg.actions.JointPositionAction.joint_names != ['.*']:
            raise ValueError('Arm action ablation requires the all-joint action order')
        for key in ('lin_vel_x','lin_vel_y','ang_vel_z'):
            setattr(cfg.commands.base_velocity.ranges,key,tuple(saved[key]))
        cfg.commands.base_velocity.debug_vis=False
        cfg.observations.policy.enable_corruption=noise
        if not push_enabled:cfg.events.push_robot=None
        cfg.rewards={'yaw_measurement':RewardTermCfg(func=record,weight=1.)}
        env=gym.make('Unitree-G1-29dof-Velocity',cfg=cfg)
        wrapped=RslRlVecEnvWrapper(env)
        base=env.unwrapped
        set_push_curriculum_state(base,push if push_enabled else {})
        arm_ids,_=base.scene['robot'].find_joints(['.*_shoulder_.*','.*_elbow_joint','.*_wrist_.*'])
        recorder=Recorder(base,arm_ids)
        base._yaw_recorder=recorder
        agent=yaml.safe_load((source.parent/'params/agent.yaml').read_text())
        agent['device']=args.device
        runner=OnPolicyRunner(wrapped,agent,log_dir=None,device=args.device)
        runner.load(str(source),load_optimizer=False)
        policy=runner.alg.policy if hasattr(runner.alg,'policy') else runner.alg.actor_critic
        policy.eval()
        # Runner construction obtains observations but must not advance/reset the recorder.
        recorder.frames.clear();recorder.episodes.clear();recorder.total.zero_()
        obs=wrapped.get_observations()
        if isinstance(obs,tuple):obs=obs[0]
        with torch.inference_mode():
            for step in range(args.steps):
                actions=policy.act(obs) if sample else policy.act_inference(obs)
                if name == 'no_arm_sampling':
                    # All-joint position actions have the articulation joint order.
                    # Replace only sampled arm actions; leg/waist samples remain.
                    actions[:, arm_ids] = policy.action_mean[:, arm_ids]
                obs,_,_,_=wrapped.step(actions)
                if step%200==0:print('PROGRESS',name,step,flush=True)
        trace=torch.stack(recorder.frames)
        result=summarize(trace,recorder.episodes)
        result.update(sampled_actions=sample,observation_noise=noise,push_enabled=push_enabled)
        report['modes'][name]=result
        torch.save({'trace':trace,'episodes':recorder.episodes,'columns':report['columns']},output/f'{name}.pt')
        (output/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print('RESULT',name,json.dumps(result),flush=True)
        wrapped.close()
        del runner,policy,wrapped,env,base,recorder
        import gc
        gc.collect();torch.cuda.empty_cache()
    print('YAW_DIAGNOSIS_COMPLETE',output,flush=True)


if __name__=='__main__':
    try:main()
    finally:app.close()
