"""Read-only checkpoint inference: observe existing gates, do not change training files."""
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
try:
    import inspect, textwrap, json, time
    from pathlib import Path
    import torch
    import gymnasium as gym
    import unitree_rl_lab.tasks
    from unitree_rl_lab.utils.parser_cfg import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from unitree_rl_lab.utils.rsl_rl_runner import CurriculumOnPolicyRunner
    import unitree_rl_lab.tasks.locomotion.mdp.stair_curriculum as sc

    output = Path('/home/wangzishuo/My_project/G1_台阶成功率测试_20261206')
    checkpoint = Path('/home/wangzishuo/My_project/unitree_rl_lab/logs/rsl_rl/unitree_g1_29dof_velocity/2026-12-06_13-04-01_mixed_stairs/model_121700.pt')
    # Observe the same tensors that the real success term uses, before reset.
    gate_names = ['all_risers', 'goal_contacts', 'landed', 'linear_quiet', 'angular_quiet', 'upright', 'within_lane', 'standing_height']
    source = textwrap.dedent(inspect.getsource(sc.StairTraversalSuccess.__call__))
    needle = 'self.hold = torch.where(stable, self.hold + env.step_dt, 0.0)'
    assert needle in source
    observer = '''linear_speed = data.root_lin_vel_w[:, :2].norm(dim=1)
    angular_speed = data.root_ang_vel_b.norm(dim=1)
    linear_quiet = linear_speed < 0.15
    angular_quiet = angular_speed < 0.4
    contact_height_ok = ((centers[..., 2] - goal_world_z[:, None]).abs() < 0.02).all(dim=1)
    env._gate_diagnostic = {
        'gates': torch.stack((all_risers, goal_contacts, landed, linear_quiet, angular_quiet, upright, within_lane, standing_height), dim=1).clone(),
        'stable': stable.clone(), 'reached': reached_goal.clone(),
        'both_loaded': loaded.all(dim=1).clone(), 'height_ok': contact_height_ok.clone(),
        'linear_speed': linear_speed.clone(), 'angular_speed': angular_speed.clone(),
        'root_x': root_x.clone(), 'hold_next': torch.where(stable, self.hold + env.step_dt, 0.0).clone(),
    }
    self.hold = torch.where(stable, self.hold + env.step_dt, 0.0)'''
    namespace = dict(sc.__dict__)
    exec(source.replace(needle, observer), namespace)
    sc.StairTraversalSuccess.__call__ = namespace['__call__']
    cfg = parse_env_cfg('Unitree-G1-29dof-Velocity', device='cuda:0', num_envs=128)
    cfg.seed = 42
    cfg.commands.base_velocity.debug_vis = False
    raw = gym.make('Unitree-G1-29dof-Velocity', cfg=cfg)
    env = RslRlVecEnvWrapper(raw)
    e = env.unwrapped
    agent = load_cfg_from_registry('Unitree-G1-29dof-Velocity', 'rsl_rl_cfg_entry_point')
    runner = CurriculumOnPolicyRunner(env, agent.to_dict(), log_dir=None, device='cuda:0')
    runner.load(str(checkpoint), load_optimizer=False)
    policy = runner.alg.policy if hasattr(runner.alg, 'policy') else runner.alg.actor_critic
    stair = sc.stair_env_mask(e)
    # One original A-stage episode per stair environment. Later reset episodes are censored.
    e._stair_course_state['stats'] = sc._fresh_stats()
    e._stair_course_state['stable_batches'] = 0
    e._stair_course_state['bad_batches'] = 0
    ids = stair.nonzero().flatten()
    sampled = torch.arange(e.num_envs, device=e.device) % 2 == 0
    modes = torch.where(sampled, 0, 1)
    active = stair.clone()
    n, k = e.num_envs, len(gate_names)
    all_count = torch.zeros(n, k, device=e.device)
    post_count = all_count.clone()
    observed = torch.zeros(n, device=e.device)
    post_steps = observed.clone()
    post_both_loaded = observed.clone()
    post_height_ok = observed.clone()
    ever = torch.zeros(n, k, dtype=torch.bool, device=e.device)
    run = torch.zeros(n, k, device=e.device)
    max_run = run.clone()
    hold_max = observed.clone()
    arrived = torch.zeros(n, dtype=torch.bool, device=e.device)
    first_cross = torch.full((n,), -1., device=e.device)
    first_arrive = first_cross.clone()
    # Shadow counterfactuals remove one conjunct; actual commands/physics unchanged.
    shadow_run = torch.zeros(n, k, device=e.device)
    shadow_max = shadow_run.clone()
    records = {}
    initial_origin = e.scene.env_origins.clone()
    initial_root = e.scene['robot'].data.root_pos_w.clone()
    q = e.scene['robot'].data.root_quat_w.clone()
    yaw = torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2))
    velocity_samples = [[], []]
    angular_samples = [[], []]
    # Capture episode outcomes before termination and success buffers reset.
    original_reset = e._reset_idx
    def observed_reset(reset_ids):
        for idx in reset_ids.tolist():
            if bool(active[idx]):
                records[idx] = {
                    'success': bool(e.termination_manager.get_term('stair_success')[idx] and not e.termination_manager.terminated[idx]),
                    'failure': bool(e.termination_manager.terminated[idx]),
                    'timeout': bool(e.termination_manager.get_term('time_out')[idx]),
                    'end_seconds': float(e.episode_length_buf[idx]*e.step_dt),
                    'base_height_failure': bool(e.termination_manager.get_term('base_height')[idx]),
                    'orientation_failure': bool(e.termination_manager.get_term('bad_orientation')[idx]),
                    'outside_failure': bool(e.termination_manager.get_term('out_of_course')[idx]),
                }
        original_reset(reset_ids)
    e._reset_idx = observed_reset
    from isaaclab.utils.warp import raycast_mesh
    offsets = torch.linspace(0, 3, 301, device=e.device)
    rays = initial_origin[ids,None,:].repeat(1,len(offsets),1)
    rays[:,:,0] += offsets
    rays[:,:,2] += 2
    directions = torch.zeros_like(rays); directions[:,:,2] = -1
    hits = raycast_mesh(rays, directions, e.scene.sensors['height_scanner'].meshes['/World/ground'])[0]
    edge_i = ((hits[:,:,2]-hits[:,:1,2]).abs()>.025).float().argmax(dim=1)
    distance = hits[torch.arange(len(ids),device=e.device),edge_i,0] - initial_root[ids,0]
    obs = env.get_observations()
    start = time.time()
    with torch.inference_mode():
        for step in range(2100):
            action = policy.act(obs)
            mean = policy.act_inference(obs)
            action[~sampled] = mean[~sampled]
            obs, reward, done, extra = env.step(action)
            d = e._gate_diagnostic
            g = d['gates']
            # Must exactly match production conjunction at every observed step.
            assert torch.equal(g.all(dim=1) & stair, d['stable'])
            assert torch.isfinite(reward).all()
            t = (step+1)*e.step_dt
            first_cross = torch.where(active & (first_cross<0) & (d['root_x']>=3.), t, first_cross)
            first_arrive = torch.where(active & (first_arrive<0) & d['reached'], t, first_arrive)
            arrived |= active & d['reached']
            context = active & arrived
            all_count += g * active[:,None]
            post_count += g * context[:,None]
            observed += active
            post_steps += context
            post_both_loaded += d['both_loaded'] & context
            post_height_ok += d['height_ok'] & context
            ever |= g & active[:,None]
            run = torch.where(g & active[:,None], run+e.step_dt, 0.)
            max_run = torch.maximum(max_run, run)
            hold_max = torch.maximum(hold_max, torch.where(active,d['hold_next'],0.))
            # Without one gate, would all remaining gates hold continuously for 0.5s?
            for j in range(k):
                other = torch.cat((g[:,:j],g[:,j+1:]),dim=1).all(dim=1) & active
                shadow_run[:,j] = torch.where(other,shadow_run[:,j]+e.step_dt,0.)
            shadow_max = torch.maximum(shadow_max, shadow_run)
            for mode in (0,1):
                mask = context & (modes==mode)
                velocity_samples[mode].extend(d['linear_speed'][mask].cpu().tolist())
                angular_samples[mode].extend(d['angular_speed'][mask].cpu().tolist())
            active &= ~done.bool()
            if (step+1)%500==0:
                print('PROGRESS',step+1,'remaining',int(active.sum()),'seconds',round(time.time()-start,1),flush=True)
            if not active.any(): break
    rows = []
    for j, idx in enumerate(ids.tolist()):
        assert idx in records, 'Incomplete episode must not count as failure'
        row = {'env_id':idx,'mode':'sampled' if bool(sampled[idx]) else 'mean',
               'column':int(e.scene.terrain.terrain_types[idx]),'initial_yaw_degrees':float(torch.rad2deg(yaw[idx])),
               'facing':'front' if bool(torch.cos(yaw[idx])>=0) else 'back',
               'distance_to_first_edge_m':float(distance[j]),
               'first_cross_seconds':float(first_cross[idx]),'first_arrive_seconds':float(first_arrive[idx]),
               'observed_steps':float(observed[idx]),'post_arrival_steps':float(post_steps[idx]),
               'post_arrival_both_loaded_steps':float(post_both_loaded[idx]),
               'post_arrival_contact_height_ok_steps':float(post_height_ok[idx]),
               'max_all_conditions_hold_seconds':float(hold_max[idx]),
               **records[idx]}
        row['gates'] = {name:{'ever':bool(ever[idx,j]),'post_arrival_pass_steps':float(post_count[idx,j]),
                              'max_hold_seconds':float(max_run[idx,j]),
                              'counterfactual_success_without_gate':bool(shadow_max[idx,j]>=.5-1e-6)}
                        for j,name in enumerate(gate_names)}
        rows.append(row)
    result={'checkpoint':str(checkpoint),'seed':42,'num_envs':128,'stair_envs':len(ids),
            'wall_seconds':round(time.time()-start,1),'dt':e.step_dt,'policy_std_mean':float(policy.std.mean()),
            'protocol':'one completed A-stage episode per stair environment; alternating sampled/mean actions; observation noise and terrain unchanged; no learning; checkpoint stats cleared in memory only',
            'conditions':gate_names,'rows':rows}
    for mode in (0,1):
        def quantiles(a):
            v=torch.tensor(a)
            return {'p50':float(v.quantile(.5)),'p90':float(v.quantile(.9)),'p95':float(v.quantile(.95))} if len(a) else {}
        result['sampled' if mode==0 else 'mean']={'post_arrival_planar_speed':quantiles(velocity_samples[mode]),
                                                'post_arrival_total_angular_speed':quantiles(angular_samples[mode])}
    (output/'raw_results.json').write_text(json.dumps(result,indent=2))
    print('SUCCESS_GATE_TEST_PASSED',len(rows),'completed stair episodes',flush=True)
    env.close()
except Exception:
    import traceback,os
    traceback.print_exc();os._exit(1)
finally:
    app.close()
