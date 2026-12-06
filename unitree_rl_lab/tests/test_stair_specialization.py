"""Actual meshes, stage decisions, and success/stop logic on CPU tensors."""
import ast
import math
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
TASK=ROOT/'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion'


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m


plan=load_module('_stairs_test.stair_training',TASK/'stair_training.py')
old=load_module('_stairs_test.mdp.curriculums',TASK/'mdp/curriculums.py')
managers=ModuleType('isaaclab.managers')
class ManagerBase:
    def __init__(self,cfg,env):self.cfg,self._env=cfg,env
managers.ManagerTermBase=ManagerBase
managers.SceneEntityCfg=SimpleNamespace
commands=ModuleType('_stairs_test.mdp.commands.velocity_command')
class CommandBase:
    def _update_command(self):pass
commands.EpisodeVelocityCommand=CommandBase
with patch.dict(sys.modules,{'isaaclab.managers':managers,
                            '_stairs_test.mdp.commands.velocity_command':commands}):
    mdp=load_module('_stairs_test.mdp.stair_curriculum',TASK/'mdp/stair_curriculum.py')


def surface_height(meshes,x,y):
    return max(m.bounds[1,2] for m in meshes if m.bounds[0,0]<x<m.bounds[1,0]
               and m.bounds[0,1]<y<m.bounds[1,1])


class GeometryTests(unittest.TestCase):
    def test_all_25_stages_mesh_direction_risers_and_platform(self):
        self.assertEqual(len(plan.STAGES),25)
        for level,stage in enumerate(plan.STAGES):
            for col in (0,1):
                cfg=SimpleNamespace(size=(10.,6.),column=col,seed=42)
                meshes,origin=plan.staged_stair_mesh((level+.37)/25,cfg)
                g=plan.stage_geometry(level,col)
                self.assertAlmostEqual(surface_height(meshes,origin[0],origin[1]),origin[2])
                self.assertAlmostEqual(surface_height(meshes,g['goal_x'],3),g['goal_z'])
                self.assertTrue(all(np.isfinite(m.vertices).all() for m in meshes))
                prior=origin[2]
                for i in range(stage.steps):
                    x=3+i*stage.tread+.01
                    h=surface_height(meshes,x,3)
                    self.assertAlmostEqual(h-prior,g['height']*(1 if g['direction']=='up' else -1))
                    prior=h
                self.assertGreaterEqual(g['platform_end_x']-g['last_edge_x'],1.5)

    def test_zero_yaw_command_has_finite_tracking_reward(self):
        path=ROOT.parent/'IsaacLab/source/isaaclab/isaaclab/envs/mdp/rewards.py'
        tree=ast.parse(path.read_text())
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='track_ang_vel_z_exp')
        module=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
        ast.fix_missing_locations(module)
        ns={'torch':torch,'SceneEntityCfg':lambda name:SimpleNamespace(name=name)}
        exec(compile(module,'yaw_reward','exec'),ns)
        env=SimpleNamespace(scene={'robot':SimpleNamespace(data=SimpleNamespace(root_ang_vel_b=torch.zeros(2,3)))},
                            command_manager=SimpleNamespace(get_command=lambda name:torch.zeros(2,3)))
        value=ns['track_ang_vel_z_exp'](env,command_name='base_velocity',std=.5,res_scale=.4)
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue((value==4).all())

    def test_random_heights_reproducible_and_in_range(self):
        for level,stage in enumerate(plan.STAGES):
            a=plan.stage_geometry(level,0,42)
            self.assertEqual(a,plan.stage_geometry(level,0,42))
            self.assertTrue(stage.height_min<=a['height']<=stage.height_max)
            self.assertNotEqual(a['height'],plan.stage_geometry(level,0,43)['height'])
        final=plan.stage_geometry(24,0)
        self.assertEqual(final['steps'],4)
        self.assertEqual(final['tread'],.25)
        self.assertTrue(.095<=final['height']<=.105)

    def test_d_and_e_return_to_mastered_low_height_before_f(self):
        for level in (12,13,14,15):
            self.assertEqual(plan.STAGES[level].height_min,.045)
            self.assertEqual(plan.STAGES[level].height_max,.055)
        self.assertEqual([plan.STAGES[x].steps for x in (12,14,15)],[2,3,4])
        self.assertTrue(all(s.tread==.6 for s in plan.STAGES[16:21]))
        self.assertEqual([s.tread for s in plan.STAGES[21:]],[.5,.4,.3,.25])


class Scene(dict):
    @property
    def sensors(self):return self
    @property
    def env_origins(self):return self.terrain.env_origins


def environment(level=0,n=8):
    origins=torch.tensor([[[i*10+1.5,3+col*6,plan.stage_geometry(i,col)['spawn_z']]
                           for col in (0,1)] for i in range(25)])
    types=torch.arange(n)%2
    levels=torch.full((n,),level,dtype=torch.long)
    terrain=SimpleNamespace(terrain_origins=origins,terrain_types=types,terrain_levels=levels,
                            env_origins=origins[levels,types].clone(),
                            cfg=SimpleNamespace(terrain_generator=SimpleNamespace(seed=42)))
    success=torch.ones(n,dtype=torch.bool)
    terms={'stair_success':success}
    data=SimpleNamespace(root_pos_w=terrain.env_origins.clone(),
                         root_quat_w=torch.tensor([1.,0.,0.,0.]).repeat(n,1),
                         body_link_pos_w=torch.zeros(n,2,3),root_lin_vel_w=torch.zeros(n,3),
                         root_ang_vel_b=torch.zeros(n,3),projected_gravity_b=torch.tensor([0.,0.,-1.]).repeat(n,1))
    env=SimpleNamespace(num_envs=n,device='cpu',step_dt=.02,common_step_counter=1000,
                        episode_length_buf=torch.ones(n,dtype=torch.long)*1000,reset_buf=torch.ones(n,dtype=torch.bool),
                        scene=Scene(robot=SimpleNamespace(data=data)),
                        termination_manager=SimpleNamespace(terminated=torch.zeros(n,dtype=torch.bool),get_term=lambda key:terms[key]),
                        command_manager=SimpleNamespace(get_term=lambda key:SimpleNamespace(mean_tracking_error=lambda metric,ids:torch.zeros(len(ids)))))
    env.scene.terrain=terrain
    for name in ('left_ground_contact','right_ground_contact'):
        env.scene[name]=SimpleNamespace(data=SimpleNamespace(contact_pos_w=torch.zeros(n,1,1,3),
                                                            force_matrix_w=torch.tensor([0.,0.,100.]).repeat(n,1,1,1)))
    return env,terms


class StageTests(unittest.TestCase):
    def batch(self,env):
        env.common_step_counter+=1000
        return mdp.stair_levels_progression(env,slice(None),min_episodes_per_direction=4)

    def test_actual_success_required_not_only_timeout_survival(self):
        env,terms=environment()
        terms['stair_success'].zero_()
        for _ in range(5):self.batch(env)
        self.assertEqual(mdp.get_stair_course_state(env)['level'],0)
        terms['stair_success'].fill_(True)
        for _ in range(3):self.batch(env)
        self.assertEqual(mdp.get_stair_course_state(env)['level'],1)

    def test_both_directions_must_pass_and_failures_demote(self):
        env,terms=environment(12)
        state=mdp.get_stair_course_state(env);state['level']=12
        mdp.set_stair_course_state(env,state)
        terms['stair_success'][env.scene.terrain.terrain_types==1]=False
        for _ in range(2):self.batch(env)
        self.assertEqual(mdp.get_stair_course_state(env)['level'],11)
        terms['stair_success'].fill_(True)
        for _ in range(3):self.batch(env)
        self.assertEqual(mdp.get_stair_course_state(env)['level'],12)

    def test_running_old_stage_episodes_not_teleported_or_counted(self):
        env,terms=environment()
        self.batch(env);self.batch(env)
        env.reset_buf[4:]=False
        self.batch(env)
        self.assertTrue((env.scene.terrain.terrain_levels[:4]==1).all())
        self.assertTrue((env.scene.terrain.terrain_levels[4:]==0).all())
        env.reset_buf[:4]=False;env.reset_buf[4:]=True
        self.batch(env)
        self.assertEqual(mdp.get_stair_course_state(env)['stats']['episodes'],[0.,0.])

    def test_final_stage_caps_without_unbounded_success_counter(self):
        env,_=environment(24)
        state=mdp.get_stair_course_state(env);state["level"]=24
        mdp.set_stair_course_state(env,state)
        for _ in range(10):self.batch(env)
        self.assertEqual(mdp.get_stair_course_state(env)["level"],24)
        self.assertEqual(mdp.get_stair_course_state(env)["stable_batches"],3)
        self.assertEqual(mdp.stair_course_log(env)["final_stage_mastered"],1)

    def test_eight_columns_provide_distinct_reproducible_flights(self):
        heights=[plan.stage_geometry(24,col)["height"] for col in range(8)]
        self.assertEqual(len(set(heights)),8)
        self.assertTrue(all(.095<=h<=.105 for h in heights))

    def test_stage_record_restores_current_level(self):
        env,_=environment();state=mdp.get_stair_course_state(env)
        state['level']=20;state['stable_batches']=2
        mdp.set_stair_course_state(env,state)
        self.assertTrue((env.scene.terrain.terrain_levels==20).all())
        self.assertEqual(mdp.stair_course_log(env)['stable_batches'],2)


class SuccessTests(unittest.TestCase):
    def setUp(self):
        self.env,_=environment()
        self.cfg=SimpleNamespace(name='robot',body_ids=[0,1])
        self.term=mdp.StairTraversalSuccess(SimpleNamespace(),self.env)

    def place_on_riser(self,number):
        g=mdp.course_geometry(self.env)
        o=self.env.scene.env_origins if hasattr(self.env.scene,'env_origins') else self.env.scene.terrain.env_origins
        data=self.env.scene['robot'].data
        sign=torch.where(g['direction']==0,1.,-1.)
        z=o[:,2]+sign*number*g['height']
        data.root_pos_w[:]=o
        data.root_pos_w[:,0]+=g['goal_x']-1.5+.05
        data.root_pos_w[:,2]=z+.78
        data.body_link_pos_w[:]=data.root_pos_w[:,None,:]
        data.body_link_pos_w[...,2]=z[:,None]+.035
        for name in ('left_ground_contact','right_ground_contact'):
            self.env.scene[name].data.contact_pos_w[:,0,0,:]=data.root_pos_w
            self.env.scene[name].data.contact_pos_w[:,0,0,2]=z

    def step(self,n):
        for _ in range(n):
            self.env.common_step_counter+=1
            value=self.term(self.env,self.cfg)
        return value

    def test_destination_requires_stable_half_second_not_just_crossing(self):
        self.place_on_riser(1)
        self.assertFalse(self.step(24).any())
        self.assertTrue(self.step(1).all())
        self.term.reset();self.env.scene['robot'].data.root_lin_vel_w[:,0]=.5
        self.assertFalse(self.step(30).any())

    def test_skipping_intermediate_riser_is_not_success(self):
        self.env,_=environment(12)
        self.term=mdp.StairTraversalSuccess(SimpleNamespace(),self.env)
        self.place_on_riser(2)
        self.assertFalse(self.step(30).any())
        self.place_on_riser(1);self.step(1)
        self.place_on_riser(2)
        self.assertTrue(self.step(25).all())

    def test_braking_drift_allowed_only_inside_landing(self):
        self.place_on_riser(1)
        self.env._stair_stop_mask=torch.ones(self.env.num_envs,dtype=torch.bool)
        self.env.scene["robot"].data.root_pos_w[:,0]-=.3
        self.assertTrue(self.step(25).all())
        self.env.scene["robot"].data.root_pos_w[:,0]-=1.
        self.assertFalse(self.step(1).any())

    def test_collapsed_body_at_destination_is_not_standing_success(self):
        self.place_on_riser(1)
        self.env.scene["robot"].data.root_pos_w[:,2]-=.5
        self.assertFalse(self.step(30).any())

    def test_stop_at_destination_is_hysteretic_and_resets(self):
        command=mdp.StairTrainingVelocityCommand.__new__(mdp.StairTrainingVelocityCommand)
        command._env=self.env
        command.vel_command_b=torch.ones(self.env.num_envs,3)*.2
        command._stair_speed=torch.ones(self.env.num_envs)*.2
        self.place_on_riser(1)
        command._update_command()
        self.assertTrue((command.vel_command_b==0).all())
        self.env.scene['robot'].data.root_pos_w[:,0]-=.1
        command._update_command()
        self.assertTrue(self.env._stair_stop_mask.all())
        self.term.reset()
        self.assertFalse(self.env._stair_stop_mask.any())
        command._update_command()
        self.assertTrue((command.vel_command_b[:,0] == .2).all())


class TraversalTests(unittest.TestCase):
    place_on_riser = SuccessTests.place_on_riser
    def setUp(self):
        SuccessTests.setUp(self)
        self.place_on_riser(1)
        self.env.scene['robot'].data.root_ang_vel_b[:,2]=.8
        self.env.scene['robot'].data.root_lin_vel_w[:,0]=.2

    def step(self,n):
        for _ in range(n):
            self.env.common_step_counter+=1
            value=self.term(self.env,self.cfg,success_mode='traversal')
        return value

    def load(self,left,right):
        for name,value in [('left_ground_contact',left),('right_ground_contact',right)]:
            self.env.scene[name].data.force_matrix_w[:,:,0,2]=100. if value else 0.

    def test_balanced_traversal_is_separate_from_strict_stationary_standing(self):
        self.assertFalse(self.step(99).any())
        self.assertTrue(self.step(1).all())
        self.assertTrue(self.term.traversed_seen.all())
        self.assertFalse(self.term.strict_seen.any())

    def test_alternating_real_support_counts_without_simultaneous_double_support(self):
        for _ in range(11):
            self.load(True,False);self.step(5)
            self.load(False,True);value=self.step(5)
        self.assertTrue(value.all())
        self.assertFalse(self.term.strict_seen.any())

    def test_one_foot_hover_and_quick_taps_cannot_complete(self):
        self.load(True,False)
        self.assertFalse(self.step(120).any())
        for _ in range(10):
            self.load(True,True);self.step(1)
            self.load(True,False);value=self.step(5)
        self.assertFalse(value.any())

    def test_flight_and_fast_motion_do_not_count_as_safe_platform_dwell(self):
        self.load(False,False)
        self.assertFalse(self.step(120).any())
        self.assertFalse(self.term.traversed_seen.any())
        self.load(True,True)
        self.env.scene['robot'].data.root_lin_vel_w[:,0]=.5
        self.assertFalse(self.step(120).any())

    def test_leaving_or_collapsing_on_platform_prevents_completion(self):
        self.env.scene['robot'].data.root_pos_w[:,0]-=1.
        self.assertFalse(self.step(120).any())
        self.place_on_riser(1)
        self.env.scene['robot'].data.root_pos_w[:,2]-=.5
        self.assertFalse(self.step(120).any())

    def test_reset_clears_contact_history_and_episode_metrics(self):
        self.step(100);self.term.reset()
        self.assertFalse(self.term.platform_qualified.any())
        self.assertFalse(self.term.arrived_seen.any())
        self.assertFalse(self.term.traversed_seen.any())
        self.assertFalse(self.term.strict_seen.any())
        self.assertFalse(self.step(1).any())

    def test_traversal_mode_still_requires_every_intermediate_riser(self):
        self.env,_=environment(12)
        self.term=mdp.StairTraversalSuccess(SimpleNamespace(),self.env)
        self.place_on_riser(2)
        self.assertFalse(self.step(120).any())
        self.place_on_riser(1);self.step(1)
        self.place_on_riser(2)
        self.assertTrue(self.step(120).all())


class MixedTerrainTests(unittest.TestCase):
    def mixed_env(self):
        env,terms=environment()
        env.cfg=SimpleNamespace(stair_terrain_columns=(1,))
        return env,terms

    def test_restore_stage_only_changes_stair_assignments(self):
        env,_=self.mixed_env()
        mask=mdp.stair_env_mask(env)
        env.scene.terrain.terrain_levels[~mask]=7
        state=mdp.get_stair_course_state(env);state['level']=12
        mdp.set_stair_course_state(env,state)
        self.assertTrue((env.scene.terrain.terrain_levels[~mask]==7).all())
        self.assertTrue((env.scene.terrain.terrain_levels[mask]==12).all())

    def test_normal_curriculum_and_stair_statistics_are_separate(self):
        env,_=self.mixed_env()
        mask=mdp.stair_env_mask(env)
        received=[]
        def ordinary(e,ids,ratio,yaw,demotion):
            received.append(ids.clone())
            self.assertEqual((ratio,yaw,demotion),(.9,.50,.60))
            e.scene.terrain.terrain_levels[ids]+=1
        with patch.object(mdp,'terrain_levels_tracking',ordinary):
            mdp.stair_levels_progression(env,slice(None))
        self.assertTrue(torch.equal(received[0],(~mask).nonzero().flatten()))
        self.assertTrue((env.scene.terrain.terrain_levels[~mask]==1).all())
        self.assertTrue((env.scene.terrain.terrain_levels[mask]==0).all())
        self.assertEqual(mdp.get_stair_course_state(env)['stats']['episodes'],[4.,0.])

    def test_normal_timeout_20_stair_timeout_40(self):
        env,_=self.mixed_env();mask=mdp.stair_env_mask(env)
        env.episode_length_buf.fill_(999)
        self.assertFalse(mdp.mixed_terrain_time_out(env).any())
        env.episode_length_buf.fill_(1000)
        self.assertTrue(torch.equal(mdp.mixed_terrain_time_out(env),~mask))
        env.episode_length_buf.fill_(2000)
        self.assertTrue(mdp.mixed_terrain_time_out(env).all())

    def test_normal_terrain_never_gets_stair_success_or_outside_failure(self):
        env,_=self.mixed_env();mask=mdp.stair_env_mask(env)
        term=mdp.StairTraversalSuccess(SimpleNamespace(),env)
        env.scene['robot'].data.root_pos_w[:,0]-=20
        self.assertTrue(torch.equal(mdp.stair_out_of_course(env),mask))
        # Exercise the full destination/hold logic, not just a static mask.
        helper=SuccessTests();helper.env=env;helper.term=term
        helper.cfg=SimpleNamespace(name='robot',body_ids=[0,1])
        helper.place_on_riser(1)
        self.assertTrue(torch.equal(helper.step(25),mask))

    def test_normal_commands_untouched_and_stair_stop_latched(self):
        env,_=self.mixed_env();mask=mdp.stair_env_mask(env)
        cmd=mdp.StairTrainingVelocityCommand.__new__(mdp.StairTrainingVelocityCommand)
        cmd._env=env;cmd.vel_command_b=torch.tensor([-.2,.1,.3]).repeat(env.num_envs,1)
        cmd._stair_speed=torch.full((env.num_envs,),.23)
        expected=cmd.vel_command_b[~mask].clone()
        g=mdp.course_geometry(env)
        env.scene['robot'].data.root_pos_w[:,0]+=g['goal_x']-1.5+.1
        cmd._update_command()
        self.assertTrue(torch.equal(cmd.vel_command_b[~mask],expected))
        self.assertTrue((cmd.vel_command_b[mask]==0).all())
        self.assertTrue(torch.equal(env._stair_stop_mask,mask))

    def test_segment_switch_does_not_change_stair_speed_or_clear_stop(self):
        env,_=self.mixed_env();mask=mdp.stair_env_mask(env)
        cmd=mdp.StairTrainingVelocityCommand.__new__(mdp.StairTrainingVelocityCommand)
        cmd._env=env;cmd.num_envs=env.num_envs;cmd.device='cpu'
        cmd.vel_command_b=torch.zeros(env.num_envs,3)
        cmd.command_counter=torch.zeros(env.num_envs,dtype=torch.long)
        cmd.is_standing_env=torch.ones(env.num_envs,dtype=torch.bool)
        cmd.is_heading_env=cmd.is_standing_env.clone()
        def sampled(self,ids):self.vel_command_b[ids]=torch.tensor([-.1,.2,-.3])
        with patch.object(CommandBase,'_resample_command',sampled,create=True):
            ids=torch.arange(env.num_envs)
            cmd._resample_command(ids)
            first=cmd._stair_speed.clone()
            env._stair_stop_mask=mask.clone()
            cmd.command_counter.fill_(1)
            cmd._resample_command(ids)
        self.assertTrue(torch.equal(first,cmd._stair_speed))
        self.assertTrue(torch.equal(env._stair_stop_mask,mask))
        self.assertTrue(torch.allclose(cmd.vel_command_b[mask,0],torch.full_like(cmd.vel_command_b[mask,0],.7)))
        self.assertTrue((cmd.vel_command_b[mask,1:]==0).all())
        self.assertTrue((cmd.vel_command_b[~mask]==torch.tensor([-.1,.2,-.3])).all())
        self.assertFalse(cmd.is_standing_env[mask].any())

    def test_speed_and_push_curriculum_exclude_stair_ids(self):
        env,_=self.mixed_env();ids=torch.arange(env.num_envs)
        selected=old._ordinary_curriculum_ids(env,ids)
        self.assertTrue(torch.equal(selected,ids[~mdp.stair_env_mask(env)]))


    def test_velocity_gate_keeps_20_second_reward_normalization(self):
        env,_=self.mixed_env();mask=mdp.stair_env_mask(env)
        env.max_episode_length_s=40.
        ranges=SimpleNamespace(lin_vel_x=(-.1,.1),lin_vel_y=(-.1,.1),ang_vel_z=(-.1,.1))
        limits=SimpleNamespace(lin_vel_x=(-1.,1.),lin_vel_y=(-1.,1.),ang_vel_z=(-1.,1.))
        cmd=SimpleNamespace(cfg=SimpleNamespace(ranges=ranges,limit_ranges=limits),
                            mean_tracking_error=lambda key,ids:torch.zeros(len(ids)))
        env.command_manager=SimpleNamespace(get_term=lambda key:cmd)
        # Ordinary yaw reward 0.3 * 20s, while stair rewards are arbitrary.
        sums=torch.full((env.num_envs,),6.)
        sums[mask]=0.
        env.reward_manager=SimpleNamespace(_episode_sums={'track_ang_vel_z':sums},
                                          get_term_cfg=lambda key:SimpleNamespace(weight=.3))
        with patch.object(old,'_MIN_EPISODES_PER_UPDATE',4):
            old.ang_vel_cmd_levels(env,slice(None))
        state=old._get_state(env)
        self.assertAlmostEqual(state['ang_stats']['last_reward'],.3,places=6)
        self.assertEqual(state['ang_update_count'],1)
        self.assertEqual(list(cmd.cfg.ranges.ang_vel_z),[-.2,.2])

    def test_push_event_excludes_stairs_after_push_curriculum_upgrades(self):
        env,_=self.mixed_env();mask=mdp.stair_env_mask(env)
        tree=ast.parse((TASK/'robots/g1/29dof/velocity_env_cfg.py').read_text())
        event=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='push_robot_by_velocity_curriculum')
        calls=[]
        api=SimpleNamespace(stair_env_mask=mdp.stair_env_mask,get_push_velocity_limit=lambda env:.5,
                            push_by_setting_velocity=lambda env,ids,**kw:calls.append(ids.clone()))
        ns={'torch':torch,'mdp':api}
        exec(compile(ast.Module(body=[event],type_ignores=[]),'push_event','exec'),ns)
        ns['push_robot_by_velocity_curriculum'](env,slice(None))
        self.assertTrue(torch.equal(calls[0],(~mask).nonzero().flatten()))
        ns['push_robot_by_velocity_curriculum'](env,mask.nonzero().flatten())
        self.assertEqual(len(calls),1)

    def test_spawn_reset_preserves_normal_distribution_and_points_stairs_forward(self):
        env,_=self.mixed_env();mask=mdp.stair_env_mask(env)
        calls=[]
        event=ModuleType('isaaclab.envs.mdp.events')
        event.reset_root_state_uniform=lambda env,ids,**kw:calls.append((ids.clone(),kw))
        pose={'x':(-.5,.5),'y':(-.5,.5),'yaw':(-3.14,3.14)}
        with patch.dict(sys.modules,{'isaaclab.envs.mdp.events':event}), \
             patch.object(torch,'rand',return_value=torch.tensor([.1,.9,.2,.8])):
            mdp.reset_base_with_stair_spawn(env,slice(None),pose_range=pose,velocity_range={})
        self.assertTrue(torch.equal(calls[0][0],(~mask).nonzero().flatten()))
        self.assertEqual(calls[0][1]['pose_range'],pose)
        stair_ids=mask.nonzero().flatten()
        self.assertTrue(torch.equal(calls[1][0],stair_ids[torch.tensor([1,3])]))
        self.assertTrue(torch.equal(calls[2][0],stair_ids[torch.tensor([0,2])]))
        self.assertEqual(calls[1][1]['pose_range']['yaw'],(-math.pi/4,math.pi/4))
        self.assertEqual(calls[2][1]['pose_range']['yaw'],(3*math.pi/4,5*math.pi/4))


    def test_heading_commands_preserve_speed_and_move_toward_stairs(self):
        angles=torch.tensor([0.,math.pi/4,-math.pi/4,math.pi,3*math.pi/4,5*math.pi/4])
        quat=torch.zeros(len(angles),4)
        quat[:,0]=torch.cos(angles/2);quat[:,3]=torch.sin(angles/2)
        command=mdp.stair_velocity_in_heading_frame(quat,.7)
        self.assertTrue(torch.allclose(command[:,:2].norm(dim=1),torch.full_like(angles,.7)))
        self.assertTrue((command[:3,0]>0).all())
        self.assertTrue((command[3:,0]<0).all())
        world_x=command[:,0]*torch.cos(angles)-command[:,1]*torch.sin(angles)
        world_y=command[:,0]*torch.sin(angles)+command[:,1]*torch.cos(angles)
        self.assertTrue(torch.allclose(world_x,torch.full_like(angles,.7),atol=1e-6))
        self.assertTrue(torch.allclose(world_y,torch.zeros_like(angles),atol=1e-6))
        self.assertFalse(command[:,2].any())

    def test_old_motion_statistics_reset_without_losing_stage(self):
        env,_=self.mixed_env()
        state=mdp.get_stair_course_state(env)
        state.pop('motion_protocol')
        state.update(level=12,stable_batches=2,bad_batches=1,last_batch_available=[True,True])
        state['stats']['episodes']=[250.,250.]
        mdp.set_stair_course_state(env,state)
        restored=mdp.get_stair_course_state(env)
        self.assertEqual(restored['level'],12)
        self.assertEqual(restored['stable_batches'],0)
        self.assertEqual(restored['stats']['episodes'],[0.,0.])
        self.assertEqual(restored['last_batch_available'],[False,False])
        self.assertEqual(restored['motion_protocol']['speed'],.7)


    def test_arrival_traversal_and_strict_rates_are_independent(self):
        env,terms=environment()
        env._stair_episode_status={'arrived':torch.ones(8,dtype=torch.bool),
                                    'traversed':torch.tensor([True]*4+[False]*4),
                                    'strict_stand':torch.zeros(8,dtype=torch.bool)}
        terms['stair_success'][:4]=True;terms['stair_success'][4:]=False
        log=mdp.stair_levels_progression(env,slice(None),min_episodes_per_direction=4)
        self.assertEqual(log['up/arrival_rate'],1.)
        self.assertEqual(log['up/traversal_rate'],.5)
        self.assertEqual(log['up/strict_stand_rate'],0.)
        self.assertEqual(log['up/success_rate'],.5)

    def test_old_success_definition_discards_pending_batch_and_preserves_level(self):
        env,_=self.mixed_env()
        state=mdp.get_stair_course_state(env);state.pop('evaluation_protocol')
        state.update(level=12,stable_batches=2)
        state['stats']['episodes']=[250.,250.]
        mdp.set_stair_course_state(env,state)
        restored=mdp.get_stair_course_state(env)
        self.assertEqual(restored['level'],12)
        self.assertEqual(restored['evaluation_protocol'],2)
        self.assertEqual(restored['stats']['episodes'],[0.,0.])
        self.assertEqual(restored['stable_batches'],0)


if __name__=='__main__':unittest.main()
