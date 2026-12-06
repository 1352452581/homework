import ast
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile
import warnings
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('action_noise_tested', ROOT / 'source/unitree_rl_lab/unitree_rl_lab/utils/action_noise.py')
noise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(noise)


class ActionNoiseTests(unittest.TestCase):
    def algorithm(self, kind='scalar'):
        policy = torch.nn.Module()
        policy.actor = torch.nn.Linear(2, 3)
        policy.critic = torch.nn.Linear(2, 1)
        policy.noise_std_type = kind
        parameter = torch.nn.Parameter(torch.tensor([.4, .6, .8]))
        if kind == 'log':
            parameter = torch.nn.Parameter(parameter.detach().log())
        policy.register_parameter('log_std' if kind == 'log' else 'std', parameter)
        optimizer = torch.optim.Adam(policy.parameters(), lr=.001)
        sum(p.square().sum() for p in policy.parameters()).backward()
        optimizer.step()
        return SimpleNamespace(policy=policy, optimizer=optimizer), parameter

    def test_only_noise_parameter_and_its_optimizer_slots_change(self):
        alg, p = self.algorithm()
        before = {n:v.detach().clone() for n,v in alg.policy.named_parameters()}
        other_state = {q:copy.deepcopy(v) for q,v in alg.optimizer.state.items() if q is not p}
        marker = noise.reduce_action_std_once(alg, .7)
        self.assertTrue(torch.allclose(p, before['std'] * .7))
        self.assertNotIn(p, alg.optimizer.state)
        for n,q in alg.policy.named_parameters():
            if n != 'std':self.assertTrue(torch.equal(q, before[n]))
        for q,state in other_state.items():
            for k,v in state.items():
                self.assertTrue(torch.equal(v, alg.optimizer.state[q][k]))
        self.assertTrue(marker['noise_optimizer_state_cleared'])

    def test_disabled_scaling_preserves_parameters_and_optimizer_state(self):
        for kind in ('scalar', 'log'):
            alg, p = self.algorithm(kind)
            before = p.detach().clone()
            state = copy.deepcopy(alg.optimizer.state_dict())
            marker = noise.reduce_action_std_once(alg, 1.0)
            self.assertTrue(torch.equal(p, before))
            self.assertFalse(marker['applied'])
            self.assertFalse(marker['noise_optimizer_state_cleared'])
            for index, slots in state['state'].items():
                for name, value in slots.items():
                    self.assertTrue(torch.equal(value, alg.optimizer.state_dict()['state'][index][name]))

    def test_default_resume_keeps_loaded_std_and_optimizer_moments(self):
        alg, p = self.algorithm()
        with torch.no_grad():
            p.copy_(torch.tensor([.2, .3, .4]))
        runner = self.runner_class()(alg, self.runner_cfg())
        before = p.detach().clone()
        state = copy.deepcopy(alg.optimizer.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'legacy.pt')
            torch.save({'policy': alg.policy.state_dict(),
                        'optimizer': state, 'infos': None}, path)
            runner.load(path)
        self.assertTrue(torch.equal(p, before))
        self.assertFalse(runner._action_std_adjustment['applied'])
        for index, slots in state['state'].items():
            for name, value in slots.items():
                self.assertTrue(torch.equal(value, alg.optimizer.state_dict()['state'][index][name]))

    def test_resume_marker_prevents_repeated_shrink(self):
        alg,p = self.algorithm()
        marker = noise.reduce_action_std_once(alg,.7)
        once = p.detach().clone()
        restored = noise.reduce_action_std_once(alg,.7,marker)
        self.assertTrue(torch.equal(p,once))
        self.assertEqual(marker,restored)

    def test_log_std_has_same_effect(self):
        alg,p = self.algorithm('log')
        before = p.detach().exp()
        noise.reduce_action_std_once(alg,.7)
        self.assertTrue(torch.allclose(p.exp(),before*.7))

    def runner_class(self):
        source = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/utils/rsl_rl_runner.py'
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CurriculumOnPolicyRunner')

        class Base:
            def __init__(self, alg, cfg):
                self.alg, self.cfg = alg, cfg
                self.env = SimpleNamespace(unwrapped=SimpleNamespace(
                    cfg=SimpleNamespace(curriculum=None)))
                self.writer = None

            def save(self, path, infos):
                self.written = infos
                torch.save({'policy': self.alg.policy.state_dict(),
                            'optimizer': self.alg.optimizer.state_dict(), 'infos': infos}, path)

            def load(self, path, load_optimizer=True, map_location=None):
                data = torch.load(path, map_location='cpu', weights_only=False)
                self.alg.policy.load_state_dict(data['policy'])
                if load_optimizer:
                    self.alg.optimizer.load_state_dict(data['optimizer'])
                return data['infos']

        namespace = {'OnPolicyRunner': Base, 'torch': torch, 'warnings': warnings,
                     'ActionStdBounds': noise.ActionStdBounds,
                     'reduce_action_std_once': noise.reduce_action_std_once,
                     'terrain_levels_tracking': object()}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), 'runner', 'exec'), namespace)
        return namespace['CurriculumOnPolicyRunner']

    def runner_cfg(self):
        return {'action_std_bounds': (.05, .5), 'resume_action_std_scale': 1.0,
                'policy': {'init_noise_std': .5}}

    def test_fresh_training_save_marks_reduced_initialization(self):
        alg, p = self.algorithm()
        runner = self.runner_class()(alg, self.runner_cfg())
        before = p.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'fresh.pt')
            runner.save(path)
            self.assertEqual(runner.written['action_std_adjustment']['origin'], 'fresh_initialization')
            runner.load(path)
        self.assertTrue(torch.equal(p, before))

    def test_legacy_resume_reduces_once_and_restores_learning_rate(self):
        alg, p = self.algorithm()
        alg.schedule = 'adaptive'
        cfg = self.runner_cfg()
        cfg["resume_action_std_scale"] = .7
        runner_class = self.runner_class()
        runner = runner_class(alg, cfg)
        with torch.no_grad():
            p.copy_(torch.tensor([.2, .4, .8]))
        original_mean_weights = copy.deepcopy(alg.policy.actor.state_dict())
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'legacy.pt')
            torch.save({'policy': alg.policy.state_dict(),
                        'optimizer': alg.optimizer.state_dict(), 'infos': None}, path)
            runner.load(path)
            self.assertTrue(torch.allclose(p, torch.tensor([.14, .28, .5])))
            self.assertNotIn(p, alg.optimizer.state)
            self.assertEqual(alg.learning_rate, alg.optimizer.param_groups[0]['lr'])
            runner.save(path)
            restored_alg, restored_p = self.algorithm()
            restored = runner_class(restored_alg, cfg)
            restored.load(path)
            self.assertTrue(torch.equal(restored_p, p))
            # The optimizer hook survives loading its state dict.
            restored_p.grad = -torch.ones_like(restored_p) * 100
            restored_alg.optimizer.param_groups[0]['lr'] = 1.
            restored_alg.optimizer.step()
            self.assertTrue((restored_p <= .5).all())
        for name, value in alg.policy.actor.state_dict().items():
            self.assertTrue(torch.equal(value, original_mean_weights[name]))

    def test_bounds_hold_under_entropy_pressure_for_scalar_and_log(self):
        for kind in ('scalar', 'log'):
            alg, p = self.algorithm(kind)
            bounds = noise.ActionStdBounds(alg, .05, .5)
            alg.optimizer.param_groups[0]['lr'] = .1
            for _ in range(30):
                alg.optimizer.zero_grad()
                # Gaussian entropy differs from sum(log std) only by a constant.
                loss = -(p if kind == 'log' else p.log()).sum()
                loss.backward()
                alg.optimizer.step()
                self.assertTrue((bounds.values() <= .500001).all())
                self.assertTrue((bounds.values() >= .049999).all())
            for _ in range(30):
                alg.optimizer.zero_grad()
                loss = p.sum()
                loss.backward()
                alg.optimizer.step()
                self.assertTrue((bounds.values() >= .049999).all())
            self.assertTrue(torch.allclose(bounds.values(), torch.full_like(p, .05)))

    def test_projection_clears_moments_only_for_clamped_coordinates(self):
        alg, p = self.algorithm()
        other_weights = {n: v.detach().clone() for n, v in alg.policy.named_parameters() if n != 'std'}
        other_states = {q: copy.deepcopy(v) for q, v in alg.optimizer.state.items() if q is not p}
        with torch.no_grad():
            p.copy_(torch.tensor([.01, .3, .8]))
        moments = alg.optimizer.state[p]['exp_avg'].clone()
        noise.ActionStdBounds(alg, .05, .5)
        self.assertTrue(torch.equal(p, torch.tensor([.05, .3, .5])))
        self.assertTrue(torch.equal(alg.optimizer.state[p]['exp_avg'], torch.tensor([0., moments[1], 0.])))
        for name, value in alg.policy.named_parameters():
            if name != 'std':
                self.assertTrue(torch.equal(value, other_weights[name]))
        for q, state in other_states.items():
            for key, value in state.items():
                self.assertTrue(torch.equal(value, alg.optimizer.state[q][key]))

    def test_invalid_bounds_rejected(self):
        alg, _ = self.algorithm()
        for minimum, maximum in [(0., .5), (.5, .5), (.6, .5), (float('nan'), .5), (.05, float('inf'))]:
            with self.assertRaises(ValueError):
                noise.ActionStdBounds(alg, minimum, maximum)

    def test_config_selects_only_g1(self):
        config = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/agents/rsl_rl_ppo_cfg.py'
        tree = ast.parse(config.read_text())
        # Execute the config with lightweight stand-ins; exercise post-init too.
        class Config:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        def configclass(cls):
            def init(self):
                self.policy = copy.deepcopy(self.policy)
                self.algorithm = copy.deepcopy(self.algorithm)
                if hasattr(self, '__post_init__'):
                    self.__post_init__()
            cls.__init__ = init
            return cls
        namespace = {'configclass': configclass, 'RslRlOnPolicyRunnerCfg': Config,
                     'RslRlPpoActorCriticCfg': Config, 'RslRlPpoAlgorithmCfg': Config}
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef)], type_ignores=[]),
                     'config', 'exec'), namespace)
        g1 = namespace['G1PPORunnerCfg']()
        base = namespace['BasePPORunnerCfg']()
        self.assertEqual(g1.policy.init_noise_std, .5)
        self.assertEqual(g1.algorithm.entropy_coef, .005)
        self.assertEqual(g1.resume_action_std_scale, 1.0)
        self.assertEqual(base.policy.init_noise_std, 1.)
        self.assertEqual(base.algorithm.entropy_coef, .01)
        registry = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/__init__.py'
        self.assertIn('rsl_rl_ppo_cfg:G1PPORunnerCfg', registry.read_text())

    def test_invalid_noise_or_scale_rejected(self):
        alg,p = self.algorithm()
        for scale in (0.,-1.,1.1):
            with self.assertRaises(ValueError):noise.reduce_action_std_once(alg,scale)
        with torch.no_grad():p[0] = 0
        with self.assertRaises(ValueError):noise.reduce_action_std_once(alg,.7)


if __name__=='__main__':unittest.main()
