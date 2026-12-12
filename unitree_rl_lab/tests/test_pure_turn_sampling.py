"""Exercise production command sampling with IsaacLab's actual parent methods on CPU."""
from __future__ import annotations

import ast
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
COMMAND = ROOT / 'source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/commands/velocity_command.py'
PARENT = ROOT.parent / 'IsaacLab/source/isaaclab/isaaclab/envs/mdp/commands/velocity_command.py'


def load_command():
    parent_tree = ast.parse(PARENT.read_text())
    parent = next(n for n in parent_tree.body if isinstance(n, ast.ClassDef) and n.name == 'UniformVelocityCommand')
    parent.body = [n for n in parent.body if isinstance(n, ast.FunctionDef)
                   and n.name in ('_resample_command', '_update_command')]
    parent.bases = []
    tree = ast.parse(COMMAND.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))
             and n.name in ('EpisodeVelocityCommand', 'is_standing_command')]
    ns = {'torch': torch, 'math': math}
    source = 'from __future__ import annotations\n' + ast.unparse(ast.Module(body=[parent, *nodes], type_ignores=[]))
    exec(compile(source, str(COMMAND), 'exec'), ns)
    return ns['EpisodeVelocityCommand'], ns['is_standing_command']


Command, standing = load_command()


class PureTurnSamplingTests(unittest.TestCase):
    def term(self, n=100_000, fraction=.15, heading=False):
        term = object.__new__(Command)
        term.device = 'cpu'
        term.num_envs = n
        term.cfg = SimpleNamespace(
            rel_standing_envs=.2, rel_pure_turn_envs=fraction,
            pure_turn_yaw_range=(.07, .2), standing_threshold=.07,
            heading_command=heading, rel_heading_envs=1.,
            ranges=SimpleNamespace(lin_vel_x=(-.1, .1), lin_vel_y=(-.1, .1),
                                   ang_vel_z=(-.1, .1), heading=(-math.pi, math.pi)),
        )
        term.vel_command_b = torch.zeros(n, 3)
        term.is_standing_env = torch.zeros(n, dtype=torch.bool)
        term.is_heading_env = torch.zeros(n, dtype=torch.bool)
        term.heading_target = torch.zeros(n)
        return term

    def test_unconditional_fractions_signs_and_command_persistence(self):
        torch.manual_seed(729)
        term = self.term()
        term._resample_command(torch.arange(term.num_envs))
        turn = (term.vel_command_b[:, :2] == 0).all(dim=1) & ~term.is_standing_env
        self.assertAlmostEqual(term.is_standing_env.float().mean().item(), .2, delta=.005)
        self.assertAlmostEqual(turn.float().mean().item(), .15, delta=.005)
        yaw = term.vel_command_b[turn, 2]
        self.assertTrue((yaw.abs() >= .07).all())
        self.assertTrue((yaw.abs() <= .2).all())
        self.assertAlmostEqual((yaw > 0).float().mean().item(), .5, delta=.02)
        self.assertTrue((yaw.abs() > .15).any())  # Also cover beyond initial mixed range.
        self.assertFalse(standing(term.vel_command_b[turn], .07).any())
        original = term.vel_command_b[turn].clone()
        for _ in range(3):
            term._update_command()
        self.assertTrue(torch.equal(original, term.vel_command_b[turn]))
        self.assertTrue((term.vel_command_b[term.is_standing_env] == 0).all())

    def test_partial_resample_does_not_change_other_environments_or_keep_heading(self):
        torch.manual_seed(53)
        term = self.term(n=1000, fraction=.8, heading=True)
        term.vel_command_b.fill_(.123)
        ids = torch.arange(0, 1000, 2)
        term._resample_command(ids)
        self.assertTrue((term.vel_command_b[1::2] == .123).all())
        turn = ~term.is_standing_env[ids]
        self.assertTrue((term.vel_command_b[ids[turn], :2] == 0).all())
        self.assertFalse(term.is_heading_env[ids[turn]].any())
        self.assertTrue(term.is_heading_env[ids[~turn]].all())

    def test_zero_opt_in_matches_parent_including_rng_state(self):
        term = self.term(n=100, fraction=0)
        parent_term = self.term(n=100, fraction=0)
        ids = torch.arange(100)
        torch.manual_seed(42)
        term._resample_command(ids)
        rng = torch.get_rng_state()
        torch.manual_seed(42)
        super(Command, parent_term)._resample_command(ids)
        self.assertTrue(torch.equal(term.vel_command_b, parent_term.vel_command_b))
        self.assertTrue(torch.equal(term.is_standing_env, parent_term.is_standing_env))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_empty_batch_and_all_standing(self):
        term = self.term(n=10, fraction=0)
        term.cfg.rel_standing_envs = 1.
        term._resample_command(torch.arange(10))
        term._resample_command(torch.empty(0, dtype=torch.long))
        term._update_command()
        self.assertTrue((term.vel_command_b == 0).all())

    def test_invalid_probability_or_range_is_rejected_before_parent_initialization(self):
        for changes in (
            {'rel_pure_turn_envs': .81}, {'rel_pure_turn_envs': -.1},
            {'pure_turn_yaw_range': (.06, .2)}, {'pure_turn_yaw_range': (.2, .07)},
            {'pure_turn_yaw_range': (.07, float('inf'))},
            {'pure_turn_yaw_range': (.07, .3)},
        ):
            cfg = self.term(n=1).cfg
            cfg.limit_ranges = SimpleNamespace(ang_vel_z=(-.2, .2))
            for name, value in changes.items():
                setattr(cfg, name, value)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Command(cfg, None)


if __name__ == '__main__':
    unittest.main()
