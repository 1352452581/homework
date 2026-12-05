"""Validate yaw attribution math without starting the physics simulator."""
import ast
from pathlib import Path
import unittest
import torch

SOURCE=Path(__file__).resolve().parents[1]/'scripts/rsl_rl/diagnose_yaw.py'
tree=ast.parse(SOURCE.read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='summarize')
ns={'torch':torch}
exec(compile(ast.Module(body=[node],type_ignores=[]),'diagnosis','exec'),ns)
summary=ns['summarize']

class YawDiagnosisTests(unittest.TestCase):
    def test_direct_vs_logged_metric_audit_and_episode_weight(self):
        trace=torch.zeros(4,2,12)
        trace[...,0]=.4;trace[...,2]=.4;trace[...,3]=.4
        episodes=[dict(direct_mae=.2,logged_mae=.2,terminated=False),
                  dict(direct_mae=.6,logged_mae=.6,terminated=True)]
        r=summary(trace,episodes)
        self.assertAlmostEqual(r['all']['mae'],.4,places=6)
        self.assertAlmostEqual(r['episode_equal_mae'],.4)
        self.assertEqual(r['metric_max_absolute_disagreement'],0)
        self.assertEqual(r['fall_fraction_finished'],.5)

    def test_tilted_samples_do_not_leak_into_upright_steady(self):
        trace=torch.zeros(2,1,12)
        trace[:,0,0]=torch.tensor([.1,1.])
        trace[:,0,4]=torch.tensor([.1,.6])
        trace[:,0,5]=3.
        r=summary(trace,[])
        self.assertAlmostEqual(r['upright_steady']['mae'],.1,places=6)
        self.assertAlmostEqual(r['tilted_over_20deg']['mae'],1.)
        self.assertAlmostEqual(r['tilted_over_20deg']['error_integral_share'],1/1.1,places=6)

    def test_empty_subgroups_report_no_data(self):
        trace=torch.zeros(1,1,12)
        trace[...,0]=.2
        r=summary(trace,[])
        self.assertIsNone(r['active_yaw_command']['mae'])
        self.assertIsNone(r['episode_equal_mae'])
        self.assertIsNone(r['metric_max_absolute_disagreement'])

if __name__=='__main__':unittest.main()
