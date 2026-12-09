import argparse
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cardiacrows import Polar, Recipe                           # noqa: E402
from test_system import clip, domain                            # noqa: E402


class TestRecipe(unittest.TestCase):
    def parser(self):
        a = argparse.ArgumentParser()
        Recipe.add_arguments(a)
        return a

    def test_options_default_to_the_recipe(self):
        self.assertEqual(Recipe.from_args(self.parser().parse_args([])), Recipe())

    def test_an_option_overrides_its_setting(self):
        r = Recipe.from_args(self.parser().parse_args(['--momentum', '0.003', '--cell-t', '0.03']))
        self.assertEqual((r.momentum, r.cell_t), (0.003, 0.03))
        d = Recipe()
        self.assertEqual({k: v for k, v in r.settings().items() if k not in ('momentum', 'cell_t')},
                         {k: v for k, v in d.settings().items() if k not in ('momentum', 'cell_t')})


class Build(unittest.TestCase):

    def test_space_is_the_domains_box(self):
        """The space spans the domain's box widened by the margin, one time
        cell per frame interval, cells no larger than cell_r and cell_s (at
        the domain's median radius); Doppler rows only inside it; roughness
        rows unless roughness is 0."""
        c = clip()
        d = domain(c)
        r = Recipe()
        system, info = r.build(c, d)
        g = Polar.to_grid(0.0, d.positions[..., 0], d.positions[..., 1]).reshape(-1, 3)
        r_mid = float(np.median(g[:, 1]))
        (t0, t1), (r0, r1), (a0, a1) = info['ranges']
        self.assertEqual((t0, t1), (0.0, c.t_span))
        self.assertAlmostEqual(r0, g[:, 1].min() - r.margin, places=12)
        self.assertAlmostEqual(r1, g[:, 1].max() + r.margin, places=12)
        self.assertAlmostEqual(a0, g[:, 2].min() - r.margin / r_mid, places=12)
        self.assertAlmostEqual(a1, g[:, 2].max() + r.margin / r_mid, places=12)
        n_t, n_r, n_a = info['cells']
        self.assertEqual(n_t, len(c.times) - 1)
        self.assertLessEqual((r1 - r0) / n_r, r.cell_r)
        self.assertLessEqual((a1 - a0) * r_mid / n_a, r.cell_s)
        rows = system.row_system()
        self.assertEqual([t.name for t in rows.terms],
                         ['doppler', 'censored', 'physics', 'no_penetration', 'roughness'])
        x = rows.terms[0].x
        self.assertTrue(((x[:, 1] >= r0) & (x[:, 1] <= r1) & (x[:, 2] >= a0) & (x[:, 2] <= a1)).all())
        self.assertLess(rows.terms[0].n, len(c.samples(r.coh_min)[0]))   # the disc reaches beyond
        off, _ = Recipe(roughness=0.0, cell_t=0.01).build(c, d)
        self.assertNotIn('roughness', [t.name for t in off.row_system().terms])
        self.assertEqual(off.space.shape[0] - system.space.shape[0], 15 - 5)


if __name__ == '__main__':
    unittest.main()
