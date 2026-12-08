import argparse
import unittest

from cardiacrows import Recipe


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


if __name__ == '__main__':
    unittest.main()
