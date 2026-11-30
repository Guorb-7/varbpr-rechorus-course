"""Guard validation-only selection and declare the search budget."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('tune_varbpr', ROOT / 'scripts' / 'tune_varbpr.py')
tuning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuning)


class TuningTests(unittest.TestCase):
    def test_declared_ablation_grid(self):
        configs = tuning.ablation_configs()
        self.assertEqual(set(configs), {'uniform_exact', 'uniform_plugin', 'designed_exact', 'designed_plugin'})
        for key, value in configs.items():
            self.assertEqual((value['var_m'], value['var_n']), (2, 4))
            if key.startswith('uniform'):
                for field in ['pos_rarity', 'pos_hardness', 'pos_quality',
                              'neg_popularity', 'neg_hardness', 'neg_badquality']:
                    self.assertEqual(value[field], 0.)
        self.assertEqual(len(tuning.search_configs(configs['uniform_exact'])), 6)

    def test_selection_uses_validation_and_stable_ties(self):
        rows = [dict(candidate=name, validation_only=True, dev={'NDCG@20': score}, test=None)
                for name, score in [('first', .4), ('best', .5), ('tie', .5)]]
        self.assertEqual(tuning.select_by_dev(rows)['candidate'], 'best')

    def test_test_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            tuning.select_by_dev([dict(validation_only=False, dev={'NDCG@20': .3},
                                       test={'NDCG@20': .99})])
        with self.assertRaises(ValueError):
            tuning.select_by_dev([dict(validation_only=True, dev={'NDCG@20': .3},
                                       test={'NDCG@20': .99})])

    def test_changed_plans_cannot_reuse_cached_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'plan.json'
            tuning.guarded_plan(path, {'epochs': 1})
            tuning.guarded_plan(path, {'epochs': 1})
            with self.assertRaises(SystemExit):
                tuning.guarded_plan(path, {'epochs': 100})


if __name__ == '__main__':
    unittest.main(verbosity=2)
