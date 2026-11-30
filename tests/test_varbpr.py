"""Independent formula, gradient, sampler, and actual ReChorus runner checks."""
import argparse
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from models.general.VarBPRMF import VarBPRMF, variational_weights, ranking_loss
from helpers.BaseRunner import BaseRunner


def fixture(extra=None):
    parser = VarBPRMF.parse_model_args(argparse.ArgumentParser())
    parser = BaseRunner.parse_runner_args(parser)
    args = parser.parse_args(extra or [])
    args.device = torch.device('cpu')
    args.train, args.log_file = 1, str(ROOT / 'results' / 'test.log')
    args.num_workers = 0
    frame = pd.DataFrame({'user_id': [1, 1, 2, 2], 'item_id': [1, 2, 2, 3], 'time': [1, 2, 1, 2]})
    corpus = SimpleNamespace(n_users=3, n_items=10, data_df={'train': frame, 'dev': frame, 'test': frame},
                             train_clicked_set={1: {1, 2}, 2: {2, 3}})
    return VarBPRMF(args, corpus), args, corpus


class VarBPRTests(unittest.TestCase):
    def test_upstream_losses_and_gradients(self):
        # Extract functions without executing upstream training or importing its utils.
        tree = ast.parse((ROOT / 'reference' / 'official_main.py').read_text())
        names = {'VarInference', 'VarBPRExact', 'VarBPRPlugIn', 'prior_plus', 'prior_minus'}
        definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {'torch': torch}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<upstream>', 'exec'), namespace)
        model, args, _ = fixture()
        namespace.update(args=SimpleNamespace(**vars(args), hardnees_tau=args.hardness_tau),
                         item_rarity=model.item_rarity, item_pop=model.item_pop,
                         good_quality=model.good_quality, bad_quality=model.bad_quality)
        torch.manual_seed(7)
        ids = torch.tensor([[1, 2, 4, 5, 6, 7], [2, 3, 4, 5, 8, 9]])
        for mode, upstream_name in [('exact', 'VarBPRExact'), ('plugin', 'VarBPRPlugIn')]:
            pos = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
            neg = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
            priors = model.get_priors(pos, neg, ids)
            ref_priors = (namespace['prior_plus'](pos, ids[:, :2]), namespace['prior_minus'](neg, ids[:, 2:]))
            for x, y in zip(priors, ref_priors):
                torch.testing.assert_close(x, y)
            alpha = variational_weights(pos, priors[0], args.cpos)
            beta = variational_weights(-neg, priors[1], args.cneg)
            torch.testing.assert_close(alpha, namespace['VarInference'](pos, priors[0], args.cpos))
            torch.testing.assert_close(beta, namespace['VarInference'](-neg, priors[1], args.cneg))
            self.assertFalse(alpha.requires_grad)
            value = ranking_loss(pos, neg, alpha, beta, mode)
            ref = namespace[upstream_name](pos, neg, alpha, beta)
            torch.testing.assert_close(value, ref, rtol=1e-12, atol=1e-12)
            grad = torch.autograd.grad(value, (pos, neg), retain_graph=True)
            ref_grad = torch.autograd.grad(ref, (pos, neg))
            for x, y in zip(grad, ref_grad):
                torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-12)

    def test_single_pair_reduces_to_bpr(self):
        p = torch.tensor([[.3], [2.]], requires_grad=True)
        n = torch.tensor([[1.], [-1.]], requires_grad=True)
        for mode in ['exact', 'plugin']:
            torch.testing.assert_close(ranking_loss(p, n, torch.ones_like(p), torch.ones_like(n), mode),
                                       F.softplus(n - p).mean())

    def test_sampling_and_candidate_shuffle(self):
        model, _, corpus = fixture()
        dataset = model.Dataset(model, corpus, 'train')
        dataset.actions_before_epoch()
        feed = dataset.collate_batch([dataset[i] for i in range(len(dataset))])
        original = feed['item_id'].clone()
        for row, user in enumerate(feed['user_id'].tolist()):
            self.assertTrue(set(original[row, :2].tolist()) <= corpus.train_clicked_set[user])
            neg = original[row, 2:].tolist()
            self.assertEqual(len(set(neg)), 4)
            self.assertFalse(set(neg) & corpus.train_clicked_set[user])
            self.assertNotIn(0, neg)
        direct = model(feed)
        perm = torch.stack([torch.randperm(6) for _ in range(4)])
        feed['item_id'] = original.gather(1, perm)
        shuffled = model(feed)
        restored = torch.zeros_like(shuffled['prediction']).scatter(1, perm, shuffled['prediction'])
        shuffled['prediction'] = restored
        torch.testing.assert_close(model.loss(direct), model.loss(shuffled))
        eval_set = model.Dataset(model, corpus, 'dev')
        eval_set.data['neg_items'] = [[4, 5, 6]] * len(eval_set)
        self.assertEqual(len(eval_set._get_feed_dict(0)['item_id']), 4)

    def test_actual_rechorus_optimizer_step(self):
        model, args, corpus = fixture()
        before = model.u_embeddings.weight.detach().clone()
        loss = BaseRunner(args).fit(model.Dataset(model, corpus, 'train'))
        self.assertTrue(np.isfinite(loss))
        self.assertFalse(torch.equal(before, model.u_embeddings.weight))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
