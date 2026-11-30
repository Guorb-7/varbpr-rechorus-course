"""VarBPR port to ReChorus (Liu et al., TPAMI 2026).

Reference: https://github.com/liubin06/VariationalBPR
The upstream implementation is Apache-2.0; see VARBPR_NOTICE.txt.
The ReChorus runner restores prediction order before calling loss().
var_item_ids deliberately retains the original order throughout that shuffle.
"""
import numpy as np
import torch
import torch.nn.functional as F

from models.general.BPRMF import BPRMF


@torch.no_grad()
def variational_weights(scores, prior, temperature):
    return (scores / temperature + prior.clamp_min(1e-12).log()).softmax(-1)


def ranking_loss(pos, neg, alpha, beta, mode):
    if mode == 'exact':
        pair_loss = F.softplus(-(pos.unsqueeze(2) - neg.unsqueeze(1)))
        return (pair_loss * alpha.unsqueeze(2) * beta.unsqueeze(1)).sum((1, 2)).mean()
    if mode == 'plugin':
        margin = (pos * alpha).sum(-1) - (neg * beta).sum(-1)
        return F.softplus(-margin).mean()
    raise ValueError(mode)


class VarBPRMF(BPRMF):
    reader, runner = 'BaseReader', 'BaseRunner'
    extra_log_args = BPRMF.extra_log_args + ['var_m', 'var_n', 'var_loss', 'cpos', 'cneg']

    @staticmethod
    def parse_model_args(parser):
        parser = BPRMF.parse_model_args(parser)
        parser.add_argument('--var_m', type=int, default=2)
        parser.add_argument('--var_n', type=int, default=4)
        parser.add_argument('--var_loss', choices=['plugin', 'exact'], default='plugin')
        parser.add_argument('--cpos', type=float, default=4.)
        parser.add_argument('--cneg', type=float, default=4.)
        parser.add_argument('--hardness_tau', type=float, default=.5)
        # Implicit-feedback prior family used by the authors; no rating required.
        parser.add_argument('--pos_rarity', type=float, default=.2)
        parser.add_argument('--pos_hardness', type=float, default=.8)
        parser.add_argument('--pos_quality', type=float, default=0.)
        parser.add_argument('--neg_popularity', type=float, default=0.)
        parser.add_argument('--neg_hardness', type=float, default=1.)
        parser.add_argument('--neg_badquality', type=float, default=0.)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.var_m, self.var_n = args.var_m, args.var_n
        self.num_neg = self.var_n
        self.var_loss = args.var_loss
        self.cpos, self.cneg = args.cpos, args.cneg
        self.hardness_tau = args.hardness_tau
        if min(self.var_m, self.var_n) < 1 or min(self.cpos, self.cneg, self.hardness_tau) <= 0:
            raise ValueError('Bag sizes and temperatures must be positive.')
        for name in ['pos_rarity', 'pos_hardness', 'pos_quality',
                     'neg_popularity', 'neg_hardness', 'neg_badquality']:
            value = getattr(args, name)
            if value < 0:
                raise ValueError('Prior exponents must be nonnegative.')
            setattr(self, name, value)

        frame = corpus.data_df['train']
        # Match upstream: count unique user/item interactions, add-one smoothing.
        unique = frame[['user_id', 'item_id']].drop_duplicates()
        pop = torch.bincount(torch.as_tensor(unique.item_id.to_numpy()), minlength=self.item_num).float() + 1
        item_pop = torch.log1p(pop) / torch.log1p(pop.max())
        self.register_buffer('item_pop', item_pop)
        self.register_buffer('item_rarity', (1 - item_pop).clamp_min(1e-12))
        quality = torch.ones(self.item_num)
        if self.pos_quality != 0 or self.neg_badquality != 0:
            if 'rating' not in frame:
                raise ValueError('Quality priors require a training-only rating column.')
            rating_sum = np.bincount(frame.item_id.to_numpy(), weights=frame.rating.to_numpy(), minlength=self.item_num)
            raw = torch.as_tensor(rating_sum, dtype=torch.float32) / pop
            # Exclude reserved item ID 0 from quality centering.
            quality = torch.sigmoid((raw - raw[1:].mean()) / .2)
        self.register_buffer('good_quality', quality)
        self.register_buffer('bad_quality', (1 - quality).clamp_min(1e-12))

    def forward(self, feed_dict):
        out = super().forward(feed_dict)
        if feed_dict.get('phase') == 'train':
            out['var_item_ids'] = feed_dict['var_item_ids']
        return out

    @torch.no_grad()
    def get_priors(self, pos, neg, item_ids):
        pi, ni = item_ids[:, :self.var_m], item_ids[:, self.var_m:]
        hard_pos = ((pos.mean(-1, keepdim=True) - pos) / self.hardness_tau).softmax(-1)
        hard_neg = ((neg - neg.mean(-1, keepdim=True)) / self.hardness_tau).softmax(-1)
        prior_pos = (self.item_rarity[pi] ** self.pos_rarity
                     * hard_pos ** self.pos_hardness
                     * self.good_quality[pi] ** self.pos_quality)
        prior_neg = (self.item_pop[ni] ** self.neg_popularity
                     * hard_neg ** self.neg_hardness
                     * self.bad_quality[ni] ** self.neg_badquality)
        return prior_pos, prior_neg

    def loss(self, out_dict):
        scores = out_dict['prediction']  # already restored by BaseRunner
        pos, neg = scores[:, :self.var_m], scores[:, self.var_m:]
        prior_pos, prior_neg = self.get_priors(pos, neg, out_dict['var_item_ids'])
        alpha = variational_weights(pos, prior_pos, self.cpos)
        beta = variational_weights(-neg, prior_neg, self.cneg)
        return ranking_loss(pos, neg, alpha, beta, self.var_loss)

    class Dataset(BPRMF.Dataset):
        def __init__(self, model, corpus, phase):
            super().__init__(model, corpus, phase)
            if phase == 'train':
                self.positive_pools = {
                    int(u): group.item_id.to_numpy(dtype=np.int64)
                    for u, group in corpus.data_df['train'].groupby('user_id', sort=False)
                }

        def actions_before_epoch(self):
            # Upstream VarBPR samples N distinct negatives, unlike GeneralModel's
            # with-replacement negatives. Only train_clicked_set is excluded.
            count = len(self)
            self.data['neg_items'] = np.empty((count, self.model.var_n), dtype=np.int64)
            self.extra_positive = np.empty((count, self.model.var_m - 1), dtype=np.int64)
            all_items = np.arange(1, self.corpus.n_items)
            for u in self.positive_pools:
                clicked = self.corpus.train_clicked_set[u]
                if len(all_items) - len(clicked) < self.model.var_n:
                    raise ValueError('User has fewer unobserved items than var_n.')
            # Rejection sampling avoids an O(users * items) complement cache.
            for row, u in enumerate(self.data['user_id']):
                self.extra_positive[row] = np.random.choice(self.positive_pools[u], self.model.var_m - 1)
                chosen = set()
                clicked = self.corpus.train_clicked_set[u]
                while len(chosen) < self.model.var_n:
                    candidates = np.random.randint(1, self.corpus.n_items, size=self.model.var_n * 2)
                    for item in candidates:
                        if item not in clicked:
                            chosen.add(int(item))
                        if len(chosen) == self.model.var_n:
                            break
                # Uniformly shuffle the set, preserving exchangeability of negatives.
                self.data['neg_items'][row] = np.random.permutation(list(chosen))

        def _get_feed_dict(self, index):
            feed = super()._get_feed_dict(index)
            if self.phase == 'train':
                ids = np.concatenate((feed['item_id'][:1], self.extra_positive[index], feed['item_id'][1:]))
                feed['item_id'] = ids
                feed['var_item_ids'] = ids.copy()
            return feed
