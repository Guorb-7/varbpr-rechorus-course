"""Recompute report tables from saved JSON records; optional scientific figure."""
import argparse
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']
DATASETS = ['Grocery_and_Gourmet_Food', 'MovieLens_1M']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--records', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'analysis')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    records = args.records or (ROOT / 'experiment_records' if (ROOT / 'experiment_records').exists() else ROOT / 'results')
    baseline = [json.loads(p.read_text()) for p in (records / 'full/cuda').glob('*/metrics.json')]
    tuned = records / 'tuning/cuda/dev_v1'
    confirmation = [json.loads(p.read_text()) for p in tuned.glob('confirm/*/*/completed.json')]
    if len(baseline) != 18 or len(confirmation) != 6:
        raise SystemExit('Expected 18 original and 6 confirmation records')
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, ablation, search = [], [], []
    for dataset in DATASETS:
        for model in ['BPRMF', 'LightGCN', 'VarBPRMF_initial', 'VarBPRMF_selected']:
            if model == 'VarBPRMF_selected':
                group = [r for r in confirmation if r['dataset'] == dataset]
                values = [r['test'] for r in group]
            else:
                group = [r for r in baseline if r['dataset'] == dataset and r['model'] == model.replace('_initial', '')]
                values = group
            assert sorted(r['seed'] for r in group) == [0, 1, 2]
            row = dict(dataset=dataset, model=model, seeds=3)
            for metric in METRICS:
                row[metric + '_mean'] = statistics.mean(v[metric] for v in values)
                row[metric + '_std'] = statistics.stdev(v[metric] for v in values)
            summaries.append(row)
        for stage, names, rows in [
            ('ablation', ['designed_plugin', 'designed_exact', 'uniform_plugin', 'uniform_exact'], ablation),
            ('search', ['anchor', 'c1', 'c8', 'n16', 'm1', 'l2_1e5'], search)]:
            for name in names:
                row = json.loads((tuned / stage / dataset / (name + '__seed0') / 'completed.json').read_text())
                assert row['validation_only'] and row['test'] is None
                rows.append(dict(dataset=dataset, candidate=name, dev_ndcg20=row['dev']['NDCG@20'], config=row['config']))
    payload = dict(test=summaries, ablation=ablation, search=search,
                   selected={d: json.loads((tuned / ('frozen_selection_' + d + '.json')).read_text())['config'] for d in DATASETS})
    (args.out / 'report_metrics.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    with (args.out / 'test_comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        colors = ['#8a949e', '#526979', '#b7c5cf', '#216a91']
        labels = ['BPRMF', 'LightGCN', 'VarBPR initial', 'VarBPR selected']
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
        for ax, dataset, title in zip(axes, DATASETS, ['Grocery', 'MovieLens 1M']):
            group = [r for r in summaries if r['dataset'] == dataset]
            means = [r['NDCG@20_mean'] for r in group]
            stds = [r['NDCG@20_std'] for r in group]
            bars = ax.bar(range(4), means, yerr=stds, capsize=3, color=colors, width=.65)
            ax.set_xticks(range(4), labels, rotation=18, ha='right', fontsize=8)
            ax.set_title(title, fontsize=11)
            ax.set_ylabel('Test NDCG@20')
            ax.set_ylim(0, .42)
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            for bar, mean, std in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width()/2, mean + std + .009, '{:.4f}'.format(mean),
                        ha='center', va='bottom', fontsize=8)
        fig.savefig(args.out / 'test_ndcg20.png', dpi=220, bbox_inches='tight')
        plt.close(fig)
    print('Saved report metrics:', args.out)


if __name__ == '__main__':
    main()
