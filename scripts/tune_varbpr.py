"""Staged VarBPR ablation/search using DEV ONLY, then frozen-config testing.

Invokes ReChorus src/main.py; does not implement a separate trainer.
All original results/full files remain untouched.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ['Grocery_and_Gourmet_Food', 'MovieLens_1M']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def guarded_plan(path, expected):
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise SystemExit('Existing run settings/source/data differ. Use a new --tag: ' + str(path))
    else:
        write_json(path, expected)


def base_config():
    return dict(var_m=2, var_n=4, var_loss='plugin', cpos=4., cneg=4.,
                pos_rarity=.2, pos_hardness=.8, pos_quality=0.,
                neg_popularity=0., neg_hardness=1., neg_badquality=0., l2=1e-6)


def ablation_configs():
    configs = {}
    for prior in ['designed', 'uniform']:
        for mode in ['plugin', 'exact']:
            config = base_config()
            config['var_loss'] = mode
            if prior == 'uniform':
                for name in ['pos_rarity', 'pos_hardness', 'pos_quality',
                             'neg_popularity', 'neg_hardness', 'neg_badquality']:
                    config[name] = 0.
            configs[prior + '_' + mode] = config
    return configs


def search_configs(anchor):
    # A small, declared one-factor-at-a-time search; no test metrics involved.
    configs = {'anchor': dict(anchor)}
    updates = {'c1': dict(cpos=1., cneg=1.), 'c8': dict(cpos=8., cneg=8.),
               'n16': dict(var_n=16), 'm1': dict(var_m=1), 'l2_1e5': dict(l2=1e-5)}
    for name, change in updates.items():
        configs[name] = dict(anchor, **change)
    return configs


def select_by_dev(records):
    if not records:
        raise ValueError('No validation records')
    for record in records:
        if not record['validation_only'] or record.get('test') is not None:
            raise ValueError('Selection accepts validation-only records, without test scores')
        if not math.isfinite(record['dev']['NDCG@20']):
            raise ValueError('Nonfinite validation score')
    # Stable tie-break is the predefined order of configurations, not test score.
    return max(records, key=lambda row: row['dev']['NDCG@20'])


def dump_csv(path, rows):
    flat = []
    for row in rows:
        item = dict(dataset=row['dataset'], candidate=row['candidate'], seed=row['seed'],
                    best_epoch=row['best_epoch'], seconds=row['seconds'])
        item.update(row['config'])
        item.update({'dev_' + key: val for key, val in row['dev'].items()})
        if row['test'] is not None:
            item.update({'test_' + key: val for key, val in row['test'].items()})
        flat.append(item)
    if flat:
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)


def run_one(args, base, dataset, candidate, config, seed, fingerprint,
            validation_only=True, checkpoint=None, checkpoint_epoch=None):
    run = base / args.stage / dataset / (candidate + '__seed' + str(seed))
    plan = dict(dataset=dataset, candidate=candidate, config=config, seed=seed,
                epochs=args.epochs, early_stop=10, main_metric='NDCG@20',
                validation_only=validation_only, fingerprint=fingerprint,
                checkpoint=None if checkpoint is None else str(checkpoint),
                checkpoint_epoch=checkpoint_epoch)
    print(('Plan ' if args.dry_run else 'Run ') + dataset + '/' + candidate + '/seed' + str(seed),
          json.dumps(config, sort_keys=True), flush=True)
    if args.dry_run:
        return None
    run.mkdir(parents=True, exist_ok=True)
    guarded_plan(run / 'plan.json', plan)
    completed_file = run / 'completed.json'
    if completed_file.exists():
        record = json.loads(completed_file.read_text())
        if record['validation_only'] != validation_only:
            raise SystemExit('Cached result has incompatible evaluation policy')
        print('Resume completed:', run, flush=True)
        return record
    # Delete only incomplete artifacts belonging to this exact guarded run.
    for name in ['train.log', 'metrics.json']:
        (run / name).unlink(missing_ok=True)
    model_path = checkpoint if checkpoint is not None else run / 'model.pt'
    if checkpoint is not None and not checkpoint.exists():
        raise SystemExit('Selected checkpoint is missing: ' + str(checkpoint))
    cmd = [sys.executable, 'main.py', '--model_name', 'VarBPRMF',
           '--path', str(ROOT / 'data'), '--dataset', dataset,
           '--gpu', '0' if args.actual_device == 'cuda' else '',
           '--epoch', str(args.epochs), '--early_stop', '10', '--random_seed', str(seed),
           '--emb_size', '64', '--batch_size', '1024', '--eval_batch_size', '512',
           '--lr', '.001', '--num_workers', '0', '--topk', '5,10,20',
           '--metric', 'HR,NDCG', '--main_metric', 'NDCG@20',
           '--validation_only', str(int(validation_only)), '--test_before_training', '0',
           '--test_epoch', '-1', '--save_final_results', '0', '--regenerate', '1',
           '--log_file', str(run / 'train.log'), '--model_path', str(model_path),
           '--result_json', str(run / 'metrics.json')]
    for key, value in config.items():
        cmd.extend(['--' + key, str(value)])
    if checkpoint is not None:
        cmd.extend(['--train', '0', '--load', '1'])
    write_json(run / 'command.json', dict(cwd=str(ROOT / 'src'), argv=cmd))
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads),
               MPLCONFIGDIR=str(ROOT / '.cache' / 'matplotlib'))
    start = time.monotonic()
    with (run / 'console.log').open('w') as stream:
        result = subprocess.run(cmd, cwd=ROOT / 'src', env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print((run / 'console.log').read_text()[-4000:])
        raise SystemExit('Run failed; inspect ' + str(run / 'console.log'))
    metrics = json.loads((run / 'metrics.json').read_text())
    log = (run / 'train.log').read_text()
    if validation_only and (metrics['test'] is not None or 'Test Before Training:' in log
                            or 'Test After Training:' in log):
        raise SystemExit('Unexpected test evaluation during validation-only run')
    epoch = re.findall(r'Best Iter\(dev\)=\s*(\d+)', log)
    record = dict(dataset=dataset, candidate=candidate, config=config, seed=seed,
                  best_epoch=int(epoch[-1]) if epoch else checkpoint_epoch,
                  seconds=round(time.monotonic() - start, 2),
                  validation_only=validation_only, dev=metrics['dev'], test=metrics['test'],
                  model_path=str(model_path))
    write_json(completed_file, record)
    print('Completed dev NDCG@20={:.6f}'.format(record['dev']['NDCG@20']), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['ablation', 'search', 'confirm'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='cuda')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--tag', default='dev_v1')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.tag) or args.epochs < 1 or args.threads < 1:
        parser.error('Use a simple tag and positive epochs/threads')
    import torch
    available = torch.cuda.is_available()
    if args.device == 'cuda' and not available and not args.dry_run:
        parser.error('CUDA unavailable here; run in the system terminal or select --device cpu')
    args.actual_device = 'cuda' if args.device == 'cuda' or (args.device == 'auto' and available) else 'cpu'
    base = ROOT / 'results' / 'tuning' / args.actual_device / args.tag
    sources = ['src/main.py', 'src/models/general/VarBPRMF.py', 'src/helpers/BaseRunner.py',
               'src/helpers/BaseReader.py', 'src/models/BaseModel.py', 'scripts/tune_varbpr.py']
    fingerprint = dict(source={name: digest(ROOT / name) for name in sources},
                       data={dataset: {phase: digest(ROOT / 'data' / dataset / (phase + '.csv'))
                                       for phase in ['train', 'dev', 'test']}
                             for dataset in args.datasets},
                       python=sys.version, torch=torch.__version__,
                       torch_cuda=torch.version.cuda, device=args.actual_device)
    if not args.dry_run:
        base.mkdir(parents=True, exist_ok=True)
        # Dataset-specific fingerprints allow executing datasets separately.
        for dataset in args.datasets:
            local = dict(fingerprint, data={dataset: fingerprint['data'][dataset]})
            guarded_plan(base / ('manifest_' + dataset + '.json'),
                         dict(fingerprint=local, epochs=args.epochs, selection_seed=0,
                              main_metric='NDCG@20', confirm_seeds=[0, 1, 2]))
    if args.stage in ['search', 'confirm']:
        predecessor = 'ablation' if args.stage == 'search' else 'search'
        for dataset in args.datasets:
            path = base / (predecessor + '_selected_' + dataset + '.json')
            if not path.exists():
                parser.error('Finish --stage ' + predecessor + ' first for ' + dataset)
        if args.stage == 'confirm' and not args.dry_run:
            # Freeze every requested dataset before any held-out test evaluation.
            for dataset in args.datasets:
                selected = json.loads((base / ('search_selected_' + dataset + '.json')).read_text())
                guarded_plan(base / ('frozen_selection_' + dataset + '.json'), selected)
    rows = []
    for dataset in args.datasets:
        local_fp = dict(fingerprint, data={dataset: fingerprint['data'][dataset]})
        if args.stage == 'ablation':
            configs = ablation_configs()
        elif args.stage == 'search':
            path = base / ('ablation_selected_' + dataset + '.json')
            if not path.exists():
                parser.error('Finish --stage ablation first for ' + dataset)
            configs = search_configs(json.loads(path.read_text())['config'])
        else:
            path = base / ('search_selected_' + dataset + '.json')
            if not path.exists():
                parser.error('Finish --stage search first for ' + dataset)
            selected = json.loads(path.read_text())
            if not args.dry_run:
                guarded_plan(base / ('frozen_selection_' + dataset + '.json'), selected)
            checkpoint = Path(selected['model_path'])
            # Seed 0 checkpoint was fitted and chosen using validation only.
            for seed in [0, 1, 2]:
                row = run_one(args, base, dataset, selected['candidate'], selected['config'], seed,
                              local_fp, validation_only=False, checkpoint=checkpoint if seed == 0 else None,
                              checkpoint_epoch=selected['best_epoch'] if seed == 0 else None)
                if row is not None:
                    rows.append(row)
            continue
        dataset_rows = []
        for candidate, config in configs.items():
            row = run_one(args, base, dataset, candidate, config, 0, local_fp)
            if row is not None:
                dataset_rows.append(row)
                rows.append(row)
                dump_csv(base / (args.stage + '.csv'), rows)
        if dataset_rows:
            chosen = select_by_dev(dataset_rows)
            write_json(base / (args.stage + '_selected_' + dataset + '.json'), chosen)
            print('Selected by DEV ONLY:', dataset, chosen['candidate'],
                  'NDCG@20={:.6f}'.format(chosen['dev']['NDCG@20']), flush=True)
    if rows:
        dump_csv(base / (args.stage + '.csv'), rows)
    if args.stage == 'confirm' and rows:
        summary = []
        for dataset in args.datasets:
            group = [row for row in rows if row['dataset'] == dataset]
            item = dict(dataset=dataset, model='VarBPRMF_selected_on_dev', seeds=len(group))
            for metric in group[0]['test']:
                values = [row['test'][metric] for row in group]
                item[metric + '_mean'] = statistics.mean(values)
                item[metric + '_std'] = statistics.stdev(values)
            summary.append(item)
        with (base / 'confirm_summary.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader(); writer.writerows(summary)
    print(('Plan only; no training or files written.' if args.dry_run else 'Saved: ' + str(base)), flush=True)


if __name__ == '__main__':
    main()
