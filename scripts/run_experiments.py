"""Run native ReChorus main.py; retain commands, checkpoints, logs and metrics."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=['smoke', 'pilot', 'full'], default='pilot')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--datasets', nargs='+', default=['Grocery_and_Gourmet_Food', 'MovieLens_1M'])
    parser.add_argument('--models', nargs='+', default=['BPRMF', 'LightGCN', 'VarBPRMF'])
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    import torch
    cuda = torch.cuda.is_available()
    if args.device == 'cuda' and not cuda:
        raise SystemExit('CUDA is unavailable here. Run this command in the system terminal or use --device cpu.')
    gpu = '0' if args.device != 'cpu' and cuda else ''
    epochs = args.epochs or {'smoke': 2, 'pilot': 10, 'full': 100}[args.profile]
    seeds = args.seeds if args.seeds is not None else ([0, 1, 2] if args.profile == 'full' else [0])
    base = ROOT / 'results' / args.profile / ('cuda' if gpu else 'cpu')
    base.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), MPLCONFIGDIR=str(ROOT / '.cache' / 'matplotlib'))
    import platform
    import numpy, pandas, scipy
    (base / 'environment.json').write_text(json.dumps({
        'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(),
        'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'cuda_available': cuda,
        'numpy': numpy.__version__, 'pandas': pandas.__version__, 'scipy': scipy.__version__,
        'device': 'cuda' if gpu else 'cpu', 'epochs_budget': epochs, 'seeds': seeds,
    }, indent=2))
    rows = []
    for dataset in args.datasets:
        for model in args.models:
            for seed in seeds:
                run = base / '{}__{}__seed{}'.format(dataset, model, seed)
                run.mkdir(parents=True, exist_ok=True)
                result_path = run / 'metrics.json'
                if result_path.exists():
                    previous = json.loads(result_path.read_text())
                    if previous['epochs_budget'] != epochs:
                        raise SystemExit('Existing run has a different epoch budget: ' + str(run))
                    rows.append(previous)
                    print('Resume: completed', run.name, flush=True)
                    continue
                cmd = [sys.executable, 'main.py', '--model_name', model,
                       '--path', str(ROOT / 'data'), '--dataset', dataset, '--gpu', gpu,
                       '--epoch', str(epochs), '--early_stop', '10', '--random_seed', str(seed),
                       '--emb_size', '64', '--batch_size', '1024', '--eval_batch_size', '512',
                       '--lr', '0.001', '--l2', '0.000001', '--num_neg', '1', '--num_workers', '0',
                       '--topk', '5,10,20', '--metric', 'HR,NDCG', '--main_metric', 'NDCG@20',
                       '--test_all', '0', '--save_final_results', '0',
                       '--log_file', str(run / 'train.log'), '--model_path', str(run / 'model.pt')]
                if model == 'LightGCN':
                    cmd += ['--n_layers', '1']
                if model == 'VarBPRMF':
                    cmd += ['--var_m', '2', '--var_n', '4', '--var_loss', 'plugin',
                            '--cpos', '4', '--cneg', '4', '--pos_rarity', '.2',
                            '--pos_hardness', '.8', '--neg_hardness', '1']
                (run / 'command.json').write_text(json.dumps({'cwd': str(ROOT / 'src'), 'argv': cmd}, indent=2))
                print('Running', run.name, 'device=' + ('cuda' if gpu else 'cpu'), flush=True)
                start = time.monotonic()
                with (run / 'console.log').open('w') as stream:
                    completed = subprocess.run(cmd, cwd=ROOT / 'src', env=env, stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    print((run / 'console.log').read_text()[-5000:])
                    raise SystemExit('Training failed; see ' + str(run / 'console.log'))
                text = (run / 'train.log').read_text()
                final = re.findall(r'Test After Training: \(([^\n]+)\)', text)[-1]
                metrics = {key: float(value) for key, value in re.findall(r'((?:HR|NDCG)@\d+):\s*([0-9.]+)', final)}
                best = re.findall(r'Best Iter\(dev\)=\s*(\d+)', text)
                row = dict(dataset=dataset, model=model, seed=seed, epochs_budget=epochs,
                           best_epoch=int(best[-1]), seconds=round(time.monotonic() - start, 2), **metrics)
                result_path.write_text(json.dumps(row, indent=2))
                rows.append(row)
                print('Completed', row, flush=True)
                with (base / 'results.csv').open('w') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader(); writer.writerows(rows)
    import pandas as pd
    frame = pd.DataFrame(rows)
    frame.groupby(['dataset', 'model'])[[c for c in frame if '@' in c]].agg(['mean', 'std']).to_csv(base / 'summary.csv')
    print('Results saved:', base, flush=True)


if __name__ == '__main__':
    main()
