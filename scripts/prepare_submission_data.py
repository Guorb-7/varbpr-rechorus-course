"""Obtain original data from its providers, or copy the user's existing local splits.

Interaction data are deliberately excluded from the submission archive.
The expected hashes pin the exact splits used in the report.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + '.partial')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=300) as response, temp.open('wb') as stream:
                shutil.copyfileobj(response, stream)
            temp.replace(target)
            return
        except Exception:
            if attempt == 2:
                raise
            print('Retrying download:', url, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-source', type=Path, help='Existing data/ directory on this computer')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'data' / 'submission_data_manifest.json').read_text())
    if args.local_source:
        for dataset, files in manifest['splits'].items():
            for name, expected in files.items():
                source = args.local_source / dataset / name
                if sha(source) != expected:
                    raise SystemExit('Local split does not match the report: ' + str(source))
                target = ROOT / 'data' / dataset / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if source.resolve() != target.resolve():
                    shutil.copy2(source, target)
    else:
        grocery = 'Grocery_and_Gourmet_Food'
        for name, expected in manifest['splits'][grocery].items():
            target = ROOT / 'data' / grocery / name
            if not target.exists() or sha(target) != expected:
                url = 'https://raw.githubusercontent.com/THUwangcy/ReChorus/{}/data/{}/{}'.format(
                    manifest['rechorus_commit'], grocery, name)
                print('Downloading', grocery, name, flush=True)
                download(url, target)
        movie = 'MovieLens_1M'
        ready = all((ROOT / 'data' / movie / name).exists()
                    and sha(ROOT / 'data' / movie / name) == expected
                    for name, expected in manifest['splits'][movie].items())
        if not ready:
            archive = ROOT / '.cache' / 'data' / 'ml-1m.zip'
            if not archive.exists() or sha(archive) != manifest['movielens_raw_sha256']:
                print('Downloading original MovieLens 1M from GroupLens', flush=True)
                download(manifest['movielens_source'], archive)
            if sha(archive) != manifest['movielens_raw_sha256']:
                raise SystemExit('Original MovieLens archive hash mismatch')
            subprocess.run([sys.executable, str(ROOT / 'scripts' / 'prepare_movielens.py'),
                            '--zip', str(archive)], check=True)
    for dataset, files in manifest['splits'].items():
        for name, expected in files.items():
            target = ROOT / 'data' / dataset / name
            if sha(target) != expected:
                raise SystemExit('Prepared split differs from report: ' + str(target))
    print('PASS: all six train/dev/test files match the report SHA256 values.')


if __name__ == '__main__':
    main()
