"""Download the pinned raw data files and verify their SHA-256 checksums.

Every file is pinned to an exact upstream revision and checked against a
recorded SHA-256. A checksum mismatch aborts the pipeline loudly instead of
silently evaluating on different data.
"""

import hashlib
import os
import sys
import urllib.request
import zipfile

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'raw')

FILES = [
    {
        'name': 'arcd-train.parquet',
        'url': 'https://huggingface.co/datasets/hsseinmz/arcd/resolve/cc6906b/plain_text/train-00000-of-00001.parquet',
        'sha256': '8167f99702ed6b2457ba74b044b2b04bce61e70ac3df5fe46c0386a31a307490',
    },
    {
        'name': 'arcd-validation.parquet',
        'url': 'https://huggingface.co/datasets/hsseinmz/arcd/resolve/cc6906b/plain_text/validation-00000-of-00001.parquet',
        'sha256': 'a74775a55a6b13d8430c2127be32efeb5c463a201c864b876d6eec29067072f8',
    },
    {
        'name': 'tydiqa-goldp-train.parquet',
        'url': 'https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/da78f23f/secondary_task/train-00000-of-00001.parquet',
        'sha256': '8139944554bcd89f6c4b167b93c9a63ec44a6d97b8caebe049061f78fcc0e786',
    },
    {
        'name': 'tydiqa-goldp-validation.parquet',
        'url': 'https://huggingface.co/datasets/google-research-datasets/tydiqa/resolve/da78f23f/secondary_task/validation-00000-of-00001.parquet',
        'sha256': '38760fbfc8fa4d0765026d56cfbb65a39231ad8cf5afef40f9c962a26bd3f94d',
    },
    {
        'name': 'MLQA_V1.zip',
        'url': 'https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip',
        'sha256': '246e8089933d13007fe80684d5c5c0713d6834cf8b3b4a0ec7c66f0a0d2baac8',
    },
]


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download_all(data_dir: str = DATA_DIR) -> None:
    os.makedirs(data_dir, exist_ok=True)
    for spec in FILES:
        dest = os.path.join(data_dir, spec['name'])
        if os.path.exists(dest) and sha256_of(dest) == spec['sha256']:
            print('ok (cached): %s' % spec['name'])
            continue
        print('downloading: %s' % spec['url'])
        tmp = dest + '.part'
        urllib.request.urlretrieve(spec['url'], tmp)
        got = sha256_of(tmp)
        if got != spec['sha256']:
            os.remove(tmp)
            sys.exit(
                'CHECKSUM MISMATCH for %s\n  expected: %s\n  got:      %s\n'
                'Aborting: refusing to run on unverified data.' % (spec['name'], spec['sha256'], got)
            )
        os.replace(tmp, dest)
        print('ok (verified): %s' % spec['name'])
    mlqa_zip = os.path.join(data_dir, 'MLQA_V1.zip')
    mlqa_dir = os.path.join(data_dir, 'mlqa')
    if not os.path.isdir(mlqa_dir):
        with zipfile.ZipFile(mlqa_zip) as z:
            z.extractall(mlqa_dir)
        print('extracted: MLQA_V1.zip -> mlqa/')


if __name__ == '__main__':
    download_all()
