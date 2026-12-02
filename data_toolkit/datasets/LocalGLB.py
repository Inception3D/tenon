"""
Local-directory GLB source for the TRELLIS.2 data_toolkit.

Unlike the ObjaverseXL/ABO/etc. sources (which download from a remote hub), this
loader treats a directory of `.glb` files that already live on local disk as the
dataset. Every toolkit script does `importlib.import_module(f'datasets.{SUBSET}')`
and expects this module to expose `add_args`, `get_metadata`, `foreach_instance`
and `download`.

Usage (only the FIRST build_metadata call needs --glb_root; later stages read the
saved metadata.csv):

    python data_toolkit/build_metadata.py LocalGLB \
        --root datasets/my_dataset \
        --glb_root /path/to/glbs \
        --max_instances 300
"""
import os
import glob
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# data_toolkit/ is on sys.path[0] because the toolkit scripts live there, so the
# shared helpers in data_toolkit/utils.py import directly as `utils`.
from utils import get_file_hash


def add_args(parser):
    parser.add_argument('--glb_root', type=str, default=None,
                        help='Directory (or comma-separated list of dirs) of .glb files to '
                             'register. Only needed for the first build_metadata.py run.')
    parser.add_argument('--max_instances', type=int, default=None,
                        help='Cap the number of assets registered (handy for small pilots).')


def _hash_one(path):
    try:
        return {'sha256': get_file_hash(path), 'local_path': os.path.abspath(path)}
    except Exception as e:
        print(f'Error hashing {path}: {e}')
        return None


def get_metadata(**kwargs):
    """Scan --glb_root for .glb files and build the base metadata table.

    Each asset is keyed by the sha256 of its file content (the join key used by
    every downstream stage). `local_path` is stored as an ABSOLUTE path so that
    `os.path.join(<any output_dir>, local_path)` in `foreach_instance` resolves
    straight back to the original file -- no copying/downloading required.

    A constant `aesthetic_score` is injected because the training datasets filter
    on `aesthetic_score >= min_aesthetic_score` (default 5.0) and this repo ships
    no aesthetic-scoring step. 6.0 clears every shipped config's threshold.
    """
    glb_root = kwargs.get('glb_root')
    if not glb_root:
        raise ValueError(
            'LocalGLB.get_metadata requires --glb_root on the first build_metadata.py run.')

    roots = [r.strip() for r in glb_root.split(',') if r.strip()]
    files = []
    for r in roots:
        r = os.path.expanduser(r)
        if os.path.isfile(r) and r.endswith('.glb'):
            files.append(r)
        else:
            files.extend(glob.glob(os.path.join(r, '**', '*.glb'), recursive=True))
    files = sorted(set(files))

    max_instances = kwargs.get('max_instances')
    if max_instances is not None:
        files = files[:max_instances]

    print(f'Found {len(files)} .glb files under {roots}. Hashing...')
    records = []
    with ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 8))) as ex:
        for rec in tqdm(ex.map(_hash_one, files), total=len(files), desc='Hashing'):
            if rec is not None:
                records.append(rec)

    metadata = pd.DataFrame.from_records(records)
    metadata = metadata.drop_duplicates(subset='sha256').reset_index(drop=True)
    metadata['aesthetic_score'] = 6.0
    print(f'Registered {len(metadata)} unique assets.')
    return metadata


def foreach_instance(metadata, output_dir, func, max_workers=None,
                     desc='Processing objects', no_file=False):
    """Run `func(file, metadatum)` over every row of `metadata` in parallel.

    - `file` is `os.path.join(output_dir, local_path)` (which equals `local_path`
      when it is absolute), or `None` when `no_file=True` (e.g. dual_grid.py, which
      works from the mesh dump rather than the raw glb).
    - Records returned by `func` (dicts) are collected into a DataFrame.
    - `max_workers=0` (the toolkit default) falls back to cpu_count.
    """
    max_workers = max_workers or os.cpu_count()
    records = []
    metadata_records = metadata.to_dict('records')

    def worker(metadatum):
        try:
            if no_file:
                file = None
            else:
                local_path = metadatum['local_path']
                file = os.path.join(output_dir, local_path) if output_dir is not None else local_path
            record = func(file, metadatum)
            if record is not None:
                records.append(record)
        except Exception as e:
            print(f"Error processing object {metadatum.get('sha256')}: {e}")

    with ThreadPoolExecutor(max_workers=max_workers) as executor, \
            tqdm(total=len(metadata_records), desc=desc) as pbar:
        def wrapped(m):
            worker(m)
            pbar.update()
        list(executor.map(wrapped, metadata_records))

    return pd.DataFrame.from_records(records)


def download(metadata, **kwargs):
    """No-op: assets are already local. Return the rows whose files exist so that
    download.py (if ever run) records a valid `local_path`."""
    records = []
    for m in metadata.to_dict('records'):
        lp = m.get('local_path')
        if lp and os.path.exists(lp):
            records.append({'sha256': m['sha256'], 'local_path': lp})
    return pd.DataFrame.from_records(records)
