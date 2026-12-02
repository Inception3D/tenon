import os
import json
import copy
import sys
import importlib
import argparse
import pandas as pd
from easydict import EasyDict as edict
from functools import partial
from subprocess import DEVNULL, call
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import numpy as np
from utils import sphere_hammersley_sequence


BLENDER_LINK = 'https://download.blender.org/release/Blender3.0/blender-3.0.1-linux-x64.tar.xz'
BLENDER_INSTALLATION_PATH = os.environ.get('BLENDER_INSTALLATION_PATH', '/tmp')
DEFAULT_BLENDER_PATH = f'{BLENDER_INSTALLATION_PATH}/blender-3.0.1-linux-x64/blender'
BLENDER_PATH = os.environ.get('TRELLIS_RENDER_BLENDER_PATH',
                              os.environ.get('TRELLIS_BLENDER_PATH', DEFAULT_BLENDER_PATH))

def _install_blender():
    if not os.path.exists(BLENDER_PATH):
        if BLENDER_PATH != DEFAULT_BLENDER_PATH:
            raise FileNotFoundError(
                f'Configured Blender executable does not exist: {BLENDER_PATH}')
        os.system('sudo apt-get update')
        os.system('sudo apt-get install -y libxrender1 libxi6 libxkbcommon-x11-0 libsm6 libxfixes3 libgl1')
        os.system(f'wget {BLENDER_LINK} -P {BLENDER_INSTALLATION_PATH}')
        os.system(f'tar -xvf {BLENDER_INSTALLATION_PATH}/blender-3.0.1-linux-x64.tar.xz -C {BLENDER_INSTALLATION_PATH}')


def _render_cond(file_path, metadatum, root, num_cond_views, output_directory='renders_cond',
                 seed=None, object_axis_transform=None, cond_resolution=1024):
    sha256 = metadatum['sha256']
    output_folder = os.path.join(root, output_directory, sha256)
    os.makedirs(output_folder, exist_ok=True)
    rng = np.random.RandomState(seed) if seed is not None else np.random
    # Build conditional view camera
    yaws = []
    pitchs = []
    offset = (rng.rand(), rng.rand())
    for i in range(num_cond_views):
        y, p = sphere_hammersley_sequence(i, num_cond_views, offset)
        yaws.append(y)
        pitchs.append(p)
    fov_min, fov_max = 10, 70
    radius_min = np.sqrt(3) / 2 / np.sin(fov_max / 360 * np.pi)
    radius_max = np.sqrt(3) / 2 / np.sin(fov_min / 360 * np.pi)
    k_min = 1 / radius_max**2
    k_max = 1 / radius_min**2
    ks = rng.uniform(k_min, k_max, (1000000,))
    radius = [1 / np.sqrt(k) for k in ks]
    fov = [2 * np.arcsin(np.sqrt(3) / 2 / r) for r in radius]
    cond_views = [{'yaw': y, 'pitch': p, 'radius': r, 'fov': f} for y, p, r, f in zip(yaws, pitchs, radius, fov)]
    
    args = [
        BLENDER_PATH, '-b', '-P', os.path.join(os.path.dirname(__file__), 'blender_script', 'render_cond.py'),
        '--',
        '--object', os.path.expanduser(file_path),
        '--cond_views', json.dumps(cond_views),
        '--cond_resolution', str(cond_resolution),
        '--cond_output_folder', output_folder,
        '--engine', 'CYCLES',
    ]
    if object_axis_transform is not None:
        args.extend(['--object_axis_transform', object_axis_transform])
    if file_path.endswith('.blend'):
        args.insert(1, file_path)
    
    if os.environ.get('TRELLIS_RENDER_VERBOSE') == '1':
        return_code = call(args)
    else:
        return_code = call(args, stdout=DEVNULL, stderr=DEVNULL)

    if return_code != 0:
        print(f'[Render Error] {sha256}: Blender exited with code {return_code}', flush=True)
        return None
    
    if os.path.exists(os.path.join(root, output_directory, sha256, 'transforms.json')):
        return {'sha256': sha256, 'cond_rendered': True}
    print(f'[Render Error] {sha256}: transforms.json was not produced', flush=True)
    return None


if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')

    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--download_root', type=str, default=None,
                        help='Directory to save the downloaded files')
    parser.add_argument('--render_cond_root', type=str, default=None,
                        help='Directory to save the mesh dumps')
    parser.add_argument('--filter_low_aesthetic_score', type=float, default=None,
                        help='Filter objects with aesthetic score lower than this value')
    parser.add_argument('--instances', type=str, default=None,
                        help='Instances to process')
    parser.add_argument('--num_cond_views', type=int, default=16,
                        help='Number of conditional views to render')
    parser.add_argument('--cond_resolution', type=int, default=1024,
                        help='Stored conditional-image resolution (default: 1024)')
    parser.add_argument('--render_cond_dirname', type=str, default='renders_cond',
                        help='Output directory name below --render_cond_root (default: renders_cond)')
    dataset_utils.add_args(parser)
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_workers', type=int, default=8)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))
    opt.download_root = opt.download_root or opt.root
    opt.render_cond_root = opt.render_cond_root or opt.root

    if opt.cond_resolution < 1:
        raise ValueError('--cond_resolution must be positive')

    os.makedirs(os.path.join(opt.render_cond_root, opt.render_cond_dirname, 'new_records'), exist_ok=True)
    
    # install blender
    print('Checking blender...', flush=True)
    _install_blender()

    # get file list
    if not os.path.exists(os.path.join(opt.root, 'metadata.csv')):
        raise ValueError('metadata.csv not found')
    metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv')).set_index('sha256')
    if os.path.exists(os.path.join(opt.root, 'aesthetic_scores', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.root, 'aesthetic_scores','metadata.csv')).set_index('sha256'))
    if os.path.exists(os.path.join(opt.download_root, 'raw', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.download_root, 'raw', 'metadata.csv')).set_index('sha256'))
    if os.path.exists(os.path.join(opt.render_cond_root, opt.render_cond_dirname, 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(
            opt.render_cond_root, opt.render_cond_dirname, 'metadata.csv')).set_index('sha256'))
    metadata = metadata.reset_index()
    if opt.instances is None:
        metadata = metadata[metadata['local_path'].notna()]
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata['aesthetic_score'] >= opt.filter_low_aesthetic_score]
        if 'cond_rendered' in metadata.columns:
            metadata = metadata[(metadata['cond_rendered'] != True)]
    else:
        if os.path.exists(opt.instances):
            with open(opt.instances, 'r') as f:
                instances = f.read().splitlines()
        else:
            instances = opt.instances.split(',')
        metadata = metadata[metadata['sha256'].isin(instances)]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]
    records = []

    # filter out objects that are already processed
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor, \
        tqdm(total=len(metadata), desc="Filtering existing objects") as pbar:
        def check_sha256(sha256):
            if os.path.exists(os.path.join(
                    opt.render_cond_root, opt.render_cond_dirname, sha256, 'transforms.json')):
                records.append({'sha256': sha256, 'cond_rendered': True})
            pbar.update()
        executor.map(check_sha256, metadata['sha256'].values)
        executor.shutdown(wait=True)
    existing_sha256 = set(r['sha256'] for r in records)
    metadata = metadata[~metadata['sha256'].isin(existing_sha256)]

    print(f'Processing {len(metadata)} objects...')

    # process objects
    func = partial(
        _render_cond,
        root=opt.render_cond_root,
        num_cond_views=opt.num_cond_views,
        output_directory=opt.render_cond_dirname,
        cond_resolution=opt.cond_resolution,
    )
    cond_rendered = dataset_utils.foreach_instance(metadata, opt.render_cond_root, func, max_workers=opt.max_workers, desc='Rendering objects')
    cond_rendered = pd.concat([cond_rendered, pd.DataFrame.from_records(records)])
    cond_rendered.to_csv(os.path.join(
        opt.render_cond_root, opt.render_cond_dirname, 'new_records', f'part_{opt.rank}.csv'),
        index=False,
    )
