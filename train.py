import os
import sys
import json
import glob
import argparse
from easydict import EasyDict as edict

import torch
import torch.multiprocessing as mp
import numpy as np
import random

from trellis2 import models, datasets, trainers
from trellis2.utils.dist_utils import setup_dist


def find_ckpt(cfg):
    # Load checkpoint
    cfg['load_ckpt'] = None
    if cfg.load_dir != '':
        if cfg.ckpt == 'latest':
            files = glob.glob(os.path.join(cfg.load_dir, 'ckpts', 'misc_*.pt'))
            if len(files) != 0:
                cfg.load_ckpt = max([
                    int(os.path.basename(f).split('step')[-1].split('.')[0])
                    for f in files
                ])
        elif cfg.ckpt == 'none':
            cfg.load_ckpt = None
        else:
            cfg.load_ckpt = int(cfg.ckpt)
    return cfg


def setup_rng(rank):
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def get_model_summary(model):
    model_summary = 'Parameters:\n'
    model_summary += '=' * 128 + '\n'
    model_summary += f'{"Name":<{72}}{"Shape":<{32}}{"Type":<{16}}{"Grad"}\n'
    num_params = 0
    num_trainable_params = 0
    for name, param in model.named_parameters():
        model_summary += f'{name:<{72}}{str(param.shape):<{32}}{str(param.dtype):<{16}}{param.requires_grad}\n'
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    model_summary += '\n'
    model_summary += f'Number of parameters: {num_params}\n'
    model_summary += f'Number of trainable parameters: {num_trainable_params}\n'
    return model_summary


def main(local_rank, cfg):
    # Set up distributed training
    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus
    if world_size > 1:
        setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

    # Seed rngs
    setup_rng(rank)

    # Load data
    dataset = getattr(datasets, cfg.dataset.name)(cfg.data_dir, **cfg.dataset.args)

    # Build model
    model_dict = {
        name: getattr(models, model.name)(**model.args).cuda()
        for name, model in cfg.models.items()
    }

    # Model summary
    if rank == 0:
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as fp:
            json.dump(cfg, fp, indent=4)   # full merged config (incl. data roots, overrides) for reproducibility
        # Record exactly which assets (sha256) this run trains on, in dataloader order.
        instances = getattr(dataset, 'instances', [])
        meta = getattr(dataset, 'metadata', None)
        extra_cols = [c for c in ('asset_id', 'category', 'source', 'num_parts', 'dual_grid_size', 'aesthetic_score')
                      if meta is not None and c in getattr(meta, 'columns', [])]
        # The concatenated metadata index may contain the same SHA in multiple
        # sources. Repeated `meta.loc[sha]` then performs a full boolean scan per
        # asset and can make startup take tens of minutes. Materialize the rows
        # once with a unique lookup index before writing the manifest.
        instance_shas = [sha256 for _, sha256 in instances]
        if meta is not None and extra_cols:
            unique_meta = meta.loc[~meta.index.duplicated(keep='first'), extra_cols]
            manifest_values = unique_meta.reindex(instance_shas).to_numpy()
        else:
            manifest_values = None
        with open(os.path.join(cfg.output_dir, 'train_instances.txt'), 'w') as fp:
            print(f'# {len(instances)} training assets (dataset order) for {cfg.dataset.name}', file=fp)
            print(f'# columns: index\tsha256' + (('\t' + '\t'.join(extra_cols)) if extra_cols else ''), file=fp)
            for i, (_root, sha256) in enumerate(instances):
                vals = '' if manifest_values is None else ''.join(
                    f'\t{value}' for value in manifest_values[i]
                )
                print(f'{i}\t{sha256}{vals}', file=fp)
        for name, backbone in model_dict.items():
            model_summary = get_model_summary(backbone)
            print(f'\n\nBackbone: {name}\n' + model_summary)
            with open(os.path.join(cfg.output_dir, f'{name}_model_summary.txt'), 'w') as fp:
                print(model_summary, file=fp)

    # Build trainer
    trainer = getattr(trainers, cfg.trainer.name)(model_dict, dataset, **cfg.trainer.args, output_dir=cfg.output_dir, load_dir=cfg.load_dir, step=cfg.load_ckpt)

    # Train
    if not cfg.tryrun:
        if cfg.profile:
            trainer.profile()
        else:
            trainer.run()


if __name__ == '__main__':
    # Arguments and config
    parser = argparse.ArgumentParser()
    ## config
    parser.add_argument('--config', type=str, required=True, help='Experiment config file')
    ## io and resume
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--load_dir', type=str, default='', help='Load directory, default to output_dir')
    parser.add_argument('--ckpt', type=str, default='latest', help='Checkpoint step to resume training, default to latest')
    parser.add_argument('--data_dir', type=str, default='./data/', help='Data directory')
    parser.add_argument('--auto_retry', type=int, default=3, help='Number of retries on error')
    ## dubug
    parser.add_argument('--tryrun', action='store_true', help='Try run without training')
    parser.add_argument('--profile', action='store_true', help='Profile training')
    ## multi-node and multi-gpu
    parser.add_argument('--num_nodes', type=int, default=1, help='Number of nodes')
    parser.add_argument('--node_rank', type=int, default=0, help='Node rank')
    parser.add_argument('--num_gpus', type=int, default=-1, help='Number of GPUs per node, default to all')
    parser.add_argument('--master_addr', type=str, default='localhost', help='Master address for distributed training')
    parser.add_argument('--master_port', type=str, default='12345', help='Port for distributed training')
    ## optional config overrides (None = keep the value from --config)
    parser.add_argument('--lr',            type=float, default=None, help='override trainer.optimizer.lr')
    parser.add_argument('--max_steps',     type=int,   default=None, help='override trainer.max_steps')
    parser.add_argument('--lambda_part',   type=float, default=None, help='override trainer.lambda_part')
    parser.add_argument('--max_instances', type=int,   default=None, help='override dataset.max_instances')
    parser.add_argument('--only_instances', type=str,  default=None, help='override dataset.only_instances with a manifest path or comma-separated IDs')
    parser.add_argument('--batch_size',    type=int,   default=None, help='override trainer.batch_size_per_gpu')
    parser.add_argument('--batch_split',   type=int,   default=None, help='override trainer.batch_split (gradient-accumulation microbatches)')
    parser.add_argument('--i_sample',      type=int,   default=None, help='override trainer.i_sample (snapshot interval)')
    parser.add_argument('--i_save',        type=int,   default=None, help='override trainer.i_save (checkpoint interval)')
    parser.add_argument('--num_workers',   type=int,   default=None, help='override trainer.num_workers (DataLoader workers per proc; auto-capped if unset)')
    opt = parser.parse_args()
    opt.load_dir = opt.load_dir if opt.load_dir != '' else opt.output_dir
    opt.num_gpus = torch.cuda.device_count() if opt.num_gpus == -1 else opt.num_gpus
    ## Load config
    config = json.load(open(opt.config, 'r'))
    ## Apply optional CLI overrides onto the config (None = keep the config value),
    ## then drop the flat keys so they don't leak into cfg as stray top-level entries.
    _overrides = {
        'lr':            lambda v: config['trainer']['args']['optimizer']['args'].update(lr=v),
        'max_steps':     lambda v: config['trainer']['args'].update(max_steps=v),
        'lambda_part':   lambda v: config['trainer']['args'].update(lambda_part=v),
        'max_instances': lambda v: config['dataset']['args'].update(max_instances=v),
        'only_instances': lambda v: config['dataset']['args'].update(only_instances=v),
        'batch_size':    lambda v: config['trainer']['args'].update(batch_size_per_gpu=v),
        'batch_split':   lambda v: config['trainer']['args'].update(batch_split=v),
        'i_sample':      lambda v: config['trainer']['args'].update(i_sample=v),
        'i_save':        lambda v: config['trainer']['args'].update(i_save=v),
        'num_workers':   lambda v: config['trainer']['args'].update(num_workers=v),
    }
    for _k, _apply in _overrides.items():
        _v = opt.__dict__.pop(_k)
        if _v is not None:
            _apply(_v)
            print(f'[override] {_k} = {_v}')
    ## Combine arguments and config
    cfg = edict()
    cfg.update(opt.__dict__)
    cfg.update(config)
    print('\n\nConfig:')
    print('=' * 80)
    print(json.dumps(cfg.__dict__, indent=4))

    # Prepare output directory
    if cfg.node_rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)
        ## Save command and config
        with open(os.path.join(cfg.output_dir, 'command.txt'), 'w') as fp:
            print(' '.join(['python'] + sys.argv), file=fp)
        with open(os.path.join(cfg.output_dir, 'config.json'), 'w') as fp:
            json.dump(config, fp, indent=4)

    # Run
    if cfg.auto_retry == 0:
        cfg = find_ckpt(cfg)
        if cfg.num_gpus > 1:
            mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
        else:
            main(0, cfg)
    else:
        for rty in range(cfg.auto_retry):
            try:
                cfg = find_ckpt(cfg)
                if cfg.num_gpus > 1:
                    mp.spawn(main, args=(cfg,), nprocs=cfg.num_gpus, join=True)
                else:
                    main(0, cfg)
                break
            except Exception as e:
                print(f'Error: {e}')
                print(f'Retrying ({rty + 1}/{cfg.auto_retry})...')
            
