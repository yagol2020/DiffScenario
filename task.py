from __future__ import annotations
import argparse
from pathlib import Path
import runpy
import sys
from my_utils.utils import load_config, resolve_project_path

ROOT = Path(__file__).resolve().parent
MODULES = {
    'world-model-cache': 'world_model.build_reactive_cache',
    'world-model-train': 'world_model.train_reactive',
    'world-model-eval': 'world_model.eval_reactive',
    'diffusion-train-stage2': 'diffusion.finetune_interaction_proto',
    'sample': 'diffusion.sampling',
    'carla': 'simulation.carla_sim',
}


def _has(args: list[str], flag: str) -> bool:
    return any(arg == flag or arg.startswith(flag + '=') for arg in args)


def _default(args: list[str], flag: str, value: object) -> None:
    if not _has(args, flag):
        args.extend([flag, str(value)])


def _run_module(module: str, args: list[str]) -> None:
    previous = sys.argv
    try:
        sys.argv = [module, *args]
        runpy.run_module(module, run_name='__main__')
    finally:
        sys.argv = previous


def _stage1(argv: list[str]) -> None:
    config = load_config()
    default_out_dir = str(resolve_project_path(config['diffusion']['model_save_dir']))
    parser = argparse.ArgumentParser()
    parser.add_argument('--save-ckpt-dir', '--out-dir', dest='out_dir', default=default_out_dir)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--num-workers', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--seed', type=int, default=2027)
    args = parser.parse_args(argv)
    overrides = {
        'standard_epochs': args.epochs,
        'batch_size': args.batch_size,
        'diffusion_num_workers': args.num_workers,
        'learning_rate': args.lr,
    }
    from diffusion.train import train
    train(save_ckpt_dir=args.out_dir, training_overrides=overrides, seed=args.seed)


def _world_model_cache(argv: list[str], config: dict) -> None:
    if _has(argv, '--data-dir') or _has(argv, '--cache-dir'):
        _run_module(MODULES['world-model-cache'], argv)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    parser.add_argument('--num-workers', type=int, default=int(config.get('num_workers', 8)))
    options, extra = parser.parse_known_args(argv)
    data_root = resolve_project_path(config['data']['data_dir'])
    for split in options.splits:
        data_dir = data_root / f'nuplan_{split}'
        cache_key = f'{split}_cache'
        if cache_key in config.get('training', {}):
            cache_dir = resolve_project_path(config['training'][cache_key])
        else:
            cache_dir = resolve_project_path(f'/path/to/outputs/cache/reactive_wm/{split}')
        split_args = [
            '--data-dir', str(data_dir),
            '--cache-dir', str(cache_dir),
            '--num-workers', str(options.num_workers),
            *extra,
        ]
        _run_module(MODULES['world-model-cache'], split_args)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    choices = ('preprocess', 'diffusion-train-stage1', *MODULES)
    parser.add_argument('task', choices=choices)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    command = parser.parse_args(argv)
    args = list(command.args)
    if args[:1] == ['--']:
        args = args[1:]
    config = load_config()
    if command.task == 'preprocess':
        child = argparse.ArgumentParser()
        child.add_argument('--splits', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val', 'test'])
        options = child.parse_args(args)
        sys.path.append(str(resolve_project_path(config['external']['nuplan_devkit_root'])))
        from dataset_process.nuplan_processor import process_splits
        process_splits(options.splits)
        return
    if command.task == 'world-model-cache':
        _world_model_cache(args, config)
        return
    if command.task == 'diffusion-train-stage1':
        _stage1(args)
        return
    if command.task in {'world-model-train', 'diffusion-train-stage2'}:
        for split in ('train', 'val'):
            if not (command.task == 'world-model-train' and _has(args, f'--{split}-dir')):
                _default(args, f'--{split}-cache', resolve_project_path(config['training'][f'{split}_cache']))
        if command.task == 'world-model-train':
            wm_cfg = config['world_model']
            for (flag, value) in {
                '--out-dir': resolve_project_path(wm_cfg.get('wm_save_dir', '/path/to/outputs/world_model')),
                '--epochs': int(wm_cfg.get('wm_epochs', 30)),
                '--traj-weight': float(wm_cfg.get('wm_ego_mse_loss_weight', 1.0)),
                '--risk-weight': float(wm_cfg.get('wm_risk_loss_weight', 0.4)),
                '--reaction-lag-steps': int(wm_cfg.get('wm_reaction_lag_steps', 3)),
                '--val-interval': 1,
            }.items():
                _default(args, flag, value)
        else:
            wm_cfg = config['world_model']
            diff_cfg = config['diffusion']
            for (flag, value) in {
                '--wm-ckpt-dir': resolve_project_path(wm_cfg.get('wm_save_dir', '/path/to/outputs/world_model')),
                '--phase1-dir': resolve_project_path(diff_cfg.get('model_save_dir', '/path/to/outputs/diffusion_stage1')),
                '--out-dir': resolve_project_path(diff_cfg.get('stage2_save_dir', '/path/to/outputs/diffusion_stage2')),
                '--lambda-risk': float(diff_cfg.get('lambda_risk', 0.095)),
                '--lambda-interaction': float(diff_cfg.get('lambda_interaction', 0.025)),
                '--epochs': int(diff_cfg.get('stage2_epochs', 8)),
            }.items():
                _default(args, flag, value)
    _run_module(MODULES[command.task], args)


if __name__ == '__main__':
    main()
