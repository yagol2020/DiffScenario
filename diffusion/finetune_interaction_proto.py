from __future__ import annotations
import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset_process.normalizer import TrajectoryNormalizer
from diffusion.encoders import EgoRouteEncoder, MapEncoder, NPCPastTrajectoryEncoder, npc_history_xy_heading_speed_to_xy_cos_sin
from diffusion.interaction_guided import (
    RISK_GRAD_PATHS,
    InteractionFinetuneDataset,
    InteractionLossConfig,
    compute_risk_interaction_objective,
    predict_npc_future_from_noise,
)
from diffusion.interaction_runtime import configure_control_group, max_metrics, sum_metrics, wait_for_all_ranks
from diffusion.models import TemporalUNet
from diffusion.pipeline import DDPMPipeline
from diffusion.train import (
    _compute_diffusion_loss,
    _map_coords,
    _map_token_padding_mask,
    _validate_checkpoint_architecture,
    _write_checkpoint_metadata,
)
from my_utils.utils import load_config
from world_model.reactive_model import (
    build_reactive_world_model,
    load_reactive_architecture,
    prepare_reactive_world_model_for_backprop,
    validate_reactive_architecture,
)

MODULE_NAMES = ('unet', 'map_encoder', 'npc_history_encoder', 'ego_route_encoder')
BEST_PREFIX = 'best_'
LAST_PREFIX = 'last_'
METRICS_FILENAME = 'metrics.csv'
PROGRESS_EVERY = 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Stage 2 diffusion fine-tuning with frozen world-model (R, I) feedback (Eq. 7).')
    parser.add_argument('--wm-ckpt-dir', required=True)
    parser.add_argument('--phase1-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--train-cache', required=True)
    parser.add_argument('--val-cache', required=True)
    parser.add_argument('--lambda-risk', type=float, default=0.095)
    parser.add_argument('--lambda-interaction', type=float, default=0.025)
    parser.add_argument('--risk-grad-path', choices=RISK_GRAD_PATHS, default='full')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--max-train-samples', type=int, default=None)
    parser.add_argument('--max-val-samples', type=int, default=None)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--num-workers', type=int, default=6)
    parser.add_argument('--wm-checkpoint-file', choices=('best', 'last'), default='best')
    parser.add_argument('--val-interval', type=int, default=1)
    parser.add_argument('--distributed-timeout-seconds', type=int, default=1800)
    parser.add_argument('--max-train-batches', type=int, default=0)
    parser.add_argument('--max-val-batches', type=int, default=0)
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args(argv)
    if args.epochs <= 0:
        parser.error('--epochs must be positive')
    return args


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_save(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(state, tmp)
    os.replace(tmp, path)


def _atomic_write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2)
    os.replace(tmp, path)


def build_models(config: dict, npc_count: int):
    data_cfg = config['data']
    diff_cfg = config['diffusion']
    feature_dim = int(diff_cfg['feature_dim'])
    diffusion_feature_dim = feature_dim * npc_count
    diffusion_map_feature_dim = int(diff_cfg.get('map_feature_dim', 16))
    unet = TemporalUNet(
        feature_dim=diffusion_feature_dim,
        map_embed_dim=int(diff_cfg['map_embed_dim']),
        history_embed_dim=int(diff_cfg['history_embed_dim']),
        base_channels=int(diff_cfg['base_channels']),
        cross_attn_heads=int(diff_cfg.get('cross_attn_heads', 4)),
        ordered_npc_count=npc_count if diff_cfg.get('ordered_npc_conditioning', False) else None,
    )
    map_encoder = MapEncoder(
        points_per_lane=int(data_cfg['points_per_lane']),
        embed_dim=int(diff_cfg['map_embed_dim']),
        max_lanes=int(data_cfg['max_lanes']),
        map_feature_dim=diffusion_map_feature_dim,
    )
    npc_history_encoder = NPCPastTrajectoryEncoder(
        feature_dim=feature_dim,
        hidden_dim=int(diff_cfg['history_hidden_dim']),
        embed_dim=int(diff_cfg['history_embed_dim']),
        max_agents=npc_count,
        max_history_len=int(data_cfg['past_steps']) + 1,
    )
    ego_route_encoder = EgoRouteEncoder(
        hidden_dim=int(diff_cfg['history_hidden_dim']),
        embed_dim=int(diff_cfg['history_embed_dim']),
        max_route_len=int(data_cfg['future_steps']),
    )
    return (unet, map_encoder, npc_history_encoder, ego_route_encoder)


def load_phase1(models: dict, phase1_dir: Path, normalizer, *, map_feature_dim: int | None = None) -> None:
    if map_feature_dim is not None:
        _validate_checkpoint_architecture(phase1_dir, int(map_feature_dim))
    for (name, module) in models.items():
        path = phase1_dir / f'{BEST_PREFIX}{name}.pth'
        if not path.exists():
            raise FileNotFoundError(f'missing Stage 1 checkpoint: {path}')
        module.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    normalizer.load_state_dict(torch.load(phase1_dir / 'normalizer.pth', map_location='cpu', weights_only=True))


def load_world_model(args, config: dict, npc_count: int, device: torch.device):
    validate_reactive_architecture(
        args.wm_ckpt_dir,
        expected_past_steps=int(config['data']['past_steps']),
        expected_future_steps=int(config['data']['future_steps']),
        expected_num_npcs=npc_count,
    )
    metadata = load_reactive_architecture(args.wm_ckpt_dir)
    world_model = build_reactive_world_model(metadata).to(device)
    path = Path(args.wm_ckpt_dir) / f'{args.wm_checkpoint_file}_reactive_world_model.pth'
    payload = torch.load(path, map_location='cpu')
    state = payload.get('state_dict', payload) if isinstance(payload, dict) else payload
    world_model.load_state_dict(state)
    prepare_reactive_world_model_for_backprop(world_model)
    if any(p.requires_grad for p in world_model.parameters()):
        raise RuntimeError('world model parameters must be frozen for Stage 2')
    return world_model


def build_dataset(args, config: dict, npc_count: int, split: str):
    cache_dir = getattr(args, f'{split}_cache')
    max_samples = getattr(args, f'max_{split}_samples')
    return InteractionFinetuneDataset(
        cache_dir=cache_dir,
        diffusion_trajectory_repr=str(config['diffusion']['trajectory_repr']),
        past_steps=int(config['data']['past_steps']),
        future_steps=int(config['data']['future_steps']),
        context_agents=int(config['world_model'].get('wm_context_agent_count', 32)),
        npc_count=npc_count,
        max_lanes=int(config['data']['max_lanes']),
        points_per_lane=int(config['data']['points_per_lane']),
        map_feature_dim=int(config['data'].get('map_feature_dim', 16)),
        diffusion_map_feature_dim=int(config['diffusion'].get('map_feature_dim', 16)),
        dt=float(config['data'].get('sample_rate', 0.1)),
        min_future_valid_steps=int(config['diffusion'].get('min_future_valid_steps', 32)),
        max_samples=max_samples,
        subset_seed=args.seed,
    )


def _forward_noise(batch: dict, config: dict, models: dict, normalizer, ddpm, device, generator=None) -> dict:
    data_cfg = config['data']
    npc_count = min(int(config['diffusion'].get('predicted_npc_count', 4)), int(data_cfg.get('max_agents', 32)))
    agent_future_norm = normalizer.normalize(batch['diffusion_agent_future'])
    npc_context = models['npc_history_encoder'](npc_history_xy_heading_speed_to_xy_cos_sin(batch['npc_history']), batch['npc_valid'])
    route_context = models['ego_route_encoder'](batch['diffusion_ego_route'])
    map_tokens = models['map_encoder'](batch['map_tensor'])
    diffusion_map_feature_dim = int(config['diffusion'].get('map_feature_dim', 16))
    map_coords = _map_coords(batch['map_tensor'], int(data_cfg['max_lanes']), int(data_cfg['points_per_lane']), diffusion_map_feature_dim)
    map_kpm = _map_token_padding_mask(map_coords, diffusion_map_feature_dim)
    (noise_mse, predicted_noise, x_t, t_step, _, _) = _compute_diffusion_loss(
        agent_future_norm,
        batch['npc_future_mask'],
        map_tokens,
        route_context,
        npc_context,
        map_kpm,
        models['unet'],
        ddpm,
        device,
        generator=generator,
    )
    return {'noise_mse': noise_mse, 'predicted_noise': predicted_noise, 'x_t': x_t, 't_step': t_step, 'npc_count': npc_count}


def reduce_epoch_metrics(accelerator, metrics: dict, samples: int) -> dict:
    if accelerator is None or accelerator.num_processes <= 1:
        return metrics
    maxima = {'epoch_seconds'}
    mean_keys = [k for k in metrics if k not in maxima]
    packed = [[float(metrics[k]) * float(samples), float(samples)] for k in mean_keys]
    totals = sum_metrics(accelerator, torch.tensor(packed, dtype=torch.float64))
    result = {k: float(t[0] / max(float(t[1]), 1.0)) for (k, t) in zip(mean_keys, totals)}
    for key in maxima:
        if key in metrics:
            result[key] = float(max_metrics(accelerator, torch.tensor([metrics[key]], dtype=torch.float64))[0])
    return result


def compute_stage2_loss(
    batch: dict,
    config: dict,
    world_model,
    models: dict,
    normalizer,
    ddpm,
    device: torch.device,
    args: argparse.Namespace,
    interaction_cfg: InteractionLossConfig,
    generator=None,
) -> dict:
    """Stage 2 fine-tuning loss (Eq. 7): L_2 = L_1 - lambda_risk * R - lambda_int * I."""
    dt = float(config['data'].get('sample_rate', 0.1))
    forward = _forward_noise(batch, config, models, normalizer, ddpm, device, generator=generator)
    l1 = forward['noise_mse']
    total = l1
    risk_mean = 0.0
    interaction_mean = 0.0
    risk_obj_val = 0.0
    int_obj_val = 0.0

    use_risk = float(args.lambda_risk) > 0.0
    use_interaction = float(args.lambda_interaction) > 0.0
    if use_risk or use_interaction:
        pred_npc_future = predict_npc_future_from_noise(
            predicted_noise=forward['predicted_noise'],
            x_t=forward['x_t'],
            t=forward['t_step'],
            ddpm=ddpm,
            normalizer=normalizer,
            npc_history=batch['npc_history'],
            npc_count=forward['npc_count'],
            dt=dt,
        )
        objective = compute_risk_interaction_objective(
            world_model,
            batch,
            pred_npc_future,
            interaction_cfg,
            compute_interaction=use_interaction,
            dt=dt,
        )
        if use_risk:
            total = total - float(args.lambda_risk) * objective['risk_objective']
        if use_interaction:
            total = total - float(args.lambda_interaction) * objective['interaction_objective']
        risk_mean = objective['risk_mean']
        interaction_mean = objective['interaction_mean']
        risk_obj_val = float(objective['risk_objective'].detach())
        int_obj_val = float(objective['interaction_objective'].detach())

    return {
        'total': total,
        'noise_mse': float(l1.detach()),
        'risk_mean': risk_mean,
        'interaction_mean': interaction_mean,
        'risk_objective': risk_obj_val,
        'interaction_objective': int_obj_val,
    }


def train_epoch(args, config: dict, epoch: int, loader: DataLoader, world_model, models: dict, normalizer, ddpm, optimizer, device, interaction_cfg: InteractionLossConfig, accelerator=None) -> dict:
    for module in models.values():
        module.train()
    parameters = [p for m in models.values() for p in m.parameters()]
    is_main = accelerator is None or accelerator.is_main_process
    sums = {'total': 0.0, 'noise_mse': 0.0, 'risk_mean': 0.0, 'interaction_mean': 0.0}
    sample_count = 0
    start = time.perf_counter()
    batch_limit = min(len(loader), args.max_train_batches or len(loader))

    for (step, raw_batch) in enumerate(loader):
        if step >= batch_limit:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for (k, v) in raw_batch.items()}
        bs = int(batch['npc_history'].shape[0])
        out = compute_stage2_loss(batch, config, world_model, models, normalizer, ddpm, device, args, interaction_cfg)
        total = out['total']
        if not bool(torch.isfinite(total)):
            raise RuntimeError(f'non-finite Stage 2 loss at epoch {epoch + 1} step {step + 1}: {float(total)!r}')

        optimizer.zero_grad(set_to_none=True)
        if accelerator is None:
            total.backward()
        else:
            accelerator.backward(total)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip, error_if_nonfinite=True)
        optimizer.step()

        if any(p.grad is not None for p in world_model.parameters()):
            raise RuntimeError('frozen world model received gradients during Stage 2 fine-tuning')

        sums['total'] += float(total.detach()) * bs
        sums['noise_mse'] += out['noise_mse'] * bs
        sums['risk_mean'] += out['risk_mean'] * bs
        sums['interaction_mean'] += out['interaction_mean'] * bs
        sample_count += bs
        if is_main and (step + 1) % PROGRESS_EVERY == 0:
            print(
                f"[Stage 2] epoch {epoch + 1} step {step + 1}/{batch_limit} "
                f"L2={float(total.detach()):.4f} L1={out['noise_mse']:.4f} R={out['risk_mean']:.4f} I={out['interaction_mean']:.4f}",
                flush=True,
            )

    denom = max(sample_count, 1)
    metrics = {k: v / denom for (k, v) in sums.items()}
    metrics['epoch_seconds'] = time.perf_counter() - start
    return reduce_epoch_metrics(accelerator, metrics, sample_count)


@torch.no_grad()
def validate_epoch(args, config: dict, loader: DataLoader, world_model, models: dict, normalizer, ddpm, device, interaction_cfg: InteractionLossConfig, accelerator=None) -> dict:
    for module in models.values():
        module.eval()
    sums = {'total': 0.0, 'noise_mse': 0.0, 'risk_mean': 0.0, 'interaction_mean': 0.0}
    sample_count = 0
    rank = 0 if accelerator is None else int(accelerator.process_index)
    val_gen = torch.Generator(device=device)
    batch_limit = min(len(loader), args.max_val_batches or len(loader))

    for (step, raw_batch) in enumerate(loader):
        if step >= batch_limit:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for (k, v) in raw_batch.items()}
        bs = int(batch['npc_history'].shape[0])
        val_gen.manual_seed(int(args.seed) + 100000 + rank * 10000 + step)
        out = compute_stage2_loss(batch, config, world_model, models, normalizer, ddpm, device, args, interaction_cfg, generator=val_gen)
        sums['total'] += float(out['total'].detach()) * bs
        sums['noise_mse'] += out['noise_mse'] * bs
        sums['risk_mean'] += out['risk_mean'] * bs
        sums['interaction_mean'] += out['interaction_mean'] * bs
        sample_count += bs

    denom = max(sample_count, 1)
    metrics = {k: v / denom for (k, v) in sums.items()}
    return reduce_epoch_metrics(accelerator, metrics, sample_count)


CSV_COLUMNS = [
    'epoch', 'lr',
    'train_total', 'train_noise_mse', 'train_risk_mean', 'train_interaction_mean', 'train_epoch_seconds',
    'val_total', 'val_noise_mse', 'val_risk_mean', 'val_interaction_mean',
]


def append_metrics(path: Path, row: dict) -> None:
    exists = path.exists()
    with open(path, 'a', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, extrasaction='ignore')
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in CSV_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit('--require-cuda was requested but torch.cuda.is_available() is False.')
    config = load_config()
    diffusion_map_feature_dim = int(config['diffusion'].get('map_feature_dim', 16))
    accelerator = Accelerator(
        step_scheduler_with_optimizer=False,
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=True),
            InitProcessGroupKwargs(timeout=datetime.timedelta(seconds=args.distributed_timeout_seconds)),
        ],
    )
    configure_control_group(accelerator, args.distributed_timeout_seconds)
    seed_everything(args.seed + accelerator.process_index)
    device = accelerator.device
    out_dir = Path(args.out_dir)
    if (out_dir / f'{BEST_PREFIX}unet.pth').exists():
        raise SystemExit(f'{out_dir / (BEST_PREFIX + "unet.pth")} already exists; choose a fresh --out-dir')
    out_dir.mkdir(parents=True, exist_ok=True)

    npc_count = min(int(config['diffusion'].get('predicted_npc_count', 4)), int(config['data'].get('max_agents', 32)))
    architecture = _validate_checkpoint_architecture(args.phase1_dir, diffusion_map_feature_dim)
    config['diffusion']['ordered_npc_conditioning'] = bool(architecture.get('ordered_npc_conditioning', False))
    models_dict = dict(zip(MODULE_NAMES, build_models(config, npc_count)))
    normalizer = TrajectoryNormalizer.from_state_dict(torch.load(Path(args.phase1_dir) / 'normalizer.pth', map_location='cpu', weights_only=True))
    load_phase1(models_dict, Path(args.phase1_dir), normalizer, map_feature_dim=diffusion_map_feature_dim)
    for module in models_dict.values():
        module.to(device)
    world_model = load_world_model(args, config, npc_count, device)
    ddpm = DDPMPipeline.from_checkpoint(args.phase1_dir, config['diffusion'], device=device)
    interaction_cfg = InteractionLossConfig(risk_grad_path=args.risk_grad_path)

    train_set = build_dataset(args, config, npc_count, 'train')
    val_set = build_dataset(args, config, npc_count, 'val')
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_set) >= args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=range(accelerator.process_index, len(val_set), accelerator.num_processes),
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=args.num_workers > 0,
    )

    optimizer = optim.AdamW([p for m in models_dict.values() for p in m.parameters()], lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=1e-7)
    prepared = accelerator.prepare(*models_dict.values(), optimizer, train_loader)
    models_dict = dict(zip(MODULE_NAMES, prepared[:len(MODULE_NAMES)]))
    (optimizer, train_loader) = prepared[-2:]
    validation_models = {name: accelerator.unwrap_model(module) for (name, module) in models_dict.items()}

    accelerator.print(
        f'[Stage 2] objective: L2 = L1 - {args.lambda_risk:g}*R - {args.lambda_interaction:g}*I '
        f'| epochs={args.epochs} | train={len(train_set)} val={len(val_set)} | device={device}',
        flush=True,
    )
    best_val_score = float('inf')

    for epoch in range(args.epochs):
        if hasattr(train_loader, 'set_epoch'):
            train_loader.set_epoch(epoch)
        train_metrics = train_epoch(args, config, epoch, train_loader, world_model, models_dict, normalizer, ddpm, optimizer, device, interaction_cfg, accelerator=accelerator)
        if (epoch + 1) % max(args.val_interval, 1) == 0 or epoch + 1 == args.epochs:
            val_metrics = validate_epoch(args, config, val_loader, world_model, validation_models, normalizer, ddpm, device, interaction_cfg, accelerator=accelerator)
        else:
            val_metrics = {'total': float('nan'), 'noise_mse': float('nan'), 'risk_mean': float('nan'), 'interaction_mean': float('nan')}
        scheduler.step()
        lr = float(optimizer.param_groups[0]['lr'])
        if not accelerator.is_main_process:
            wait_for_all_ranks(accelerator)
            continue

        row = {
            'epoch': epoch + 1,
            'lr': lr,
            'train_total': train_metrics['total'],
            'train_noise_mse': train_metrics['noise_mse'],
            'train_risk_mean': train_metrics['risk_mean'],
            'train_interaction_mean': train_metrics['interaction_mean'],
            'train_epoch_seconds': train_metrics['epoch_seconds'],
            'val_total': val_metrics['total'],
            'val_noise_mse': val_metrics['noise_mse'],
            'val_risk_mean': val_metrics['risk_mean'],
            'val_interaction_mean': val_metrics['interaction_mean'],
        }
        append_metrics(out_dir / METRICS_FILENAME, row)
        selected = np.isfinite(val_metrics['total']) and val_metrics['total'] < best_val_score
        if selected:
            best_val_score = float(val_metrics['total'])
            _atomic_write_json({'epoch': epoch + 1, **val_metrics}, out_dir / 'best_val_metrics.json')
        for (name, module) in models_dict.items():
            state = accelerator.unwrap_model(module).state_dict()
            _atomic_save(state, out_dir / f'{LAST_PREFIX}{name}.pth')
            if selected:
                _atomic_save(state, out_dir / f'{BEST_PREFIX}{name}.pth')
        _atomic_save(normalizer.state_dict(), out_dir / 'normalizer.pth')
        _atomic_save(normalizer.state_dict(), out_dir / 'last_normalizer.pth')
        _write_checkpoint_metadata(
            out_dir,
            map_feature_dim=diffusion_map_feature_dim,
            phase='phase2_interaction',
            points_per_lane=int(config['data']['points_per_lane']),
            dt=float(config['data'].get('sample_rate', 0.1)),
            diffusion_process=ddpm.state_dict(),
            ordered_npc_conditioning=config['diffusion']['ordered_npc_conditioning'],
        )
        print(
            f"[Stage 2] epoch {epoch + 1}/{args.epochs} lr={lr:.2e} "
            f"train(L2={train_metrics['total']:.4f} L1={train_metrics['noise_mse']:.4f} R={train_metrics['risk_mean']:.4f} I={train_metrics['interaction_mean']:.4f}) "
            f"val(L2={val_metrics['total']:.4f} L1={val_metrics['noise_mse']:.4f} R={val_metrics['risk_mean']:.4f} I={val_metrics['interaction_mean']:.4f})",
            flush=True,
        )
        wait_for_all_ranks(accelerator)

    accelerator.print(f'[Stage 2] done -> {out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
