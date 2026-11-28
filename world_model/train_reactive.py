from __future__ import annotations
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from world_model.interaction_metric import constant_velocity_npc_baseline
from world_model.reactive_dataset import ReactiveWorldModelDataset
from world_model.reactive_model import (
    REACTIVE_ARCHITECTURE_VERSION,
    ReactiveWorldModel,
    save_reactive_architecture,
    validate_reactive_architecture,
)

MODEL_INPUT_KEYS = (
    'ego_history',
    'agent_history',
    'agent_mask',
    'map_lanes',
    'map_mask',
    'route_lanes',
    'route_mask',
    'npc_history',
    'npc_valid',
    'npc_future',
    'npc_future_mask',
)
BEST_FILENAME = 'best_reactive_world_model.pth'
LAST_FILENAME = 'last_reactive_world_model.pth'
OPTIMIZER_FILENAME = 'optimizer_state.pth'
METRICS_FILENAME = 'metrics.csv'
BEST_METRICS_FILENAME = 'best_val_metrics.json'
PAST_STEPS = 20
FUTURE_STEPS = 80
MAX_LANES = 128
POINTS_PER_LANE = 10
MAP_FEATURE_DIM = 16
NUM_NPCS = 4
CONTEXT_AGENTS = 32
MAX_ROUTE_LANES = 25
DT = 0.1
MIN_FUTURE_VALID_STEPS = 32
MIN_LR = 1e-6


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train the conditional rollout latent world model.')
    parser.add_argument('--train-cache', default=None)
    parser.add_argument('--val-cache', default=None)
    parser.add_argument('--train-dir', default=None)
    parser.add_argument('--val-dir', default=None)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--warmup-epochs', type=int, default=1)
    parser.add_argument('--traj-weight', type=float, default=1.0)
    parser.add_argument('--risk-weight', type=float, default=0.4)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--val-interval', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2027)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--max-train-samples', type=int, default=None)
    parser.add_argument('--max-val-samples', type=int, default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--reaction-lag-steps', type=int, default=3)
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args(argv)
    for kind in ('train', 'val'):
        cache = getattr(args, f'{kind}_cache')
        data_dir = getattr(args, f'{kind}_dir')
        if (cache is None) == (data_dir is None):
            parser.error(f'exactly one of --{kind}-cache/--{kind}-dir must be provided')
    if args.epochs <= 0:
        parser.error('--epochs must be positive')
    return args


def enforce_require_cuda(args: argparse.Namespace) -> None:
    if not args.require_cuda:
        return
    if os.environ.get('REACTIVE_WM_FORCE_CPU', '').lower() in ('1', 'true', 'yes'):
        raise SystemExit('REACTIVE_WM_FORCE_CPU conflicts with --require-cuda.')
    if not torch.cuda.is_available():
        raise SystemExit('--require-cuda was requested but torch.cuda.is_available() is False.')


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_accelerator() -> Accelerator:
    kwargs = {'kwargs_handlers': [DistributedDataParallelKwargs(find_unused_parameters=True)]}
    if os.environ.get('REACTIVE_WM_FORCE_CPU', '').lower() in ('1', 'true', 'yes'):
        return Accelerator(cpu=True, **kwargs)
    return Accelerator(**kwargs)


def finalize_sums(accelerator: Accelerator, sums: dict[str, float], sample_count: int) -> dict[str, float]:
    names = tuple(sums)
    totals = torch.tensor([sums[name] for name in names] + [float(sample_count)], dtype=torch.float64, device=accelerator.device)
    totals = accelerator.reduce(totals, reduction='sum')
    denominator = max(float(totals[-1]), 1.0)
    return {name: float(totals[i]) / denominator for (i, name) in enumerate(names)}


def build_dataset(args: argparse.Namespace, split: str) -> ReactiveWorldModelDataset:
    cache = getattr(args, f'{split}_cache')
    data_dir = getattr(args, f'{split}_dir')
    max_samples = getattr(args, f'max_{split}_samples')
    return ReactiveWorldModelDataset(
        data_dir=data_dir,
        cache_dir=cache,
        past_steps=PAST_STEPS,
        future_steps=FUTURE_STEPS,
        context_agents=CONTEXT_AGENTS,
        npc_count=NUM_NPCS,
        max_lanes=MAX_LANES,
        points_per_lane=POINTS_PER_LANE,
        map_feature_dim=MAP_FEATURE_DIM,
        max_route_lanes=MAX_ROUTE_LANES,
        dt=DT,
        min_future_valid_steps=MIN_FUTURE_VALID_STEPS,
        max_samples=max_samples,
    )


def build_model(args: argparse.Namespace) -> ReactiveWorldModel:
    return ReactiveWorldModel(
        feature_dim=4,
        past_steps=PAST_STEPS,
        future_steps=FUTURE_STEPS,
        max_lanes=MAX_LANES,
        points_per_lane=POINTS_PER_LANE,
        map_feature_dim=MAP_FEATURE_DIM,
        ego_embed_dim=128,
        agent_embed_dim=128,
        map_embed_dim=256,
        npc_embed_dim=128,
        fusion_dim=256,
        num_risk_types=1,
        dt=DT,
        num_npcs=NUM_NPCS,
        reaction_lag_steps=args.reaction_lag_steps,
        max_route_lanes=MAX_ROUTE_LANES,
    )


def learning_rate_at(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + (base_lr - MIN_LR) * cosine


def model_inputs(batch: dict) -> dict:
    return {key: batch[key] for key in MODEL_INPUT_KEYS}


def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _atomic_write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as file:
        json.dump(payload, file, indent=2)
    os.replace(tmp, path)


def _cpu_state_dict(model: torch.nn.Module) -> dict:
    return {key: value.detach().cpu() for (key, value) in model.state_dict().items()}


def compute_train_losses(model: torch.nn.Module, batch: dict, args: argparse.Namespace) -> dict:
    """Joint world model objective (Eq. 4): L_wm = lambda_traj * ||X_e_hat - X_e||_2^2 + lambda_r * (R - y_col)^2."""
    output = model(**model_inputs(batch))
    ego_pred = output['ego_future']
    ego_target = batch['ego_future']
    risk_pred = output['risk']
    risk_labels = batch['risk_label']
    ego_loss = F.mse_loss(ego_pred, ego_target)
    risk_loss = F.mse_loss(risk_pred, risk_labels)
    total = float(args.traj_weight) * ego_loss + float(args.risk_weight) * risk_loss
    losses = {'total': total, 'ego': ego_loss, 'risk': risk_loss}
    for (name, value) in losses.items():
        if not bool(torch.isfinite(value)):
            raise RuntimeError(f'non-finite training loss component {name}={float(value)!r}')
    return losses


@torch.no_grad()
def run_validation(
    accelerator: Accelerator,
    model: torch.nn.Module,
    loader: DataLoader,
    args: argparse.Namespace,
    epoch: int,
    learning_rate: float,
) -> dict:
    model.eval()
    sums = {
        'total_loss': 0.0,
        'ego_loss': 0.0,
        'risk_mse': 0.0,
        'risk_mae': 0.0,
        'ego_ade': 0.0,
        'ego_fde': 0.0,
        'ego_open_loop': 0.0,
        'ego_ade_cv_npc': 0.0,
        'ego_fde_cv_npc': 0.0,
    }
    count = 0
    for batch in loader:
        inputs = model_inputs(batch)
        output = model(**inputs)
        ego_pred = output['ego_future']
        ego_target = batch['ego_future']
        risk_pred = output['risk']
        risk_labels = batch['risk_label']
        baseline = constant_velocity_npc_baseline(batch['npc_history'], ego_pred.shape[-1], dt=DT).to(dtype=batch['npc_future'].dtype)
        baseline_mask = batch['npc_valid'].unsqueeze(-1) & batch['npc_future_mask'].to(dtype=torch.bool)
        cv_inputs = dict(inputs)
        cv_inputs['npc_future'] = baseline
        cv_inputs['npc_future_mask'] = baseline_mask
        cv_pred = model(**cv_inputs)['ego_future']

        bs = int(ego_pred.shape[0])
        ego_mse = (ego_pred - ego_target).pow(2).mean(dim=(1, 2))
        risk_sq = (risk_pred - risk_labels).pow(2).mean(dim=-1)
        risk_abs = (risk_pred - risk_labels).abs().mean(dim=-1)
        total = float(args.traj_weight) * ego_mse + float(args.risk_weight) * risk_sq
        xy_l2 = torch.linalg.norm(ego_pred[:, :2] - ego_target[:, :2], dim=1)
        ade = xy_l2.mean(dim=-1)
        fde = xy_l2[:, -1]
        cv_xy_l2 = torch.linalg.norm(cv_pred[:, :2] - ego_target[:, :2], dim=1)
        cv_ade = cv_xy_l2.mean(dim=-1)
        cv_fde = cv_xy_l2[:, -1]

        sums['total_loss'] += float(total.sum())
        sums['ego_loss'] += float(ego_mse.sum())
        sums['risk_mse'] += float(risk_sq.sum())
        sums['risk_mae'] += float(risk_abs.sum())
        sums['ego_ade'] += float(ade.sum())
        sums['ego_fde'] += float(fde.sum())
        sums['ego_open_loop'] += float((ade + fde).sum())
        sums['ego_ade_cv_npc'] += float(cv_ade.sum())
        sums['ego_fde_cv_npc'] += float(cv_fde.sum())
        count += bs
    model.train()
    metrics = finalize_sums(accelerator, sums, count)
    metrics.update(
        epoch=int(epoch),
        split='val',
        traj_loss_weight=float(args.traj_weight),
        risk_loss_weight=float(args.risk_weight),
        learning_rate=float(learning_rate),
        checkpoint_selected=False,
    )
    return metrics


CSV_COLUMNS = [
    'epoch',
    'learning_rate',
    'train_total',
    'train_ego',
    'train_risk',
    'train_steps',
    'train_seconds',
    'val_total_loss',
    'val_ego_loss',
    'val_risk_mse',
    'val_risk_mae',
    'val_ego_ade',
    'val_ego_fde',
    'val_ego_open_loop',
    'val_ego_ade_cv_npc',
    'val_ego_fde_cv_npc',
    'epoch_seconds',
]


def append_metrics_row(path: Path, row: dict) -> None:
    exists = path.exists()
    with open(path, 'a', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS, extrasaction='ignore')
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in CSV_COLUMNS})


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    enforce_require_cuda(args)
    out_dir = Path(args.out_dir)
    best_path = out_dir / BEST_FILENAME
    if best_path.exists() and not args.resume:
        raise SystemExit(f'{best_path} already exists; pass --resume to continue this run')
    if args.resume and (out_dir / LAST_FILENAME).exists():
        validate_reactive_architecture(out_dir, expected_version=REACTIVE_ARCHITECTURE_VERSION)
    seed_everything(args.seed)
    accelerator = build_accelerator()
    device = accelerator.device
    train_dataset = build_dataset(args, 'train')
    val_dataset = build_dataset(args, 'val')
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_dataset) >= args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=args.num_workers > 0,
    )
    model = build_model(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    (model, optimizer, train_loader, val_loader) = accelerator.prepare(model, optimizer, train_loader, val_loader)
    if accelerator.is_main_process:
        out_dir.mkdir(parents=True, exist_ok=True)
        metadata_extra = {
            'args': {key: str(value) if isinstance(value, Path) else value for (key, value) in vars(args).items()},
        }
        save_reactive_architecture(accelerator.unwrap_model(model), out_dir, extra=metadata_extra)
        total_params = sum(p.numel() for p in model.parameters())
        print(f'[WorldModel] params={total_params:,} | train={len(train_dataset)} val={len(val_dataset)} | device={device}')
    accelerator.wait_for_everyone()

    start_epoch = 0
    if args.resume and (out_dir / LAST_FILENAME).exists():
        checkpoint = torch.load(out_dir / LAST_FILENAME, map_location='cpu')
        accelerator.unwrap_model(model).load_state_dict(checkpoint['state_dict'])
        if (out_dir / OPTIMIZER_FILENAME).exists():
            payload = torch.load(out_dir / OPTIMIZER_FILENAME, map_location='cpu')
            state = payload['optimizer'] if isinstance(payload, dict) else payload
            optimizer.load_state_dict(state)
        start_epoch = int(checkpoint.get('epoch', -1)) + 1
        if accelerator.is_main_process:
            print(f'[WorldModel] resumed from epoch {start_epoch}')

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(args.warmup_epochs * steps_per_epoch)
    metrics_path = out_dir / METRICS_FILENAME
    best_metric = float('inf')
    best_record: dict | None = None
    if args.resume and (out_dir / BEST_METRICS_FILENAME).exists():
        with open(out_dir / BEST_METRICS_FILENAME, 'r', encoding='utf-8') as file:
            previous = json.load(file)
        if previous.get('ego_open_loop') is not None:
            best_metric = float(previous['ego_open_loop'])
            best_record = previous

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        model.train()
        train_sums = {'total': 0.0, 'ego': 0.0, 'risk': 0.0}
        train_count = 0
        step_index = epoch * steps_per_epoch
        learning_rate = args.lr
        for (step, batch) in enumerate(train_loader):
            learning_rate = learning_rate_at(step_index, total_steps, warmup_steps, args.lr)
            for group in optimizer.param_groups:
                group['lr'] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            losses = compute_train_losses(model, batch, args)
            accelerator.backward(losses['total'])
            if args.grad_clip > 0:
                accelerator.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step_index += 1
            bs = int(batch['ego_history'].shape[0])
            for name in train_sums:
                train_sums[name] += float(losses[name].detach()) * bs
            train_count += bs
            if accelerator.is_main_process and (step + 1) % 50 == 0:
                print(
                    f"[WorldModel] epoch {epoch + 1} step {step + 1}/{steps_per_epoch} "
                    f"total={float(losses['total']):.4f} ego={float(losses['ego']):.4f} risk={float(losses['risk']):.4f}",
                    flush=True,
                )
        train_epoch = finalize_sums(accelerator, train_sums, train_count)
        epoch_seconds = time.perf_counter() - epoch_start
        is_last = epoch + 1 >= args.epochs
        do_validate = (epoch + 1) % max(1, args.val_interval) == 0 or is_last
        record: dict | None = None
        if do_validate:
            record = run_validation(accelerator, model, val_loader, args, epoch=epoch + 1, learning_rate=learning_rate)
        if accelerator.is_main_process:
            row = {
                'epoch': epoch + 1,
                'learning_rate': learning_rate,
                'train_total': train_epoch['total'],
                'train_ego': train_epoch['ego'],
                'train_risk': train_epoch['risk'],
                'train_steps': steps_per_epoch,
                'train_seconds': epoch_seconds,
                'epoch_seconds': epoch_seconds,
            }
            if record is not None:
                row.update({
                    'val_total_loss': record['total_loss'],
                    'val_ego_loss': record['ego_loss'],
                    'val_risk_mse': record['risk_mse'],
                    'val_risk_mae': record['risk_mae'],
                    'val_ego_ade': record['ego_ade'],
                    'val_ego_fde': record['ego_fde'],
                    'val_ego_open_loop': record['ego_open_loop'],
                    'val_ego_ade_cv_npc': record['ego_ade_cv_npc'],
                    'val_ego_fde_cv_npc': record['ego_fde_cv_npc'],
                })
            append_metrics_row(metrics_path, row)
            summary = (
                f"[WorldModel] epoch {epoch + 1}/{args.epochs} lr={learning_rate:.2e} "
                f"train(total={train_epoch['total']:.4f} ego={train_epoch['ego']:.4f} risk={train_epoch['risk']:.4f})"
            )
            if record is not None:
                summary += (
                    f" val(ade={record['ego_ade']:.4f} fde={record['ego_fde']:.4f} "
                    f"cv_ade={record['ego_ade_cv_npc']:.4f} cv_fde={record['ego_fde_cv_npc']:.4f} "
                    f"risk_mse={record['risk_mse']:.4f})"
                )
            summary += f' time={epoch_seconds:.1f}s'
            print(summary, flush=True)
            payload = {
                'state_dict': _cpu_state_dict(accelerator.unwrap_model(model)),
                'epoch': epoch,
                'args': {key: str(value) if isinstance(value, Path) else value for (key, value) in vars(args).items()},
            }
            _atomic_save(payload, out_dir / LAST_FILENAME)
            _atomic_save({'optimizer': optimizer.state_dict(), 'epoch': epoch}, out_dir / OPTIMIZER_FILENAME)
            if record is not None and float(record['ego_open_loop']) < best_metric:
                best_metric = float(record['ego_open_loop'])
                best_record = dict(record)
                best_record['checkpoint_selected'] = True
                _atomic_save(payload, best_path)
                _atomic_write_json(best_record, out_dir / BEST_METRICS_FILENAME)
        accelerator.wait_for_everyone()
    if accelerator.is_main_process and best_record is None:
        _atomic_write_json({'note': 'no validation was run'}, out_dir / BEST_METRICS_FILENAME)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
