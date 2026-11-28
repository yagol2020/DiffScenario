from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from world_model.interaction_metric import constant_velocity_npc_baseline
from world_model.reactive_dataset import ReactiveWorldModelDataset
from world_model.reactive_model import build_reactive_world_model, load_reactive_architecture

PAST_STEPS = 20
FUTURE_STEPS = 80
DT = 0.1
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
CHECKPOINT_FILENAMES = {
    'best': 'best_reactive_world_model.pth',
    'last': 'last_reactive_world_model.pth',
}


def load_model(ckpt_dir: str | Path, checkpoint_file: str, device: torch.device):
    metadata = load_reactive_architecture(ckpt_dir)
    model = build_reactive_world_model(metadata)
    path = Path(ckpt_dir) / CHECKPOINT_FILENAMES[checkpoint_file]
    payload = torch.load(path, map_location='cpu')
    state = payload.get('state_dict', payload) if isinstance(payload, dict) else payload
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def _ade_fde(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    distance = (pred[:, :2] - target[:, :2]).norm(dim=1)
    return (distance.mean(dim=-1), distance[:, -1])


def _constant_velocity_ego(ego_history: torch.Tensor, steps: int) -> torch.Tensor:
    last = ego_history[:, :, -1]
    times = torch.arange(1, steps + 1, device=ego_history.device, dtype=ego_history.dtype).view(1, -1) * DT
    x = last[:, 0:1] + last[:, 3:4].clamp_min(0.0) * torch.cos(last[:, 2:3]) * times
    y = last[:, 1:2] + last[:, 3:4].clamp_min(0.0) * torch.sin(last[:, 2:3]) * times
    return torch.stack((x, y), dim=1)


@torch.no_grad()
def evaluate_open_loop(model, loader: DataLoader, device: torch.device) -> dict:
    ade_wm, fde_wm = [], []
    ade_cv_npc, fde_cv_npc = [], []
    ade_const_ego, fde_const_ego = [], []
    risk_sq, risk_abs = [], []

    for batch in loader:
        batch = {k: v.to(device) for (k, v) in batch.items()}
        inputs = {k: batch[k] for k in MODEL_INPUT_KEYS}
        target = batch['ego_future']

        output = model(**inputs)
        pred = output['ego_future']
        risk_pred = output['risk']
        risk_label = batch['risk_label']

        ade, fde = _ade_fde(pred, target)
        ade_wm.extend(ade.cpu().tolist())
        fde_wm.extend(fde.cpu().tolist())
        risk_sq.extend((risk_pred - risk_label).pow(2).mean(dim=-1).cpu().tolist())
        risk_abs.extend((risk_pred - risk_label).abs().mean(dim=-1).cpu().tolist())

        ego_cv = _constant_velocity_ego(batch['ego_history'], FUTURE_STEPS)
        ade_e, fde_e = _ade_fde(ego_cv, target)
        ade_const_ego.extend(ade_e.cpu().tolist())
        fde_const_ego.extend(fde_e.cpu().tolist())

        cv_npc = constant_velocity_npc_baseline(batch['npc_history'], FUTURE_STEPS, dt=DT).to(dtype=batch['npc_future'].dtype)
        cv_mask = batch['npc_valid'].unsqueeze(-1) & batch['npc_future_mask'].to(dtype=torch.bool)
        cv_inputs = dict(inputs, npc_future=cv_npc, npc_future_mask=cv_mask)
        cv_pred = model(**cv_inputs)['ego_future']
        ade_c, fde_c = _ade_fde(cv_pred, target)
        ade_cv_npc.extend(ade_c.cpu().tolist())
        fde_cv_npc.extend(fde_c.cpu().tolist())

    return {
        'num_scenes': len(ade_wm),
        'constant_motion': {
            'ade_m': float(np.mean(ade_const_ego)) if ade_const_ego else None,
            'fde_m': float(np.mean(fde_const_ego)) if fde_const_ego else None,
        },
        'world_model_non_interactive': {
            'ade_m': float(np.mean(ade_cv_npc)) if ade_cv_npc else None,
            'fde_m': float(np.mean(fde_cv_npc)) if fde_cv_npc else None,
        },
        'world_model': {
            'ade_m': float(np.mean(ade_wm)) if ade_wm else None,
            'fde_m': float(np.mean(fde_wm)) if fde_wm else None,
            'risk_mse': float(np.mean(risk_sq)) if risk_sq else None,
            'risk_mae': float(np.mean(risk_abs)) if risk_abs else None,
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Evaluate open-loop ego trajectory prediction (RQ2).')
    parser.add_argument('--ckpt-dir', required=True)
    parser.add_argument('--checkpoint-file', choices=('best', 'last'), default='best')
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--cache-dir', default=None)
    parser.add_argument('--max-samples', type=int, default=2000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--out', default=None)
    args = parser.parse_args(argv)
    if (args.data_dir is None) == (args.cache_dir is None):
        parser.error('exactly one of --data-dir/--cache-dir must be provided')
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = ReactiveWorldModelDataset(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        past_steps=PAST_STEPS,
        future_steps=FUTURE_STEPS,
        max_samples=args.max_samples,
        subset_seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = load_model(args.ckpt_dir, args.checkpoint_file, device)
    summary = evaluate_open_loop(model, loader, device)
    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
