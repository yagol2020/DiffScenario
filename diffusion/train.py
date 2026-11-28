from __future__ import annotations
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from accelerate import Accelerator
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_utils.utils import load_config, resolve_project_path
from dataset_process.normalizer import TrajectoryNormalizer
from dataset_process.dataset import MultiAgentDiffusionDataset
from dataset_process.trajectory_representation import REP_AGENT_LOCAL_DELTA_XY_COS_SIN
from diffusion.generation_validation import evaluate_generation
from diffusion.models import TemporalUNet
from diffusion.encoders import EgoRouteEncoder, MapEncoder, NPCPastTrajectoryEncoder, npc_history_xy_heading_speed_to_xy_cos_sin
from diffusion.pipeline import DDPMPipeline

_NUPLAN_SPLIT_DIR_NAME = {'train': 'nuplan_train', 'val': 'nuplan_val', 'test': 'nuplan_test'}
CHECKPOINT_METADATA_FILENAME = 'diffusion_architecture.json'


def resolve_split_data_dir(config: dict, split: str) -> str:
    if split not in _NUPLAN_SPLIT_DIR_NAME:
        raise ValueError(f'unknown split: {split}; expect one of {list(_NUPLAN_SPLIT_DIR_NAME)}')
    root = resolve_project_path(config['data']['data_dir'])
    return str(root / _NUPLAN_SPLIT_DIR_NAME[split])


def clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_checkpoint_metadata(directory: str | os.PathLike[str], *, strict: bool = False) -> dict:
    path = Path(directory) / CHECKPOINT_METADATA_FILENAME
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as error:
        if strict:
            raise ValueError(f'corrupt diffusion architecture metadata: {path}: {error}') from error
        return {}
    if not isinstance(payload, dict):
        if strict:
            raise ValueError(f'diffusion architecture metadata must be a JSON object: {path}')
        return {}
    return payload


def _infer_map_feature_dim_from_checkpoint(directory: str | os.PathLike[str]) -> int | None:
    for name in ('best_map_encoder.pth', 'last_map_encoder.pth'):
        path = Path(directory) / name
        if not path.is_file():
            continue
        state = torch.load(path, map_location='cpu', weights_only=True)
        weight = state.get('point_mlp.0.weight')
        if weight is not None and weight.dim() == 2:
            return int(weight.shape[1])
    return None


def _checkpoint_map_feature_dim(directory: str | os.PathLike[str]) -> int | None:
    metadata = _load_checkpoint_metadata(directory, strict=True)
    actual = _infer_map_feature_dim_from_checkpoint(directory)
    declared = metadata.get('map_feature_dim')
    if declared is not None:
        declared = int(declared)
        if actual is None:
            raise ValueError(f'Checkpoint {directory} declares map_feature_dim={declared} but exposes no readable map-encoder weight.')
        if declared != actual:
            raise ValueError(f'Checkpoint {directory} metadata declares map_feature_dim={declared}, but weights expect {actual}.')
    return actual


def _validate_checkpoint_architecture(directory: str | os.PathLike[str], expected_map_feature_dim: int, *, require_trained: bool = False) -> dict:
    metadata = _load_checkpoint_metadata(directory, strict=True)
    actual = _checkpoint_map_feature_dim(directory)
    if actual is None:
        raise ValueError(f'Cannot determine map_feature_dim for diffusion checkpoint at {directory}.')
    if int(actual) != int(expected_map_feature_dim):
        raise ValueError(f'Diffusion checkpoint at {directory} uses map_feature_dim={actual}, expected {expected_map_feature_dim}.')
    if require_trained and bool(metadata.get('requires_training', False)):
        raise ValueError(f'Diffusion checkpoint at {directory} is marked requires_training=true.')
    return metadata


def _write_checkpoint_metadata(
    directory: str | os.PathLike[str],
    *,
    map_feature_dim: int,
    phase: str,
    points_per_lane: int = 10,
    dt: float = 0.1,
    diffusion_process: Optional[dict] = None,
    ordered_npc_conditioning: bool = False,
) -> None:
    path = Path(directory) / CHECKPOINT_METADATA_FILENAME
    payload = {
        'format_version': 1,
        'map_feature_dim': int(map_feature_dim),
        'phase': str(phase),
        'points_per_lane': int(points_per_lane),
        'dt': float(dt),
        'requires_training': False,
        'ordered_npc_conditioning': bool(ordered_npc_conditioning),
    }
    if diffusion_process is not None:
        payload['diffusion_process'] = diffusion_process
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def _load_initial_checkpoint(
    modules: dict[str, nn.Module],
    normalizer: TrajectoryNormalizer,
    directory: str | os.PathLike[str],
    expected_map_feature_dim: int,
) -> dict:
    metadata = _validate_checkpoint_architecture(directory, expected_map_feature_dim, require_trained=False)
    for (name, module) in modules.items():
        path = Path(directory) / f'best_{name}.pth'
        if not path.is_file():
            raise FileNotFoundError(f'missing initial checkpoint module: {path}')
        state = torch.load(path, map_location='cpu', weights_only=True)
        if name == 'unet' and module.npc_slot_proj is not None and 'npc_slot_proj.weight' not in state:
            state = dict(state)
            state['npc_slot_proj.weight'] = module.npc_slot_proj.weight.detach().clone()
            state['npc_slot_proj.bias'] = module.npc_slot_proj.bias.detach().clone()
        module.load_state_dict(state)
    normalizer_path = Path(directory) / 'normalizer.pth'
    if not normalizer_path.is_file():
        raise FileNotFoundError(f'missing initial checkpoint normalizer: {normalizer_path}')
    normalizer.load_state_dict(torch.load(normalizer_path, map_location='cpu', weights_only=True))
    return metadata


def _map_coords(map_tensor: torch.Tensor, max_lanes: int, points_per_lane: int, map_feature_dim: int) -> torch.Tensor:
    B = map_tensor.shape[0]
    if map_tensor.dim() == 4:
        return map_tensor
    return map_tensor.view(B, max_lanes, points_per_lane, map_feature_dim)


def _trainable_parameters(*modules: nn.Module) -> list[nn.Parameter]:
    return [parameter for module in modules for parameter in module.parameters() if parameter.requires_grad]


def _phase1_scheduler(optimizer: optim.Optimizer, epochs: int, start_epoch: int = 0) -> optim.lr_scheduler.CosineAnnealingLR:
    if start_epoch:
        for group in optimizer.param_groups:
            base_lr = group['lr']
            group['initial_lr'] = base_lr
            group['lr'] = 1e-6 + 0.5 * (base_lr - 1e-6) * (1.0 + math.cos(math.pi * start_epoch / epochs))
    return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6, last_epoch=start_epoch - 1)


def _compute_diffusion_loss(
    agent_future_norm: torch.Tensor,
    agent_future_valid: Optional[torch.Tensor],
    map_tokens: torch.Tensor,
    route_context: Tuple[torch.Tensor, ...],
    npc_context: Tuple[torch.Tensor, ...],
    map_token_padding_mask: Optional[torch.Tensor],
    unet: TemporalUNet,
    ddpm: DDPMPipeline,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Stage 1 denoising objective (Eq. 6): L_1 = MSE(eps, eps_theta(x_t, t, c))."""
    (B, K, C, T) = agent_future_norm.shape
    target = agent_future_norm.reshape(B, K * C, T)
    if generator is None:
        noise = torch.randn_like(target)
        t = torch.randint(0, ddpm.num_timesteps, (B,), device=device).long()
    else:
        noise = torch.randn(target.shape, dtype=target.dtype, device=target.device, generator=generator)
        t = torch.randint(0, ddpm.num_timesteps, (B,), device=device, generator=generator).long()
    x_t = ddpm.add_noise(target, t, noise)
    if agent_future_valid is not None:
        present = agent_future_valid.to(device=device, dtype=torch.bool).any(-1)
        active = present[:, :, None, None].expand(-1, -1, C, T).reshape_as(x_t)
        x_t = x_t.masked_fill(~active, 0.0)
    predicted_noise = unet(x_t, t, map_tokens, route_context, npc_context, map_context_mask=map_token_padding_mask)
    if agent_future_valid is None:
        mse_loss = nn.functional.mse_loss(predicted_noise, noise)
    else:
        valid = agent_future_valid.to(device=device, dtype=torch.bool)
        valid = valid.reshape(B, K, 1, T).expand(-1, -1, C, -1).reshape(B, K * C, T)
        sq = (predicted_noise - noise).pow(2)
        denom = valid.float().sum().clamp_min(1.0)
        mse_loss = (sq * valid.float()).sum() / denom
    return (mse_loss, predicted_noise, x_t, t, mse_loss.item(), 0.0)


def _reduce_mean(accelerator: Accelerator, value: float) -> float:
    if accelerator.num_processes <= 1:
        return value
    t = torch.tensor(float(value), device=accelerator.device)
    return accelerator.reduce(t, reduction='mean').item()


def _map_token_padding_mask(map_lanes: torch.Tensor, map_feature_dim: int = 2) -> torch.Tensor:
    B = map_lanes.shape[0]
    if map_lanes.dim() == 4:
        points = map_lanes
    else:
        points = map_lanes.view(B, map_lanes.shape[1], -1, int(map_feature_dim))
    geometry = points[..., :2] if int(map_feature_dim) == 2 else points[..., :8]
    valid = geometry.abs().sum(dim=-1).any(dim=-1)
    mask = ~valid
    all_masked = mask.all(dim=-1)
    if all_masked.any():
        mask = mask.clone()
        mask[all_masked] = False
    return mask


def _apply_training_overrides(config: dict, overrides: Optional[dict[str, object]]) -> None:
    if not overrides:
        return
    diff_cfg = config['diffusion']
    for (key, value) in overrides.items():
        if value is not None:
            diff_cfg[key] = value


def train(
    save_ckpt_dir: str | os.PathLike[str] | None = None,
    training_overrides: Optional[dict[str, object]] = None,
    seed: int = 2027,
) -> None:
    """Stage 1 pretraining of the conditional multi-NPC diffusion model (Eq. 6)."""
    accelerator = Accelerator(step_scheduler_with_optimizer=False)
    config = load_config()
    _apply_training_overrides(config, training_overrides)
    device = accelerator.device
    process_seed = int(seed) + accelerator.process_index
    if accelerator.is_main_process:
        print(f'[Diffusion Stage 1] device={device} | processes={accelerator.num_processes} | seed={int(seed)}')
    random.seed(process_seed)
    torch.manual_seed(process_seed)
    np.random.seed(process_seed % (2 ** 32 - 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(process_seed)

    data_cfg = config['data']
    diff_cfg = config['diffusion']
    past_steps = int(data_cfg['past_steps'])
    future_steps = int(data_cfg['future_steps'])
    feature_dim = int(diff_cfg['feature_dim'])
    diffusion_target_repr = str(diff_cfg.get('trajectory_repr', REP_AGENT_LOCAL_DELTA_XY_COS_SIN))
    dt = float(data_cfg.get('sample_rate', 0.1))
    predicted_agent_count = min(int(diff_cfg.get('predicted_npc_count', 4)), int(data_cfg.get('max_agents', 32)))
    diffusion_feature_dim = feature_dim * predicted_agent_count
    diffusion_map_feature_dim = int(diff_cfg.get('map_feature_dim', 16))
    if diffusion_map_feature_dim not in (2, 16):
        raise ValueError(f'diffusion.map_feature_dim must be 2 or 16, got {diffusion_map_feature_dim}')

    initial_checkpoint_dir = diff_cfg.get('initial_checkpoint_dir')
    if initial_checkpoint_dir:
        initial_checkpoint_dir = str(resolve_project_path(initial_checkpoint_dir))
    initial_metadata = _load_checkpoint_metadata(initial_checkpoint_dir) if initial_checkpoint_dir else {}
    ordered_npc_conditioning = bool(diff_cfg.get('ordered_npc_conditioning', initial_metadata.get('ordered_npc_conditioning', False)))
    grad_clip = float(diff_cfg.get('grad_clip_norm', 1.0))
    save_dir = str(resolve_project_path(save_ckpt_dir if save_ckpt_dir is not None else diff_cfg['model_save_dir']))

    train_data_dir = resolve_split_data_dir(config, 'train')
    val_data_dir = resolve_split_data_dir(config, 'val')
    test_data_dir = resolve_split_data_dir(config, 'test')
    evaluate_test = bool(diff_cfg.get('evaluate_test_during_training', False))
    for (split_name, d) in [('train', train_data_dir), ('val', val_data_dir)]:
        if not Path(d).exists():
            raise FileNotFoundError(f'Processed nuPlan {split_name} split not found: {d}')
    if evaluate_test and not Path(test_data_dir).exists():
        raise FileNotFoundError(f'Processed nuPlan test split not found: {test_data_dir}')

    standard_epochs = int(diff_cfg.get('standard_epochs', 40))
    phase1_start_epoch = int(diff_cfg.get('phase1_start_epoch', 0))
    if not 0 <= phase1_start_epoch < standard_epochs:
        raise ValueError('phase1_start_epoch must be in [0, standard_epochs)')
    if phase1_start_epoch and initial_checkpoint_dir is None:
        raise ValueError('phase1_start_epoch requires initial_checkpoint_dir')
    standard_lr = float(diff_cfg.get('learning_rate', 1e-4))
    standard_batch = int(diff_cfg.get('batch_size', 16))
    p1_val_interval = max(1, int(diff_cfg.get('val_interval', 5)))
    standard_workers = int(diff_cfg.get('diffusion_num_workers', 4))
    max_train_batches = diff_cfg.get('max_train_batches')
    max_val_batches = diff_cfg.get('max_val_batches')
    max_train_batches = None if max_train_batches in {None, 0, '0'} else int(max_train_batches)
    max_val_batches = None if max_val_batches in {None, 0, '0'} else int(max_val_batches)

    if accelerator.is_main_process:
        os.makedirs(save_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    if initial_checkpoint_dir:
        normalizer = TrajectoryNormalizer.from_state_dict(torch.load(Path(initial_checkpoint_dir) / 'normalizer.pth', map_location='cpu', weights_only=True))
        if normalizer.trajectory_repr != diffusion_target_repr:
            raise ValueError('Initial checkpoint trajectory representation differs from training target.')
    else:
        normalizer = TrajectoryNormalizer(
            train_data_dir,
            past_steps,
            future_steps,
            include_agents=True,
            trajectory_repr=diffusion_target_repr,
            min_future_valid_steps=int(diff_cfg.get('min_future_valid_steps', 32)),
        )

    if phase1_start_epoch:
        ddpm = DDPMPipeline.from_checkpoint(initial_checkpoint_dir, diff_cfg, device=device)
    else:
        ddpm = DDPMPipeline.from_config(diff_cfg, device=device)

    dataset_kwargs = dict(
        past_steps=past_steps,
        future_steps=future_steps,
        max_agents=int(data_cfg.get('max_agents', 32)),
        max_lanes=int(data_cfg['max_lanes']),
        points_per_lane=int(data_cfg['points_per_lane']),
        map_feature_dim=int(data_cfg.get('map_feature_dim', 16)),
        diffusion_map_feature_dim=diffusion_map_feature_dim,
        predicted_agent_count=predicted_agent_count,
        target_repr=diffusion_target_repr,
        min_future_valid_steps=int(diff_cfg.get('min_future_valid_steps', 32)),
    )
    train_set = MultiAgentDiffusionDataset(train_data_dir, **dataset_kwargs)
    val_set = MultiAgentDiffusionDataset(val_data_dir, **dataset_kwargs)
    test_set = MultiAgentDiffusionDataset(test_data_dir, **dataset_kwargs) if evaluate_test else None

    clear_cuda_cache()
    unet = TemporalUNet(
        feature_dim=diffusion_feature_dim,
        map_embed_dim=int(diff_cfg['map_embed_dim']),
        history_embed_dim=int(diff_cfg['history_embed_dim']),
        base_channels=int(diff_cfg['base_channels']),
        cross_attn_heads=int(diff_cfg.get('cross_attn_heads', 4)),
        ordered_npc_count=predicted_agent_count if ordered_npc_conditioning else None,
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
        max_agents=predicted_agent_count,
        max_history_len=past_steps + 1,
    )
    ego_route_encoder = EgoRouteEncoder(
        hidden_dim=int(diff_cfg['history_hidden_dim']),
        embed_dim=int(diff_cfg['history_embed_dim']),
        max_route_len=future_steps,
    )
    if initial_checkpoint_dir is not None:
        _load_initial_checkpoint(
            {'unet': unet, 'map_encoder': map_encoder, 'npc_history_encoder': npc_history_encoder, 'ego_route_encoder': ego_route_encoder},
            normalizer,
            initial_checkpoint_dir,
            diffusion_map_feature_dim,
        )

    train_loader = DataLoader(
        train_set,
        batch_size=standard_batch,
        shuffle=True,
        drop_last=len(train_set) >= standard_batch,
        num_workers=standard_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=standard_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=standard_batch,
        shuffle=False,
        drop_last=False,
        num_workers=standard_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=standard_workers > 0,
    )
    test_loader = DataLoader(test_set, batch_size=standard_batch, shuffle=False, num_workers=standard_workers) if test_set is not None else None

    optimizer = optim.AdamW(
        list(unet.parameters())
        + list(map_encoder.parameters())
        + list(npc_history_encoder.parameters())
        + list(ego_route_encoder.parameters()),
        lr=standard_lr,
    )
    scheduler = _phase1_scheduler(optimizer, standard_epochs, phase1_start_epoch)
    (unet, map_encoder, npc_history_encoder, ego_route_encoder, optimizer, scheduler, train_loader, val_loader) = accelerator.prepare(
        unet, map_encoder, npc_history_encoder, ego_route_encoder, optimizer, scheduler, train_loader, val_loader
    )
    if test_loader is not None:
        test_loader = accelerator.prepare(test_loader)

    if accelerator.is_main_process:
        print(f'[Stage 1] epochs={standard_epochs} | train={len(train_set)} val={len(val_set)} | batch={standard_batch} | objective=MSE(eps, eps_theta)')

    best_val_score = float('inf')
    generation_scenes = int(diff_cfg.get('generation_val_scenes', 0))
    generation_batches = None
    if generation_scenes > 0:
        indices = np.random.default_rng(2026).choice(len(val_set), min(generation_scenes, len(val_set)), replace=False).tolist()
        generation_batches = DataLoader(Subset(val_set, indices), batch_size=min(standard_batch, 16), num_workers=0)

    for epoch in range(phase1_start_epoch, standard_epochs):
        epoch_start = time.perf_counter()
        unet.train()
        map_encoder.train()
        npc_history_encoder.train()
        ego_route_encoder.train()
        epoch_mse = 0.0
        n_batches = 0
        for (batch_idx, batch) in enumerate(train_loader, start=1):
            (_ego_history, ego_route, agent_history, agent_future_raw, agent_mask, agent_future_valid, map_tensor, _world_map) = [x.to(device) for x in batch]
            agent_future_norm = normalizer.normalize(agent_future_raw)
            npc_context = npc_history_encoder(npc_history_xy_heading_speed_to_xy_cos_sin(agent_history), agent_mask)
            route_context = ego_route_encoder(ego_route)
            m_tok = map_encoder(map_tensor)
            map_coords = _map_coords(map_tensor, int(data_cfg['max_lanes']), int(data_cfg['points_per_lane']), diffusion_map_feature_dim)
            map_kpm = _map_token_padding_mask(map_coords, diffusion_map_feature_dim)
            (loss, _pred_noise, _x_t, _t_step, mse_val, _) = _compute_diffusion_loss(
                agent_future_norm, agent_future_valid, m_tok, route_context, npc_context, map_kpm, unet, ddpm, device
            )
            optimizer.zero_grad()
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(_trainable_parameters(unet, map_encoder, npc_history_encoder, ego_route_encoder), grad_clip)
            optimizer.step()
            epoch_mse += mse_val
            n_batches += 1
            if accelerator.is_main_process and batch_idx % 20 == 0:
                elapsed = time.perf_counter() - epoch_start
                print(
                    f'[Stage 1] epoch {epoch + 1} step {batch_idx}/{len(train_loader)} '
                    f'mse={mse_val:.4f} samples/s={batch_idx * standard_batch * accelerator.num_processes / max(elapsed, 1e-6):.1f}',
                    flush=True,
                )
            if max_train_batches is not None and batch_idx >= max_train_batches:
                break

        avg_mse = _reduce_mean(accelerator, epoch_mse / max(n_batches, 1))
        if (epoch + 1) % p1_val_interval == 0 or epoch + 1 == standard_epochs:
            unet.eval()
            map_encoder.eval()
            npc_history_encoder.eval()
            ego_route_encoder.eval()
            vm = 0.0
            vn = 0
            with torch.no_grad():
                for (batch_idx, batch) in enumerate(val_loader, start=1):
                    (_eh, er, ah, af, am, afv, mt, _wm) = [x.to(device) for x in batch]
                    afn = normalizer.normalize(af)
                    nc = npc_history_encoder(npc_history_xy_heading_speed_to_xy_cos_sin(ah), am)
                    rc = ego_route_encoder(er)
                    mk = map_encoder(mt)
                    map_coords = _map_coords(mt, int(data_cfg['max_lanes']), int(data_cfg['points_per_lane']), diffusion_map_feature_dim)
                    map_kpm = _map_token_padding_mask(map_coords, diffusion_map_feature_dim)
                    (_tl, _pn, _xt, _tv, mv, _) = _compute_diffusion_loss(afn, afv, mk, rc, nc, map_kpm, unet, ddpm, device)
                    vm += mv
                    vn += 1
                    if max_val_batches is not None and batch_idx >= max_val_batches:
                        break
            avg_vm = _reduce_mean(accelerator, vm / max(vn, 1))
            if accelerator.is_main_process:
                print(f'[Stage 1] Epoch [{epoch + 1}/{standard_epochs}] | Train MSE={avg_mse:.4f} | Val MSE={avg_vm:.4f}')
            if generation_batches is not None:
                cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
                with torch.random.fork_rng(devices=cuda_devices):
                    generated = evaluate_generation(
                        unet=accelerator.unwrap_model(unet),
                        map_encoder=accelerator.unwrap_model(map_encoder),
                        npc_history_encoder=accelerator.unwrap_model(npc_history_encoder),
                        ego_route_encoder=accelerator.unwrap_model(ego_route_encoder),
                        ddpm=ddpm,
                        normalizer=normalizer,
                        batches=generation_batches,
                        device=device,
                        num_samples=int(diff_cfg.get('generation_val_samples', 2)),
                        sampling_steps=int(diff_cfg.get('generation_val_steps', 50)),
                        dt=dt,
                    )
                if accelerator.is_main_process:
                    with (Path(save_dir) / 'generation_validation.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps({'epoch': epoch + 1, 'val_mse': avg_vm, **generated}) + '\n')
            if avg_vm < best_val_score:
                best_val_score = avg_vm
                if accelerator.is_main_process:
                    torch.save(accelerator.unwrap_model(unet).state_dict(), os.path.join(save_dir, 'best_unet.pth'))
                    torch.save(accelerator.unwrap_model(map_encoder).state_dict(), os.path.join(save_dir, 'best_map_encoder.pth'))
                    torch.save(accelerator.unwrap_model(npc_history_encoder).state_dict(), os.path.join(save_dir, 'best_npc_history_encoder.pth'))
                    torch.save(accelerator.unwrap_model(ego_route_encoder).state_dict(), os.path.join(save_dir, 'best_ego_route_encoder.pth'))
                    torch.save(normalizer.state_dict(), os.path.join(save_dir, 'normalizer.pth'))
                    _write_checkpoint_metadata(
                        save_dir,
                        map_feature_dim=diffusion_map_feature_dim,
                        phase='phase1',
                        points_per_lane=int(data_cfg['points_per_lane']),
                        dt=dt,
                        diffusion_process=ddpm.state_dict(),
                        ordered_npc_conditioning=ordered_npc_conditioning,
                    )
                    print(f'  -> Saved best Stage 1 model (val_mse={best_val_score:.6f})')
                accelerator.wait_for_everyone()
        elif accelerator.is_main_process:
            print(f'[Stage 1] Epoch [{epoch + 1}/{standard_epochs}] | Train MSE={avg_mse:.4f}')
        scheduler.step()

    if accelerator.is_main_process:
        torch.save(accelerator.unwrap_model(unet).state_dict(), os.path.join(save_dir, 'last_unet.pth'))
        torch.save(accelerator.unwrap_model(map_encoder).state_dict(), os.path.join(save_dir, 'last_map_encoder.pth'))
        torch.save(accelerator.unwrap_model(npc_history_encoder).state_dict(), os.path.join(save_dir, 'last_npc_history_encoder.pth'))
        torch.save(accelerator.unwrap_model(ego_route_encoder).state_dict(), os.path.join(save_dir, 'last_ego_route_encoder.pth'))
        torch.save(normalizer.state_dict(), os.path.join(save_dir, 'last_normalizer.pth'))
        _write_checkpoint_metadata(
            save_dir,
            map_feature_dim=diffusion_map_feature_dim,
            phase='phase1',
            points_per_lane=int(data_cfg['points_per_lane']),
            dt=dt,
            diffusion_process=ddpm.state_dict(),
            ordered_npc_conditioning=ordered_npc_conditioning,
        )
        print(f'[Stage 1] Done -> {save_dir}')
    accelerator.wait_for_everyone()


if __name__ == '__main__':
    train()
