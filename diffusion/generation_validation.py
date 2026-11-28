from __future__ import annotations
import torch
from dataset_process.trajectory_representation import REP_XY_HEADING_SPEED, convert_representation
from diffusion.encoders import npc_history_xy_heading_speed_to_xy_cos_sin

@torch.no_grad()
def evaluate_generation(*, unet, map_encoder, npc_history_encoder, ego_route_encoder, ddpm, normalizer, batches, device, num_samples=2, sampling_steps=50, seed=2026, dt=0.1):
    if num_samples <= 0 or sampling_steps <= 0:
        raise ValueError('num_samples and sampling_steps must be positive')
    modules = (unet, map_encoder, npc_history_encoder, ego_route_encoder)
    training = [module.training for module in modules]
    for module in modules:
        module.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    totals = {key: 0.0 for key in ('ade_m', 'minade_m', 'fde_m', 'path_length_m', 'gt_path_length_m', 'path_length_error_m', 'initial_speed_error_mps', 'gt_initial_speed_error_mps')}
    group_totals = {}
    group_counts = {}
    count = 0
    schedule = ddpm.get_ddim_schedule(sampling_steps, 'linspace')
    try:
        for batch in batches:
            if isinstance(batch, dict):
                (route, history, target, mask, future_mask, map_tensor) = (batch[key].to(device) for key in ('diffusion_ego_route', 'npc_history', 'diffusion_agent_future', 'npc_valid', 'npc_future_mask', 'map_tensor'))
            else:
                (_, route, history, target, mask, future_mask, map_tensor, *_) = [tensor.to(device) for tensor in batch]
            (batch_size, agents, channels, horizon) = target.shape
            complete = mask & future_mask.all(-1)
            if not complete.any():
                continue
            npc_context = npc_history_encoder(npc_history_xy_heading_speed_to_xy_cos_sin(history), mask)
            route_context = ego_route_encoder(route)
            map_tokens = map_encoder(map_tensor)
            points = map_tensor.reshape(batch_size, map_tensor.shape[1], -1, map_encoder.map_feature_dim)
            geometry = points[..., :min(8, points.shape[-1])]
            map_padding = ~geometry.abs().sum(-1).any(-1)
            map_padding[map_padding.all(-1)] = False
            truth = convert_representation(target, source=normalizer.trajectory_repr, target=REP_XY_HEADING_SPEED, channel_dim=2, current_state=history[:, :, :, -1], dt=dt)
            current = history[:, :, :2, -1:]
            true_path = torch.diff(torch.cat((current, truth[:, :, :2]), -1), dim=-1).norm(dim=2).sum(-1)
            speed_change = truth[:, :, 3, -5:].mean(-1) - history[:, :, 3, -1]
            heading_change = truth[:, :, 2, -1] - history[:, :, 2, -1]
            heading_change = torch.atan2(heading_change.sin(), heading_change.cos()).abs()
            groups = {'stationary': true_path < 2.0, 'steady': (true_path >= 2.0) & (speed_change.abs() < 1.0) & (heading_change < 0.2), 'accelerating': (true_path >= 2.0) & (speed_change >= 2.0), 'decelerating': (true_path >= 2.0) & (speed_change <= -2.0), 'turning': (true_path >= 5.0) & (heading_change >= 0.35)}
            ade_samples = []
            fde_samples = []
            paths = []
            initial_speed_errors = []
            for _ in range(num_samples):
                x = torch.randn(batch_size, agents * channels, horizon, device=device, generator=generator)
                active = mask[:, :, None, None].expand(-1, -1, channels, horizon).reshape_as(x)
                x = x * active
                for (index, timestep) in enumerate(schedule):
                    t = torch.full((batch_size,), timestep, device=device, dtype=torch.long)
                    noise = unet(x, t, map_tokens, route_context, npc_context, map_context_mask=map_padding)
                    previous = schedule[index + 1] if index + 1 < len(schedule) else -1
                    x = ddpm.clip_sample(ddpm.ddim_step(x, noise, timestep, previous, eta=0.0)) * active
                raw = normalizer.denormalize(x.reshape(batch_size, agents, channels, horizon))
                sample = convert_representation(raw, source=normalizer.trajectory_repr, target=REP_XY_HEADING_SPEED, channel_dim=2, current_state=history[:, :, :, -1], dt=dt)
                error = (sample[:, :, :2] - truth[:, :, :2]).norm(dim=2)
                ade_samples.append(error.mean(-1))
                fde_samples.append(error[:, :, -1])
                paths.append(torch.diff(torch.cat((current, sample[:, :, :2]), -1), dim=-1).norm(dim=2).sum(-1))
                initial_speed_errors.append((sample[:, :, 3, 0] - history[:, :, 3, -1]).abs())
            ade = torch.stack(ade_samples)
            fde = torch.stack(fde_samples)
            path = torch.stack(paths)
            values = {'ade_m': ade.mean(0), 'minade_m': ade.min(0).values, 'fde_m': fde.mean(0), 'path_length_m': path.mean(0), 'gt_path_length_m': true_path, 'path_length_error_m': (path - true_path).abs().mean(0), 'initial_speed_error_mps': torch.stack(initial_speed_errors).mean(0), 'gt_initial_speed_error_mps': (truth[:, :, 3, 0] - history[:, :, 3, -1]).abs()}
            for (key, value) in values.items():
                totals[key] += float(value[complete].sum())
            count += int(complete.sum())
            for (name, group) in groups.items():
                valid_group = complete & group
                group_count = int(valid_group.sum())
                if group_count:
                    group_counts[name] = group_counts.get(name, 0) + group_count
                    accumulated = group_totals.setdefault(name, {key: 0.0 for key in totals})
                    for (key, value) in values.items():
                        accumulated[key] += float(value[valid_group].sum())
    finally:
        for (module, was_training) in zip(modules, training):
            module.train(was_training)
    if count == 0:
        raise ValueError('Full-generation validation requires at least one complete NPC future')
    by_motion = {name: {key: value / group_counts[name] for (key, value) in sums.items()} | {'npc_targets': group_counts[name]} for (name, sums) in group_totals.items()}
    return {key: value / count for (key, value) in totals.items()} | {'npc_targets': count, 'samples_per_scene': int(num_samples), 'by_motion': by_motion}

def main(argv=None):
    import argparse
    import json
    from pathlib import Path
    import numpy as np
    from torch.utils.data import DataLoader, Subset
    from dataset_process.dataset import MultiAgentDiffusionDataset
    from diffusion.sampling import ConstraintGuidedSampler
    from my_utils.utils import load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data-dir', default=None)
    parser.add_argument('--num-scenes', type=int, default=256)
    parser.add_argument('--num-samples', type=int, default=4)
    parser.add_argument('--sampling-steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--disable-clipping', action='store_true', help='Diagnostic override of the saved clipping policy.')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if min(args.num_scenes, args.num_samples, args.sampling_steps, args.batch_size) <= 0:
        parser.error('scene/sample/step/batch counts must be positive')
    config = load_config()
    config['risk_guided']['training']['rg_save_dir'] = args.checkpoint
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sampler = ConstraintGuidedSampler(config=config, device=device)
    if args.disable_clipping:
        sampler.ddpm.sample_clip_range = None
    data = config['data']
    dataset = MultiAgentDiffusionDataset(args.data_dir or str(Path(data['data_dir']) / 'nuplan_val'), past_steps=data['past_steps'], future_steps=data['future_steps'], predicted_agent_count=sampler.predicted_agent_count, min_future_valid_steps=config['diffusion'].get('min_future_valid_steps', 32), diffusion_map_feature_dim=sampler.map_encoder_feature_dim, target_repr=sampler.normalizer.trajectory_repr)
    indices = np.random.default_rng(args.seed).choice(len(dataset), min(args.num_scenes, len(dataset)), replace=False).tolist()
    batches = DataLoader(Subset(dataset, indices), batch_size=args.batch_size, num_workers=args.num_workers)
    metrics = evaluate_generation(**{name: getattr(sampler, name) for name in ('unet', 'map_encoder', 'npc_history_encoder', 'ego_route_encoder')}, ddpm=sampler.ddpm, normalizer=sampler.normalizer, batches=batches, device=device, num_samples=args.num_samples, sampling_steps=args.sampling_steps, seed=args.seed, dt=float(data.get('sample_rate', 0.1)))
    result = {'checkpoint': str(Path(args.checkpoint).resolve()), 'metrics': metrics, 'seed': args.seed, 'scene_count': len(indices), 'sampling_steps': args.sampling_steps, 'noise_schedule': sampler.ddpm.state_dict(), 'files': [str(dataset.file_list[index]) for index in indices], 'motion_groups': 'Overlapping logged-future groups: stationary path<2m; steady speed change<1m/s and heading change<0.2rad; accelerating/decelerating speed change>=2m/s; turning path>=5m and heading change>=0.35rad.', 'note': 'Raw complete reverse sampling; no sampling guidance, anchors, smoothing or projection. Distances to logged futures are diagnostics, not a complete multimodal or closed-loop evaluation.'}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))
if __name__ == '__main__':
    main()
