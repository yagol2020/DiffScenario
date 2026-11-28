from __future__ import annotations
import argparse
import hashlib
import json
import os
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from dataset_process.npz_files import find_scene_npz_files
from world_model.reactive_dataset import REACTIVE_CACHE_ARRAY_KEYS, REACTIVE_CACHE_META_FILENAME, REACTIVE_CACHE_VERSION, compute_reactive_risk_label, reactive_dataset_params, select_npc_slots

def _load_scene(task: tuple[str, dict]) -> dict:
    (path, params) = task
    file_path = Path(path)
    with np.load(file_path) as data:
        ego_traj = np.asarray(data['ego_traj'], dtype=np.float32)
        agent_traj = np.asarray(data['agent_traj'], dtype=np.float32)
        agent_mask = np.asarray(data['agent_mask'], dtype=bool)
        map_features = np.asarray(data['map_features'] if 'map_features' in data else data['map_lanes'], dtype=np.float32)
        map_mask = np.asarray(data['map_mask'], dtype=bool)
    past_steps = int(params['past_steps'])
    future_steps = int(params['future_steps'])
    (npc_traj, npc_mask_full, _npc_valid) = select_npc_slots(agent_traj, agent_mask, past_steps=past_steps, future_steps=future_steps, npc_count=int(params['npc_count']), min_future_valid_steps=int(params['min_future_valid_steps']))
    future_slice = slice(past_steps + 1, past_steps + 1 + future_steps)
    risk_label = compute_reactive_risk_label(ego_traj[future_slice], npc_traj[:, future_slice, :], npc_mask_full[:, future_slice].astype(bool, copy=False), dt=float(params['dt']), ttc_threshold=float(params['ttc_threshold']), collision_distance=float(params['collision_distance']), collision_distance_scale=float(params['collision_distance_scale']))
    return {'ego_traj': ego_traj, 'agent_traj': agent_traj, 'agent_mask': agent_mask, 'map_features': map_features, 'map_mask': map_mask, 'risk_label': risk_label}

def _hash_paths(paths: list[Path]) -> str:
    digest = hashlib.sha1()
    for path in paths:
        digest.update(str(path).encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()

def build_reactive_cache(data_dir: str | Path, cache_dir: str | Path, *, num_workers: int=0, max_samples: int | None=None, subset_seed: int=2026, past_steps: int=20, future_steps: int=80, context_agents: int=32, npc_count: int=4, max_lanes: int=128, points_per_lane: int=10, map_feature_dim: int=16, max_route_lanes: int=25, dt: float=0.1, ttc_threshold: float=3.0, collision_distance: float=2.0, collision_distance_scale: float=2.0, min_future_valid_steps: int=32) -> Path:
    params = reactive_dataset_params(past_steps=past_steps, future_steps=future_steps, context_agents=context_agents, npc_count=npc_count, max_lanes=max_lanes, points_per_lane=points_per_lane, map_feature_dim=map_feature_dim, max_route_lanes=max_route_lanes, dt=dt, ttc_threshold=ttc_threshold, collision_distance=collision_distance, collision_distance_scale=collision_distance_scale, min_future_valid_steps=min_future_valid_steps)
    data_root = Path(data_dir)
    cache_root = Path(cache_dir)
    file_list = find_scene_npz_files(data_root)
    if len(file_list) == 0:
        raise ValueError(f'No .npz files found in {data_dir}')
    if max_samples is not None and int(max_samples) < len(file_list):
        rng = np.random.default_rng(int(subset_seed))
        selected = np.sort(rng.permutation(len(file_list))[:int(max_samples)])
        file_list = [file_list[int(index)] for index in selected]
    cache_root.mkdir(parents=True, exist_ok=True)
    meta_path = cache_root / REACTIVE_CACHE_META_FILENAME
    if meta_path.exists():
        meta_path.unlink()
    tasks = [(str(path), params) for path in file_list]
    first = _load_scene(tasks[0])
    shapes = {key: first[key].shape for key in REACTIVE_CACHE_ARRAY_KEYS}
    dtypes = {key: first[key].dtype for key in REACTIVE_CACHE_ARRAY_KEYS}
    memmaps = {key: np.lib.format.open_memmap(cache_root / f'{key}.npy', mode='w+', dtype=dtypes[key], shape=(len(tasks), *shapes[key])) for key in REACTIVE_CACHE_ARRAY_KEYS}

    def _write(index: int, sample: dict) -> None:
        for key in REACTIVE_CACHE_ARRAY_KEYS:
            value = sample[key]
            if value.shape != shapes[key]:
                raise RuntimeError(f'scene {file_list[index]} has {key} shape {value.shape}, expected {shapes[key]}; mixed scene shapes are not supported')
            memmaps[key][index] = value
    _write(0, first)
    pending = tasks[1:]
    written = 1
    if num_workers and num_workers > 0 and pending:
        with Pool(processes=int(num_workers)) as pool:
            for (index, sample) in enumerate(pool.imap(_load_scene, pending, chunksize=8), start=1):
                _write(index, sample)
                written += 1
                if written % 500 == 0:
                    print(f'[build_reactive_cache] {written}/{len(tasks)}', flush=True)
    else:
        for (index, task) in enumerate(pending, start=1):
            _write(index, _load_scene(task))
            written += 1
            if written % 500 == 0:
                print(f'[build_reactive_cache] {written}/{len(tasks)}', flush=True)
    for memmap in memmaps.values():
        memmap.flush()
    del memmaps
    meta = {'version': REACTIVE_CACHE_VERSION, 'scene_count': len(tasks), 'params': params, 'shapes': {key: list(value) for (key, value) in shapes.items()}, 'dtypes': {key: str(value) for (key, value) in dtypes.items()}, 'path_sha1': _hash_paths(file_list), 'source_dir': str(data_root), 'subset_seed': int(subset_seed)}
    meta_tmp = cache_root / f'{REACTIVE_CACHE_META_FILENAME}.tmp'
    with open(meta_tmp, 'w', encoding='utf-8') as file:
        json.dump(meta, file, indent=2)
    os.replace(meta_tmp, meta_path)
    print(f'[build_reactive_cache] wrote {len(tasks)} scenes to {cache_root}', flush=True)
    return cache_root

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--subset-seed', type=int, default=2026)
    parser.add_argument('--past-steps', type=int, default=20)
    parser.add_argument('--future-steps', type=int, default=80)
    parser.add_argument('--context-agents', type=int, default=32)
    parser.add_argument('--npc-count', type=int, default=4)
    parser.add_argument('--max-lanes', type=int, default=128)
    parser.add_argument('--points-per-lane', type=int, default=10)
    parser.add_argument('--map-feature-dim', type=int, default=16)
    parser.add_argument('--max-route-lanes', type=int, default=25)
    parser.add_argument('--dt', type=float, default=0.1)
    parser.add_argument('--ttc-threshold', type=float, default=3.0)
    parser.add_argument('--collision-distance', type=float, default=2.0)
    parser.add_argument('--collision-distance-scale', type=float, default=2.0)
    parser.add_argument('--min-future-valid-steps', type=int, default=32)
    args = parser.parse_args()
    build_reactive_cache(args.data_dir, args.cache_dir, num_workers=args.num_workers, max_samples=args.max_samples, subset_seed=args.subset_seed, past_steps=args.past_steps, future_steps=args.future_steps, context_agents=args.context_agents, npc_count=args.npc_count, max_lanes=args.max_lanes, points_per_lane=args.points_per_lane, map_feature_dim=args.map_feature_dim, max_route_lanes=args.max_route_lanes, dt=args.dt, ttc_threshold=args.ttc_threshold, collision_distance=args.collision_distance, collision_distance_scale=args.collision_distance_scale, min_future_valid_steps=args.min_future_valid_steps)
if __name__ == '__main__':
    main()
