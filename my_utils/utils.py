import copy
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Union
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG: Dict[str, Any] = {
    'num_workers': 8,
    'data': {
        'data_dir': '/path/to/processed_data',
        'overwriting_processed_data': True,
        'nuplan_raw_dataset_dir': '/path/to/nuplan',
        'nuplan_maps_dir': '/path/to/nuplan/maps',
        'nuplan_train_db_dir': '/path/to/nuplan/data/cache/train',
        'nuplan_test_db_dir': '/path/to/nuplan/data/cache/test',
        'nuplan_val_db_dir': '/path/to/nuplan/data/cache/val',
        'nuplan_scenario_filter_dir_abs_path': '/path/to/nuplan-devkit/nuplan/planning/script/config/common/scenario_filter',
        'nuplan_scenario_filter_name': 'training_scenarios.yaml',
        'nuplan_scenario_filter_num_scenarios_per_type': None,
        'nuplan_scenario_filter_shuffle': False,
        'points_per_lane': 10,
        'max_lanes': 128,
        'map_feature_dim': 16,
        'max_agents': 32,
        'map_radius': 80.0,
        'past_steps': 20,
        'future_steps': 80,
        'sample_rate': 0.1,
        'past_seconds': 2.0,
        'future_seconds': 8.0,
        'nuplan_subset_seed': 2026,
        'nuplan_selection_policy': 'deterministic_random_per_type',
        'nuplan_db_file_limit': -1,
        'nuplan_high_motion_filter_enabled': False,
        'nuplan_npc_motion_top_fraction': 1.0,
        'nuplan_npc_motion_score_top_agent_fraction': 0.25,
        'nuplan_builder_use_process_pool': True,
        'nuplan_extraction_executor': 'process',
    },
    'world_model': {
        'wm_batch_size': 128,
        'wm_epochs': 30,
        'wm_learning_rate': 3e-4,
        'wm_ego_embed_dim': 128,
        'wm_agent_embed_dim': 128,
        'wm_map_embed_dim': 256,
        'wm_npc_embed_dim': 128,
        'wm_fusion_dim': 256,
        'wm_context_agent_count': 32,
        'wm_npc_count': 4,
        'wm_reaction_lag_steps': 3,
        'wm_ego_mse_loss_weight': 1.0,
        'wm_risk_loss_weight': 0.4,
        'wm_ttc_threshold': 3.0,
        'wm_collision_distance': 2.0,
        'wm_collision_distance_scale': 2.0,
        'wm_min_future_valid_steps': 32,
        'wm_save_dir': '/path/to/outputs/world_model',
    },
    'diffusion': {
        'batch_size': 16,
        'feature_dim': 4,
        'map_feature_dim': 16,
        'trajectory_repr': 'agent_local_delta_xy_cos_sin',
        'predicted_npc_count': 4,
        'min_future_valid_steps': 32,
        'base_channels': 64,
        'map_embed_dim': 256,
        'history_embed_dim': 128,
        'history_hidden_dim': 64,
        'cross_attn_heads': 4,
        'num_timesteps': 200,
        'ddim_steps': 50,
        'ddim_schedule': 'strided',
        'ddim_eta': 0.0,
        'learning_rate': 1e-4,
        'standard_epochs': 40,
        'stage2_epochs': 8,
        'lambda_risk': 0.095,
        'lambda_interaction': 0.025,
        'val_interval': 5,
        'evaluate_test_during_training': False,
        'grad_clip_norm': 1.0,
        'model_save_dir': '/path/to/outputs/diffusion_stage1',
        'stage2_save_dir': '/path/to/outputs/diffusion_stage2',
        'initial_checkpoint_dir': None,
    },
    'risk_guided': {
        'training': {
            'rg_save_dir': '/path/to/outputs/diffusion_stage2',
        },
    },
    'constraint_guided_sampling': {
        'constraint_step_size': 0.03,
        'constraint_grad_normalize': True,
        'constraint_grad_clip': 2.0,
        'constraint_grad_eps': 1e-6,
        'kinematic_smooth_weight': 1.0,
        'vehicle_dynamics_weight': 1.0,
        'speed_violation_weight': 1.0,
        'accel_violation_weight': 1.0,
        'decel_violation_weight': 1.0,
        'jerk_violation_weight': 1.0,
        'yaw_rate_violation_weight': 1.0,
        'steer_violation_weight': 1.0,
        'lateral_accel_violation_weight': 1.0,
        'default_max_speed': 64.0,
        'default_max_accel': 9.0,
        'default_max_decel': 4.0,
        'default_max_jerk': 40.0,
        'default_max_yaw_rate': 0.8,
        'default_wheel_base': 3.0,
        'default_max_steer_angle': 0.6,
        'default_max_lateral_accel': 7.0,
        'allow_legacy_xy_map': False,
        'allow_untrained_map_checkpoint': False,
        'demo_num_samples': 5,
    },
    'external': {
        'nuplan_devkit_root': '${NUPLAN_DEVKIT_ROOT:-/path/to/nuplan-devkit}',
        'unicarla_ads_root': '${UNICARLA_ADS_ROOT:-/path/to/unicarla_ads}',
    },
    'ads': {
        'port': '${DIFFSCENARIO_ADS_PORT:-8080}',
        'interfuser': {
            'image': 'diffscenario-interfuser:ego-route',
            'carla_version': '0.9.15',
            'blueprint': 'vehicle.lincoln.mkz_2017',
        },
        'autoware': {
            'image': 'diffscenario-autoware:ndt-ready',
            'map_root': '/path/to/carla_map',
            'deploy_timeout': 120.0,
        },
    },
    'training': {
        'train_cache': '/path/to/outputs/cache/reactive_wm/train',
        'val_cache': '/path/to/outputs/cache/reactive_wm/val',
    },
}


def get_project_root() -> Path:
    return _PROJECT_ROOT


def resolve_project_path(path: Union[str, os.PathLike[str]]) -> Path:
    resolved = Path(path).expanduser()
    if resolved.is_absolute():
        return resolved
    return _PROJECT_ROOT / resolved


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for (key, value) in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _expand_env(v) for (k, v) in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        if name == 'DIFFSCENARIO_ROOT':
            return os.environ.get(name, str(_PROJECT_ROOT))
        return os.environ.get(name, default if default is not None else match.group(0))

    expanded = re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}', replace, value)
    return os.path.expandvars(os.path.expanduser(expanded))


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    cfg_path = Path(path).expanduser() if path else _PROJECT_ROOT / 'config.yaml'
    if not cfg_path.is_absolute():
        cwd_candidate = Path.cwd() / cfg_path
        project_candidate = _PROJECT_ROOT / cfg_path
        cfg_path = cwd_candidate if cwd_candidate.exists() else project_candidate
    merged = copy.deepcopy(DEFAULT_CONFIG)
    if cfg_path.is_file():
        with open(cfg_path, 'r', encoding='utf-8') as f:
            nested = yaml.safe_load(f) or {}
        merged = _deep_merge(merged, nested)
    if 'stage2_save_dir' in merged.get('diffusion', {}):
        merged.setdefault('risk_guided', {}).setdefault('training', {})['rg_save_dir'] = merged['diffusion']['stage2_save_dir']
    return _expand_env(merged)
