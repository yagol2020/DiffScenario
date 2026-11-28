from __future__ import annotations
import sys
from pathlib import Path

from my_utils.utils import load_config, resolve_project_path

_DIFFSCENARIO_ROOT = Path(__file__).resolve().parent.parent
_STANDARD_CKPT_DIR = Path('/path/to/outputs/diffusion_stage1')
_PHASE2_CKPT_DIR = Path('/path/to/outputs/diffusion_stage2')
_REQUIRED_CKPTS = (
    'best_unet.pth',
    'best_map_encoder.pth',
    'best_npc_history_encoder.pth',
    'best_ego_route_encoder.pth',
    'normalizer.pth',
)
_bootstrapped = False


def ensure_on_path() -> Path:
    global _bootstrapped
    root_str = str(_DIFFSCENARIO_ROOT)
    if not _DIFFSCENARIO_ROOT.is_dir():
        raise FileNotFoundError(f'DiffScenario repository not found: {_DIFFSCENARIO_ROOT}')
    if root_str not in sys.path:
        sys.path.append(root_str)
    _bootstrapped = True
    return _DIFFSCENARIO_ROOT


def get_standard_ckpt_dir() -> Path:
    diff_cfg = load_config().get('diffusion', {})
    return resolve_project_path(diff_cfg.get('model_save_dir', str(_STANDARD_CKPT_DIR)))


def get_phase2_ckpt_dir() -> Path:
    diff_cfg = load_config().get('diffusion', {})
    return resolve_project_path(diff_cfg.get('stage2_save_dir', str(_PHASE2_CKPT_DIR)))


def get_checkpoint_dir(variant: str = 'phase2') -> Path:
    if variant in {'phase1', 'stage1', 'standard', 'diffusion'}:
        return get_standard_ckpt_dir()
    if variant in {'phase2', 'stage2', 'risk_guided', 'risk_guided_finetune'}:
        return get_phase2_ckpt_dir()
    raise ValueError(f'Unknown DiffScenario checkpoint variant: {variant}')


def validate_checkpoint_dir(ckpt_dir: str | Path) -> Path:
    ckpt_dir = Path(ckpt_dir).expanduser().resolve()
    missing = [name for name in _REQUIRED_CKPTS if not (ckpt_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f'DiffScenario checkpoint missing weights {missing} in {ckpt_dir}')
    metadata_path = ckpt_dir / 'diffusion_architecture.json'
    if metadata_path.is_file():
        import json
        try:
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f'Corrupt DiffScenario checkpoint metadata: {metadata_path}: {error}') from error
        if isinstance(metadata, dict) and metadata.get('requires_training'):
            raise RuntimeError(f'Checkpoint is marked requires_training=true ({ckpt_dir}); complete training before simulation.')
    return ckpt_dir


def validate_checkpoints(variant: str = 'phase2') -> Path:
    return validate_checkpoint_dir(get_checkpoint_dir(variant))
