from __future__ import annotations
from pathlib import Path
from typing import Final
RISK_LABEL_CACHE_PREFIX: Final = 'world_model_risk_labels_'

def is_scene_npz_file(path: Path) -> bool:
    return path.suffix == '.npz' and (not path.name.startswith(RISK_LABEL_CACHE_PREFIX))

def find_scene_npz_files(data_dir: str | Path, *, recursive: bool=True) -> list[Path]:
    root = Path(data_dir)
    paths = root.rglob('*.npz') if recursive else root.glob('*.npz')
    return sorted((path for path in paths if is_scene_npz_file(path)))
