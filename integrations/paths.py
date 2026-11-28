from pathlib import Path
from my_utils.utils import load_config, resolve_project_path

def external_path(key: str) -> Path:
    value = load_config().get('external', {}).get(key)
    if not value:
        raise RuntimeError(f'Configure external.{key} in config.yaml')
    path = resolve_project_path(value)
    if not path.is_dir():
        raise FileNotFoundError(f'external.{key} does not exist: {path}')
    return path
