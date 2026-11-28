"""Optional per-task dataset exclusion lists."""
import json
from pathlib import Path


def filter_motion_files(motion_dir, files, task_name=None):
    """Find filter.json inside the motion directory.

    Paths in exclude are relative to the filter file (and optional path_base).
    No task, missing file, or missing task entry leaves selection unchanged.
    """
    if not task_name:
        return files
    directory = Path(motion_dir).expanduser().resolve()
    filter_path = directory / 'filter.json'
    if not filter_path.is_file():
        return files
    config = json.loads(filter_path.read_text())
    if config.get('version', 1) != 1:
        raise ValueError(f'Unsupported dataset filter version: {filter_path}')
    rule = config.get('tasks', {}).get(task_name)
    if rule is None:
        return files
    excluded = rule.get('exclude', [])
    if not isinstance(excluded, list) or any(not isinstance(x, str) for x in excluded):
        raise ValueError(f'exclude must be a list of relative paths: {filter_path}')
    base = filter_path.parent / config.get('path_base', '.')
    excluded_paths = {(base / name).resolve() for name in excluded}
    selected = [f for f in files if Path(f).resolve() not in excluded_paths]
    print(f'[AMP] Task filter {task_name}: excluded {len(files)-len(selected)} files using {filter_path}')
    if not selected:
        raise ValueError(f'Task filter {task_name} excludes all selected motions in {directory}')
    return selected
