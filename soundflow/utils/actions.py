import subprocess
from pathlib import Path
from typing import Dict, Optional

import yaml


def load_actions(config_path: Path) -> Dict[str, Dict[str, str]]:
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    actions = data.get("actions", {}) if isinstance(data, dict) else {}
    if not isinstance(actions, dict):
        return {}
    return actions  # type: ignore[return-value]


def trigger_action(label: str, actions: Dict[str, Dict[str, str]]) -> Optional[int]:
    mapping = actions.get(label)
    if not mapping:
        return None
    command = mapping.get("command")
    if not command:
        return None
    # Run shell command non-blocking
    try:
        proc = subprocess.Popen(command, shell=True)
        return proc.pid
    except Exception:
        return None



