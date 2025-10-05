from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import yaml


@dataclass
class AppConfig:
    actions: Dict[str, Dict[str, str]]
    sensitivity_threshold: float = 0.05  # amplitude gate [0..1]
    confidence_threshold: float = 0.6
    block_ms: int = 500
    cooldown_s: float = 1.0
    hotkey: Optional[str] = None  # e.g., "f8" or "cmd+shift+l"
    notifications: bool = True
    double_snap_window_s: float = 0.8


def load_config(config_path: Path) -> AppConfig:
    if not config_path.exists():
        return AppConfig(actions={})
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        return AppConfig(actions={})

    actions = data.get("actions") or {}
    if not isinstance(actions, dict):
        actions = {}

    sensitivity = float(data.get("sensitivity_threshold", 0.05))
    confidence = float(data.get("confidence_threshold", 0.6))
    block_ms = int(data.get("block_ms", 500))
    cooldown_s = float(data.get("cooldown_s", 1.0))
    hotkey = data.get("hotkey")
    if hotkey is not None:
        hotkey = str(hotkey)
    notifications = bool(data.get("notifications", True))
    double_snap_window_s = float(data.get("double_snap_window_s", 0.8))

    return AppConfig(
        actions=actions,
        sensitivity_threshold=sensitivity,
        confidence_threshold=confidence,
        block_ms=block_ms,
        cooldown_s=cooldown_s,
        hotkey=hotkey,
        notifications=notifications,
        double_snap_window_s=double_snap_window_s,
    )


