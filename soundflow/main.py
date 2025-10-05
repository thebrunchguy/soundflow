import argparse
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from utils.actions import trigger_action
from utils.audio import AudioStream
from utils.features import extract_features_from_audio
from utils.config import load_config
from utils.notify import notify


def listen_for_audio(model_path: Path, config_path: Path, sample_rate: int = 16000) -> None:
    cfg = load_config(config_path)
    clf = joblib.load(model_path)

    block_size = int(sample_rate * (cfg.block_ms / 1000.0))
    stream = AudioStream(sample_rate=sample_rate, block_size=block_size)
    last_trigger_time: float = 0.0
    last_snap_time: Optional[float] = None
    listening_enabled = True

    print("Listening for gestures... Press Ctrl+C to stop.")
    print(f"Sensitivity: {cfg.sensitivity_threshold:.3f}, Confidence: {cfg.confidence_threshold:.2f}")

    # Optional hotkey toggle (requires pynput)
    listener = None
    if cfg.hotkey:
        try:
            from pynput import keyboard

            def on_press(key):  # noqa: ANN001
                nonlocal listening_enabled
                try:
                    name = key.char.lower() if hasattr(key, 'char') and key.char else str(key).lower()
                except Exception:
                    name = str(key).lower()
                if cfg.hotkey.lower() in name:
                    listening_enabled = not listening_enabled
                    state = "ON" if listening_enabled else "OFF"
                    print(f"Listening toggled {state}")
                    if cfg.notifications:
                        notify("Soundflow", f"Listening {state}")

            listener = keyboard.Listener(on_press=on_press)
            listener.daemon = True
            listener.start()
        except Exception:
            listener = None

    for chunk in stream.chunks():
        if not listening_enabled:
            continue

        # Energy gate to reduce false positives
        if float(np.max(np.abs(chunk))) < cfg.sensitivity_threshold:
            continue

        feats = extract_features_from_audio(chunk, sample_rate)
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba([feats])[0]
            pred_idx = int(np.argmax(probs))
            label = str(clf.classes_[pred_idx])
            confidence = float(probs[pred_idx])
        else:
            label = str(clf.predict([feats])[0])
            confidence = 1.0

        now = time.time()
        if now - last_trigger_time < cfg.cooldown_s:
            continue

        # Double snap logic: trigger only when two "snap" events occur in window
        if label.lower() == "snap" and confidence >= cfg.confidence_threshold:
            if last_snap_time and (now - last_snap_time) <= cfg.double_snap_window_s:
                # Double snap detected
                pid = trigger_action("double_snap", cfg.actions)
                last_trigger_time = now
                last_snap_time = None
                print(f"Triggered 'double_snap' (snap x2, {confidence:.2f}) pid={pid}")
                if cfg.notifications:
                    notify("Soundflow", "Double snap triggered")
            else:
                last_snap_time = now


def main() -> None:
    parser = argparse.ArgumentParser(description="Sound-Triggered Workflow Assistant")
    parser.add_argument("--model", type=str, default=str(Path(__file__).parent / "model" / "gesture_model.pkl"))
    parser.add_argument("--config", type=str, default=str(Path(__file__).parent / "config.yaml"))
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args()

    listen_for_audio(Path(args.model), Path(args.config), sample_rate=args.sample_rate)


if __name__ == "__main__":
    main()


