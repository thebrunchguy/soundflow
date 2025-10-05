import argparse
import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.audio import AudioStream
from utils.features import extract_features_from_audio
from utils.config import load_config


def record_samples(
    label: str,
    num_samples: int,
    out_dir: Path,
    sample_rate: int = 16000,
    duration_s: float = 0.5,
    threshold: float = 0.05,
    prompt: bool = True,
) -> List[np.ndarray]:
    """Record short snippets per label.

    threshold: amplitude gate (0..1). Only chunks exceeding this max-abs amplitude are captured.
    """
    block_size = int(sample_rate * duration_s)
    stream = AudioStream(sample_rate=sample_rate, block_size=block_size)
    if prompt:
        input(f"Ready to record {num_samples} samples for '{label}'. Press Enter, then perform the gesture when the counter advances... ")
    samples: List[np.ndarray] = []
    count = 0
    for chunk in stream.chunks():
        # Energy gate using configured threshold
        if float(np.max(np.abs(chunk))) < threshold:
            continue
        samples.append(chunk.copy())
        count += 1
        print(f"  captured {count}/{num_samples}")
        if count >= num_samples:
            break
    return samples


def train(labels: List[str], per_label: int, model_path: Path, sample_rate: int = 16000, threshold: float = 0.05, prompt: bool = True) -> None:
    X: List[np.ndarray] = []
    y: List[str] = []

    for label in labels:
        samples = record_samples(
            label,
            per_label,
            out_dir=model_path.parent,
            sample_rate=sample_rate,
            threshold=threshold,
            prompt=prompt,
        )
        for s in samples:
            feats = extract_features_from_audio(s, sample_rate)
            X.append(feats)
            y.append(label)

    X_arr = np.vstack(X)
    y_arr = np.array(y)

    # Basic classical pipeline
    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]
    )

    X_tr, X_te, y_tr, y_te = train_test_split(X_arr, y_arr, test_size=0.2, random_state=42, stratify=y_arr)
    clf.fit(X_tr, y_tr)
    acc = clf.score(X_te, y_te)
    print(f"Validation accuracy: {acc:.2f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    print(f"Saved model to {model_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train gesture classifier")
    parser.add_argument("--labels", nargs="+", required=True, help="Labels to record, e.g., snap tap")
    parser.add_argument("--per-label", type=int, default=10, help="Samples per label")
    parser.add_argument("--model", type=str, default=str(Path(__file__).parent / "model" / "gesture_model.pkl"))
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--threshold", type=float, default=None, help="Amplitude gate (0..1). Defaults to config.yaml sensitivity_threshold or 0.05")
    parser.add_argument("--auto-start", action="store_true", help="Start recording immediately (skip Enter prompt)")
    args = parser.parse_args()

    model_path = Path(args.model)
    try:
        # Resolve threshold from CLI, then config, then default
        if args.threshold is not None:
            threshold = float(args.threshold)
        else:
            cfg_path = Path(__file__).parent / "config.yaml"
            threshold = load_config(cfg_path).sensitivity_threshold if cfg_path.exists() else 0.05

        train(
            args.labels,
            args.per_label,
            model_path,
            sample_rate=args.sample_rate,
            threshold=threshold,
            prompt=not args.auto_start,
        )
    except KeyboardInterrupt:
        print("Interrupted. Exiting...")
        sys.exit(1)


if __name__ == "__main__":
    main()


