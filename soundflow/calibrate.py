import time
from pathlib import Path

import numpy as np

from utils.audio import AudioStream


def main() -> None:
    sample_rate = 16000
    block_ms = 500
    block_size = int(sample_rate * (block_ms / 1000.0))
    stream = AudioStream(sample_rate=sample_rate, block_size=block_size)
    print("Calibrating background noise... Stay quiet for 5 seconds.")
    values = []
    start = time.time()
    for chunk in stream.chunks():
        amp = float(np.max(np.abs(chunk)))
        values.append(amp)
        if time.time() - start > 5.0:
            break
    if not values:
        print("No audio captured. Try again.")
        return
    base = float(np.percentile(values, 95))
    suggested = min(0.2, max(0.02, base * 2.5))
    print(f"Background amplitude (95th percentile): {base:.4f}")
    print(f"Suggested sensitivity_threshold: {suggested:.4f}")
    print("Update this value in config.yaml under 'sensitivity_threshold'.")


if __name__ == "__main__":
    main()



