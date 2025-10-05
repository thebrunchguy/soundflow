from typing import Dict, List

import numpy as np

try:
    import librosa
except Exception:  # pragma: no cover - optional until installed
    librosa = None  # type: ignore


def extract_features_from_audio(
    audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Compute a small set of robust features for transient non-speech events.

    Returns a 1D feature vector suitable for classical ML models.
    """
    if librosa is None:
        raise RuntimeError("librosa is not available. Please install dependencies.")

    if audio.ndim != 1:
        audio = np.squeeze(audio)

    # Ensure float32
    y = audio.astype(np.float32, copy=False)

    # Basic energy-based features
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)
    rms_mean = float(np.mean(rms))
    rms_std = float(np.std(rms))

    # Spectral centroid/rolloff/flatness capture brightness characteristics
    centroid = librosa.feature.spectral_centroid(y=y, sr=sample_rate)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sample_rate)
    flatness = librosa.feature.spectral_flatness(y=y)

    c_mean, c_std = float(np.mean(centroid)), float(np.std(centroid))
    r_mean, r_std = float(np.mean(rolloff)), float(np.std(rolloff))
    f_mean, f_std = float(np.mean(flatness)), float(np.std(flatness))

    # Zero-crossing rate captures percussive/transient characteristics
    zcr = librosa.feature.zero_crossing_rate(y)
    z_mean, z_std = float(np.mean(zcr)), float(np.std(zcr))

    # Short MFCC summary stabilizes across devices
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=13)
    mfcc_means = np.mean(mfcc, axis=1)
    mfcc_stds = np.std(mfcc, axis=1)

    features = np.concatenate(
        [
            np.array(
                [
                    rms_mean,
                    rms_std,
                    c_mean,
                    c_std,
                    r_mean,
                    r_std,
                    f_mean,
                    f_std,
                    z_mean,
                    z_std,
                ],
                dtype=np.float32,
            ),
            mfcc_means.astype(np.float32),
            mfcc_stds.astype(np.float32),
        ]
    )
    return features



