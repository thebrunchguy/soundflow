import queue
import threading
from typing import Generator, Optional

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - optional at import time
    sd = None  # type: ignore


class AudioStream:
    """Lightweight audio stream wrapper yielding mono float32 chunks.

    Designed for short, distinct sound detection (snaps/taps). Uses a
    background callback to push audio blocks into a thread-safe queue.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        block_size: int = 2048,
        channels: int = 1,
        device: Optional[int] = None,
    ) -> None:
        if sd is None:
            raise RuntimeError(
                "sounddevice is not available. Ensure it's installed and a microphone is accessible."
            )

        self.sample_rate = sample_rate
        self.block_size = block_size
        self.channels = channels
        self.device = device

        self._audio_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=32)
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def _callback(self, indata, frames, time, status):  # noqa: ANN001
        if status:  # type: ignore[truthy-bool]
            # Avoid raising, just drop a note via queue if needed
            pass

        # Ensure mono float32 array
        chunk = np.asarray(indata, dtype=np.float32)
        if self.channels > 1:
            chunk = np.mean(chunk, axis=1, keepdims=True)
        chunk = np.squeeze(chunk, axis=-1)

        try:
            self._audio_queue.put_nowait(chunk)
        except queue.Full:
            # Drop if consumer is slower; for short events this is acceptable
            pass

    def start(self) -> None:
        if self._running:
            return
        self._running = True

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.block_size,
            dtype="float32",
            callback=self._callback,
            device=self.device,
        )
        self._stream.start()

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        # Drain queue
        with self._audio_queue.mutex:
            self._audio_queue.queue.clear()  # type: ignore[attr-defined]

    def chunks(self) -> Generator[np.ndarray, None, None]:
        """Generator yielding audio chunks while the stream is running."""
        if not self._running:
            self.start()
        try:
            while self._running:
                try:
                    chunk = self._audio_queue.get(timeout=0.5)
                    yield chunk
                except queue.Empty:
                    continue
        finally:
            self.stop()


def read_continuous_audio(
    sample_rate: int = 16000,
    block_size: int = 2048,
) -> Generator[np.ndarray, None, None]:
    """Convenience generator for continuous audio chunks."""
    stream = AudioStream(sample_rate=sample_rate, block_size=block_size)
    yield from stream.chunks()



