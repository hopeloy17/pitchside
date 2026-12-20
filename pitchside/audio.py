"""Microphone in (16 kHz) and speaker out (24 kHz), as Gemini Live expects."""

from __future__ import annotations

import asyncio
import threading

MIC_RATE = 16_000
SPEAKER_RATE = 24_000
MIC_BLOCK = 800  # 50 ms of audio per chunk


def _device(value: str):
    """Config gives a device as '' (default), a number, or part of a name."""
    value = (value or "").strip()
    if not value:
        return None
    return int(value) if value.isdigit() else value


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())


class Speaker:
    """Plays 16-bit mono PCM. write() can be called from any thread."""

    def __init__(self, device: str = ""):
        import sounddevice as sd

        self._buf = bytearray()
        self._lock = threading.Lock()
        self._stream = sd.RawOutputStream(
            samplerate=SPEAKER_RATE,
            channels=1,
            dtype="int16",
            device=_device(device),
            callback=self._callback,
        )

    def _callback(self, outdata, frames, time_info, status) -> None:
        need = frames * 2
        with self._lock:
            chunk = bytes(self._buf[:need])
            del self._buf[:need]
        if len(chunk) < need:
            chunk += b"\x00" * (need - len(chunk))
        outdata[:] = chunk

    @property
    def playing(self) -> bool:
        with self._lock:
            return len(self._buf) > 0

    def write(self, pcm: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm)

    def clear(self) -> None:
        """Stop talking right away (used when you interrupt the AI)."""
        with self._lock:
            self._buf.clear()

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class Microphone:
    """Pushes 50 ms chunks of 16-bit mono PCM onto an asyncio queue."""

    def __init__(self, loop: asyncio.AbstractEventLoop, device: str = "", muted=lambda: False):
        import sounddevice as sd

        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)
        self._loop = loop
        self._muted = muted
        self._stream = sd.RawInputStream(
            samplerate=MIC_RATE,
            channels=1,
            dtype="int16",
            blocksize=MIC_BLOCK,
            device=_device(device),
            callback=self._callback,
        )

    def _callback(self, indata, frames, time_info, status) -> None:
        if self._muted():
            return
        self._loop.call_soon_threadsafe(self._push, bytes(indata))

    def _push(self, data: bytes) -> None:
        if self.queue.full():  # if we fall behind, drop the oldest audio
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.queue.put_nowait(data)

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()
