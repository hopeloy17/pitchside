"""Microphone in (16 kHz) and speaker out (24 kHz), as Gemini Live expects."""

from __future__ import annotations

import asyncio
import math
import threading
from collections import deque

import numpy as np

MIC_RATE = 16_000
SPEAKER_RATE = 24_000
MIC_BLOCK = 480  # 30 ms of audio per chunk (what the speech filter works on)
FRAME_BYTES = MIC_BLOCK * 2


def _device(value: str):
    """Config gives a device as '' (default), a number, or part of a name."""
    value = (value or "").strip()
    if not value:
        return None
    return int(value) if value.isdigit() else value


def list_devices() -> str:
    import sounddevice as sd

    return str(sd.query_devices())


def device_names(kind: str) -> list[str]:
    """Microphones (kind="input") or speakers (kind="output") as
    "Name, Host API" strings, which sounddevice matches exactly.
    Only the default host API is listed, so each device appears once."""
    try:
        import sounddevice as sd

        default_api = sd.query_devices(kind=kind)["hostapi"]
        api_name = sd.query_hostapis(default_api)["name"]
        names = []
        for info in sd.query_devices():
            if info["hostapi"] == default_api and info[f"max_{kind}_channels"] > 0:
                names.append(f"{info['name']}, {api_name}")
        return names
    except Exception:  # no audio system, or sounddevice missing
        return []


def level_from_pcm(pcm: bytes) -> float:
    """Loudness of 16-bit audio on a 0..1 scale that looks right on a meter."""
    samples = np.frombuffer(pcm, dtype=np.int16)
    if samples.size == 0:
        return 0.0
    rms = math.sqrt(float(np.mean(samples.astype(np.float32) ** 2)))
    if rms < 1:
        return 0.0
    db = 20 * math.log10(rms / 32768)  # -90 .. 0
    return max(0.0, min(1.0, (db + 60) / 60))


class SpeechGate:
    """Lets your voice through and turns everything else into silence:
    controller clicks, taps, hum and other short noises. Without it, any
    sound counts as you talking and makes the AI stop mid-sentence.

    Uses WebRTC's speech detector when it's installed, otherwise loudness only.
    """

    # strength: (detector aggressiveness 0-3, speech frames needed out of the
    # last 10 (30 ms each) to open, quietest level that can count as speech, dBFS)
    PRESETS = {"strong": (3, 6, -45.0), "normal": (2, 4, -52.0)}
    WINDOW = 10  # 300 ms
    HANGOVER = 15  # stay open through 450 ms pauses between words

    def __init__(self, strength: str = "strong"):
        self.enabled = strength in self.PRESETS
        aggressiveness, self.need, self.floor_db = self.PRESETS.get(strength, self.PRESETS["normal"])
        self.vad = None
        if self.enabled:
            try:
                import webrtcvad

                self.vad = webrtcvad.Vad(aggressiveness)
            except Exception:
                self.vad = None
        self.recent: deque = deque(maxlen=self.WINDOW)
        self.open = False
        self._quiet = 0
        self._pending = b""

    def _voiced(self, frame: bytes) -> bool:
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        rms = math.sqrt(float(np.mean(samples**2))) if samples.size else 0.0
        if rms < 1 or 20 * math.log10(rms / 32768) < self.floor_db:
            return False
        if self.vad is None:
            return True
        try:
            return bool(self.vad.is_speech(frame, MIC_RATE))
        except Exception:
            return True

    def process(self, pcm: bytes) -> bytes:
        """Returns the audio to send: your speech, or silence of the same length.
        When speech starts, the 300 ms before it is included so first words aren't cut."""
        if not self.enabled:
            return pcm
        self._pending += pcm
        out = bytearray()
        while len(self._pending) >= FRAME_BYTES:
            frame, self._pending = self._pending[:FRAME_BYTES], self._pending[FRAME_BYTES:]
            voiced = self._voiced(frame)
            self.recent.append((frame, voiced))
            if not self.open:
                if sum(1 for _, v in self.recent if v) >= self.need:
                    self.open = True
                    self._quiet = 0
                    out += b"".join(f for f, _ in self.recent)
                else:
                    out += bytes(len(frame))
            else:
                out += frame
                self._quiet = 0 if voiced else self._quiet + 1
                if self._quiet >= self.HANGOVER:
                    self.open = False
                    self.recent.clear()
        return bytes(out)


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

    def __init__(self, loop: asyncio.AbstractEventLoop, device: str = "", muted=lambda: False, gate: SpeechGate | None = None):
        import sounddevice as sd

        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=160)
        self.level = 0.0  # 0..1, for a level meter
        self.gate = gate or SpeechGate("off")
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
        data = bytes(indata)
        self.level = level_from_pcm(data)
        if self._muted():
            return
        data = self.gate.process(data)
        if data:
            self._loop.call_soon_threadsafe(self._push, data)

    @property
    def hearing_speech(self) -> bool:
        return not self.gate.enabled or self.gate.open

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
