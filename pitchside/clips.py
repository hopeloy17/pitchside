"""The last minute and a bit of the screen, so the match analyst can watch a
real video clip instead of a few stills.

Five small pictures a second are kept in memory as JPEGs, plus a sharper one
every couple of seconds (names, clock and radar are readable in those). When
the analyst wants to look, the small ones are turned into a short MP4.
"""

from __future__ import annotations

import io
import logging
import sys
import threading
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .cards import encode_jpeg

log = logging.getLogger("pitchside")

FPS = 5.0
KEEP_SECONDS = 90.0
VIDEO_WIDTH = 768
STILL_WIDTH = 1280
STILL_EVERY = 2.0
MAX_PICTURES = 20  # when a clip has to be sent as still pictures


@dataclass(frozen=True)
class Shot:
    t: float  # when it was on screen (time.monotonic)
    jpeg: bytes
    live: bool  # False while paused, in menus, or during a replay or cutscene


def encode_mp4(jpegs: list[bytes], fps: float = FPS) -> bytes | None:
    """Pictures to H.264 video. None if video support (PyAV) isn't installed."""
    try:
        import av
    except Exception as exc:  # not installed yet: run install-windows.bat again
        log.warning("no video support (%s), so the analyst gets still pictures", exc)
        return None
    try:
        buf = io.BytesIO()
        with av.open(buf, "w", format="mp4") as out:
            stream = None
            for data in jpegs:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                if stream is None:
                    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
                    stream = out.add_stream("libx264", rate=int(round(fps)))
                    codec = stream.codec_context
                    codec.width, codec.height, codec.pix_fmt = w, h, "yuv420p"
                    # one thread and the lightest preset: FIFA needs the processor more
                    codec.options = {"preset": "ultrafast", "crf": "28", "threads": "1"}
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img[:h, :w]), format="bgr24")
                for packet in stream.encode(frame):
                    out.mux(packet)
            if stream is None:
                return None
            for packet in stream.encode():
                out.mux(packet)
        return buf.getvalue()
    except Exception:
        log.exception("couldn't make a video clip, so the analyst gets still pictures")
        return None


@dataclass
class Clip:
    shots: list[Shot]
    stills: list[Shot] = field(default_factory=list)
    video: bytes | None = None

    @property
    def t0(self) -> float:
        return self.shots[0].t

    @property
    def t1(self) -> float:
        return self.shots[-1].t

    @property
    def length(self) -> float:
        """Seconds of clip. Pauses are cut out, so this can be less than t1 - t0."""
        return len(self.shots) / FPS

    def when(self, second: float) -> float:
        """The real time of a moment in the clip."""
        i = int(round(max(0.0, second) * FPS))
        return self.shots[min(i, len(self.shots) - 1)].t

    def second_of(self, t: float) -> float:
        """Where in the clip a real time falls."""
        i = bisect_left([s.t for s in self.shots], t)
        return min(i, len(self.shots) - 1) / FPS

    def parts(self, use_video: bool = True) -> list:
        """What to send to Gemini: the clip (or, failing that, numbered pictures), then the stills."""
        from google.genai import types

        out = []
        if use_video and self.video:
            out.append(types.Part(text=f"The clip, {self.length:.0f} seconds long, no sound:"))
            out.append(
                types.Part(
                    inline_data=types.Blob(data=self.video, mime_type="video/mp4"),
                    video_metadata=types.VideoMetadata(fps=FPS),
                )
            )
        else:
            step = max(1, len(self.shots) // MAX_PICTURES)
            picked = self.shots[::step][: MAX_PICTURES + 1]
            out.append(types.Part(text=f"The clip as {len(picked)} pictures over {self.length:.0f} seconds:"))
            for s in picked:
                out.append(types.Part(text=f"At {self.second_of(s.t):.1f}s:"))
                out.append(types.Part.from_bytes(data=s.jpeg, mime_type="image/jpeg"))
        for s in self.stills:
            out.append(types.Part(text=f"Sharp still at {self.second_of(s.t):.1f}s in the clip:"))
            out.append(types.Part.from_bytes(data=s.jpeg, mime_type="image/jpeg"))
        return out


class Footage:
    """Filled by the capture thread, read by the analyst."""

    def __init__(self, keep: float = KEEP_SECONDS):
        self.keep = keep
        self._shots: deque[Shot] = deque()
        self._stills: deque[Shot] = deque()
        self._lock = threading.Lock()
        self._next_shot = -1e9
        self._next_still = -1e9

    def add(self, t: float, frame_bgr: np.ndarray, live: bool = True, sharp: np.ndarray | None = None) -> None:
        """frame_bgr can be a shrunk copy; sharp is the full-size frame, for the stills."""
        if t < self._next_shot:
            return
        # keep to the 5-a-second beat even if captures come a little late
        self._next_shot = max(self._next_shot + 1 / FPS, t + 0.5 / FPS)
        shot = Shot(t, encode_jpeg(frame_bgr, min(VIDEO_WIDTH, max(frame_bgr.shape[:2])), 78), live)
        still = None
        if t >= self._next_still:
            self._next_still = t + STILL_EVERY
            full = frame_bgr if sharp is None else sharp
            still = Shot(t, encode_jpeg(full, min(STILL_WIDTH, max(full.shape[:2])), 84), live)
        with self._lock:
            self._shots.append(shot)
            if still is not None:
                self._stills.append(still)
            for q in (self._shots, self._stills):
                while q and t - q[0].t > self.keep:
                    q.popleft()

    def between(self, t0: float, t1: float, live_only: bool = False) -> list[Shot]:
        with self._lock:
            return [s for s in self._shots if t0 <= s.t <= t1 and (s.live or not live_only)]

    def live_seconds(self, t0: float, t1: float) -> float:
        """How much actual play there is between two times."""
        return len(self.between(t0, t1, live_only=True)) / FPS

    def cut(self, t0: float, t1: float, stills: int = 4, live_only: bool = False) -> Clip | None:
        """The footage between two times, without the video made yet (see render)."""
        shots = self.between(t0, t1, live_only)
        if len(shots) < 2 * FPS:
            return None
        with self._lock:
            sharp = [s for s in self._stills if t0 <= s.t <= t1 and (s.live or not live_only)]
        if len(sharp) > stills > 0:
            step = (len(sharp) - 1) / max(1, stills - 1)
            sharp = [sharp[round(i * step)] for i in range(stills)] if stills > 1 else [sharp[-1]]
        return Clip(shots, sharp[:stills] if stills else [])


def _yield_to_the_game() -> None:
    """Let FIFA have the processor first while a clip is being made (Windows)."""
    if sys.platform == "win32":
        try:
            import ctypes

            kernel = ctypes.windll.kernel32
            kernel.SetThreadPriority(ctypes.c_void_p(kernel.GetCurrentThread()), -2)  # THREAD_PRIORITY_LOWEST
        except Exception:
            pass


def render(clip: Clip) -> Clip:
    """Make the clip's video. Takes about a second, so call it from a worker thread."""
    if clip.video is None:
        _yield_to_the_game()
        clip.video = encode_mp4([s.jpeg for s in clip.shots])
    return clip
