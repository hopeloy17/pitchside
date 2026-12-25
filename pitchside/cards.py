"""Turning screen captures into the images the AI sees."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

BUFFER_WIDTH = 960  # frames kept in memory are shrunk to this width
STRIP_HEIGHT = 0.17  # the top of the screen, where FIFA keeps the scoreboard
STRIP_WIDTH = 1920


def resize_long_side(frame: np.ndarray, long_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = long_side / max(h, w)
    if abs(scale - 1.0) < 1e-3:
        return frame
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def encode_jpeg(frame_bgr: np.ndarray, long_side: int = 768, quality: int = 80) -> bytes:
    img = resize_long_side(frame_bgr, long_side)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode frame as JPEG")
    return buf.tobytes()


def expand_box(box, sx: float, sy: float):
    """Grow a fractional box around its centre, staying on screen."""
    left, top, w, h = box
    cx, cy = left + w / 2, top + h / 2
    nw, nh = min(1.0, w * sx), min(1.0, h * sy)
    nl = min(max(0.0, cx - nw / 2), 1.0 - nw)
    nt = min(max(0.0, cy - nh / 2), 1.0 - nh)
    return [nl, nt, nw, nh]


@dataclass
class BufferedFrame:
    t: float
    frame: np.ndarray  # BGR, at most BUFFER_WIDTH wide
    strip: np.ndarray  # BGR, the top of the screen at (nearly) full size

    def scoreboard(self, box=None) -> np.ndarray:
        """The scoreboard, sharp: around the known score box, or the top-left corner."""
        h, w = self.strip.shape[:2]
        if not box:
            return self.strip[:, : max(1, int(w * 0.45))]
        left, top, bw, bh = expand_box(box, 4.5, 1.8)
        x0, x1 = int(left * w), int((left + bw) * w)
        y0, y1 = int(top / STRIP_HEIGHT * h), int((top + bh) / STRIP_HEIGHT * h)
        crop = self.strip[max(0, y0) : max(y0 + 1, min(y1, h)), max(0, x0) : max(x0 + 1, min(x1, w))]
        return crop if crop.size else self.strip


class FrameBuffer:
    """The last few seconds of frames, shared between the capture thread and the AI sender."""

    def __init__(self, seconds: float = 3.0, keep_every: float = 0.2):
        self.seconds = seconds
        self.keep_every = keep_every
        self._frames: deque[BufferedFrame] = deque()
        self._latest: BufferedFrame | None = None
        self._lock = threading.Lock()

    def add(self, t: float, frame_bgr: np.ndarray) -> BufferedFrame:
        h, w = frame_bgr.shape[:2]
        small = frame_bgr if w <= BUFFER_WIDTH else cv2.resize(
            frame_bgr, (BUFFER_WIDTH, round(h * BUFFER_WIDTH / w)), interpolation=cv2.INTER_AREA
        )
        strip = frame_bgr[: max(1, int(h * STRIP_HEIGHT))]
        strip = strip.copy() if w <= STRIP_WIDTH else resize_long_side(strip, STRIP_WIDTH)
        item = BufferedFrame(t, small, strip)
        with self._lock:
            self._latest = item
            if not self._frames or t - self._frames[-1].t >= self.keep_every:
                self._frames.append(item)
            while self._frames and t - self._frames[0].t > self.seconds:
                self._frames.popleft()
        return item

    def latest(self) -> BufferedFrame | None:
        with self._lock:
            return self._latest

    def at(self, t: float) -> BufferedFrame | None:
        """Frame closest to time t."""
        with self._lock:
            candidates = list(self._frames)
            if self._latest is not None:
                candidates.append(self._latest)
        if not candidates:
            return None
        return min(candidates, key=lambda f: abs(f.t - t))


def _fit_tile(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    """Resize to fit inside tw x th, centred on black."""
    h, w = img.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    tile = np.zeros((th, tw, 3), dtype=np.uint8)
    y, x = (th - nh) // 2, (tw - nw) // 2
    tile[y:y + nh, x:x + nw] = resized
    return tile


def _label(tile: np.ndarray, text: str) -> None:
    """Small caption in the bottom-left corner (the FIFA scoreboard is top-left)."""
    h = tile.shape[0]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(tile, (0, h - th - 12), (tw + 10, h), (0, 0, 0), -1)
    cv2.putText(tile, text, (5, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


CARD_LAYOUT_TEXT = (
    "a 2x2 grid: top-left 1 second ago, top-right half a second ago, "
    "bottom-left now, bottom-right the scoreboard zoomed in"
)


def make_event_card(buffer: FrameBuffer, now: float, width: int = 768, box=None) -> np.ndarray | None:
    """One image showing the last second of play plus a zoomed scoreboard.

    Gemini Live takes at most one image per second, so instead of sending
    three frames we tile them into a single picture.
    """
    latest = buffer.latest()
    if latest is None:
        return None
    tw = width // 2
    th = round(tw * 9 / 16)
    picks = [
        (buffer.at(now - 1.0) or latest, "1s ago"),
        (buffer.at(now - 0.5) or latest, "0.5s ago"),
        (latest, "now"),
    ]
    tiles = []
    for item, text in picks:
        tile = _fit_tile(item.frame, tw, th)
        _label(tile, text)
        tiles.append(tile)
    score = _fit_tile(latest.scoreboard(box), tw, th)
    _label(score, "scoreboard")
    tiles.append(score)
    top = np.hstack(tiles[:2])
    bottom = np.hstack(tiles[2:])
    return np.vstack([top, bottom])
