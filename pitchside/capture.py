"""Grabbing the screen, plus the background thread that watches it."""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable

import numpy as np

from .cards import FrameBuffer
from .clips import Footage
from .config import CaptureConfig, EventsConfig
from .events import EventDetector, GameEvent


class CaptureError(RuntimeError):
    pass


class ScreenGrabber:
    """Returns the screen as a BGR numpy array.

    Create it in the thread that will use it: mss on Windows is tied to
    the thread that made it.
    """

    def __init__(self, backend: str = "auto", monitor: int = 0):
        self.backend = None
        self._last: np.ndarray | None = None
        errors = []
        order = ["dxcam", "mss"] if backend == "auto" else [backend]
        for name in order:
            try:
                getattr(self, f"_open_{name}")(monitor)
                self.backend = name
                break
            except Exception as exc:  # try the next backend
                errors.append(f"{name}: {exc}")
        if self.backend is None:
            raise CaptureError("couldn't start screen capture (" + "; ".join(errors) + ")")

    def _open_dxcam(self, monitor: int) -> None:
        if sys.platform != "win32":
            raise CaptureError("dxcam only works on Windows")
        import dxcam  # type: ignore

        # output_idx=None makes dxcam pick the primary monitor.
        self._cam = dxcam.create(output_idx=None if monitor == 0 else monitor, output_color="BGR")
        if self._cam is None:
            raise CaptureError(f"no monitor number {monitor}")

    def _open_mss(self, monitor: int) -> None:
        import mss  # type: ignore

        self._sct = mss.mss()
        monitors = self._sct.monitors  # [0] is all screens together
        if monitor + 1 >= len(monitors):
            raise CaptureError(f"no monitor number {monitor}")
        self._mon = monitors[monitor + 1]

    def grab(self) -> np.ndarray | None:
        if self.backend == "dxcam":
            frame = self._cam.grab()
            if frame is not None:  # None means "nothing new on screen"
                self._last = frame
            return self._last
        shot = self._sct.grab(self._mon)
        frame = np.asarray(shot)[:, :, :3]  # BGRA -> BGR
        self._last = np.ascontiguousarray(frame)
        return self._last

    def close(self) -> None:
        try:
            if self.backend == "dxcam":
                self._cam.release()
            elif self.backend == "mss":
                self._sct.close()
        except Exception:
            pass


def looks_black(frame: np.ndarray) -> bool:
    return float(frame[::8, ::8].mean()) < 2.0


class CaptureThread(threading.Thread):
    """Grabs the screen detect_fps times a second, feeds the frame buffer and
    the event detector, and reports events through on_event."""

    def __init__(
        self,
        capture_cfg: CaptureConfig,
        events_cfg: EventsConfig,
        buffer: FrameBuffer,
        on_event: Callable[[GameEvent], None],
        on_error: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr),
        on_metrics: Callable[[EventDetector], None] | None = None,
        footage: Footage | None = None,
        checked: bool = False,
    ):
        super().__init__(name="pitchside-capture", daemon=True)
        self.capture_cfg = capture_cfg
        self.events_cfg = events_cfg
        self.buffer = buffer
        self.on_event = on_event
        self.on_error = on_error
        self.on_metrics = on_metrics
        self.footage = footage
        self.detector = EventDetector(events_cfg, checked=checked)
        self.backend_name: str | None = None
        self.ready = threading.Event()
        self.failed: str | None = None
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            grabber = ScreenGrabber(self.capture_cfg.backend, self.capture_cfg.monitor)
        except CaptureError as exc:
            self.failed = str(exc)
            self.ready.set()
            return
        self.backend_name = grabber.backend
        self.ready.set()
        period = 1.0 / self.capture_cfg.detect_fps
        black_since: float | None = None
        warned_black = False
        try:
            while not self._stop_event.is_set():
                started = time.monotonic()
                try:
                    frame = grabber.grab()
                except Exception as exc:
                    self.on_error(f"[capture] {exc}")
                    time.sleep(1.0)
                    continue
                if frame is not None:
                    now = time.monotonic()
                    if looks_black(frame):
                        black_since = black_since or now
                        if not warned_black and now - black_since > 5:
                            warned_black = True
                            self.on_error(
                                "[capture] the screen capture is coming out black. "
                                "Set FIFA's display mode to Borderless or Windowed."
                            )
                    else:
                        black_since = None
                    kept = self.buffer.add(now, frame)
                    for event in self.detector.update(frame, now):
                        self.on_event(event)
                    if self.footage is not None:
                        # with no scoreboard on screen it's a replay, a cutscene or a menu
                        live = not self.detector.paused and self.detector.score_visible(now) is not False
                        self.footage.add(now, kept.frame, live, sharp=frame)
                    if self.on_metrics:
                        self.on_metrics(self.detector)
                elapsed = time.monotonic() - started
                self._stop_event.wait(max(0.0, period - elapsed))
        finally:
            grabber.close()
