"""Fast, local game-event detection. Runs on your PC many times a second.

It doesn't understand football; it just notices three cheap signals:
- the score box changed and settled on a new look  -> probably a goal
- the whole screen jumped                           -> camera cut / replay
- the whole screen froze for a few seconds          -> paused or in a menu
The AI is then told about the event, so it can react quickly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from .config import EventsConfig

SMALL_SIZE = (160, 90)  # whole-screen thumbnail used for cut/pause checks
ROI_SIZE = (96, 32)  # score box is resized to this before comparing


class EventKind(str, Enum):
    SCORE_CHANGED = "score_changed"
    SCENE_CUT = "scene_cut"
    PAUSED = "paused"
    RESUMED = "resumed"


@dataclass
class GameEvent:
    kind: EventKind
    t: float
    detail: str = ""


@dataclass
class Metrics:
    """Numbers from the last update, printed by --watch-only --debug."""

    scene_diff: float = 0.0  # whole screen, average change 0-255
    roi_motion: float = 0.0  # score box, % of pixels changed since last check
    roi_vs_baseline: float = 0.0  # score box, % of pixels different from the last known score
    paused: bool = False


def to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr.ndim == 2:
        return frame_bgr
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def crop_fraction(frame: np.ndarray, box) -> np.ndarray:
    """Crop [left, top, width, height] given as fractions of the frame."""
    h, w = frame.shape[:2]
    left, top, bw, bh = box
    x0 = int(round(left * w))
    y0 = int(round(top * h))
    x1 = max(x0 + 1, int(round((left + bw) * w)))
    y1 = max(y0 + 1, int(round((top + bh) * h)))
    return frame[y0:min(y1, h), x0:min(x1, w)]


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two uint8 images, 0-255."""
    return float(cv2.absdiff(a, b).mean())


def changed_pct(a: np.ndarray, b: np.ndarray, pixel_threshold: int = 48) -> float:
    """Percent of pixels that clearly changed. Better than an average for small
    things like one digit of the score changing."""
    return float((cv2.absdiff(a, b) > pixel_threshold).mean() * 100.0)


class EventDetector:
    def __init__(self, cfg: EventsConfig):
        self.cfg = cfg
        self.metrics = Metrics()

        self._prev_small: np.ndarray | None = None
        self._prev_roi: np.ndarray | None = None
        self._roi_still_since: float | None = None
        self._baseline: np.ndarray | None = None
        self._prev_baseline: np.ndarray | None = None

        self._frozen_since: float | None = None
        self._last_frozen_t = -1e9
        self._moving_since: float | None = None
        self.paused = False

        self._last_fired: dict[EventKind, float] = {}

    # -- helpers -----------------------------------------------------------
    def _cooled(self, kind: EventKind, t: float) -> bool:
        last = self._last_fired.get(kind)
        return last is None or (t - last) >= self.cfg.cooldown_seconds

    def _fire(self, out: list, kind: EventKind, t: float, detail: str = "", cooldown: bool = True) -> None:
        if cooldown and not self._cooled(kind, t):
            return
        self._last_fired[kind] = t
        out.append(GameEvent(kind, t, detail))

    # -- main entry point --------------------------------------------------
    def update(self, frame_bgr: np.ndarray, t: float) -> list[GameEvent]:
        events: list[GameEvent] = []
        gray = to_gray(frame_bgr)
        small = cv2.resize(gray, SMALL_SIZE, interpolation=cv2.INTER_AREA)
        roi = cv2.resize(crop_fraction(gray, self.cfg.score_box), ROI_SIZE, interpolation=cv2.INTER_AREA)

        scene_diff = _mad(small, self._prev_small) if self._prev_small is not None else 0.0
        self._prev_small = small
        self.metrics.scene_diff = scene_diff

        self._update_pause(scene_diff, t, events)

        if scene_diff >= self.cfg.scene_cut_threshold and not self.paused:
            # Camera cuts are frequent, so keep a short cooldown of their own.
            last = self._last_fired.get(EventKind.SCENE_CUT)
            if last is None or t - last >= 2.0:
                self._last_fired[EventKind.SCENE_CUT] = t
                events.append(GameEvent(EventKind.SCENE_CUT, t, f"screen changed by {scene_diff:.0f}"))

        self._update_score(roi, t, events)
        self.metrics.paused = self.paused
        return events

    def _update_pause(self, scene_diff: float, t: float, events: list) -> None:
        frozen = scene_diff < self.cfg.pause_threshold
        if frozen:
            self._last_frozen_t = t
            self._moving_since = None
            if self._frozen_since is None:
                self._frozen_since = t
            if not self.paused and t - self._frozen_since >= self.cfg.pause_seconds:
                self.paused = True
                self._fire(events, EventKind.PAUSED, t, "screen frozen", cooldown=False)
        else:
            self._frozen_since = None
            if self.paused:
                # Need a little sustained movement so menu animations don't count.
                if scene_diff >= self.cfg.pause_threshold * 2:
                    if self._moving_since is None:
                        self._moving_since = t
                    if t - self._moving_since >= 0.3:
                        self.paused = False
                        self._moving_since = None
                        self._fire(events, EventKind.RESUMED, t, "screen moving again", cooldown=False)
                else:
                    self._moving_since = None

    def _update_score(self, roi: np.ndarray, t: float, events: list) -> None:
        roi_motion = changed_pct(roi, self._prev_roi) if self._prev_roi is not None else 100.0
        self._prev_roi = roi
        self.metrics.roi_motion = roi_motion

        if roi_motion < self.cfg.score_still_threshold:
            if self._roi_still_since is None:
                self._roi_still_since = t
        else:
            self._roi_still_since = None

        # "Settled" = the score box has stopped changing for a moment while the
        # game itself keeps moving (a frozen screen is a pause menu, not a goal).
        settled = (
            self._roi_still_since is not None
            and t - self._roi_still_since >= self.cfg.score_stable_seconds
            and t - self._last_frozen_t >= self.cfg.score_stable_seconds
        )

        if self._baseline is None:
            self.metrics.roi_vs_baseline = 0.0
            if settled and not self.paused:
                self._baseline = roi.copy()  # first look at the scoreboard
            return

        diff = changed_pct(roi, self._baseline)
        self.metrics.roi_vs_baseline = diff
        if not settled or self.paused or diff < self.cfg.score_change_threshold:
            return

        # The box settled on a new look. If it went back to how it looked
        # before the last change (e.g. a static overlay came and went), don't
        # announce anything.
        if self._prev_baseline is not None and changed_pct(roi, self._prev_baseline) < self.cfg.score_change_threshold:
            self._baseline, self._prev_baseline = roi.copy(), self._baseline
            return

        self._prev_baseline = self._baseline
        self._baseline = roi.copy()
        self._fire(events, EventKind.SCORE_CHANGED, t, f"{diff:.0f}% of the score box changed")
