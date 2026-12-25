"""Fast, local game-event detection. Runs on your PC many times a second.

It doesn't understand football; it just notices three cheap signals:
- the score box looks different and has settled  -> worth reading the score
- the whole screen jumped                         -> camera cut / replay
- the whole screen froze for a few seconds        -> paused or in a menu

A change in the score box is only a hint. Menus, kick-offs and replays change
it too, so scoreboard.py reads the actual numbers before anyone shouts "goal".
"""

from __future__ import annotations

from collections import deque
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


def score_change(a: np.ndarray, b: np.ndarray) -> float:
    """How different two looks of the score box are, in %. Measured in thirds, taking
    the biggest: one thin digit changing is a small part of the whole box."""
    third = a.shape[1] // 3
    return max(changed_pct(a[:, i * third : (i + 1) * third], b[:, i * third : (i + 1) * third]) for i in range(3))


class EventDetector:
    """update() is called by the capture thread with every frame.

    checked=True (playing with the AI): SCORE_CHANGED means "the score box looks
    different from the last confirmed score, go and read it". It repeats, less and
    less often, until accept_look() says the current look is fine.
    checked=False (testing detection, no AI): every settled change counts once.
    """

    FIRST_WAIT = 3.0  # seconds before asking again about the same change
    LONGEST_WAIT = 40.0

    def __init__(self, cfg: EventsConfig, checked: bool = False):
        self.cfg = cfg
        self.checked = checked
        self.metrics = Metrics()
        self.box: list | None = list(cfg.score_box) if cfg.score_box else None

        self._prev_small: np.ndarray | None = None
        self._prev_roi: np.ndarray | None = None
        self._roi_still_since: float | None = None
        self._baseline: np.ndarray | None = None  # how the box looks with the last known score
        self._prev_baseline: np.ndarray | None = None
        self._looks: deque = deque(maxlen=90)  # recent (time, look) pairs, about 6 seconds
        self._last_match_t = -1e9
        self._ask_again_t = -1e9
        self._ask_wait = self.FIRST_WAIT

        self._frozen_since: float | None = None
        self._last_frozen_t = -1e9
        self._moved = 0.0  # seconds of movement since the pause
        self._last_t = 0.0
        self.paused = False

        self._last_fired: dict[EventKind, float] = {}
        # set from another thread, picked up at the next frame
        self._new_box: list | None = None
        self._accept_t: float | None = None
        self._still_playing = False
        self._hold_until = -1e9

    # -- called from other threads -------------------------------------------
    def set_box(self, box) -> None:
        """Start watching this part of the screen: [left, top, width, height] as fractions."""
        self._new_box = list(box)

    def accept_look(self, t: float) -> None:
        """The score was read on the frame from time t, so that look is the known score."""
        self._accept_t = t

    def hold(self, until: float) -> None:
        """Don't ask about the score until then: a goal was just read, and the scoreboard
        goes away for the celebration."""
        self._hold_until = until

    def still_playing(self) -> None:
        """The screen was read and it's live play, so that wasn't a pause after all."""
        self._still_playing = True

    def score_visible(self, now: float) -> bool | None:
        """Is the scoreboard on screen, showing the known score? None = can't tell yet.
        FIFA hides it during replays and cutscenes, so this also means "live play"."""
        if self.box is None or self._baseline is None:
            return None
        return now - self._last_match_t < 0.7

    def settled(self, now: float) -> bool:
        """The score box has stopped changing, so it's readable if it's there."""
        return self._roi_still_since is not None and now - self._roi_still_since >= 0.4

    # -- helpers -----------------------------------------------------------
    def _fire(self, out: list, kind: EventKind, t: float, detail: str = "") -> None:
        self._last_fired[kind] = t
        out.append(GameEvent(kind, t, detail))

    # -- main entry point --------------------------------------------------
    def update(self, frame_bgr: np.ndarray, t: float) -> list[GameEvent]:
        events: list[GameEvent] = []
        gray = to_gray(frame_bgr)
        small = cv2.resize(gray, SMALL_SIZE, interpolation=cv2.INTER_AREA)

        scene_diff = _mad(small, self._prev_small) if self._prev_small is not None else 0.0
        self._prev_small = small
        self.metrics.scene_diff = scene_diff

        self._update_pause(scene_diff, t, events)
        self._last_t = t

        if scene_diff >= self.cfg.scene_cut_threshold and not self.paused:
            last = self._last_fired.get(EventKind.SCENE_CUT)
            if last is None or t - last >= 2.0:  # camera cuts are frequent
                self._fire(events, EventKind.SCENE_CUT, t, f"screen changed by {scene_diff:.0f}")

        if self._new_box is not None:
            self.box, self._new_box = self._new_box, None
            self._prev_roi = self._roi_still_since = self._baseline = self._prev_baseline = None
            self._looks.clear()
        if self.box is not None:
            roi = cv2.resize(crop_fraction(gray, self.box), ROI_SIZE, interpolation=cv2.INTER_AREA)
            self._update_score(roi, t, events)
        self.metrics.paused = self.paused
        return events

    def _update_pause(self, scene_diff: float, t: float, events: list) -> None:
        if self._still_playing:
            self._still_playing = False
            self._frozen_since = None
            if self.paused:
                self.paused = False
                self._fire(events, EventKind.RESUMED, t, "still playing")
        frozen = scene_diff < self.cfg.pause_threshold
        step = min(0.2, t - self._last_t)
        if frozen:
            self._last_frozen_t = t
            self._moved = max(0.0, self._moved - step)  # one repeated frame doesn't undo the rest
            if self._frozen_since is None:
                self._frozen_since = t
            if not self.paused and t - self._frozen_since >= self.cfg.pause_seconds:
                self.paused = True
                self._moved = 0.0
                self._fire(events, EventKind.PAUSED, t, "screen frozen")
        else:
            self._frozen_since = None
            if self.paused:
                # A little sustained movement, so a menu's animations don't count.
                # Gentle movement counts too if it goes on, and so does the
                # scoreboard being back, so it can't get stuck.
                back = self.score_visible(t) is True
                self._moved += step if back or scene_diff >= self.cfg.pause_threshold * 2 else step / 5
                if self._moved >= 0.3:
                    self.paused = False
                    self._fire(events, EventKind.RESUMED, t, "screen moving again")

    def _update_score(self, roi: np.ndarray, t: float, events: list) -> None:
        roi_motion = changed_pct(roi, self._prev_roi) if self._prev_roi is not None else 100.0
        self._prev_roi = roi
        self.metrics.roi_motion = roi_motion
        self._looks.append((t, roi))

        if roi_motion < self.cfg.score_still_threshold:
            if self._roi_still_since is None:
                self._roi_still_since = t
        else:
            self._roi_still_since = None

        if self._accept_t is not None:
            # the look on the very frame that was read, not whatever is there now
            asked, self._accept_t = self._accept_t, None
            self._baseline = min(self._looks, key=lambda item: abs(item[0] - asked))[1].copy()
            self._ask_wait, self._ask_again_t = self.FIRST_WAIT, -1e9

        # "Settled" = the score box has stopped changing for a moment while the
        # game itself keeps moving (a frozen screen is a pause menu, not a goal).
        settled = (
            self._roi_still_since is not None
            and t - self._roi_still_since >= self.cfg.score_stable_seconds
            and t - self._last_frozen_t >= self.cfg.score_stable_seconds
        )
        same = False
        if self._baseline is not None:
            diff = score_change(roi, self._baseline)
            self.metrics.roi_vs_baseline = diff
            same = diff < self.cfg.score_change_threshold
            if same:
                self._last_match_t = t
        else:
            self.metrics.roi_vs_baseline = 0.0

        if self.checked:
            self._ask_about(same, settled, t, events)
        else:
            self._count_changes(roi, same, settled, t, events)

    def _ask_about(self, same: bool, settled: bool, t: float, events: list) -> None:
        if same:
            self._ask_wait, self._ask_again_t = self.FIRST_WAIT, -1e9
            return
        if not settled or self.paused or t < max(self._ask_again_t, self._hold_until):
            return
        self._ask_again_t = t + self._ask_wait
        self._ask_wait = min(self.LONGEST_WAIT, self._ask_wait * 2)
        self._fire(events, EventKind.SCORE_CHANGED, t, f"{self.metrics.roi_vs_baseline:.0f}% of the score box changed")

    def _count_changes(self, roi: np.ndarray, same: bool, settled: bool, t: float, events: list) -> None:
        if not settled or self.paused or same:
            return
        if self._baseline is None:
            self._baseline = roi.copy()  # first look at the scoreboard
            return
        # If it went back to how it looked before the last change (e.g. an
        # overlay came and went), don't announce anything.
        if self._prev_baseline is not None and score_change(roi, self._prev_baseline) < self.cfg.score_change_threshold:
            self._baseline, self._prev_baseline = roi.copy(), self._baseline
            return
        self._prev_baseline, self._baseline = self._baseline, roi.copy()
        self._fire(events, EventKind.SCORE_CHANGED, t, f"{self.metrics.roi_vs_baseline:.0f}% of the score box changed")
