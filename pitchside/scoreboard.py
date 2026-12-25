"""Reading the actual score, so nobody celebrates a goal that never happened.

The detector in events.py only notices that the score box looks different. Here
the quick model reads the numbers from the screen, and ScoreKeeper compares them
with the last known score: only a number that went up is a goal. Along the way
it finds the scoreboard by itself, learns which team is the player's, follows
the match clock, and spots a new match, half-time and full-time.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter, deque
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

from .cards import STRIP_HEIGHT, FrameBuffer, encode_jpeg

log = logging.getLogger("pitchside")

SCREENS = [
    "live_match",
    "replay_or_cutscene",
    "goal_celebration",
    "pause_menu",
    "half_time",
    "full_time",
    "other_menu",
    "not_fifa",
]

READ_SYSTEM = """\
You read the scoreboard of the football video game FIFA 19 from a screenshot. Report only what is
printed on the screen right now, and never guess a digit or a name.

During play the scoreboard is a small bar in the top left corner: the match clock, two short team
names and the score between them. The team on the left is the home team. After a goal the new score
can also be on a banner at the bottom. Replays, cutscenes and menus usually show no scoreboard; then
scoreboard_visible is false. A list of results, a league table or a menu of matches is not the
scoreboard.

screen: what the whole picture is. half_time and full_time are the match menus at the interval and
at the end; pause_menu is the menu when the match is paused in the middle of play."""

READ_SCHEMA = {
    "type": "object",
    "properties": {
        "screen": {"type": "string", "enum": SCREENS},
        "scoreboard_visible": {"type": "boolean"},
        "home_team": {"type": "string", "description": "As printed, or ''."},
        "away_team": {"type": "string", "description": "As printed, or ''."},
        "home_score": {"type": "integer"},
        "away_score": {"type": "integer"},
        "clock": {"type": "string", "description": "The match clock as printed, like 15:24, or ''."},
        "player_side": {
            "type": "string",
            "enum": ["home", "away", "unknown"],
            "description": "Which of the two teams is the player's, only if what they say about themselves tells you.",
        },
    },
    "required": ["screen", "scoreboard_visible"],
}
BOX_FIELD = {
    "score_box": {
        "type": "array",
        "items": {"type": "integer"},
        "description": (
            "In the FIRST picture: a tight box around the two score numbers and the gap between them, "
            "without the clock or the team names, as [ymin, xmin, ymax, xmax] from 0 to 1000. Empty if not visible."
        ),
    }
}


def pitch_share(frame_bgr: np.ndarray) -> float:
    """How much of the picture is grass, 0 to 1. A free check for "a match is on", so
    sitting in the menus doesn't cost requests."""
    small = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA)
    hue, sat, val = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    return float(((hue >= 28) & (hue <= 90) & (sat >= 45) & (val >= 35)).mean())


def _overlap(a: list, b: list) -> float:
    """How much two boxes have in common, 0 to 1."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def parse_clock(text) -> int | None:
    """Seconds of match time from "15:24" (or "45:00 +2")."""
    m = re.search(r"\b(\d{1,3}):(\d{2})\b", str(text or ""))
    if not m or int(m.group(2)) > 59 or int(m.group(1)) > 130:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


@dataclass
class Reading:
    t: float  # when that picture was on screen
    screen: str = "other_menu"
    visible: bool = False
    home: str = ""
    away: str = ""
    score: tuple | None = None
    clock: int | None = None
    player_side: str = "unknown"
    box: list | None = None  # where the score numbers are, as fractions of the screen


def _box_from(raw) -> list | None:
    if not isinstance(raw, list) or len(raw) != 4 or not all(isinstance(v, (int, float)) for v in raw):
        return None
    ymin, xmin, ymax, xmax = (float(v) / 1000.0 for v in raw)
    left, top = xmin, ymin * STRIP_HEIGHT
    width, height = xmax - xmin, (ymax - ymin) * STRIP_HEIGHT
    if not (0.006 <= width <= 0.14 and 0.008 <= height <= 0.09):
        return None
    # a little air around the numbers, so a slightly tight box still sees all of them
    left, width = left - width * 0.05, width * 1.10
    top, height = top - height * 0.08, height * 1.16
    left, top = max(0.0, left), max(0.0, top)
    return [round(v, 4) for v in (left, top, min(width, 1 - left), min(height, 1 - top))]


def parse_reading(data: dict, t: float) -> Reading:
    screen = str(data.get("screen") or "other_menu")
    r = Reading(t, screen if screen in SCREENS else "other_menu")
    home, away = data.get("home_score"), data.get("away_score")
    numbers = all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 30 for v in (home, away))
    r.visible = bool(data.get("scoreboard_visible")) and numbers
    if r.visible:
        r.score = (home, away)
        r.home, r.away = (" ".join(str(data.get(k) or "").split())[:30] for k in ("home_team", "away_team"))
        r.clock = parse_clock(data.get("clock"))
        r.box = _box_from(data.get("score_box"))
    side = str(data.get("player_side") or "unknown")
    r.player_side = side if side in ("home", "away") else "unknown"
    return r


@dataclass
class Change:
    kind: str  # "first", "goal", "new_match" or "corrected"
    score: tuple
    side: str = ""  # who scored: "home" or "away"
    goals: int = 1


def _same_team(a: str, b: str) -> bool:
    """LUT, Luton and Luton Town are the same team."""
    a, b = (re.sub(r"[^a-z]", "", s.lower()) for s in (a, b))
    return not a or not b or a[:3] == b[:3] or a in b or b in a


class ScoreKeeper:
    """What's known about the score and the clock. Pure logic, no requests."""

    def __init__(self, live_between=None):
        # live_between(t0, t1): seconds of actual play between two times, because the
        # match clock stands still in pauses and replays
        self.live_between = live_between
        self.clear()

    def clear(self) -> None:
        self.home = self.away = ""
        self.score: tuple | None = None
        self.clock: int | None = None
        self.clock_t = 0.0
        self.unsure = False  # the last reading was surprising: read again before believing it
        self.went_back = False  # a clip showed an earlier clock: probably another match
        self._maybe = None
        self._sides: Counter = Counter()
        self._speeds: deque = deque(maxlen=7)

    # -- whose team -------------------------------------------------------------
    def vote_side(self, side: str, weight: int = 1) -> None:
        if side in ("home", "away"):
            self._sides[side] += weight

    @property
    def player_side(self) -> str:
        """ "home", "away" or "unknown"."""
        ranked = self._sides.most_common(2)
        if not ranked or ranked[0][1] < 2 or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
            return "unknown"
        return ranked[0][0]

    # -- the clock -----------------------------------------------------------------
    def note_clock(self, clock: int | None, t: float) -> None:
        if clock is None:
            return
        if self.clock is not None and clock + 240 < self.clock:
            self.went_back = True
            return
        if self.clock is not None and 4.0 <= t - self.clock_t <= 90.0:
            running = self._running(self.clock_t, t)
            speed = (clock - self.clock) / running if running >= 4.0 else 0.0
            if 2.0 <= speed <= 12.5:  # 4 to 20 minute halves
                self._speeds.append(speed)
        self.clock, self.clock_t = clock, t

    def _running(self, a: float, b: float) -> float:
        """Seconds the match clock was running between two times."""
        return b - a if self.live_between is None else min(b - a, self.live_between(a, b))

    @property
    def speed(self) -> float:
        """How many times faster than real time the match clock runs."""
        return median(self._speeds) if self._speeds else 6.5

    def clock_at(self, t: float) -> int | None:
        """Match time in seconds at a real time near the last reading."""
        if self.clock is None or abs(t - self.clock_t) > 100.0:
            return None
        if t >= self.clock_t:
            return round(self.clock + self._running(self.clock_t, t) * self.speed)
        return max(0, round(self.clock - self._running(t, self.clock_t) * self.speed))

    def minute_at(self, t: float) -> int | None:
        """The minute as commentators say it: 0:40 is in the 1st minute."""
        c = self.clock_at(t)
        return None if c is None else c // 60 + 1

    # -- the score -------------------------------------------------------------------
    def _twice(self, key) -> bool:
        """Believe a surprising reading only when the next one says the same."""
        if self._maybe == key:
            self._maybe = None
            return True
        self._maybe = key
        self.unsure = True
        return False

    def read(self, r: Reading, hinted: bool = False) -> list[Change]:
        """Compare a reading with what's known. hinted = the score box had just changed,
        which is a second, independent sign that something really happened."""
        self.unsure = False
        if not r.visible or r.score is None:
            return []
        self.vote_side(r.player_side, 2)
        if self.score is None:
            self._maybe = None
            self.home, self.away, self.score = r.home, r.away, r.score
            self.note_clock(r.clock, r.t)
            return [Change("first", r.score)]

        renamed = bool(
            r.home and r.away and self.home and self.away
            and not _same_team(r.home, self.home) and not _same_team(r.away, self.away)
        )
        known_clock = self.clock if self.clock is not None else 0
        went_back = r.clock is not None and self.clock is not None and r.clock + 240 < known_clock
        restarted = r.score == (0, 0) and went_back
        if renamed or restarted or (r.score == (0, 0) and self.score != (0, 0)):
            sure = restarted and (self.score != (0, 0) or r.clock < 180)
            if not sure and not self._twice(("new", r.score)):
                return []
            sides = self._sides if not renamed else Counter()
            self.clear()
            self._sides = sides if self._still_theirs(r) else Counter()
            self.vote_side(r.player_side, 2)
            self.home, self.away, self.score = r.home, r.away, r.score
            self.note_clock(r.clock, r.t)
            return [Change("new_match", r.score)]

        self.home, self.away = self.home or r.home, self.away or r.away
        up = (r.score[0] - self.score[0], r.score[1] - self.score[1])
        if up == (0, 0):
            self._maybe = None
            self.note_clock(r.clock, r.t)
            return []
        one_more = up in ((1, 0), (0, 1))
        if not (one_more and hinted) and not self._twice(r.score):
            return []
        self._maybe = None
        self.score = r.score
        self.note_clock(r.clock, r.t)
        if min(up) == 0 and max(up) > 0:
            side = "home" if up[0] else "away"
            return [Change("goal", r.score, side, max(up))]
        return [Change("corrected", r.score)]

    @staticmethod
    def _still_theirs(r: Reading) -> bool:
        # in the next match the player may be at the other end of the scoreboard,
        # so only keep the side if this reading confirms it
        return r.player_side in ("home", "away")

    def text(self) -> str:
        """Like "LUT 1-0 CAR", or '' before the first reading."""
        if self.score is None:
            return ""
        return f"{self.home or 'Home'} {self.score[0]}-{self.score[1]} {self.away or 'Away'}"


class ScoreWatch:
    """Reads the screen when something hints that the score or the stage changed.

    on_change(change, t, reading)  a goal, a new match, or the first score seen. t is
                                   when the scoreboard changed, or None if nobody saw it change
    on_unread(t)                   the box changed but nothing could read it (offline)
    on_screen(reading)             every reading, for half-time and so on
    on_box(box)                    found where the score is
    """

    RETRY = (5.0, 45.0)  # seconds between tries while there's a pitch on screen but no scoreboard yet
    HEARTBEAT = 60.0  # ... and when there's no pitch to see, just in case
    PITCH = 0.25  # this much grass means a match could be on

    def __init__(self, cfg, buffer: FrameBuffer, brains, keeper: ScoreKeeper, detector, about, is_paused,
                 on_change, on_unread, on_screen, on_box):
        self.cfg = cfg
        self.buffer = buffer
        self.brains = brains
        self.keeper = keeper
        self._detector = detector  # a function: the detector belongs to the capture thread
        self._about = about
        self.is_paused = is_paused
        self.on_change = on_change
        self.on_unread = on_unread
        self.on_screen = on_screen
        self.on_box = on_box

        self.box = list(cfg.events.score_box) or None
        self.need_box = self.box is None or cfg.events.find_score_box
        self._trust_box = self.box is not None  # it worked before, so small differences don't matter
        self._no_box = 0  # readings that saw the scoreboard but couldn't say where
        self._box_set_t: float | None = None
        self._seen = [0, 0]  # checks since the box was set: scoreboard there, scoreboard not there
        self._refinds = 0
        self._false_hints = 0

        self.last_screen = ""  # what the last reading said
        self.match_over = False  # set at full-time: the next match can start with the very same score
        self.reads = 0
        self._busy = False
        self._last_try = -1e9
        self._wait = 0.0
        self._pitch_since: float | None = None

    async def read(self, want_box: bool = False, urgent: bool = False, fallback: bool = False) -> Reading | None:
        """What the screen says right now. None if no model could look. fallback: use up a
        smart model's request if the quick one can't answer."""
        from google.genai import types

        shot = self.buffer.latest()
        if shot is None:
            return None
        parts = [
            types.Part(text="The top of the screen, at full size:"),
            types.Part.from_bytes(data=encode_jpeg(shot.strip, max(shot.strip.shape[:2]), 88), mime_type="image/jpeg"),
            types.Part(text="The whole screen:"),
            types.Part.from_bytes(data=encode_jpeg(shot.frame, max(shot.frame.shape[:2]), 80), mime_type="image/jpeg"),
        ]
        about = self._about()
        if about:
            parts.append(types.Part(text="What the player says about themselves: " + about[:600]))
        schema = READ_SCHEMA
        if want_box:
            schema = {**READ_SCHEMA, "properties": {**READ_SCHEMA["properties"], **BOX_FIELD}}
        answer = await self.brains.ask(
            "reading the score", parts, READ_SYSTEM, schema,
            tier="quick", timeout=8.0, thinking="minimal", fallback=fallback, urgent=urgent,
        )
        if answer is None:
            return None
        self.reads += 1
        reading = parse_reading(answer.data, shot.t)
        self.last_screen = reading.screen
        log.info(
            "screen: %s, %s", reading.screen,
            f"{reading.home} {reading.score[0]}-{reading.score[1]} {reading.away} at {answer.data.get('clock')}"
            if reading.visible else "no scoreboard",
        )
        return reading

    def _use(self, reading: Reading, hinted: bool, t: float | None = None) -> None:
        """Take in a reading: tell the detector what the known score looks like, report changes."""
        detector = self._detector()
        found = False
        if reading.visible:
            if self.need_box and reading.box:
                self._set_box(reading.box, reading.t)
                found = True
            elif self.box and detector is not None:
                detector.accept_look(reading.t)
        changes = self.keeper.read(reading, hinted)
        for change in changes:
            log.info("score: %s %s", change.kind, self.keeper.text())
            if change.kind == "new_match":
                self._refinds, self.match_over = 0, False
                if self.cfg.events.find_score_box and not found:
                    self.need_box, self._last_try, self._wait = True, time.monotonic(), 3.0
            elif change.kind == "goal" and detector is not None:
                detector.hold(time.monotonic() + 15.0)  # the scoreboard goes away for the celebration
            self.on_change(change, t, reading)
        if changes:
            self._false_hints = 0
        self.on_screen(reading)

    # -- when the detector says something changed -----------------------------------
    async def hint(self, t: float) -> None:
        """The score box looks different. Find out whether it's a goal."""
        if self._busy or (self._between_matches() and not self._pitch_on_screen()):
            return  # in the menus there's nothing to read; run() notices when a match starts
        # straight out of play it could well be a goal; during a cutscene it hardly ever is
        from_play = self.last_screen in ("live_match", "")
        self._busy = True
        try:
            for attempt in range(3):
                reading = await self.read(urgent=True, fallback=from_play)
                if reading is None:
                    if from_play:
                        self.on_unread(t)
                    return
                self._use(reading, True, t)
                if not self.keeper.unsure:
                    if reading.visible:
                        self._false_hints += 1
                    break
                await asyncio.sleep(0.8)
            if self._false_hints >= 4 and self._refinds < 4:
                # it keeps "changing" with the score the same: the box must be off the numbers
                self._refind("it keeps changing without a goal")
        finally:
            self._busy = False

    async def look_at_screen(self) -> Reading | None:
        """One reading outside the usual: is it half-time, full-time, a missed goal?"""
        if self._busy:
            return None
        self._busy = True
        try:
            reading = await self.read(fallback=True)
            if reading is not None:
                self._use(reading, False)
            return reading
        finally:
            self._busy = False

    def disagrees(self, score: tuple | None) -> bool:
        """The analyst's look saw this score. True if the screen should be read to be sure."""
        if self.keeper.went_back:
            self.keeper.went_back = False
            return True
        return score is not None and self.keeper.score is not None and score != self.keeper.score

    # -- finding the scoreboard --------------------------------------------------------
    def _set_box(self, box: list, seen_t: float) -> None:
        self.need_box, self._no_box = False, 0
        detector = self._detector()
        if self._trust_box and self.box and _overlap(box, self.box) >= 0.45:
            if detector is not None:  # still where it was
                detector.accept_look(seen_t)
            return
        log.info("found the scoreboard at %s", box)
        self.box, self._trust_box = box, True
        self._box_set_t, self._seen, self._false_hints = time.monotonic(), [0, 0], 0
        if detector is not None:
            detector.set_box(box)
            detector.accept_look(time.monotonic())
        self.on_box(box)

    def _refind(self, why: str) -> None:
        log.info("looking for the scoreboard again: %s", why)
        self._refinds += 1
        self.need_box, self._trust_box = True, False
        self._last_try, self._wait = -1e9, 0.0

    def _pitch_on_screen(self) -> bool:
        shot = self.buffer.latest()
        return shot is not None and pitch_share(shot.frame) >= self.PITCH

    def _between_matches(self) -> bool:
        return self.match_over or self.last_screen in ("other_menu", "not_fifa")

    def _due(self, now: float) -> bool:
        """Is it time for another try? Soon after a pitch appears, then less and less
        often, and hardly ever in the menus."""
        if not self._pitch_on_screen():
            self._pitch_since, self._wait = None, 0.0
        elif self._pitch_since is None:
            self._pitch_since = now
        since = now - self._last_try
        if self._pitch_since is not None and now - self._pitch_since >= 1.5:
            return since >= self._wait
        return since >= self.HEARTBEAT

    def _visible(self, now: float) -> bool | None:
        detector = self._detector()
        return detector.score_visible(now) if detector is not None else None

    async def run(self) -> None:
        """Until the score is known, look for it now and then; afterwards, check the box is right."""
        while True:
            await asyncio.sleep(0.5)
            now = time.monotonic()
            if self.is_paused() or self.buffer.latest() is None:
                continue
            if not (self.need_box or self.keeper.score is None or self._between_matches()):
                self._check_box(now)
            elif self._due(now) and not self._busy:
                await self._try_to_find()

    async def _try_to_find(self) -> None:
        self._busy = True
        try:
            reading = await self.read(want_box=self.need_box)
            self._last_try = time.monotonic()
            self._wait = min(self.RETRY[1], max(self.RETRY[0], self._wait * 1.5))
            if reading is None:
                return
            if self.need_box and reading.visible and not reading.box:
                self._no_box += 1
                if self._no_box >= 2 and self.box:
                    self.need_box = False  # the place it was last time will have to do
            self._use(reading, False)
            if self.keeper.unsure:
                self._wait = 1.0  # something surprising: read it again before believing it
        finally:
            self._busy = False

    def _check_box(self, now: float) -> None:
        """Shortly after finding the scoreboard, see that the box really holds still on the score."""
        if self._box_set_t is None:
            return
        self._seen[0 if self._visible(now) else 1] += 1
        if now - self._box_set_t < 12.0:
            return
        self._box_set_t = None
        there, gone = self._seen
        if there < gone and self._refinds < 4:
            self._refind(f"the score was only steady in {there} of {there + gone} checks")
