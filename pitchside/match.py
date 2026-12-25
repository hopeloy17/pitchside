"""Everything worth remembering about the match being played: the story from
kick-off, goals, plays worth talking about, habits, and what's already been said.

Both the match analyst and the voice work from this, so neither has to
remember the match on its own. It starts fresh with every new match.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

from .playbook import TOPICS, label
from .scoreboard import ScoreKeeper

STAGE_NAMES = {
    "unknown": "",
    "first_half": "first half",
    "half_time": "half-time",
    "second_half": "second half",
    "full_time": "full time",
    "extra_time": "extra time",
}
SAME_PLAY = 10.0  # seconds: two notes this close together are about the same play


@dataclass
class Play:
    """One moment, with the real time it happened (not when an answer arrived)."""

    t0: float
    t1: float
    what: str
    topic: str = "other"
    who: str = ""
    better: str = ""
    good: bool = False
    matters: int = 1  # 0 to 3
    minute: int | None = None
    checked: bool = False  # watched a second time and confirmed
    why: str = ""
    move: str = "none"
    said: bool = False
    shots: list = field(default_factory=list, repr=False)  # the footage, for the double-check

    def when(self, now: float) -> str:
        return ago(now - self.t1)

    def includes(self, t: float) -> bool:
        """Is something that happened at time t (a goal) part of this play?"""
        return self.t0 - 4.0 <= t <= self.t1 + 8.0


@dataclass
class Goal:
    t: float
    score: str
    by_player: bool | None
    minute: int | None = None
    how: str = ""
    missed: bool = False  # noticed later: it happened some time before t


@dataclass
class StoryLine:
    t0: float
    t1: float
    minutes: str
    text: str


def ago(seconds: float) -> str:
    """Rounded the way people say it."""
    s = max(0.0, seconds)
    if s < 12:
        return "just now"
    if s < 55:
        return f"about {int(round(s / 10.0) * 10)} seconds ago"
    if s < 80:
        return "about a minute ago"
    if s < 105:
        return "about a minute and a half ago"
    return f"about {int(round(s / 60.0))} minutes ago"


def ordinal(n: int) -> str:
    end = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{end}"


class MatchMemory:
    def __init__(self, keeper: ScoreKeeper):
        self.keeper = keeper
        self.focus = ""  # the one thing being worked on, in words
        self.focus_topic = ""
        self.reset()

    def reset(self) -> None:
        """A new match. What's being worked on carries over."""
        self.stage = "unknown"
        self.stage_t = -1e9  # when that stage was noticed
        self.had_half_time = False
        self.story: list[StoryLine] = []
        self.plays: list[Play] = []
        self.goals: list[Goal] = []
        self.said: list[tuple] = []  # (time, minute, what it was about)
        self.areas: list[tuple] = []  # (time, where the ball mostly was, who's on top)
        self.pressing = "unknown"
        self.last_look_t: float | None = None  # up to when play has been studied
        self.result = self.keeper.text()  # kept here, because the keeper moves on to the next match first
        self.side = self.keeper.player_side
        self.saved = False  # for next time, in the notebook
        self.saved_too_soon = False  # it was, but then there was extra time

    # -- taking things in ------------------------------------------------------
    def add_story(self, t0: float, t1: float, text: str) -> None:
        text = " ".join(text.split())[:320]
        if not text:
            return
        a, b = self.keeper.minute_at(t0), self.keeper.minute_at(t1)
        minutes = "" if b is None else (f"{b}'" if a is None or a == b else f"{a}'-{b}'")
        self.story.append(StoryLine(t0, t1, minutes, text))
        self.story.sort(key=lambda line: line.t0)  # a late answer still lands in the right place

    def add_play(self, play: Play) -> bool:
        """False if it's a play that's already noted (clips overlap a little), or a goal:
        those are studied separately."""
        if any(play.includes(g.t) for g in self.goals if not g.missed):
            return False
        for old in self.plays:
            if old.t0 - SAME_PLAY < play.t1 and play.t0 - SAME_PLAY < old.t1 and old.topic == play.topic:
                return False
        if play.minute is None:
            play.minute = self.keeper.minute_at(play.t1)
        self.plays.append(play)
        self.plays.sort(key=lambda p: p.t0)
        return True

    def add_goal(self, goal: Goal) -> None:
        if goal.minute is None:
            goal.minute = self.keeper.minute_at(goal.t)
        self.goals.append(goal)
        if not goal.missed:
            self.plays = [p for p in self.plays if p.said or not p.includes(goal.t)]

    def add_goal_play(self, play: Play) -> None:
        """How a goal came about, once it's been studied. It counts towards habits too."""
        self.plays.append(play)
        self.plays.sort(key=lambda p: p.t0)

    def note_score(self) -> None:
        """The score was read: remember it as this match's result so far."""
        self.result = self.keeper.text()
        if self.keeper.player_side != "unknown":
            self.side = self.keeper.player_side

    def note_area(self, t: float, where: str, on_top: str) -> None:
        self.areas.append((t, where, on_top))

    def note_said(self, what: str, now: float) -> None:
        self.said.append((now, self.keeper.minute_at(now), what))

    def set_stage(self, stage: str) -> bool:
        """True if this is news. Ignores a half-time that can't be right, like at 12 minutes."""
        if stage == self.stage or stage not in STAGE_NAMES:
            return False
        clock = self.keeper.clock
        if stage == "half_time":
            if self.had_half_time or self.stage in ("full_time", "extra_time"):
                return False
            if clock is not None and not 38 * 60 <= clock <= 56 * 60:
                return False
            self.had_half_time = True
        if stage == "full_time" and clock is not None and clock < 80 * 60:
            return False
        self.had_half_time = self.had_half_time or stage == "second_half"
        if stage == "extra_time":
            self.saved_too_soon, self.saved = self.saved, False
        self.stage, self.stage_t = stage, time.monotonic()
        return True

    def follow_clock(self) -> None:
        """Work out the half from the clock while the ball is in play."""
        clock = self.keeper.clock
        if clock is None:
            return
        # a clip from just before the whistle can be studied after it
        after_the_whistle = self.keeper.clock_t > self.stage_t + 1.0
        if self.stage == "half_time":
            if clock >= 45 * 60 and after_the_whistle:
                self.set_stage("second_half")
        elif self.stage == "full_time":
            if clock >= 90 * 60 and after_the_whistle:
                self.set_stage("extra_time")  # it wasn't over after all
        elif self.stage == "unknown" or self.stage == "first_half":
            # past 45:00 can still be stoppage time
            self.set_stage("second_half" if clock > 52 * 60 else "first_half")

    # -- looking things up ---------------------------------------------------------
    def forget(self, play: Play) -> None:
        """It was watched again and didn't hold up."""
        self.plays = [p for p in self.plays if p is not play]

    def unchecked(self, now: float, older_than: float) -> Play | None:
        """The most important play that hasn't been watched a second time yet."""
        rest = [p for p in self.plays if not p.checked and p.shots and p.matters >= 2 and now - p.t1 > older_than]
        return max(rest, key=lambda p: (p.matters, p.t1), default=None)

    def drop_old_footage(self, keep: int = 10) -> None:
        """Footage of plays is held for a second look, but not without end."""
        held = [p for p in self.plays if p.shots]
        for p in sorted(held, key=lambda p: (p.matters, p.t1))[: max(0, len(held) - keep)]:
            p.shots = []

    def earlier(self, topic: str, before: float) -> list[Play]:
        """The same problem earlier in this match, each time counted once. Only plays that
        were checked: "you did that before" has to be true."""
        if topic in ("other", ""):
            return []
        return [p for p in self.plays if p.topic == topic and p.checked and not p.good and p.t1 < before - SAME_PLAY]

    def habits(self) -> list[tuple[str, list[Play]]]:
        """Problems seen at least twice, most frequent first."""
        by_topic: dict[str, list[Play]] = {}
        for p in self.plays:
            if p.checked and not p.good and p.topic != "other":
                by_topic.setdefault(p.topic, []).append(p)
        return sorted(((t, ps) for t, ps in by_topic.items() if len(ps) >= 2), key=lambda item: -len(item[1]))

    def pinned_back(self) -> int:
        """How many of the last four looks had the opponent camped in the player's half."""
        recent = self.areas[-4:]
        return sum(1 for _, where, on_top in recent if where == "own_half" and on_top == "opponent")

    @property
    def player_team(self) -> str:
        side = self.keeper.player_side
        return {"home": self.keeper.home, "away": self.keeper.away}.get(side, "")

    def headline(self) -> str:
        """Like "LUT 1-0 CAR, 33rd minute. The player is LUT (home)."."""
        text = self.keeper.text()
        if not text:
            return "No scoreboard has been seen yet."
        bits = [text]
        if self.stage in ("half_time", "full_time"):
            bits.append(STAGE_NAMES[self.stage])
        else:
            minute = self.keeper.minute_at(time.monotonic())
            if minute is not None:
                bits.append(f"{ordinal(minute)} minute")
        line = ", ".join(bits) + "."
        side = self.keeper.player_side
        if side != "unknown":
            line += f" The player is {self.player_team or 'the ' + side + ' team'} ({side})."
        return line

    def _goal_lines(self) -> list[str]:
        out = []
        for g in self.goals:
            who = {True: "for the player", False: "against the player"}.get(g.by_player, "scored")
            out.append(
                f"- {str(g.minute) + chr(39) if g.minute else 'Goal'} {who}, {g.score}" + (f": {g.how}" if g.how else "")
            )
        return out

    def card(self, now: float | None = None, plays: bool = True) -> str:
        """The match so far, for the voice and the analyst."""
        now = time.monotonic() if now is None else now
        out = [self.headline()]
        if self.goals:
            out += ["Goals:"] + self._goal_lines()
        if self.story:
            out.append("The story so far:")
            out += [f"- {line.minutes + ' ' if line.minutes else ''}{line.text}" for line in self.story[-40:]]
        for topic, seen in self.habits()[:3]:
            times = ", ".join(f"{p.minute}'" for p in seen if p.minute) or "several times"
            out.append(f"Keeps happening: {label(topic)} ({len(seen)} times: {times}).")
        if self.pinned_back() >= 3:
            out.append("The opponent has spent most of the last few minutes in the player's half.")
        if self.pressing in ("high", "low"):
            out.append(f"The opponent is pressing {'high and hard' if self.pressing == 'high' else 'very little'}.")
        if plays:
            for p in [p for p in self.plays if p.checked and not p.said][-3:]:
                better = f" Better: {p.better}" if p.better and not p.good else ""
                out.append(f"Worth bringing up ({p.when(now)}): {p.what}{better}")
        if self.said:
            out.append("Already talked about: " + "; ".join(what for _, _, what in self.said[-6:]) + ".")
        if self.focus:
            out.append(f"Working on: {self.focus.rstrip('.')}.")
        return "\n".join(out)

    def record(self) -> dict | None:
        """A few lines about this match to remember next time. None if there's nothing to say."""
        if len(self.story) < 3 or not self.result:
            return None
        sure = [p for p in self.plays if p.checked and p.topic in TOPICS and p.topic != "other"]
        topics = Counter(p.topic for p in sure if not p.good)
        good = Counter(p.topic for p in sure if p.good)
        return {
            "result": self.result,
            "side": self.side,
            "finished": self.stage == "full_time",
            "problems": dict(topics.most_common(4)),
            "did_well": dict(good.most_common(3)),
        }
