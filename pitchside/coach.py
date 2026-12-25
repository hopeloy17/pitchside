"""Decides what's worth saying to the player, and when.

The analyst notes plays; the coach picks the one that matters most to this
player, has it double-checked, and waits for a good moment: a replay, a
stoppage, a pause. Advice in the middle of a move is only a distraction. Plays
are kept side by side, so a goal doesn't wipe out a good point about something
else, and anything that's too old by the time there's room for it is dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .match import MatchMemory, Play, ordinal
from .playbook import label, move_text, tip_for

# How old a play may be when it's brought up, in seconds.
OLDEST = {"look_back": 150.0, "praise": 100.0, "goal_review": 110.0, "pinned_back": 90.0, "half_time": 60.0, "full_time": 120.0}


@dataclass
class Remark:
    kind: str  # "look_back", "praise", "goal_review", "pinned_back", "half_time" or "full_time"
    t: float  # when the thing it's about happened
    ready_t: float  # when it became ready to say
    topic: str = "other"
    play: Play | None = None
    talk: dict = field(default_factory=dict)
    by_player: bool | None = None  # for goals


class Coach:
    CHECK_AHEAD = 25.0  # start double-checking this long before there's room to speak
    CHECK_OLDEST = 85.0
    LONGEST_WAIT = 30.0  # for a calm moment; after that it's said anyway
    SAME_TOPIC_GAP = 300.0
    MUTED = -2  # this many more "Not useful" than "Good call" and it stops bringing it up

    def __init__(self, tip_every: float, memory: MatchMemory, weight=lambda topic: 0, double_check: bool = True,
                 controller: str = "xbox"):
        self.tip_every = tip_every
        self.memory = memory
        self.weight = weight
        self.double_check = double_check
        self.controller = controller
        self.reset()

    def reset(self) -> None:
        """A new match."""
        self.waiting: list[Play] = []  # noted, not checked yet
        self.ready: list[Remark] = []  # good to go
        self.last_remark = getattr(self, "last_remark", -1e9)
        self.quiet_until = 0.0
        self.talk_by = 0.0  # a half-time or full-time talk is being prepared, and nothing else goes first
        self.last_on_topic: dict[str, float] = {}
        self.recent_kinds: list[str] = []
        self._pinned_t = -1e9
        self.dropped = 0

    @property
    def volunteers(self) -> bool:
        """False = tips are off: only speak when asked (goals and talks aside)."""
        return self.tip_every > 0

    # -- things to talk about ----------------------------------------------------
    def add(self, play: Play) -> None:
        if play.matters >= 1:
            self.waiting.append(play)

    def goal_scored(self, now: float, t: float) -> None:
        """The voice is celebrating (or commiserating). Leave some room, and don't bring
        the goal itself up again as if it were another play."""
        self.quiet_until = max(self.quiet_until, now + 14.0)
        self.waiting = [p for p in self.waiting if not p.includes(t)]
        self.ready = [r for r in self.ready if r.kind == "goal_review" or r.play is None or not r.play.includes(t)]

    def goal_review(self, play: Play, by_player: bool | None, now: float) -> None:
        self.ready.append(Remark("goal_review", play.t1, now, play.topic, play, by_player=by_player))

    def preparing_talk(self, now: float) -> None:
        self.talk_by = now + 45.0

    def match_talk(self, stage: str, talk: dict | None, now: float) -> None:
        """The talk is ready, or (None) there won't be one."""
        self.talk_by = 0.0
        if talk is not None:
            self.ready.append(Remark(stage, now, now, talk.get("topic", "other"), talk=talk))

    def look_done(self, now: float) -> None:
        """After every look: has the opponent been camped in our half for a while?"""
        if (
            self.volunteers
            and self.memory.pinned_back() >= 3
            and now - self._pinned_t > 480.0
            and self.weight("camped_in") > self.MUTED
        ):
            self._pinned_t = now
            self.ready.append(Remark("pinned_back", now, now, "camped_in"))

    # -- choosing ---------------------------------------------------------------------
    def _value(self, play: Play, now: float) -> float:
        value = float(play.matters) + 0.5 * self.weight(play.topic)
        if play.topic != "other" and play.topic == self.memory.focus_topic:
            value += 1.0
        again = len(self.memory.earlier(play.topic, play.t0))
        if again and not play.good:
            value += 0.6
        if now - self.last_on_topic.get(play.topic, -1e9) < self.SAME_TOPIC_GAP and again < 2:
            value -= 1.5
        if play.good and self.recent_kinds[-2:] == ["look_back", "look_back"]:
            value += 0.8  # not just criticism
        return value - (now - play.t1) / 90.0

    def _wanted(self, play: Play, now: float) -> bool:
        if play.said or self.weight(play.topic) <= self.MUTED:
            return False
        needed = 1 if play.topic != "other" and play.topic == self.memory.focus_topic else 2
        return play.matters >= needed and (play.good or bool(play.better))

    def next_to_check(self, now: float) -> Play | None:
        """The play most worth a second look, once there's nearly room to talk about it."""
        self.waiting = [p for p in self.waiting if now - p.t1 <= self.CHECK_OLDEST and p.matters > 0]
        if not self.volunteers or any(r.kind in ("look_back", "praise") for r in self.ready):
            return None
        if now < self.last_remark + self.tip_every - self.CHECK_AHEAD:
            return None
        wanted = [p for p in self.waiting if self._wanted(p, now)]
        if not wanted:
            return None
        best = max(wanted, key=lambda p: self._value(p, now))
        self.waiting.remove(best)
        return best

    def confirmed(self, play: Play, now: float) -> None:
        self.ready.append(Remark("praise" if play.good else "look_back", play.t1, now, play.topic, play))

    # -- timing ---------------------------------------------------------------------------
    def pick(self, now: float, calm: bool, busy: bool, paused: bool = False) -> Remark | None:
        """What to say right now, or None. Call it often; then call said()."""
        fresh = [r for r in self.ready if now - r.t <= OLDEST[r.kind]]
        self.dropped += len(self.ready) - len(fresh)
        self.ready = fresh
        if busy or not fresh or now < self.quiet_until:
            return None
        for kind in ("full_time", "half_time"):
            talks = [r for r in fresh if r.kind == kind]
            if talks:
                return talks[-1]
        if now < self.talk_by:
            return None
        room = now >= self.last_remark + (min(20.0, self.tip_every) if paused else self.tip_every)
        choices = []
        for r in fresh:
            if not (calm or paused or now - r.ready_t >= self.LONGEST_WAIT):
                continue
            if r.kind == "goal_review":
                if now >= self.last_remark + 12.0:
                    choices.append((3.0, r))
            elif room:
                choices.append((2.5 if r.kind == "pinned_back" else self._value(r.play, now), r))
        return max(choices, key=lambda c: c[0])[1] if choices else None

    def said(self, remark: Remark, now: float) -> None:
        self.ready = [r for r in self.ready if r is not remark]
        self.last_remark = now
        self.last_on_topic[remark.topic] = now
        self.recent_kinds = (self.recent_kinds + [remark.kind])[-6:]
        if remark.play is not None:
            remark.play.said = True
        self.memory.note_said(self._short(remark), now)

    def _short(self, r: Remark) -> str:
        if r.kind in ("half_time", "full_time"):
            return f"the {r.kind.replace('_', '-')} talk"
        if r.kind == "pinned_back":
            return "being pinned back"
        what = (r.play.what if r.play else label(r.topic)).rstrip(".")
        return what if len(what) <= 90 else what[:87].rsplit(" ", 1)[0] + "..."

    # -- in words, for the voice ----------------------------------------------------------------
    def brief(self, r: Remark, now: float) -> str:
        """The facts for the voice to talk from. When it happened is worked out now, as it's said."""
        if r.kind == "pinned_back":
            return (
                "[LOOK BACK] For most of the last few minutes the ball has been in the player's own half with the "
                f"opponent on top. What helps: {tip_for('camped_in', self.controller)}"
            )
        if r.kind in ("half_time", "full_time"):
            t = r.talk
            bits = [f"[{r.kind.replace('_', '-').upper()}] {self.memory.headline()}"]
            if t.get("went_well"):
                bits.append(f"Went well: {t['went_well']}")
            if t.get("problem"):
                bits.append(f"The one thing to fix: {t['problem']}")
            if t.get("do_this"):
                bits.append(f"{'Second half' if r.kind == 'half_time' else 'Next match'}: {t['do_this']}")
            if t.get("move") not in (None, "", "none"):
                bits.append(f"Buttons: {move_text(t['move'], self.controller)}.")
            if t.get("compared"):
                bits.append(f"Compared with earlier matches: {t['compared']}")
            return "\n".join(bits)

        p = r.play
        when = p.when(now)
        if p.minute:
            when += f", in the {ordinal(p.minute)} minute"
        tag = {"goal_review": "GOAL REVIEW", "praise": "WELL PLAYED"}.get(r.kind, "LOOK BACK")
        bits = [f"[{tag}] {when[0].upper() + when[1:]}: {p.what}"]
        if p.better:
            bits.append(("What nearly spoiled it, or would have made it safer: " if r.by_player else "Better: ") + p.better)
        if p.why:
            bits.append(f"Why: {p.why}")
        if p.move != "none" and (p.better or r.kind == "praise"):
            bits.append(f"Buttons: {move_text(p.move, self.controller)}.")
        again = [e for e in self.memory.earlier(p.topic, p.t0) if e is not p]
        if again and not p.good:
            times = ", ".join(f"{ordinal(e.minute)} minute" for e in again[-3:] if e.minute)
            bits.append(f"Same thing earlier: {label(p.topic)}" + (f" ({times})." if times else "."))
        if p.good and p.topic != "other" and p.topic == self.memory.focus_topic:
            focus = (self.memory.focus or label(p.topic, good=True)).rstrip(".")
            bits.append(f"This is what they've been working on: {focus}.")
        return "\n".join(bits)
