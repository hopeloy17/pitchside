"""The match analyst: watches video clips of the match and works out what
actually happened, before anything is said about it.

- look():   the quick model watches the latest stretch of play and takes notes.
- check():  a smart model watches one play again, in more detail, and tries to
            prove the note wrong. Only notes that survive are used as advice.
- goal():   how a goal came about.
- talk():   the substance of a half-time or full-time talk.

Every note carries the real time of the play, worked out from the clip, so an
answer that comes back late can't pass off an old play as a new one.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from .brains import Brains, NoVideo
from .cards import FrameBuffer, encode_jpeg
from .clips import FPS, Clip, Footage, render
from .config import Config
from .match import Goal, MatchMemory, Play
from .playbook import MOVES, TOPICS, label, tip_for, topic_guide
from .scoreboard import SCREENS, parse_clock

log = logging.getLogger("pitchside")

SCREEN_NOTES = """\
Reading the picture:
- The scoreboard is top left, home team first. The match clock runs several times faster than real time.
- The player controls one team; the notes say which, if it's known. The footballer they control has a
  marker and his name above his head. The names at the bottom are the active footballers: home team on
  the left, away team on the right.
- The radar at the bottom centre shows where everyone is.
- No scoreboard means a replay, a cutscene or a menu. That's nothing new, so leave it out."""

LOOK_SYSTEM = """\
You're the match analyst for someone playing FIFA 19 on PC. You watch a silent clip of the latest stretch
of their match and take notes for a coach, who talks to them about it. A few sharp stills from the same
clip come with it, because names, the clock and the radar are easier to read there.

{screen_notes}

Follow the ball from the start of the clip to the end: who has it, where, what they try, how it ends.

story: two or three short sentences on what happened, with names and sides of the pitch, and how each
move ended. Only what the clip shows.

plays: moments worth a coach's attention, at most 4, and often none.
- from, to: seconds in the clip where it starts and ends.
- finished: true only if you see how it ends. If it's still going on when the clip stops, it's false;
  you'll get the rest in the next clip.
- what: what happened, with names and positions.
- better: a better option you can see was there: which teammate was free, or where the space was. Leave
  it empty if you can't see one. Never a general tip.
- good: true if the player did this well.
- topic: the situation from the list that it shows, or "other".
- matters: 0 not worth mentioning, 1 minor, 2 worth bringing up, 3 it changed the match, or it's exactly
  what this player is working on.

ball_mostly and on_top are from the player's point of view.

If you can't tell something, leave it out. A short true note is worth more than a page of guesses.

Situations:
{topics}"""

CHECK_SYSTEM = """\
You check a note about football footage before a coach says it out loud. The clip is from someone's
FIFA 19 match. Notes are written fast and are often wrong about who had the ball, how the move ended, or
what was really open. Watch the clip, try to prove the note wrong, and then decide.

{screen_notes}

verdict:
- "right": the clip clearly shows it.
- "fixed": the moment is there but some details were wrong, and your version is right.
- "wrong": it didn't happen, or there's nothing in it worth a coach's word.
- "cant_tell": the clip doesn't show it clearly enough.

what_happened: the moment as you see it, one or two sentences, with names and positions.
better: an option that was really on, as you see it: which teammate or which space, and where. Empty if
there wasn't one. Sometimes they did the right thing and it just didn't come off.
why: one short sentence. For something done well, what made it good.
move: the move that would have done it, or "none" if this isn't about one particular move."""

GOAL_SYSTEM = """\
A goal has just been scored in someone's FIFA 19 match; that's confirmed from the scoreboard. The clip runs
from the build-up to just after it. Work out how it came about, for a coach who talks to the player.

{screen_notes}

clear: true only if the clip shows the build-up and the goal well enough to explain it.
how: the move from where it really began to the finish: who, where, what. One to three short sentences.
scorer: his name if you can read it, or ''.
better: if the player scored, what nearly spoiled it or would have made it safer, and '' if it was simply
good. If they conceded, what they could have done at the moment it started to go wrong. Only what you can
see in the clip.
why: one short sentence.
move: the move that goes with it, or "none".
topic: the situation from the list that it shows, or "other".

Situations:
{topics}"""

TALK_SYSTEM = """\
You prepare a very short talk at {moment} for someone playing FIFA 19. Their coach, who is also a mate,
will say it in his own words, so give him the substance: true, specific, and from this match only. Use
the match notes, and point to real moments with names and minutes. If the notes are thin, say less.

went_well: the best thing they did, with the moment that shows it.
problem: the one thing that's costing them most, with the moments that show it. One thing, not a list.
do_this: what to do about it {ahead}, concrete enough to try straight away.
move: the move that goes with it, or "none".
topic: the situation from the list that the problem is, or "other".
compared: if there are notes from earlier matches, what's better now or still the same. Otherwise ''.

Situations:
{topics}"""


def _text(description: str = "") -> dict:
    return {"type": "string", "description": description} if description else {"type": "string"}


TOPIC_ENUM = {"type": "string", "enum": list(TOPICS)}
MOVE_ENUM = {"type": "string", "enum": ["none", *MOVES]}

LOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "screen": {"type": "string", "enum": SCREENS, "description": "What's on screen at the end of the clip."},
        "story": _text(),
        "clock": _text("The match clock at the end of the clip, like 27:55, or ''."),
        "score": _text("The score on the scoreboard, home team first, like 1-0, or ''."),
        "player_side": {"type": "string", "enum": ["home", "away", "unknown"]},
        "ball_mostly": {"type": "string", "enum": ["own_half", "midfield", "their_half", "unknown"]},
        "on_top": {"type": "string", "enum": ["player", "opponent", "even", "unknown"]},
        "pressing": {
            "type": "string",
            "enum": ["high", "medium", "low", "unknown"],
            "description": "How hard and how high the opponent presses the player's team.",
        },
        "plays": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "from": {"type": "number"},
                    "to": {"type": "number"},
                    "finished": {"type": "boolean"},
                    "who": _text("The player's footballer it's about, or ''."),
                    "what": _text(),
                    "better": _text(),
                    "good": {"type": "boolean"},
                    "topic": TOPIC_ENUM,
                    "matters": {"type": "integer"},
                },
                "required": ["from", "to", "finished", "what", "better", "good", "topic", "matters"],
            },
        },
    },
    "required": ["screen", "story", "clock", "score", "player_side", "ball_mostly", "on_top", "pressing", "plays"],
}
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["right", "fixed", "wrong", "cant_tell"]},
        "what_happened": _text(),
        "better": _text(),
        "why": _text(),
        "move": MOVE_ENUM,
    },
    "required": ["verdict", "what_happened", "better", "why", "move"],
}
GOAL_SCHEMA = {
    "type": "object",
    "properties": {
        "clear": {"type": "boolean"},
        "how": _text(),
        "scorer": _text(),
        "better": _text(),
        "why": _text(),
        "move": MOVE_ENUM,
        "topic": TOPIC_ENUM,
    },
    "required": ["clear", "how", "better", "why", "move", "topic"],
}
TALK_SCHEMA = {
    "type": "object",
    "properties": {
        "went_well": _text(),
        "problem": _text(),
        "do_this": _text(),
        "move": MOVE_ENUM,
        "topic": TOPIC_ENUM,
        "compared": _text(),
    },
    "required": ["went_well", "problem", "do_this", "move", "topic", "compared"],
}


def _clean(value, limit: int = 400) -> str:
    text = " ".join(str(value or "").split())
    return "" if text.lower() in ("none", "n/a", "unknown", "null", "''", '""', "-") else text[:limit]


def _one_of(value, allowed, default: str) -> str:
    return value if isinstance(value, str) and value in allowed else default


@dataclass
class Look:
    """What the quick model saw in one clip."""

    t0: float
    t1: float
    screen: str = "live_match"
    story: str = ""
    score: tuple | None = None
    clock: int | None = None
    player_side: str = "unknown"
    ball_mostly: str = "unknown"
    on_top: str = "unknown"
    pressing: str = "unknown"
    plays: list[Play] = field(default_factory=list)
    open_t: float | None = None  # when a play began that's still going on at the end of the clip


def parse_look(data: dict, clip: Clip) -> Look:
    look = Look(
        clip.t0,
        clip.t1,
        screen=_one_of(data.get("screen"), SCREENS, "live_match"),
        story=_clean(data.get("story")),
        clock=parse_clock(data.get("clock")),
        player_side=_one_of(data.get("player_side"), ("home", "away"), "unknown"),
        ball_mostly=_one_of(data.get("ball_mostly"), ("own_half", "midfield", "their_half"), "unknown"),
        on_top=_one_of(data.get("on_top"), ("player", "opponent", "even"), "unknown"),
        pressing=_one_of(data.get("pressing"), ("high", "medium", "low"), "unknown"),
    )
    digits = str(data.get("score") or "").replace(" ", "").split("-")
    if len(digits) == 2 and all(d.isdigit() and int(d) <= 30 for d in digits):
        look.score = (int(digits[0]), int(digits[1]))
    for raw in data.get("plays") or []:
        play = _parse_play(raw, clip)
        if play is None:
            continue
        # the end has to be visible: a play that runs into the last moment isn't over
        if not raw.get("finished") or float(raw["to"]) > clip.length - 0.8:
            if clip.t1 - play.t0 <= 25.0:
                look.open_t = min(play.t0, look.open_t if look.open_t is not None else play.t0)
        elif len(look.plays) < 4:
            look.plays.append(play)
    return look


def _parse_play(raw, clip: Clip) -> Play | None:
    """None for anything outside the clip, or empty."""
    if not isinstance(raw, dict):
        return None
    try:
        start, end = float(raw.get("from")), float(raw.get("to"))
    except (TypeError, ValueError):
        return None
    what = _clean(raw.get("what"))
    if not what or not 0 <= start <= end or start > clip.length:
        return None
    try:
        matters = max(0, min(3, int(raw.get("matters", 1))))
    except (TypeError, ValueError):
        matters = 1
    return Play(
        clip.when(start),
        clip.when(end),
        what,
        topic=_one_of(raw.get("topic"), TOPICS, "other"),
        who=_clean(raw.get("who"), 40),
        better=_clean(raw.get("better")),
        good=bool(raw.get("good")),
        matters=matters,
    )


class Analyst:
    MIN_NEW = 8.0  # seconds of new play before another look is worth it
    OVERLAP = 3.0  # each look starts a little before the last one ended
    LONGEST = 60.0
    AROUND = 4.0  # seconds before and after a play for the second look

    def __init__(self, cfg: Config, footage: Footage, buffer: FrameBuffer, brains: Brains, memory: MatchMemory,
                 about=lambda: "", history=lambda: ""):
        self.cfg = cfg
        self.footage = footage
        self.buffer = buffer
        self.brains = brains
        self.memory = memory
        self._about = about  # what the player has told us about themselves
        self._history = history  # earlier matches
        self.looks = self.checks = self.confirmed = 0

    # -- helpers ----------------------------------------------------------------
    def _context(self, extra: str = ""):
        from google.genai import types

        bits = ["What's known so far:\n" + self.memory.card(plays=False)]
        about = self._about()
        if about:
            bits.append("About the player, in their own words:\n" + about)
        if extra:
            bits.append(extra)
        return types.Part(text="\n\n".join(bits))

    def _scoreboard(self, box=None) -> list:
        from google.genai import types

        latest = self.buffer.latest()
        if latest is None:
            return []
        crop = latest.scoreboard(box)
        return [
            types.Part(text="The scoreboard at the end of the clip:"),
            types.Part.from_bytes(data=encode_jpeg(crop, max(256, max(crop.shape[:2])), 88), mime_type="image/jpeg"),
        ]

    async def _ask_about_clip(self, what: str, clip: Clip, tail: list, system: str, schema: dict, **options):
        """Send the clip as video, or as pictures if video isn't possible."""
        for _ in range(2):
            video = self.brains.video_ok
            if video:
                await asyncio.to_thread(render, clip)
                video = clip.video is not None
            try:
                return await self.brains.ask(
                    what, clip.parts(use_video=video) + tail, system, schema, has_video=video, **options
                )
            except NoVideo:
                continue
        return None

    # -- watching the match ---------------------------------------------------------
    def new_play(self, now: float) -> float:
        """Seconds of live play since the last look."""
        since = self.memory.last_look_t
        return self.footage.live_seconds(now - self.LONGEST if since is None else since, now)

    async def look(self) -> Look | None:
        """Study everything since the last look. None if there's nothing new or nobody could look."""
        now = time.monotonic()
        since = self.memory.last_look_t
        start = now - self.LONGEST if since is None else max(since - self.OVERLAP, now - self.LONGEST)
        if self.new_play(now) < self.MIN_NEW:
            return None
        clip = self.footage.cut(start, now, stills=4, live_only=True)
        if clip is None:
            return None
        self.looks += 1
        answer = await self._ask_about_clip(
            "watching play",
            clip,
            self._scoreboard() + [self._context()],
            LOOK_SYSTEM.format(screen_notes=SCREEN_NOTES, topics=topic_guide()),
            LOOK_SCHEMA,
            tier="quick",
            timeout=25.0,
            thinking="low",
            fallback=False,
        )
        if answer is None:
            return None  # last_look_t stays, so the next look covers this stretch too
        look = parse_look(answer.data, clip)
        self._remember(look)
        return look

    def _remember(self, look: Look) -> None:
        memory, keeper = self.memory, self.memory.keeper
        # a play that isn't over yet is watched from its start next time
        memory.last_look_t = look.t1 if look.open_t is None else min(look.t1, look.open_t + self.OVERLAP)
        keeper.note_clock(look.clock, look.t1)
        keeper.vote_side(look.player_side)
        memory.follow_clock()
        memory.add_story(look.t0, look.t1, look.story)
        if look.ball_mostly != "unknown":
            memory.note_area(look.t1, look.ball_mostly, look.on_top)
        if look.pressing != "unknown":
            memory.pressing = look.pressing
        kept = []
        for play in look.plays:
            if memory.add_play(play):
                # hold on to its footage now; it may be gone by the time it's checked
                play.shots = self.footage.between(play.t0 - self.AROUND, play.t1 + self.AROUND)
                kept.append(play)
        look.plays = kept
        memory.drop_old_footage()
        log.info("saw: %s", look.story)
        for p in kept:
            log.info(
                "noted (%s, matters %d%s): %s%s", p.topic, p.matters, ", good" if p.good else "", p.what,
                f" | better: {p.better}" if p.better else "",
            )

    # -- the second look ------------------------------------------------------------------
    async def check(self, play: Play, tier: str = "smart") -> bool | None:
        """Watch one play again, closely. True: confirmed (and corrected if needed).
        False: it didn't hold up. None: nobody could check, so it can't be used."""
        from google.genai import types

        shots = play.shots or self.footage.between(play.t0 - self.AROUND, play.t1 + self.AROUND)
        shots = shots[-int(20 * FPS):]
        if len(shots) < 2 * FPS:
            return None
        clip = Clip(shots)
        self.checks += 1
        note = f"The note, about seconds {clip.second_of(play.t0):.0f} to {clip.second_of(play.t1):.0f}:\n{play.what}"
        if play.better:
            note += f"\nBetter option, according to the note: {play.better}"
        note += "\nThe note says the player did this well." if play.good else ""
        tip = tip_for(play.topic, self.cfg.ai.controller)
        if tip and not play.good:
            note += f"\n\nKnow-how for this kind of situation, if it fits what you see: {tip}"
        answer = await self._ask_about_clip(
            "double-checking a play",
            clip,
            [types.Part(text=self.memory.headline()), types.Part(text=note)],
            CHECK_SYSTEM.format(screen_notes=SCREEN_NOTES),
            CHECK_SCHEMA,
            tier=tier,
            timeout=30.0,
            thinking="medium",
            detail=True,
            fallback=tier == "smart",
        )
        if answer is None:
            return None
        verdict = answer.data.get("verdict")
        what = _clean(answer.data.get("what_happened"))
        better = _clean(answer.data.get("better"))
        ok = verdict in ("right", "fixed") and bool(what) and (play.good or bool(better))
        log.info("checked: %s%s", verdict, f" -> {what}" + (f" | better: {better}" if better else "") if ok else "")
        play.shots = []
        if not ok:
            play.matters = 0
            self.memory.forget(play)
            return False
        self.confirmed += 1
        play.checked = True
        play.what, play.better = what, "" if play.good else better
        play.why = _clean(answer.data.get("why"))
        play.move = _one_of(answer.data.get("move"), MOVES, "none")
        return True

    # -- goals ------------------------------------------------------------------------------
    async def goal(self, goal: Goal) -> Play | None:
        """How a goal came about. None if the footage doesn't make it clear."""
        from google.genai import types

        before, after = (60.0, 0.0) if goal.missed else (24.0, 4.0)
        clip = self.footage.cut(goal.t - before, goal.t + after, stills=3)
        if clip is None:
            return None
        whose = {True: "The player scored it.", False: "The player conceded it."}.get(
            goal.by_player, "It's not certain which team is the player's."
        )
        answer = await self._ask_about_clip(
            "studying the goal",
            clip,
            [self._context(), types.Part(text=f"The goal: it's {goal.score} now. {whose}")],
            GOAL_SYSTEM.format(screen_notes=SCREEN_NOTES, topics=topic_guide()),
            GOAL_SCHEMA,
            tier="smart",
            timeout=30.0,
            thinking="medium",
            detail=True,
        )
        if answer is None:
            return None
        how = _clean(answer.data.get("how"))
        if not answer.data.get("clear") or not how:
            log.info("the footage doesn't show the goal clearly")
            return None
        goal.how = how
        better = _clean(answer.data.get("better"))
        log.info("goal: %s%s", how, f" | better: {better}" if better else "")
        return Play(
            clip.t0,
            goal.t,
            how,
            topic=_one_of(answer.data.get("topic"), TOPICS, "other"),
            who=_clean(answer.data.get("scorer"), 40),
            better=better,
            good=goal.by_player is True,
            matters=3,
            minute=goal.minute,
            checked=True,
            why=_clean(answer.data.get("why")),
            move=_one_of(answer.data.get("move"), MOVES, "none"),
        )

    # -- half-time and full-time ---------------------------------------------------------------
    async def talk(self, stage: str) -> dict | None:
        """went_well, problem, do_this, move, topic and compared; empty strings where there's nothing to say."""
        from google.genai import types

        if len(self.memory.story) < 2:
            return None
        half = stage == "half_time"
        notes = ["The match so far:" if half else "The match:", self.memory.card()]
        checked = [p for p in self.memory.plays if p.checked]
        if checked:
            notes.append("Plays that were checked closely, so lean on these (the rest are quick notes, and details can be off):")
            for p in checked[-8:]:
                minute = f"{p.minute}' " if p.minute else ""
                notes.append(
                    f"- {minute}{'(done well) ' if p.good else ''}{p.what}" + (f" Better: {p.better}" if p.better else "")
                )
        about = self._about()
        if about:
            notes.append("About the player, in their own words:\n" + about)
        history = self._history()
        if history:
            notes.append("Earlier matches:\n" + history)
        answer = await self.brains.ask(
            "preparing the " + ("half-time" if half else "full-time") + " talk",
            [types.Part(text="\n".join(notes))],
            TALK_SYSTEM.format(
                moment="half-time" if half else "full-time",
                ahead="in the second half" if half else "in the next match",
                topics=topic_guide(),
            ),
            TALK_SCHEMA,
            tier="smart",
            timeout=30.0,
            thinking="medium",
        )
        if answer is None:
            return None
        out = {k: _clean(answer.data.get(k)) for k in ("went_well", "problem", "do_this", "compared")}
        out["move"] = _one_of(answer.data.get("move"), MOVES, "none")
        out["topic"] = _one_of(answer.data.get("topic"), TOPICS, "other")
        if not (out["went_well"] or out["problem"]):
            return None
        if out["problem"]:
            self.memory.focus = out["do_this"] or label(out["topic"])
            self.memory.focus_topic = out["topic"]
        return out
