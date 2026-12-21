"""The match analyst: a second Gemini model that studies the last half minute
of play (a strip of screenshots in time order) and works out what actually
happened before anything is said about it.

The voice model only sees one snapshot at a time, so on its own it tends to
guess. The analyst gives it evidence: what happened, how sure it is, a key
play worth looking back on, and repeated problems. CoachBrain then decides
whether any of that is worth saying, and waits for a calm moment to say it.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import deque
from dataclasses import dataclass, field

from .cards import FrameBuffer, encode_jpeg
from .config import Config
from .playbook import playbook_text

log = logging.getLogger("pitchside")

PHASES = [
    "attacking",
    "building_up",
    "defending",
    "counter_attack_against",
    "counter_attack_for",
    "set_piece",
    "replay_or_cutscene",
    "menu_or_paused",
    "unknown",
]
PATTERNS = [
    "losing_ball",
    "stuck_in_own_half",
    "opponent_camping_in_our_half",
    "hesitating_in_attack",
    "slow_build_up_against_press",
    "poor_chances",
    "misplaced_passes",
    "better_pass_available",
    "defending_shape",
    "none",
]
CALM_PHASES = {"set_piece", "replay_or_cutscene", "menu_or_paused"}

SCHEMA = {
    "type": "object",
    "properties": {
        "user_team": {"type": "string", "description": "The player's team, or 'unknown'."},
        "score": {"type": "string", "description": "Score as shown on screen, or 'unknown'."},
        "phase_now": {"type": "string", "enum": PHASES},
        "summary": {
            "type": "string",
            "description": "What happened over these screenshots, concretely: where the ball went, who had it, what came of it.",
        },
        "confidence": {"type": "number", "description": "0 to 1: how sure you are about the summary."},
        "key_play": {
            "type": "object",
            "properties": {
                "what_happened": {"type": "string"},
                "when": {"type": "string", "description": "Roughly when, e.g. 'about 20 seconds ago'."},
                "better_option": {"type": "string", "description": "A specific better option or a good alternative, or ''."},
                "why": {"type": "string"},
                "move": {"type": "string", "description": "Name of the pass or move to use (e.g. 'threaded through pass'), or ''."},
                "worth_mentioning": {"type": "boolean"},
                "confidence": {"type": "number"},
            },
            "required": ["what_happened", "better_option", "worth_mentioning", "confidence"],
        },
        "pattern": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": PATTERNS},
                "description": {"type": "string"},
                "confidence": {"type": "number"},
            },
            "required": ["type", "confidence"],
        },
        "highlight": {"type": "string", "description": "A genuinely great moment by the player worth praise, or ''."},
        "events": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The specific things that happened in these frames, in order: who had it, where, what came of it. Use player names when you can read them.",
        },
        "momentum": {"type": "string", "description": "Who is on top right now and why, in a few words."},
        "match_clock": {"type": "string", "description": "The match clock as shown, or ''."},
        "opponent_pressing": {
            "type": "string",
            "enum": ["high", "medium", "low", "unknown"],
            "description": "How hard and how high the opponent is pressing the player's team.",
        },
    },
    "required": ["phase_now", "summary", "confidence", "key_play", "pattern", "highlight"],
}

SYSTEM = """\
You are a sharp football analyst watching a human play FIFA 19 on PC. You get screenshots from
the last half minute in time order (each labelled with how many seconds ago it was taken), and
notes from your earlier analyses. Work out what actually happened, like an analyst reviewing
footage: follow the ball and the player's team from frame to frame, use the radar at the bottom
of the screen for shape and space, and read the scoreboard.

Be specific to this match, never generic. Name players when you can read their names (FIFA
shows the name of the controlled player), say which side of the pitch, read the clock. events is
your running log of what actually happened; keep adding to the story from your earlier notes.

Be honest about uncertainty. Screenshots are seconds apart, so a lot happens between them. Only
describe what the frames support; if you can't tell, say so and give a low confidence. Replays,
cutscenes and menus are not live play.

key_play: the one moment in these frames most worth looking back on, if any. Set
worth_mentioning to true only if you can see clearly what happened AND there was a genuinely
better option or a good alternative (a pass that was on, space that was open, a defender who
should have been tracked). Be specific about players' positions. If nothing like that is clear,
set worth_mentioning to false.

pattern: a problem that this stretch of play shows, if it's clear; otherwise "none".
opponent_pressing: how hard and how high the opponent presses. It decides what advice fits:
patient possession from the back suits a side that sits off, while against a strong press it's
better to get the ball into midfield or wide early.
highlight: something the player did really well, if anything.

Write for the coach who will talk to the player: short, concrete, football language. Never
advice that could apply to any match; every suggestion must point at a moment you saw. The
know-how below is background for your judgement, not a checklist. JSON only.

Practical know-how from experienced FIFA 19 players. Use an item for better_option or the
pattern only when the situation in the frames really matches its "When"; never force one in:
{playbook}
"""


@dataclass
class Analysis:
    t: float
    phase_now: str = "unknown"
    summary: str = ""
    confidence: float = 0.0
    user_team: str = "unknown"
    score: str = "unknown"
    key_play: dict = field(default_factory=dict)
    pattern: dict = field(default_factory=dict)
    highlight: str = ""
    opponent_pressing: str = "unknown"
    events: list = field(default_factory=list)
    momentum: str = ""
    match_clock: str = ""
    focus: str = ""

    @property
    def pattern_type(self) -> str:
        return str(self.pattern.get("type") or "none")

    @property
    def pattern_confidence(self) -> float:
        return _num(self.pattern.get("confidence"))

    def short(self) -> str:
        return f"{self.summary} ({round(self.confidence * 100)}% sure)"

    def as_briefing(self) -> dict:
        return {
            "seconds_ago": round(time.monotonic() - self.t),
            "phase_now": self.phase_now,
            "score": self.score,
            "your_team": self.user_team,
            "what_happened": self.summary,
            "confidence": round(self.confidence, 2),
            "key_play": self.key_play,
            "pattern": self.pattern,
            "highlight": self.highlight,
            "opponent_pressing": self.opponent_pressing,
            "events": self.events,
            "momentum": self.momentum,
            "match_clock": self.match_clock,
        }


def _num(value, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def parse_analysis(text: str, t: float | None = None, focus: str = "") -> Analysis | None:
    """Read the analyst's JSON, tolerating code fences or extra text around it."""
    if not text:
        return None
    raw = text.strip()
    try:
        data = json.loads(raw)
    except ValueError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except ValueError:
            return None
    if not isinstance(data, dict):
        return None
    phase = str(data.get("phase_now") or "unknown")
    key_play = data.get("key_play") if isinstance(data.get("key_play"), dict) else {}
    pattern = data.get("pattern") if isinstance(data.get("pattern"), dict) else {}
    if str(pattern.get("type")) not in PATTERNS:
        pattern = {"type": "none", "confidence": 0.0}
    return Analysis(
        t=time.monotonic() if t is None else t,
        phase_now=phase if phase in PHASES else "unknown",
        summary=str(data.get("summary") or "").strip(),
        confidence=_num(data.get("confidence")),
        user_team=str(data.get("user_team") or "unknown"),
        score=str(data.get("score") or "unknown"),
        key_play=key_play,
        pattern=pattern,
        highlight=str(data.get("highlight") or "").strip(),
        opponent_pressing=str(data.get("opponent_pressing") or "unknown"),
        events=[str(e).strip() for e in (data.get("events") or []) if str(e).strip()][:8]
        if isinstance(data.get("events"), list)
        else [],
        momentum=str(data.get("momentum") or "").strip(),
        match_clock=str(data.get("match_clock") or "").strip(),
        focus=focus,
    )


class Analyst:
    def __init__(self, cfg: Config, buffer: FrameBuffer, client_getter, notes_getter=lambda: ""):
        self.cfg = cfg
        self.buffer = buffer
        self._client = client_getter
        self._notes = notes_getter
        self.history: deque[Analysis] = deque(maxlen=8)
        self.match_log: deque[str] = deque(maxlen=24)  # the story of the match so far
        self.failures = 0

    @property
    def latest(self) -> Analysis | None:
        return self.history[-1] if self.history else None

    def _contents(self, focus: str):
        from google.genai import types

        now = time.monotonic()
        frames = self.buffer.timeline_frames(self.cfg.analyst.span_seconds, self.cfg.analyst.frames)
        if len(frames) < 3:
            return None
        parts = []
        for t, frame in frames:
            parts.append(types.Part(text=f"Screenshot from {round(now - t)} seconds ago:"))
            parts.append(types.Part.from_bytes(data=encode_jpeg(frame, 768, 80), mime_type="image/jpeg"))
        latest = self.buffer.latest()
        if latest is not None:
            parts.append(types.Part(text="The scoreboard right now, zoomed in:"))
            parts.append(types.Part.from_bytes(data=encode_jpeg(latest.score_crop, 512, 85), mime_type="image/jpeg"))
        context = []
        if self.match_log:
            context.append("The match so far (your log, oldest first):")
            context.extend(f"- {line}" for line in list(self.match_log)[-12:])
        if self.history:
            last = self.history[-1]
            context.append(
                f"Your last read ({round(now - last.t)}s ago): {last.short()} Team: {last.user_team}. "
                f"Score: {last.score}. Momentum: {last.momentum or 'unclear'}."
            )
        notes = self._notes()
        if notes:
            context.append("What the player has told the coach about themselves:\n" + notes)
        if focus == "goal":
            context.append("The scoreboard just changed: focus on how the goal came about.")
        if context:
            parts.append(types.Part(text="\n".join(context)))
        return [types.Content(role="user", parts=parts)]

    async def analyze(self, focus: str = "") -> Analysis | None:
        from google.genai import types

        contents = self._contents(focus)
        if contents is None:
            return None
        system = SYSTEM.format(playbook=playbook_text(self.cfg.ai.controller))
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=SCHEMA,
        )
        try:
            response = await self._client().aio.models.generate_content(
                model=self.cfg.analyst.model, contents=contents, config=config
            )
        except Exception as exc:
            self.failures += 1
            log.warning("analyst call failed (%d in a row): %r", self.failures, exc)
            if self.failures == 1 and "schema" in str(exc).lower():
                # fall back to asking for JSON in words, in case the schema isn't accepted
                config = types.GenerateContentConfig(
                    system_instruction=system + "\nReply with one JSON object with the keys: "
                    + ", ".join(SCHEMA["properties"]),
                    response_mime_type="application/json",
                )
                try:
                    response = await self._client().aio.models.generate_content(
                        model=self.cfg.analyst.model, contents=contents, config=config
                    )
                except Exception:
                    return None
            else:
                return None
        self.failures = 0
        analysis = parse_analysis(getattr(response, "text", "") or "", focus=focus)
        if analysis is not None:
            self.history.append(analysis)
            stamp = analysis.match_clock or time.strftime("%H:%M")
            for event in analysis.events:
                if not self.match_log or event.lower() != self.match_log[-1].split("] ", 1)[-1].lower():
                    self.match_log.append(f"[{stamp}] {event}")
            log.info("analyst: %s | key play: %s | pattern: %s", analysis.short(), analysis.key_play, analysis.pattern)
        return analysis


@dataclass
class Insight:
    kind: str  # "pattern", "key_play", "highlight", "goal_review"
    text: str  # the briefing for the voice model
    created: float
    analysis: Analysis


class CoachBrain:
    """Decides which analyses are worth saying out loud, and when.

    Nothing is said unless the analyst is confident. Things worth saying wait
    for a calm moment (a replay, a set piece, a pause) so they come across as
    a look back, not a distraction, and go stale if no moment comes."""

    MIN_CONFIDENCE = 0.7
    MAX_WAIT = 40.0  # say it anyway after this long if no calm moment comes
    STALE_AFTER = 100.0
    SAME_PATTERN_GAP = 300.0  # don't repeat the same kind of tip within 5 minutes

    def __init__(self, tip_every: float = 120.0, style: str = "hype"):
        self.tip_every = tip_every
        self.style = style
        self.recent: deque[Analysis] = deque(maxlen=4)
        self.pending: Insight | None = None
        self.last_spoken = -1e9
        self.last_pattern_said: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return self.tip_every > 0

    def consider(self, a: Analysis, now: float) -> Insight | None:
        """Look at a new analysis; maybe queue something to say. Returns the queued insight."""
        self.recent.append(a)
        if not self.enabled or a.confidence < 0.5 or a.phase_now in ("menu_or_paused",):
            return self.pending
        candidate = None

        if a.focus == "goal":
            kp = a.key_play
            if kp.get("what_happened") and _num(kp.get("confidence")) >= self.MIN_CONFIDENCE:
                candidate = Insight("goal_review", self._key_play_text(kp, goal=True), now, a)

        ptype = a.pattern_type
        if candidate is None and ptype != "none" and a.pattern_confidence >= self.MIN_CONFIDENCE:
            repeats = sum(
                1 for r in self.recent if r.pattern_type == ptype and r.pattern_confidence >= self.MIN_CONFIDENCE
            )
            if repeats >= 2 and now - self.last_pattern_said.get(ptype, -1e9) >= self.SAME_PATTERN_GAP:
                candidate = Insight(
                    "pattern",
                    f"Over the last couple of minutes: {a.pattern.get('description') or ptype.replace('_', ' ')}."
                    + (f" Most recently: {a.key_play.get('what_happened')}" if a.key_play.get("what_happened") else "")
                    + (f" A better option: {a.key_play.get('better_option')}." if a.key_play.get("better_option") else ""),
                    now,
                    a,
                )

        kp = a.key_play
        if (
            candidate is None
            and kp.get("worth_mentioning")
            and kp.get("better_option")
            and _num(kp.get("confidence")) >= 0.75
        ):
            candidate = Insight("key_play", self._key_play_text(kp), now, a)

        if candidate is None and a.highlight and a.confidence >= self.MIN_CONFIDENCE and self.style == "hype":
            candidate = Insight("highlight", f"Something the player did well: {a.highlight}", now, a)

        if candidate is not None and (self.pending is None or self._rank(candidate) >= self._rank(self.pending)):
            self.pending = candidate
        return self.pending

    @staticmethod
    def _rank(insight: Insight) -> int:
        return {"goal_review": 3, "pattern": 2, "key_play": 1, "highlight": 0}.get(insight.kind, 0)

    @staticmethod
    def _key_play_text(kp: dict, goal: bool = False) -> str:
        bits = [("How the goal came about" if goal else "A play worth looking back on")
                + (f" ({kp.get('when')})" if kp.get("when") else "") + f": {kp.get('what_happened')}"]
        if kp.get("better_option"):
            bits.append(f"Better option: {kp.get('better_option')}" + (f", because {kp.get('why')}" if kp.get("why") else ""))
        if kp.get("move"):
            bits.append(f"The move: {kp.get('move')}")
        return ". ".join(b.rstrip(".") for b in bits) + "."

    def ready(self, now: float, calm: bool, busy: bool) -> Insight | None:
        """The insight to say now, if it's time. Call often."""
        p = self.pending
        if p is None:
            return None
        if now - p.created > self.STALE_AFTER:
            self.pending = None
            return None
        if busy:
            return None
        gap = 20.0 if p.kind == "goal_review" else self.tip_every
        if now - self.last_spoken < gap:
            return None
        if calm or now - p.created >= self.MAX_WAIT:
            self.pending = None
            return p
        return None

    def spoken(self, insight: Insight, now: float) -> None:
        self.last_spoken = now
        if insight.kind == "pattern":
            self.last_pattern_said[insight.analysis.pattern_type] = now
