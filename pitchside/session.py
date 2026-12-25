"""The live voice: hears you, sees small screenshots, and talks.

The voice (Gemini Live) is one of three parts working together here:

- scoreboard.py reads the score, so goals are facts, not guesses
- analyst.py watches video of the match and notes plays, and coach.py picks what's
  worth saying and when
- the voice says it, in its own words, and chats with you

They run on their own: if the analyst has trouble, the voice keeps talking, and
if the voice's connection drops, the match memory carries on.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .analyst import Analyst
from .brains import Brains
from .cards import CARD_LAYOUT_TEXT, FrameBuffer, encode_jpeg, make_event_card
from .clips import Footage
from .coach import Coach
from .config import Config
from .events import EventKind, GameEvent
from .match import Goal, MatchMemory, ago, ordinal
from .playbook import TOPICS, controls_text, tip_for
from .scoreboard import Change, Reading, ScoreKeeper, ScoreWatch

log = logging.getLogger("pitchside")

MIN_FRAME_GAP = 1.0  # Gemini Live takes at most one image per second
PAUSED_AMBIENT_EVERY = 10.0  # while paused, the screen barely changes
STALE_EVENT_SECONDS = 5.0

STYLE = {
    "hype": """\
You're their hype man, and you mean it. When they score, you lose it with them. When they concede,
you've got their back and keep it light. You notice the good stuff and say so. And because you know
the game, you tell them straight when there was a better ball on.""",
    "calm": """\
You're calm and sharp. You give credit when it's earned, you stay steady when it goes wrong, and you
tell them straight when there was a better ball on.""",
}


def build_prompt(cfg: Config, learned: str = "", match: str = "") -> str:
    """The voice's instructions. Kept short on purpose: long lists of rules and tips
    make it stiff and generic. Facts about the match reach it in messages instead."""
    name = clean_name(cfg.ai.name) or "Pitchside"
    user = clean_name(cfg.ai.user_name)
    accent = cfg.ai.accent.strip()
    speech = f"You speak English with a {accent} accent" if accent else "You speak English"
    prompt = f"""\
You're {name}, on the sofa next to {user or "a mate"} while they play FIFA 19 on their PC. You talk with them
through the match, like a mate who also happens to be a very good FIFA coach. {speech},
whatever language you hear, unless they ask you to change.

{STYLE.get(cfg.ai.style, STYLE["hype"])}

Talk like a person: short, loose sentences, your own opinions, your own humour. Say things a new way
each time. {f"You call them {user}, now and then, not in every sentence." if user else "You don't know their name yet, so don't make one up."}

How you follow the match
You hear them, and you see a small picture of their screen every couple of seconds. A match analyst
also watches the video closely and passes you checked facts, in messages that start with a tag in
square brackets. They can't hear or see those messages, so just talk as if you saw it yourself.
- [GOAL] is confirmed from the scoreboard. React straight away, about this goal.
- [GOAL REVIEW], [LOOK BACK] and [WELL PLAYED] are about something from a little earlier. Bring it up the way
  a mate would: when it was, what happened, and the better option if there is one, with the buttons if
  they're given. Two or three sentences.
- [HALF-TIME] and [FULL-TIME] are your moment to talk properly: what went well, the one thing to fix, and
  what to do about it. Make it a chat, not a list.
- [PAUSED] means they've stopped the game, so there's room for a word.

In between, let them play. Quiet is fine between mates. If something happens on screen that nobody
could mistake, like a penalty, a red card or an attacker running clear, a quick shout is great. Goals
and scores always reach you as a [GOAL] message a couple of seconds after the ball goes in, so wait for
it before you celebrate.

When they talk to you
Answer first, in a sentence or two, and go deeper if they want to. For how the match is going, what just
happened, or what they should change, use match_facts and talk about those real moments. For how to do
a move, use how_to. The pictures are small and a second old, so when you're not sure what you saw, say
so the way a person would.
If they give you or themselves a new name, use set_names. If they tell you how they play, what they
want to work on, how they like things, or what they think of something you said, save it with
remember and carry on without mentioning it.
You may also hear FIFA's commentators, the crowd, or someone else in the room. That's not them talking
to you, so leave it be.
"""
    if cfg.ai.persona.strip():
        prompt += "\nWhat they've told you about themselves: " + cfg.ai.persona.strip() + "\n"
    if learned:
        prompt += "\nWhat you know from playing together before:\n" + learned + "\n"
    if match:
        prompt += "\nYou've been watching this match already. So far:\n" + match + "\n"
    return prompt


def clean_name(value) -> str:
    """A name as said by the player: trimmed, no odd characters, not too long."""
    text = " ".join(str(value or "").split())
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:30].strip(" .,!?\"'")


SET_NAMES_TOOL = "set_names"
REMEMBER_TOOL = "remember"
FACTS_TOOL = "match_facts"
HOW_TO_TOOL = "how_to"


def tools_for(cfg: Config):
    from google.genai import types

    S = types.Schema
    T = types.Type
    decls = [
        types.FunctionDeclaration(
            name=SET_NAMES_TOOL,
            description=(
                "Change the name the player calls you, and/or the name you call the player. Use it "
                "whenever they ask to rename you or ask you to call them something else. Saved for next time."
            ),
            parameters=S(
                type=T.OBJECT,
                properties={
                    "assistant_name": S(type=T.STRING, description="Your new name, if the player is renaming you."),
                    "user_name": S(type=T.STRING, description="What to call the player from now on, if they asked."),
                },
            ),
        ),
        types.FunctionDeclaration(
            name=FACTS_TOOL,
            description=(
                "The facts of this match so far: score, minute, goals, the story, what keeps happening and plays "
                "worth talking about. Use it whenever they ask about the match, how they're doing, what just "
                "happened or what to change, and when they ask why you've gone quiet."
            ),
            behavior=types.Behavior.BLOCKING,
        ),
        types.FunctionDeclaration(
            name=HOW_TO_TOOL,
            description="The buttons for every move on their controller, and know-how for a kind of situation.",
            parameters=S(
                type=T.OBJECT,
                properties={
                    "situation": S(
                        type=T.STRING,
                        enum=[t for t in TOPICS if t != "other"],
                        description="The situation they're asking about, if it's one of these.",
                    ),
                },
            ),
            behavior=types.Behavior.BLOCKING,
        ),
    ]
    if cfg.learning.enabled:
        decls.append(
            types.FunctionDeclaration(
                name=REMEMBER_TOOL,
                description=(
                    "Save a short note for this match and future ones: how they play, what they want to work on, "
                    "how they like to be coached, or what they thought of something you said."
                ),
                parameters=S(
                    type=T.OBJECT,
                    properties={
                        "note": S(type=T.STRING, description="The note, one sentence, in the third person."),
                        "kind": S(
                            type=T.STRING,
                            enum=["player", "focus", "preference", "liked", "disliked"],
                            description=(
                                "player = how they play; focus = what they want to work on; preference = how they "
                                "like to be coached; liked / disliked = what they thought of your last comment."
                            ),
                        ),
                    },
                    required=["note", "kind"],
                ),
            )
        )
    return [types.Tool(function_declarations=decls)]


PICTURE = f"The picture you just got is {CARD_LAYOUT_TEXT}."


def goal_cue(score: str, by_player: bool | None, minute: int | None, late: bool = False) -> str:
    who = {
        True: "They scored! It's the player's goal.",
        False: "They conceded: the other team scored.",
        None: "Somebody scored; the picture should show who.",
    }[by_player]
    when = f", {ordinal(minute)} minute" if minute else ""
    if late:
        return f"[GOAL] {who} It happened a little while ago and it's {score} now{when}."
    return f"[GOAL] {who} It's {score}{when}. {PICTURE}"


def maybe_cue(score: str) -> str:
    """When nothing can read the scoreboard: let the voice look, but only react to a clear change."""
    known = f"The last score known for sure is {score}. " if score else ""
    return (
        f"[MAYBE A GOAL] The scoreboard may just have changed. {known}{PICTURE} If it clearly shows somebody has "
        "scored, react. If it's the same score, or you can't read it, say nothing at all."
    )


def stage_cue(stage: str, card: str) -> str:
    """When nobody could prepare the talk: the voice has the match notes to go on."""
    return (
        f"[{stage.replace('_', '-').upper()}] The match notes:\n{card}\nPick the one thing that matters most in "
        "there and talk about that. If there isn't much, keep it short."
    )


def pause_cue(card: str) -> str:
    return (
        f"[PAUSED] They paused the game. The match so far:\n{card}\nIf there's something in there worth a word, "
        "give them a quick thought on it. Two sentences at most."
    )


def _thumb(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)


class FramePolicy:
    """Decides when to send screenshots. No I/O, so it's easy to test."""

    def __init__(self, ambient_every: float):
        self.ambient_every = ambient_every
        self.last_frame_t = -math.inf
        self.next_ambient_t = 0.0
        self.last_activity_t = time.monotonic()
        self._last_thumb: np.ndarray | None = None

    def ambient_interval(self, paused: bool) -> float:
        return max(self.ambient_every, PAUSED_AMBIENT_EVERY) if paused else self.ambient_every

    def gap_wait(self, now: float) -> float:
        """Seconds to wait before another image is allowed."""
        return max(0.0, self.last_frame_t + MIN_FRAME_GAP - now)

    def seconds_until_next(self, now: float) -> float:
        return max(0.05, min(self.next_ambient_t - now, 2.0))

    def ambient_unchanged(self, frame_bgr: np.ndarray, now: float) -> bool:
        """True if the screen looks the same as the last image we sent
        (and we sent one recently), so we can skip sending it again."""
        if self._last_thumb is None or now - self.last_frame_t > PAUSED_AMBIENT_EVERY:
            return False
        return float(cv2.absdiff(_thumb(frame_bgr), self._last_thumb).mean()) < 1.0

    def schedule_ambient(self, now: float, paused: bool) -> None:
        self.next_ambient_t = now + self.ambient_interval(paused)

    def record_frame(self, frame_bgr: np.ndarray, now: float, paused: bool) -> None:
        self.last_frame_t = now
        self._last_thumb = _thumb(frame_bgr)
        self.schedule_ambient(now, paused)

    def note_activity(self, now: float) -> None:
        self.last_activity_t = now


def build_connect_config(cfg: Config, handle: str | None, learned: str = "", match: str = ""):
    from google.genai import types

    prompt = build_prompt(cfg, learned, match)
    kwargs = dict(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=prompt,
        tools=tools_for(cfg),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=cfg.ai.voice)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        # Without this, sessions with images are cut off after about 2 minutes.
        context_window_compression=types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        # Lets us carry the conversation over when the server resets the connection.
        session_resumption=types.SessionResumptionConfig(handle=handle),
    )
    # Make Google's own speech detection harder to trigger by short noises.
    vad = None
    if cfg.audio.mic_filter != "off":
        vad = types.AutomaticActivityDetection(
            start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_LOW,
            prefix_padding_ms=300 if cfg.audio.mic_filter == "strong" else 150,
        )
    if vad is not None or not cfg.audio.allow_interrupt:
        kwargs["realtime_input_config"] = types.RealtimeInputConfig(
            automatic_activity_detection=vad,
            activity_handling=None if cfg.audio.allow_interrupt else types.ActivityHandling.NO_INTERRUPTION,
        )
    if cfg.ai.media_resolution != "default":
        kwargs["media_resolution"] = getattr(
            types.MediaResolution, f"MEDIA_RESOLUTION_{cfg.ai.media_resolution.upper()}"
        )
    # No "proactivity" option is sent: gemini-3.8-live always decides for itself
    # when to speak (so it can stay quiet), and rejects proactive_video with 1007.
    return types.LiveConnectConfig(**kwargs)


class PlannedReconnect(Exception):
    """Google said the connection will close soon (each one lasts about 10
    minutes), so we close it ourselves at a quiet moment and resume."""


def is_resume_rejected(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "already connected" in text or "resum" in text or "session handle" in text


def parse_seconds(value, default: float = 5.0) -> float:
    """Google sends durations like "12s" or "1.5s"."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    total = getattr(value, "total_seconds", None)
    if callable(total):
        return float(total())
    m = re.match(r"\s*([0-9.]+)\s*s?\s*$", str(value))
    return float(m.group(1)) if m else default


def handshake_status(exc: BaseException) -> int | None:
    """HTTP status if Google refused the connection before it opened."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    m = re.search(r"rejected WebSocket connection: HTTP (\d{3})", str(exc))
    return int(m.group(1)) if m else None


def is_fatal(exc: BaseException) -> bool:
    """Errors that reconnecting won't fix, such as a bad API key or model name."""
    status = handshake_status(exc)
    if status is not None:
        return 400 <= status < 500 and status != 429  # 429 = busy, worth retrying
    text = str(exc).lower()
    code = getattr(exc, "code", None)
    if code in (400, 401, 403, 404):
        return True
    return any(s in text for s in ("api key", "api_key", "permission denied", "not found", "not supported"))


def make_client(cfg: Config, key: str):
    """A Gemini Developer API client that always uses the live API's version,
    whatever the SDK's default or any GOOGLE_GENAI_* environment variables say."""
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=key,
        vertexai=False,
        http_options=types.HttpOptions(api_version=cfg.ai.api_version or "v1beta"),
    )


def format_line(kind: str, text: str, ai_name: str = "Pitchside") -> str:
    """How a line looks when printed in the command line version."""
    if kind == "you":
        return f"You: {text}"
    if kind == "ai":
        return f"{ai_name}: {text}"
    return f"[pitchside] {text}"


@dataclass
class Cue:
    """Something for the voice to react to."""

    text: str
    image: np.ndarray | None = None
    label: str = ""
    expires: float = 0.0


class LiveBuddy:
    """Talks to Gemini Live. Reports what happens through callbacks:

    emit(kind, text)      kind is "you", "ai", "you_partial", "ai_partial", "event", "info" or "notice"
    on_state(state, text) state is "connecting", "live" or "reconnecting"
    on_image(jpeg, label) after each image is sent to the AI
    on_analyst(state, text)  "watching", "limited", "offline" or "off", and what it saw or why
    on_score(text)        the score as read from the scoreboard, like "LUT 1-0 CAR"
    on_box(box)           found where the scoreboard is
    """

    BREAK_NEEDS = 15.0  # seconds of new play before a stoppage is worth a look

    def __init__(
        self,
        cfg: Config,
        buffer: FrameBuffer,
        speaker,
        mic_queue: asyncio.Queue,
        is_paused: Callable[[], bool] = lambda: False,
        client=None,
        say: Callable[[str], None] = print,
        emit: Callable[[str, str], None] | None = None,
        on_state: Callable[[str, str], None] | None = None,
        on_image: Callable[[bytes, str], None] | None = None,
        on_names: Callable[[str, str], None] | None = None,
        on_analyst: Callable[[str, str], None] | None = None,
        on_score: Callable[[str], None] | None = None,
        on_box: Callable[[list], None] | None = None,
        notebook=None,
        footage: Footage | None = None,
        detector: Callable | None = None,
    ):
        self.cfg = cfg
        self.buffer = buffer
        self.speaker = speaker
        self.mic_queue = mic_queue
        self.is_paused = is_paused
        self._show = emit or (
            lambda kind, text: None if kind.endswith("_partial") else say(format_line(kind, text, cfg.ai.name or "Pitchside"))
        )
        self.on_state = on_state or (lambda state, text: say(f"[pitchside] {text}"))
        self.on_image = on_image or (lambda jpeg, label: None)
        self.on_names = on_names or (lambda name, user_name: None)
        self.on_analyst = on_analyst or (lambda state, text: None)
        self.on_score = on_score or (lambda text: None)
        self.on_box = on_box or (lambda box: None)
        self.notebook = notebook
        self.footage = footage or Footage()
        self._detector = detector or (lambda: None)

        self.keeper = ScoreKeeper(self.footage.live_seconds)
        self.memory = MatchMemory(self.keeper)
        self.coach = Coach(
            cfg.stream.tips_every_seconds,
            self.memory,
            weight=notebook.weight if notebook is not None else (lambda topic: 0),
            double_check=cfg.analyst.double_check,
            controller=cfg.ai.controller,
        )
        self.brains = Brains(cfg, self.client, on_status=self._analyst_status)
        self.analyst: Analyst | None = None
        self.scores: ScoreWatch | None = None
        if cfg.analyst.enabled:
            self.analyst = Analyst(
                cfg, self.footage, buffer, self.brains, self.memory, about=self._about, history=self._history
            )
            self.scores = ScoreWatch(
                cfg, buffer, self.brains, self.keeper, self._detector, self._about, is_paused,
                on_change=self._on_score_change, on_unread=self._on_unread_change,
                on_screen=self._on_screen, on_box=self._on_box,
            )
        if notebook is not None and cfg.learning.enabled:
            self.memory.focus, self.memory.focus_topic = notebook.last_focus()

        self._session = None
        self._tasks: set = set()
        self._tool_tasks: dict[str, asyncio.Task] = {}
        self._look_task: asyncio.Task | None = None
        self._checking = False
        self._next_look = 0.0
        self._last_cut = -1e9
        self._last_maybe = -1e9
        self._last_pause_talk = -1e9
        self._talks_ahead: dict[str, asyncio.Task] = {}  # talks prepared shortly before the whistle
        self._last_remark = None  # (remark, when), so a reaction can be matched to it
        self._aside = ""  # something the voice should know, added to the next message
        self.goals_seen = 0
        self.events: asyncio.Queue[GameEvent] = asyncio.Queue(maxsize=50)
        self._cues: asyncio.Queue[Cue] = asyncio.Queue()
        self.policy = FramePolicy(cfg.stream.ambient_every_seconds)
        self._image_lock = asyncio.Lock()
        self.handle: str | None = None
        self._client = client
        self._you = ""
        self._ai = ""
        self._go_away = asyncio.Event()
        self._go_away_deadline = 0.0
        self.resume_retry_wait = 2.0

    # -- called from the capture thread via loop.call_soon_threadsafe ------
    def push_event(self, event: GameEvent) -> None:
        if event.kind is EventKind.SCENE_CUT and self.events.qsize() > 5:
            return  # don't let camera cuts crowd out goals
        if self.events.full():
            try:
                self.events.get_nowait()
            except asyncio.QueueEmpty:
                pass
        self.events.put_nowait(event)

    def emit(self, kind: str, text: str) -> None:
        """Show a line, and keep it in the log so odd comments can be looked into later."""
        if not kind.endswith("_partial"):
            log.info("%s: %s", {"you": "you said", "ai": "it said"}.get(kind, kind), text)
        self._show(kind, text)

    # -- what the AIs know about the player ----------------------------------
    def _learned(self) -> str:
        return self.notebook.for_prompt() if self.notebook is not None and self.cfg.learning.enabled else ""

    def _about(self) -> str:
        """For the analyst and the score reader: who the player is and how they play."""
        bits = [self.cfg.ai.persona.strip()]
        if self.notebook is not None and self.cfg.learning.enabled:
            bits.append(self.notebook.about_player())
        return "\n".join(b for b in bits if b)

    def _history(self) -> str:
        return self.notebook.history_text() if self.notebook is not None and self.cfg.learning.enabled else ""

    # -- connection management ---------------------------------------------
    def client(self):
        if self._client is None:
            key = self.cfg.api_key()
            if not key:
                raise RuntimeError(
                    "No Gemini API key. Set the GEMINI_API_KEY environment variable "
                    "(see the README) or put api_key in config.toml."
                )
            self._client = make_client(self.cfg, key)
        return self._client

    async def run_forever(self) -> None:
        """The voice stays connected here; everything else runs beside it."""
        jobs = [("events", self._watch_events)]
        if self.analyst is not None:
            jobs += [("scoreboard", self.scores.run), ("analyst", self._watch_play), ("coach", self._coach_loop)]
            self.on_analyst("watching", "Waiting for a match to start.")
        else:
            self.on_analyst("off", "")
        helpers = [asyncio.create_task(self._keep_going(name, job), name=name) for name, job in jobs]
        try:
            await self._stay_connected()
        finally:
            running = [*helpers, *self._tasks]
            for task in running:
                task.cancel()
            await asyncio.gather(*running, return_exceptions=True)

    async def _keep_going(self, name: str, job) -> None:
        """A problem in one part is logged and that part restarts. It never takes the voice down."""
        while True:
            try:
                await job()
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("%s had a problem and is starting again", name)
                await asyncio.sleep(5.0)

    async def _stay_connected(self) -> None:
        backoff = 1.0
        failures = 0
        resume_failures = 0
        quiet = False  # planned reconnects don't need announcing
        while True:
            started = time.monotonic()
            resuming = self.handle is not None
            try:
                if failures == 0 and not quiet:
                    self.on_state("connecting", f"Connecting to {self.cfg.ai.model}...")
                match = self.memory.card() if self.memory.story or self.memory.goals else ""
                async with self.client().aio.live.connect(
                    model=self.cfg.ai.model, config=build_connect_config(self.cfg, self.handle, self._learned(), match)
                ) as session:
                    resume_failures = 0
                    if quiet:
                        log.info("reconnected after Google's 10-minute connection limit")
                        self.on_state("live", "")
                    else:
                        log.info("voice connected%s", " again" if resuming else "")
                        self.on_state("live", "Connected" + (" again" if resuming else "") + ". Talk any time.")
                    quiet = False
                    await self.run_session(session)
                raise ConnectionError("session closed")
            except asyncio.CancelledError:
                raise
            except PlannedReconnect:
                quiet = True
                backoff, failures = 1.0, 0
                continue
            except Exception as exc:
                quiet = False
                if resuming and is_resume_rejected(exc):
                    # Google still thinks the old connection owns the conversation.
                    resume_failures += 1
                    log.warning("resuming was refused (%r), attempt %d", exc, resume_failures)
                    if resume_failures == 1:
                        self.on_state("reconnecting", "Reconnecting...")
                        await asyncio.sleep(self.resume_retry_wait)
                    else:
                        self.handle = None
                        resume_failures = 0
                        self.on_state("reconnecting", "Couldn't pick up the old conversation, so starting a fresh one...")
                    continue
                lasted = time.monotonic() - started
                log.warning("live session ended after %.0fs: %r", lasted, exc)
                body = getattr(getattr(exc, "response", None), "body", None)
                if body:
                    log.warning("server said: %s", bytes(body)[:500])
                if lasted > 20:
                    backoff, failures = 1.0, 0
                failures += 1
                if is_fatal(exc) and lasted < 20:
                    raise
                if failures >= 6:
                    raise RuntimeError(f"giving up after repeated connection errors: {exc}") from exc
                self.on_state("reconnecting", f"Connection dropped ({exc}). Reconnecting in {backoff:.0f}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def run_session(self, session) -> None:
        while not self.mic_queue.empty():  # don't send audio from before we connected
            self.mic_queue.get_nowait()
        self._go_away.clear()
        self._session = session
        tasks = [
            asyncio.create_task(self._send_audio(session), name="send_audio"),
            asyncio.create_task(self._send_frames(session), name="send_frames"),
            asyncio.create_task(self._send_cues(session), name="send_cues"),
            asyncio.create_task(self._receive(session), name="receive"),
            asyncio.create_task(self._watch_go_away(), name="go_away"),
        ]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self._session = None
            if self._ai or self._you:
                self._flush(interrupted=True)
            for t in [*tasks, *self._tool_tasks.values()]:
                if not t.done():
                    t.cancel()
            self._tool_tasks.clear()
            await asyncio.gather(*tasks, return_exceptions=True)
        for t in done:
            if t.exception():
                raise t.exception()

    # -- sending -------------------------------------------------------------
    async def _send_audio(self, session) -> None:
        from google.genai import types

        while True:
            chunk = await self.mic_queue.get()
            await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000"))

    async def _send_image(self, session, image_bgr: np.ndarray, label: str = "screenshot") -> None:
        from google.genai import types

        async with self._image_lock:
            await asyncio.sleep(self.policy.gap_wait(time.monotonic()))
            jpeg = encode_jpeg(image_bgr, self.cfg.capture.send_size)
            await session.send_realtime_input(video=types.Blob(data=jpeg, mime_type="image/jpeg"))
            self.policy.record_frame(image_bgr, time.monotonic(), self.is_paused())
        self.on_image(jpeg, label)

    async def _send_text(self, session, text: str) -> None:
        await session.send_realtime_input(text=text)
        self.policy.note_activity(time.monotonic())

    async def _send_frames(self, session) -> None:
        self.policy.schedule_ambient(time.monotonic(), self.is_paused())
        while True:
            await asyncio.sleep(min(0.25, self.policy.seconds_until_next(time.monotonic())))
            now = time.monotonic()
            latest = self.buffer.latest()
            if now < self.policy.next_ambient_t or not self._cues.empty():
                continue  # a goal goes first
            if latest is None or self.policy.ambient_unchanged(latest.frame, now):
                self.policy.schedule_ambient(now, self.is_paused())
                continue
            await self._send_image(session, latest.frame)

    def say(self, text: str, image: np.ndarray | None = None, label: str = "", ttl: float = 12.0) -> None:
        """Give the voice something to react to. Dropped if it can't be sent in time."""
        if self._aside:
            text, self._aside = f"{text}\n({self._aside})", ""
        self._cues.put_nowait(Cue(text, image, label, time.monotonic() + ttl))

    async def _send_cues(self, session) -> None:
        while True:
            cue = await self._cues.get()
            if time.monotonic() > cue.expires:
                log.info("too late to say: %s", cue.text[:120])
                continue
            if cue.image is not None:
                await self._send_image(session, cue.image, cue.label)
            log.info("told the voice: %s", cue.text.replace("\n", " | "))
            await self._send_text(session, cue.text)

    # -- game events ------------------------------------------------------------
    async def _watch_events(self) -> None:
        while True:
            event = await self.events.get()
            if time.monotonic() - event.t > STALE_EVENT_SECONDS:
                continue
            if event.kind is EventKind.SCORE_CHANGED:
                if self.scores is not None:
                    self._spawn(self.scores.hint(event.t))
                else:
                    self._on_unread_change(event.t)
            elif event.kind is EventKind.SCENE_CUT:
                self._last_cut = event.t
                self.policy.next_ambient_t = event.t  # a fresh look soon
            elif event.kind is EventKind.PAUSED:
                self.emit("event", "Game paused")
                self.policy.schedule_ambient(time.monotonic(), True)
                self._spawn(self._on_pause())
            elif event.kind is EventKind.RESUMED:
                self.emit("event", "Game back on")
                self.policy.schedule_ambient(time.monotonic(), False)

    def _on_score_change(self, change: Change, t: float | None, reading: Reading) -> None:
        now = time.monotonic()
        if change.kind == "new_match":
            self._save_match()  # the one that just ended
            self.memory.reset()
            self.coach.reset()
            self._drop_talks_ahead()
        if change.kind in ("first", "new_match"):
            # study play from the kick-off on, not the menus before it
            played = 5.0 if self.keeper.clock is None else self.keeper.clock / self.keeper.speed
            self.memory.last_look_t = reading.t - min(played, Analyst.LONGEST) + Analyst.OVERLAP
        self.memory.note_score()
        self.memory.follow_clock()
        self.on_score(self.keeper.text())
        if change.kind in ("first", "new_match"):
            self.emit("event", f"Watching {self.keeper.text()}")
            self.on_analyst("watching", "Watching the match.")
        elif change.kind == "goal":
            self._on_goal(change, t, now)

    def _on_goal(self, change: Change, t: float | None, now: float) -> None:
        self.goals_seen += change.goals
        side = self.keeper.player_side
        by_player = None if side == "unknown" else change.side == side
        late = t is None or now - t > 20.0
        if t is None:  # nobody saw it change, so it was some time in the last minute
            goal = Goal(now, self.keeper.text(), by_player, missed=True)
        else:  # the scoreboard changes a moment after the ball goes in
            goal = Goal(t - 1.0, self.keeper.text(), by_player, self.keeper.minute_at(t))
        self.memory.add_goal(goal)
        self.emit("event", {True: "Goal! ", False: "They scored. ", None: "Goal. "}[by_player] + self.keeper.text())
        self.coach.goal_scored(now, goal.t)
        card = None if late else make_event_card(
            self.buffer, now, self.cfg.capture.send_size, self.scores.box if self.scores else None
        )
        self.say(goal_cue(goal.score, by_player, None if goal.missed else goal.minute, late), card, "goal card", ttl=15.0)
        self._spawn(self._study_goal(goal))

    def _on_unread_change(self, t: float) -> None:
        """The score box changed and nothing could read it."""
        now = time.monotonic()
        detector = self._detector()
        if detector is not None:
            detector.accept_look(t)
        if now - self._last_maybe < 25.0:
            return
        self._last_maybe = now
        box = self.scores.box if self.scores else (self.cfg.events.score_box or None)
        card = make_event_card(self.buffer, now, self.cfg.capture.send_size, box)
        self.say(maybe_cue(self.keeper.text()), card, "goal card", ttl=8.0)

    def _on_box(self, box: list) -> None:
        self.cfg.events.score_box = list(box)
        self.on_box(box)

    def _on_screen(self, reading: Reading) -> None:
        if reading.screen in ("half_time", "full_time"):
            if self.keeper.score is not None and self.memory.set_stage(reading.screen):
                self.emit("event", "Half-time" if reading.screen == "half_time" else "Full time")
                self.scores.match_over = reading.screen == "full_time"
                self._spawn(self._match_talk(reading.screen))
        elif reading.visible and reading.screen == "live_match":
            self.memory.follow_clock()
            if self.memory.stage == "extra_time":
                self.scores.match_over = False

    async def _read_pause_screen(self) -> Reading | None:
        """What kind of pause is it? Half-time only comes round once, so keep trying."""
        for wait in (0.0, 4.0, 8.0, 15.0):
            await asyncio.sleep(wait)
            if not self.is_paused():
                return None
            reading = await self.scores.look_at_screen()
            if reading is not None:
                return reading
        clock = self.keeper.clock
        if clock is not None and 44 * 60 <= clock <= 50 * 60 and self.memory.stage == "first_half":
            return Reading(time.monotonic(), "half_time")  # nobody could look, but the clock says so
        return None

    async def _on_pause(self) -> None:
        reading = await self._read_pause_screen() if self.scores is not None else None
        if reading is not None and reading.screen == "half_time" and self.memory.stage == "first_half":
            self._on_screen(reading)
        if reading is not None and reading.screen == "live_match" and reading.visible:
            detector = self._detector()
            if detector is not None:
                detector.still_playing()  # just a quiet moment
            return
        if self.memory.stage in ("half_time", "full_time") or not self.cfg.stream.talk_on_pause:
            return
        if reading is not None and reading.screen != "pause_menu":
            return
        now = time.monotonic()
        if not self.memory.story or now - self._last_pause_talk < 60.0:
            return
        await asyncio.sleep(2.0)  # a look-back that's ready goes first
        if not self.is_paused() or self._session is None or time.monotonic() - self.coach.last_remark < 20.0:
            return
        self._last_pause_talk = now
        self.say(pause_cue(self.memory.card()), ttl=6.0)

    # -- the match analyst --------------------------------------------------------
    def _spawn(self, coro) -> None:
        async def safely():
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("a background job had a problem")

        self._keep(asyncio.create_task(safely()))

    def _keep(self, task: asyncio.Task) -> asyncio.Task:
        """Hold on to a background task, so it isn't thrown away early and stops when we do."""
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _analyst_status(self, state: str, text: str) -> None:
        self.on_analyst({"ok": "watching"}.get(state, state), text or "Watching the match.")
        if text:
            self.emit("notice", text)

    def _time_for_a_look(self, now: float) -> bool:
        """Study play when it has just stopped, so whole moves are seen, or when it's been a while."""
        if now < self._next_look or self.keeper.score is None or self.memory.stage == "full_time":
            return False
        new = self.analyst.new_play(now)
        if new < Analyst.MIN_NEW or not self.brains.available("quick", fallback=False):
            return False
        if new >= self.cfg.analyst.every_seconds:
            return True
        return new >= self.BREAK_NEEDS and self._stopped(now)

    def _stopped(self, now: float) -> bool:
        """Is the ball out of play: a pause, a replay, a cutscene?"""
        if self.is_paused():
            return True
        detector = self._detector()
        visible = detector.score_visible(now) if detector is not None else None
        if visible is None:
            return 1.0 < now - self._last_cut < 8.0  # no scoreboard to go by: go by camera cuts
        return not visible

    async def _look(self) -> None:
        look = await self.analyst.look()
        now = time.monotonic()
        if look is None:
            self._next_look = now + 8.0
            return
        for play in look.plays:
            self.coach.add(play)
        self.coach.look_done(now)
        self.memory.note_score()
        if self.brains.state != "offline":
            self.on_analyst("limited" if self.brains.state == "limited" else "watching", look.story)
        # the clip can show something the score box didn't: a missed goal, another match, half-time
        if self.scores.disagrees(look.score) or look.screen in ("half_time", "full_time"):
            for _ in range(3):
                await self.scores.look_at_screen()
                if not self.keeper.unsure:
                    break
                await asyncio.sleep(1.0)

    def _start_look(self) -> asyncio.Task:
        """One look at a time; anyone else who wants one waits for the same answer."""
        if self._look_task is None or self._look_task.done():
            self._look_task = self._keep(asyncio.create_task(self._look()))
        return self._look_task

    async def _watch_play(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if self._time_for_a_look(time.monotonic()):
                await asyncio.shield(self._start_look())

    async def _study_goal(self, goal: Goal) -> None:
        await asyncio.sleep(max(0.0, goal.t + 4.5 - time.monotonic()))  # include the moments after it
        play = await self.analyst.goal(goal)
        if play is None or goal not in self.memory.goals:  # unclear, or the match is over
            return
        self.memory.add_goal_play(play)
        if self.coach.volunteers:
            self.coach.goal_review(play, goal.by_player, time.monotonic())

    async def _double_check(self, play, tier: str = "smart") -> None:
        try:
            if not self.cfg.analyst.double_check:
                play.checked, play.shots = True, []
                ok = True
            else:
                ok = await self.analyst.check(play, tier)
                if ok is None:
                    play.shots = []  # nobody could check it, so it's never used
            if ok and tier == "smart":
                self.coach.confirmed(play, time.monotonic())
        finally:
            self._checking = False

    def _calm(self, now: float) -> bool:
        return self._stopped(now)

    def _busy(self, now: float) -> bool:
        return self.speaker.playing or bool(self._ai) or now - self.policy.last_activity_t < 4.0

    async def _coach_loop(self) -> None:
        while True:
            await asyncio.sleep(0.4)
            now = time.monotonic()
            self._prepare_talk(now)
            if self._session is not None:
                remark = self.coach.pick(now, self._calm(now), self._busy(now), self.is_paused())
                if remark is not None:
                    self.coach.said(remark, now)
                    self._last_remark = (remark, now)
                    self.say(self.coach.brief(remark, now), ttl=10.0)
                    continue
            if not self._checking:
                play, tier = self.coach.next_to_check(now), "smart"
                if play is None and self.brains.available("quick", fallback=False):
                    # nothing urgent: check the rest too, cheaply, so half-time has facts to go on
                    play, tier = self.memory.unchecked(now, self.coach.CHECK_OLDEST), "quick"
                if play is not None:
                    self._checking = True
                    self._spawn(self._double_check(play, tier))

    TALK_AHEAD = {"first_half": ("half_time", 43), "second_half": ("full_time", 88)}

    def _prepare_talk(self, now: float) -> None:
        """Get the talk ready just before the whistle: most people skip through the break,
        and thinking it up takes a while."""
        stage, minute = self.TALK_AHEAD.get(self.memory.stage, ("", 0))
        if not stage or stage in self._talks_ahead or not self.cfg.analyst.match_talks:
            return
        if (self.keeper.minute_at(now) or 0) >= minute:
            score = self.keeper.score

            async def prepare():
                return score, await self.analyst.talk(stage)

            self._talks_ahead[stage] = self._keep(asyncio.create_task(prepare()))

    def _drop_talks_ahead(self) -> None:
        for task in self._talks_ahead.values():
            task.cancel()
        self._talks_ahead.clear()

    async def _match_talk(self, stage: str) -> None:
        """Half-time or full-time: have a proper word."""
        talk = None
        wanted = self.cfg.analyst.match_talks
        if wanted:
            self.coach.preparing_talk(time.monotonic())
        ahead = self._talks_ahead.pop(stage, None)
        if ahead is not None:
            try:
                score, talk = await ahead
                if score != self.keeper.score:
                    talk = None  # there was a goal after it was prepared
            except Exception:
                log.exception("preparing the talk")
        if talk is None:  # study what's left, then think of something
            if self.analyst.new_play(time.monotonic()) >= Analyst.MIN_NEW:
                await asyncio.shield(self._start_look())
            if wanted or stage == "full_time":
                talk = await self.analyst.talk(stage)
        if wanted:
            self.coach.match_talk(stage, talk, time.monotonic())
            if talk is None and self.memory.story:
                self.say(stage_cue(stage, self.memory.card()), ttl=30.0)  # the voice does it from the notes
        if stage == "full_time":
            self._save_match(talk)

    def _save_match(self, talk: dict | None = None) -> None:
        """Keep a line about the match for next time, once."""
        if self.memory.saved or self.notebook is None:
            return
        record = self.memory.record()
        if record is None:
            return
        self.memory.saved = True
        if talk and talk.get("problem"):
            record["focus"] = talk.get("do_this") or talk["problem"]
            record["focus_topic"] = talk.get("topic", "other")
        elif self.memory.focus:
            record["focus"], record["focus_topic"] = self.memory.focus, self.memory.focus_topic
        if self.notebook.add_match(record, replace_last=self.memory.saved_too_soon):
            log.info("saved this match: %s", record)

    def finish(self) -> str:
        """At the end of a session: save the match, and say what was done."""
        self._save_match()
        if self.analyst is None:
            return ""
        text = (
            f"This session: {self.goals_seen} goal{'s' if self.goals_seen != 1 else ''} read from the scoreboard, "
            f"{self.analyst.looks} looks at play, {self.analyst.checks} plays double-checked "
            f"({self.analyst.confirmed} held up). {self.brains.summary().capitalize()}."
        )
        log.info(text)
        return text

    async def match_facts(self) -> dict:
        """What the voice gets when it asks about the match. Quick: it's all kept up to date."""
        if self.analyst is None:
            return {"analyst": "off", "note": "Only your own small pictures are available, so be careful what you claim."}
        now = time.monotonic()
        offline = self.brains.state == "offline" or not self.brains.available("quick")
        if self.keeper.score is not None and not offline and self.analyst.new_play(now) >= Analyst.MIN_NEW:
            try:  # include the last few seconds, but don't keep them waiting
                await asyncio.wait_for(asyncio.shield(self._start_look()), timeout=6.0)
            except asyncio.TimeoutError:
                pass
        now = time.monotonic()
        facts = {"match": self.memory.card(now)}
        seen = self.memory.last_look_t
        if seen is None:
            facts["note"] = "No play has been studied yet, so there's nothing to say about how they're playing."
        else:
            facts["play_studied_up_to"] = ago(now - seen)
        if offline:
            why = self.brains.state_text or "Google's AI isn't answering right now."
            facts["analyst"] = f"Not available: {why}"
            facts["note"] = (
                "Nobody has watched the play since then. Be open about that: you can talk about what was seen "
                "before, but not about what's happened after it."
            )
        return facts

    # -- learning -----------------------------------------------------------------
    def feedback(self, comment: str, liked: bool) -> None:
        """You pressed Good call / Not useful in the app (runs on the engine's loop)."""
        if self.notebook is not None and self.cfg.learning.enabled and comment:
            self.notebook.add(f'"{comment[:160]}"', "liked" if liked else "disliked")
        self._rate_last_remark(liked)
        if not liked:
            self._aside = "They didn't find your last comment useful. Don't mention that, just steer away from that kind."

    def _rate_last_remark(self, liked: bool) -> None:
        """Count a reaction for the kind of advice it was about, if the last remark was advice."""
        if self._last_remark is None or self.notebook is None:
            return
        remark, when = self._last_remark
        if time.monotonic() - when <= 120.0:
            self.notebook.rate(remark.topic, liked)
            log.info("%s for advice about %s", "good call" if liked else "not useful", remark.topic)
            self._last_remark = None

    async def _watch_go_away(self) -> None:
        """After Google's warning, wait for a quiet moment (or the deadline),
        then end this connection so _stay_connected resumes on a fresh one."""
        await self._go_away.wait()
        while time.monotonic() < self._go_away_deadline and (self.speaker.playing or self._ai):
            await asyncio.sleep(0.1)
        raise PlannedReconnect()

    # -- receiving -----------------------------------------------------------
    async def _receive(self, session) -> None:
        while True:
            got_any = False
            async for msg in session.receive():
                got_any = True
                self.handle_message(msg)
                call = getattr(msg, "tool_call", None)
                if call is not None:
                    self._start_tool_call(session, call)
                cancelled = getattr(msg, "tool_call_cancellation", None)
                for call_id in getattr(cancelled, "ids", None) or []:
                    task = self._tool_tasks.pop(call_id, None)
                    if task is not None:
                        task.cancel()
            if not got_any:
                raise ConnectionError("the server closed the session")

    def _start_tool_call(self, session, tool_call) -> None:
        """Answer in the background, so the voice can still be heard and interrupted meanwhile."""
        for call in tool_call.function_calls or []:
            task = asyncio.create_task(self._answer_tool_call(session, call))
            key = call.id or str(id(task))
            self._tool_tasks[key] = task
            task.add_done_callback(lambda _, key=key: self._tool_tasks.pop(key, None))

    async def _answer_tool_call(self, session, call) -> None:
        from google.genai import types

        extra = {}
        try:
            if call.name == FACTS_TOOL:
                result = await self.match_facts()
            elif call.name == HOW_TO_TOOL:
                situation = str((call.args or {}).get("situation") or "")
                result = {"buttons": controls_text(self.cfg.ai.controller)}
                tip = tip_for(situation, self.cfg.ai.controller)
                if tip:
                    result["know_how"] = tip
            elif call.name == REMEMBER_TOOL:
                result = {"saved": self._remember_note(call.args or {})}
                extra["scheduling"] = types.FunctionResponseScheduling.SILENT
            elif call.name == SET_NAMES_TOOL:
                result = self._set_names(call.args or {})
            else:
                result = {"error": f"unknown function {call.name}"}
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("answering %s", call.name)
            result = {"error": "that didn't work"}
        try:
            await session.send_tool_response(
                function_responses=[types.FunctionResponse(id=call.id, name=call.name, response=result, **extra)]
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("couldn't answer %s: %r", call.name, exc)  # the connection has gone; _receive deals with it

    def _remember_note(self, args: dict) -> bool:
        note, kind = str(args.get("note") or ""), str(args.get("kind") or "player")
        if self.notebook is None or not self.cfg.learning.enabled:
            return False
        saved = self.notebook.add(note, kind)
        if kind in ("liked", "disliked"):
            self._rate_last_remark(kind == "liked")
        elif kind == "focus" and note:
            self.memory.focus, self.memory.focus_topic = note, ""
        if saved:
            self.emit("info", f"Learned: {note}")
        return saved

    def _set_names(self, args: dict) -> dict:
        new_name, new_user = clean_name(args.get("assistant_name")), clean_name(args.get("user_name"))
        if new_name:
            self.cfg.ai.name = new_name
        if new_user:
            self.cfg.ai.user_name = new_user
        if new_name or new_user:
            self.on_names(self.cfg.ai.name, self.cfg.ai.user_name)
        return {
            "saved": bool(new_name or new_user),
            "your_name": self.cfg.ai.name,
            "user_name": self.cfg.ai.user_name or "(not set)",
        }

    def _flush(self, interrupted: bool = False) -> None:
        if self._you.strip():
            self.emit("you", self._you.strip())
        if self._ai.strip():
            self.emit("ai", self._ai.strip() + (" [cut off]" if interrupted else ""))
        self._you = self._ai = ""

    def handle_message(self, msg) -> None:
        update = getattr(msg, "session_resumption_update", None)
        if update is not None and update.resumable and update.new_handle:
            self.handle = update.new_handle

        go_away = getattr(msg, "go_away", None)
        if go_away is not None and not self._go_away.is_set():
            left = parse_seconds(getattr(go_away, "time_left", None))
            log.info("Google will close this connection in %.1fs; reconnecting at a quiet moment", left)
            self._go_away_deadline = time.monotonic() + max(0.0, left - 1.5)
            self._go_away.set()

        sc = getattr(msg, "server_content", None)
        if sc is None:
            return
        now = time.monotonic()
        if sc.interrupted:
            self.speaker.clear()
            self._flush(interrupted=True)
        if sc.input_transcription is not None and sc.input_transcription.text:
            self._you += sc.input_transcription.text
            self.policy.note_activity(now)
            self.emit("you_partial", self._you.strip())
        if sc.output_transcription is not None and sc.output_transcription.text:
            if self._you.strip() and not self._ai:
                self.emit("you", self._you.strip())  # you've finished; it's answering
                self._you = ""
            self._ai += sc.output_transcription.text
            self.emit("ai_partial", self._ai.strip())
        if sc.model_turn is not None and sc.model_turn.parts:
            for part in sc.model_turn.parts:
                data = part.inline_data.data if part.inline_data is not None else None
                if data:
                    self.speaker.write(data)
                    self.policy.note_activity(now)
        if sc.turn_complete:
            self._flush()
