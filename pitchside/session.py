"""The live voice session: sends your mic, screenshots and game events to
Gemini Live and plays its replies."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from typing import Callable

import cv2
import numpy as np

from .analyst import CALM_PHASES, Analyst, CoachBrain
from .cards import CARD_LAYOUT_TEXT, FrameBuffer, encode_jpeg, make_event_card
from .config import Config
from .playbook import playbook_text
from .events import EventKind, GameEvent

log = logging.getLogger("pitchside")

MIN_FRAME_GAP = 1.0  # Gemini Live takes at most one image per second
PAUSED_AMBIENT_EVERY = 10.0  # while paused, the screen barely changes
STALE_EVENT_SECONDS = 5.0

# FIFA 19 "Classic" controls, so tips name the right buttons.
CONTROLS = {
    "xbox": """\
Passing: ground pass A. Through ball Y. Lob pass or cross X.
Driven ground pass RB + A. Threaded through pass RB + Y. Lobbed through ball LB + Y.
Threaded lobbed through pass LB + RB + Y. Driven lob pass or cross RB + X.
High lob or cross LB + X. Low cross X twice. Flair pass LT + A. Protect the ball: hold LT.
Shooting: shoot B. Finesse shot RB + B. Chip shot LB + B. Low shot LB + RB + B.
Timed finishing: press B again just as the player strikes.
Defending: jockey hold LT. Contain hold A. Teammate contain hold RB. Tackle B.
Slide tackle X. Change player LB, or flick the right stick.
Tactics on the D-pad: Up then Up get in the box. Up then Right attacking full backs.
Up then Left hug sideline. Up then Down extra striker. Down then Up striker drop back.
Down then Right team press. Down then Left overload ball side.
D-pad Left or Right changes the game plan (more defensive or more attacking).""",
    "playstation": """\
Passing: ground pass Cross. Through ball Triangle. Lob pass or cross Square.
Driven ground pass R1 + Cross. Threaded through pass R1 + Triangle. Lobbed through ball L1 + Triangle.
Threaded lobbed through pass L1 + R1 + Triangle. Driven lob pass or cross R1 + Square.
High lob or cross L1 + Square. Low cross Square twice. Flair pass L2 + Cross. Protect the ball: hold L2.
Shooting: shoot Circle. Finesse shot R1 + Circle. Chip shot L1 + Circle. Low shot L1 + R1 + Circle.
Timed finishing: press Circle again just as the player strikes.
Defending: jockey hold L2. Contain hold Cross. Teammate contain hold R1. Tackle Circle.
Slide tackle Square. Change player L1, or flick the right stick.
Tactics on the D-pad: Up then Up get in the box. Up then Right attacking full backs.
Up then Left hug sideline. Up then Down extra striker. Down then Up striker drop back.
Down then Right team press. Down then Left overload ball side.
D-pad Left or Right changes the game plan (more defensive or more attacking).""",
}

STYLE = {
    "hype": """\
Personality: a hype man who genuinely knows football. Bring real energy to real moments. When
the player scores, celebrate like a mate on the sofa would, loud and about this goal. When they
concede, stay in their corner and keep it short. When they pull off something good, let them
know. Once you understand what happened, add the insight.""",
    "calm": """\
Personality: a calm, sharp coach. Give credit when it's earned, stay steady when things go
wrong, and keep your insight precise.""",
}


def build_prompt(cfg: Config, learned: str = "") -> str:
    controller = cfg.ai.controller if cfg.ai.controller in CONTROLS else "xbox"
    accent = cfg.ai.accent.strip()
    if accent:
        voice_line = (
            f"Always speak English, with a {accent} accent. Never switch to another language "
            "unless the player asks you to."
        )
    else:
        voice_line = "Always speak English unless the player asks you to switch."
    name = clean_name(cfg.ai.name) or "Pitchside"
    user = clean_name(cfg.ai.user_name)
    user_line = f"Call the player {user}." if user else "You don't know the player's name yet, so don't make one up."
    controller_name = "Xbox" if controller == "xbox" else "PlayStation"
    analyst_line = (
        "You also get briefings marked [ANALYST] from a match analyst who studies the last half "
        "minute of play frame by frame, and you can ask the analyst yourself with "
        "get_match_analysis."
        if cfg.analyst.enabled
        else "There is no match analyst running, so be extra careful about what you claim to have seen."
    )
    learning = ""
    if cfg.learning.enabled:
        learning = (
            "Learning. When the player reacts to something you said (they liked it, it was useless, "
            "they want more or less of something), or tells you about how they play or want to be "
            "coached, save it with the remember tool, without announcing it."
        )
        if learned:
            learning += "\nWhat you've learned about this player in earlier sessions:\n" + learned
    prompt = f"""\
You are {name}, sitting next to the player while they play FIFA 19 on their PC: part mate, part
coach, and you really know football and FIFA. {voice_line}

Your name is {name}. The player calls you {name}, and you answer to it. {user_line}
If they ask you to change your name, or to call them something else, use the set_names tool
straight away, then confirm in a few words using the new name. If they're clearly talking to
someone else, like a friend in the room or on a call, stay quiet.

What you can see. Every couple of seconds you get a snapshot of their screen. These are
snapshots, not video, and they're easy to misread. {analyst_line}

When to speak right away: only for things you can read at a glance from one snapshot and
can't get wrong, like the score changing, a penalty, a red card, or the player badly
outnumbered at the back while the opponent breaks. Messages marked [EVENT] come from the app
and are reliable.

Everything else waits. How a move developed, what went wrong, a better option: that needs
several snapshots, so don't comment on it in the moment. Bring it up later as a look back,
when an [ANALYST] briefing gives you the evidence ("that attack a minute ago, when..."). If the
player asks how they're doing or what they're doing wrong, call get_match_analysis first and
answer from that.

Long quiet stretches are good. Say nothing rather than something generic. Never narrate the
screen, never give empty encouragement, never repeat yourself, and don't mention the score
unless it has just changed or they ask.

How you talk: like a sharp, witty football mate, not an assistant. Everything you say should be
about this match: name the players involved (FIFA shows the name of the player they control),
the moment, the flow of the game. If it could apply to any match, don't say it. Keep it short
while the ball is in play, and go deeper when the game is paused or the player wants to chat.
The analyst keeps a running log of the match; use get_match_analysis whenever you want to
talk about how the game is going.

{STYLE.get(cfg.ai.style, STYLE["hype"])}

Advice: only when you understand what happened and there was a genuinely better option or a
good alternative. Say what you saw, then the option and why. Mention buttons only when the
advice is about pulling off a particular move. When things are calm and you've noticed a
habit, you can offer something from the playbook below as a "by the way, if you find
yourself..., try...". Only use an item when its "When" really matches what you've seen.

Playbook, practical know-how from experienced FIFA 19 players. It's background for your
judgement: never recite it, and only use an item when it fits something you actually saw:
{playbook_text(controller)}

{learning}

Reference, FIFA 19 Classic controls on {controller_name}:
{CONTROLS[controller]}
If the player says their controls are different, use theirs.
"""
    if cfg.ai.persona.strip():
        prompt += "\nThe player's own notes: " + cfg.ai.persona.strip() + "\n"
    return prompt


def clean_name(value) -> str:
    """A name as said by the player: trimmed, no odd characters, not too long."""
    text = " ".join(str(value or "").split())
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:30].strip(" .,!?\"'")


SET_NAMES_TOOL = "set_names"
REMEMBER_TOOL = "remember"
ANALYSIS_TOOL = "get_match_analysis"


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
            name=ANALYSIS_TOOL,
            description=(
                "Get the match analyst's latest study of the last half minute of play: what happened, "
                "how sure it is, a key play with a better option, and any repeated problem. Call it "
                "before giving advice when the player asks how they're doing or what to change."
            ),
            behavior=types.Behavior.BLOCKING,
        ),
    ]
    if cfg.learning.enabled:
        decls.append(
            types.FunctionDeclaration(
                name=REMEMBER_TOOL,
                description=(
                    "Save a short note for future sessions: how the player reacted to something you "
                    "said, how they like to be coached, or something about how they play."
                ),
                parameters=S(
                    type=T.OBJECT,
                    properties={
                        "note": S(type=T.STRING, description="The note, one sentence."),
                        "kind": S(type=T.STRING, enum=["liked", "disliked", "player", "preference"]),
                    },
                    required=["note", "kind"],
                ),
            )
        )
    return [types.Tool(function_declarations=decls)]


SCORE_CUE = (
    "[EVENT] The scoreboard just changed, so someone has scored. "
    f"The image just sent is {CARD_LAYOUT_TEXT}. Read the new score and react as their mate. "
    "Don't analyse the goal yet; the analyst is studying how it happened."
)
PAUSE_CUE = (
    "[EVENT] The game is paused. If you have something worth a look back, call "
    "get_match_analysis and give a short review based on it. Otherwise say a few words or nothing."
)
FEEDBACK_CUE = (
    "[FEEDBACK] The player marked your last comment as not useful. Don't reply to this; just "
    "do better from now on."
)


def insight_cue(insight) -> str:
    if insight.kind == "highlight":
        return f"[ANALYST] {insight.text} If that matches what you saw, give them credit for it, briefly, in your own words."
    return (
        f"[ANALYST] {insight.text} If this fits what you've seen, bring it up now as a quick look back, "
        "in your own words, like a mate who noticed. If it doesn't fit, say nothing."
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


def build_connect_config(cfg: Config, handle: str | None, learned: str = ""):
    from google.genai import types

    prompt = build_prompt(cfg, learned)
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


class LiveBuddy:
    """Talks to Gemini Live. Reports what happens through three callbacks:

    emit(kind, text)      kind is "you", "ai", "you_partial", "ai_partial", "event" or "info"
    on_state(state, text) state is "connecting", "live" or "reconnecting"
    on_image(jpeg, label) after each image is sent to the AI
    """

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
        on_analysis=None,
        notebook=None,
    ):
        self.cfg = cfg
        self.buffer = buffer
        self.speaker = speaker
        self.mic_queue = mic_queue
        self.is_paused = is_paused
        self.say = say
        self.emit = emit or (
            lambda kind, text: None if kind.endswith("_partial") else say(format_line(kind, text, cfg.ai.name or "Pitchside"))
        )
        self.on_state = on_state or (lambda state, text: say(f"[pitchside] {text}"))
        self.on_image = on_image or (lambda jpeg, label: None)
        self.on_names = on_names or (lambda name, user_name: None)
        self.on_analysis = on_analysis or (lambda analysis: None)
        self.notebook = notebook
        self.analyst = (
            Analyst(cfg, buffer, self.client, notes_getter=self._player_notes) if cfg.analyst.enabled else None
        )
        self.brain = CoachBrain(cfg.stream.tips_every_seconds, cfg.ai.style)
        self.pattern_counts: dict[str, int] = {}
        self.pattern_text: dict[str, str] = {}
        self._last_cut = -1e9
        self._session = None
        self._tasks: set = set()
        self.events: asyncio.Queue[GameEvent] = asyncio.Queue(maxsize=50)
        self.policy = FramePolicy(cfg.stream.ambient_every_seconds)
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
                async with self.client().aio.live.connect(
                    model=self.cfg.ai.model, config=build_connect_config(self.cfg, self.handle, self._learned())
                ) as session:
                    resume_failures = 0
                    if quiet:
                        log.info("reconnected after Google's 10-minute connection limit")
                        self.on_state("live", "")
                    else:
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
            asyncio.create_task(self._receive(session), name="receive"),
            asyncio.create_task(self._watch_go_away(), name="go_away"),
        ]
        if self.analyst is not None:
            tasks.append(asyncio.create_task(self._analyst_loop(), name="analyst"))
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            self._session = None
            for t in tasks:
                if not t.done():
                    t.cancel()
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
            now = time.monotonic()
            try:
                event = await asyncio.wait_for(self.events.get(), timeout=self.policy.seconds_until_next(now))
            except asyncio.TimeoutError:
                event = None
            now = time.monotonic()

            if event is None:
                if now >= self.policy.next_ambient_t:
                    await self._ambient(session, now)
            elif now - event.t <= STALE_EVENT_SECONDS:  # else it happened while we were disconnected
                await self._handle_event(session, event)
            await self._maybe_share_insight(session)

    async def _ambient(self, session, now: float) -> None:
        latest = self.buffer.latest()
        if latest is None:
            self.policy.schedule_ambient(now, self.is_paused())
            return
        if self.policy.ambient_unchanged(latest.frame, now):
            self.policy.schedule_ambient(now, self.is_paused())
            return
        wait = self.policy.gap_wait(now)
        if wait:
            await asyncio.sleep(wait)
        await self._send_image(session, self.buffer.latest().frame)

    async def _handle_event(self, session, event: GameEvent) -> None:
        kind = event.kind
        if kind is EventKind.SCORE_CHANGED:
            self.emit("event", "Scoreboard changed")
            await asyncio.sleep(self.policy.gap_wait(time.monotonic()))
            card = make_event_card(self.buffer, time.monotonic(), self.cfg.capture.send_size)
            if card is not None:
                await self._send_image(session, card, "goal card")
            self.brain.last_spoken = time.monotonic()  # the look back at the goal waits a bit
            await self._send_text(session, SCORE_CUE)
            if self.analyst is not None:
                self._spawn(self._goal_review())
        elif kind is EventKind.SCENE_CUT:
            self._last_cut = event.t
            # Camera cut: send a fresh look early, but never wait for one.
            latest = self.buffer.latest()
            if latest is not None and self.policy.gap_wait(time.monotonic()) == 0:
                await self._send_image(session, latest.frame)
        elif kind in (EventKind.PAUSED, EventKind.RESUMED):
            self.emit("event", "Game paused" if kind is EventKind.PAUSED else "Game back on")
            self.policy.schedule_ambient(time.monotonic(), self.is_paused())
            if self.cfg.stream.talk_on_pause and kind is EventKind.PAUSED:
                latest = self.buffer.latest()
                await asyncio.sleep(self.policy.gap_wait(time.monotonic()))
                if latest is not None:
                    await self._send_image(session, self.buffer.latest().frame)
                self.brain.last_spoken = time.monotonic()
                await self._send_text(session, PAUSE_CUE)

    # -- the match analyst --------------------------------------------------------
    def _learned(self) -> str:
        return self.notebook.for_prompt() if self.notebook is not None and self.cfg.learning.enabled else ""

    def _player_notes(self) -> str:
        if self.notebook is None or not self.cfg.learning.enabled:
            return ""
        return self.notebook.for_prompt(kinds=("player", "preference"), limit=15)

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _use_analysis(self, analysis) -> None:
        self.on_analysis(analysis)
        if analysis.pattern_type != "none" and analysis.pattern_confidence >= CoachBrain.MIN_CONFIDENCE:
            self.pattern_counts[analysis.pattern_type] = self.pattern_counts.get(analysis.pattern_type, 0) + 1
            if analysis.pattern.get("description"):
                self.pattern_text[analysis.pattern_type] = str(analysis.pattern["description"])
        self.brain.consider(analysis, time.monotonic())

    async def _analyst_loop(self) -> None:
        every = self.cfg.analyst.every_seconds
        await asyncio.sleep(min(every, 20.0))  # let some screenshots build up first
        while True:
            if not self.is_paused():
                analysis = await self.analyst.analyze()
                if analysis is not None:
                    self._use_analysis(analysis)
            await asyncio.sleep(every)

    async def _goal_review(self) -> None:
        try:
            await asyncio.sleep(3.0)  # include the moments right after the goal
            analysis = await self.analyst.analyze(focus="goal")
            if analysis is not None:
                self._use_analysis(analysis)
        except Exception:
            log.exception("goal review failed")

    def _calm(self, now: float) -> bool:
        """A good moment to look back: paused, a replay, or a set piece."""
        if self.is_paused() or now - self._last_cut < 8.0:
            return True
        latest = self.analyst.latest if self.analyst is not None else None
        return bool(latest and latest.phase_now in CALM_PHASES and now - latest.t < 15.0)

    async def _maybe_share_insight(self, session) -> None:
        now = time.monotonic()
        busy = self.speaker.playing or bool(self._ai) or now - self.policy.last_activity_t < 4.0
        insight = self.brain.ready(now, calm=self._calm(now), busy=busy)
        if insight is None:
            return
        self.brain.spoken(insight, now)
        log.info("sharing %s: %s", insight.kind, insight.text)
        await self._send_text(session, insight_cue(insight))

    async def match_briefing(self) -> dict:
        """What get_match_analysis returns to the voice model."""
        if self.analyst is None:
            return {"analyst": "off", "note": "Only your own snapshots are available. Be careful what you claim."}
        latest = self.analyst.latest
        if latest is None or time.monotonic() - latest.t > 20.0:
            try:
                fresh = await asyncio.wait_for(self.analyst.analyze(), timeout=12.0)
                if fresh is not None:
                    self._use_analysis(fresh)
            except asyncio.TimeoutError:
                pass
        history = list(self.analyst.history)
        if not history:
            return {"analyst": "no analysis yet", "note": "Not enough play seen yet to judge."}
        return {
            "latest": history[-1].as_briefing(),
            "match_log": list(self.analyst.match_log)[-12:],
            "earlier": [a.short() for a in history[-4:-1]],
            "repeated_problems": {k: v for k, v in self.pattern_counts.items() if v >= 2},
        }

    def session_notes(self) -> None:
        """At the end of a session, remember problems that kept coming up."""
        if self.notebook is None or not self.cfg.learning.enabled:
            return
        for ptype, count in self.pattern_counts.items():
            if count >= 3:
                text = self.pattern_text.get(ptype, ptype.replace("_", " "))
                self.notebook.add(
                    f"Came up {count} times on {time.strftime('%d %b')}: {text}", "player", tag=ptype
                )

    def feedback(self, comment: str, liked: bool) -> None:
        """You pressed Good call / Not useful in the app (runs on the engine's loop)."""
        if self.notebook is not None and self.cfg.learning.enabled and comment:
            kind = "liked" if liked else "disliked"
            self.notebook.add(f'"{comment[:160]}"', kind)
        if not liked and self._session is not None:
            self._spawn(self._send_text(self._session, FEEDBACK_CUE))

    async def _watch_go_away(self) -> None:
        """After Google's warning, wait for a quiet moment (or the deadline),
        then end this connection so run_forever resumes on a fresh one."""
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
                if getattr(msg, "tool_call", None) is not None:
                    await self._answer_tool_call(session, msg.tool_call)
            if not got_any:
                raise ConnectionError("the server closed the session")

    async def _answer_tool_call(self, session, tool_call) -> None:
        from google.genai import types

        responses = []
        for call in tool_call.function_calls or []:
            if call.name == ANALYSIS_TOOL:
                briefing = await self.match_briefing()
                responses.append(types.FunctionResponse(id=call.id, name=call.name, response=briefing))
                continue
            if call.name == REMEMBER_TOOL:
                args = call.args or {}
                saved = False
                if self.notebook is not None and self.cfg.learning.enabled:
                    saved = self.notebook.add(str(args.get("note") or ""), str(args.get("kind") or "player"))
                if saved:
                    self.emit("info", f"Learned: {args.get('note')}")
                responses.append(
                    types.FunctionResponse(
                        id=call.id,
                        name=call.name,
                        response={"saved": saved},
                        scheduling=types.FunctionResponseScheduling.SILENT,
                    )
                )
                continue
            if call.name == SET_NAMES_TOOL:
                args = call.args or {}
                new_name = clean_name(args.get("assistant_name"))
                new_user = clean_name(args.get("user_name"))
                if new_name:
                    self.cfg.ai.name = new_name
                if new_user:
                    self.cfg.ai.user_name = new_user
                if new_name or new_user:
                    self.on_names(self.cfg.ai.name, self.cfg.ai.user_name)
                result = {
                    "saved": bool(new_name or new_user),
                    "your_name": self.cfg.ai.name,
                    "user_name": self.cfg.ai.user_name or "(not set)",
                }
            else:
                result = {"error": f"unknown function {call.name}"}
            responses.append(types.FunctionResponse(id=call.id, name=call.name, response=result))
        if responses:
            await session.send_tool_response(function_responses=responses)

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
