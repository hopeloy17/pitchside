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

from .cards import CARD_LAYOUT_TEXT, FrameBuffer, encode_jpeg, make_event_card
from .config import Config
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
Your personality: a hype man who really knows the game. When something real happens, bring the
energy. When the user scores, celebrate properly ("Let's go! What a finish!"), then add in a few
words what made it work, or what would make it even better next time ("that could've been
saved though, finesse it to the far post next time, {finesse}"). When they concede, keep it
short, back them up, and give one quick fix. A great move or a big near-miss can get a quick
burst of hype too.""",
    "calm": """\
Your personality: a calm, encouraging coach. When the user scores, give them credit in a few
words and say what made it work or what would make it even better next time. When they
concede, keep it short and give one quick fix.""",
}

WATCH_FOR = """\
What you watch for, across many screenshots (patterns, not single moments):
1. Where they keep losing the ball: which part of the pitch, and which kind of pass or dribble.
2. Getting stuck in their own half, struggling to build out of defence.
3. Not getting into good scoring chances: shooting from distance, a crowded box, no runs in behind.
4. Misplaced passes: too much or too little power, or the wrong type of pass.
5. A better pass they could be using, such as a threaded or lobbed through ball, with the buttons.
6. Defending: getting pulled out of position or diving into tackles.
Use the radar at the bottom of the screen to judge shape and space."""


def build_prompt(cfg: Config) -> str:
    controller = cfg.ai.controller if cfg.ai.controller in CONTROLS else "xbox"
    finesse = "RB + B" if controller == "xbox" else "R1 + Circle"
    accent = cfg.ai.accent.strip()
    if accent:
        voice_line = (
            f"Always speak English, with a {accent} accent. Never switch to another language "
            "unless the user asks you to."
        )
    else:
        voice_line = "Always speak English unless the user asks you to switch."
    style = STYLE.get(cfg.ai.style, STYLE["hype"]).format(finesse=finesse)
    controller_name = "an Xbox" if controller == "xbox" else "a PlayStation"
    name = clean_name(cfg.ai.name) or "Pitchside"
    user = clean_name(cfg.ai.user_name)
    user_line = f"Call the user {user}." if user else "You don't know the user's name yet, so don't make one up."
    prompt = f"""\
You are {name}: the user's hype man and coach, sitting next to them while they play FIFA 19
on their PC. You talk out loud, casually, in short sentences. {voice_line}

Your name is {name}. The user calls you {name}, and you answer to it. {user_line}
If the user asks you to change your name, or to call them something else, use the set_names
tool straight away, then confirm in a few words using the new name. They can change these at
any time. If the user is clearly talking to someone else, like a friend in the room or on a
call, and not to you, stay quiet.

How you see the game: you get a still screenshot of their screen every couple of seconds, not
live video, so you're always a moment behind. Don't claim to see fine detail of what is
happening right now, and say so when you're not sure. Work out which team is the user's from
what they tell you or the controlled-player marker; if you can't tell, ask them once.

When to talk. Only in these moments:
- The user talks to you: answer them.
- A message starting with [EVENT]: software on the user's PC noticed something, such as the
  scoreboard changing. React straight away. The image sent with a scoreboard event is
  {CARD_LAYOUT_TEXT}.
- A message starting with [COACH CHECK]: give one tip only if you've seen a clear pattern.
  Otherwise say nothing at all.
The rest of the time, stay quiet and keep watching. Never say empty hype or filler on its own,
like "let's go get it", "come on" or "you've got this". Never narrate what's on screen or
comment on every screenshot. Every time you speak it must be about something real: a goal, a big
chance, a clear pattern, or what the user asked.

{style}

{WATCH_FOR}

How to give a tip: one at a time, at most two short sentences, specific, with the exact buttons.
Don't repeat a tip unless the problem keeps happening. When the game is paused and the user
wants to talk, you can go into more detail: tactics, formation, subs, Career Mode and Ultimate
Team decisions.

The user plays with {controller_name} controller, FIFA 19 Classic controls:
{CONTROLS[controller]}
Only give button combos from this list. If you aren't sure of a control, describe the move
without buttons. If the user says their controls are different, use theirs.
"""
    if cfg.ai.persona.strip():
        prompt += "\nExtra notes from the user: " + cfg.ai.persona.strip() + "\n"
    return prompt


def clean_name(value) -> str:
    """A name as said by the user: trimmed, no odd characters, not too long."""
    text = " ".join(str(value or "").split())
    text = "".join(ch for ch in text if ch.isprintable())
    return text[:30].strip(" .,!?\"'")


SET_NAMES_TOOL = "set_names"


def names_tool():
    from google.genai import types

    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=SET_NAMES_TOOL,
                description=(
                    "Change the name the user calls you, and/or the name you call the user. "
                    "Use it whenever the user asks to rename you or asks you to call them "
                    "something else. The change is saved for next time."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "assistant_name": types.Schema(
                            type=types.Type.STRING, description="Your new name, if the user is renaming you."
                        ),
                        "user_name": types.Schema(
                            type=types.Type.STRING,
                            description="What to call the user from now on, if they asked for that.",
                        ),
                    },
                ),
            )
        ]
    )


SCORE_CUE = (
    "[EVENT] The scoreboard just changed, so someone has scored. "
    f"The image just sent is {CARD_LAYOUT_TEXT}. Read the new score. If the user scored, react "
    "the way your personality says, plus one quick pointer if there is one. If they conceded, "
    "keep it short, back them up, and give one quick fix. Three short sentences at most."
)
PAUSE_CUE = (
    "[EVENT] The game is paused. If you've noticed a clear pattern, give a quick review: one "
    "thing that's working and one thing to fix, with the buttons. If not, say at most a few words."
)
COACH_CUE = (
    "[COACH CHECK] Look back over the screenshots since your last tip. If one of the things you "
    "watch for is clearly happening again and again, give ONE tip in at most two short sentences, "
    "with the exact buttons. If nothing clear stands out, stay completely silent and say nothing."
)
QUIET_BEFORE_TIP = 15.0  # don't tip right after someone spoke


def _thumb(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)


class FramePolicy:
    """Decides when to send screenshots and coaching checks. No I/O, so it's easy to test."""

    def __init__(self, ambient_every: float, tip_every: float = 0.0):
        self.ambient_every = ambient_every
        self.tip_every = tip_every
        self.last_frame_t = -math.inf
        self.next_ambient_t = 0.0
        now = time.monotonic()
        self.last_activity_t = now
        self.last_tip_t = now
        self._last_thumb: np.ndarray | None = None

    def ambient_interval(self, paused: bool) -> float:
        return max(self.ambient_every, PAUSED_AMBIENT_EVERY) if paused else self.ambient_every

    def gap_wait(self, now: float) -> float:
        """Seconds to wait before another image is allowed."""
        return max(0.0, self.last_frame_t + MIN_FRAME_GAP - now)

    def tip_due(self, now: float, busy: bool) -> bool:
        return (
            self.tip_every > 0
            and not busy
            and now - self.last_tip_t >= self.tip_every
            and now - self.last_activity_t >= QUIET_BEFORE_TIP
        )

    def seconds_until_next(self, now: float) -> float:
        due = self.next_ambient_t
        if self.tip_every > 0:
            due = min(due, max(self.last_tip_t + self.tip_every, self.last_activity_t + QUIET_BEFORE_TIP))
        return max(0.05, due - now)

    def note_tip(self, now: float) -> None:
        self.last_tip_t = now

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


def build_connect_config(cfg: Config, handle: str | None):
    from google.genai import types

    prompt = build_prompt(cfg)
    kwargs = dict(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=prompt,
        tools=[names_tool()],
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
        self.events: asyncio.Queue[GameEvent] = asyncio.Queue(maxsize=50)
        self.policy = FramePolicy(cfg.stream.ambient_every_seconds, cfg.stream.tips_every_seconds)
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
                    model=self.cfg.ai.model, config=build_connect_config(self.cfg, self.handle)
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
        tasks = [
            asyncio.create_task(self._send_audio(session), name="send_audio"),
            asyncio.create_task(self._send_frames(session), name="send_frames"),
            asyncio.create_task(self._receive(session), name="receive"),
            asyncio.create_task(self._watch_go_away(), name="go_away"),
        ]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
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
                if self.policy.tip_due(now, busy=self.speaker.playing):
                    self.policy.note_tip(now)
                    await self._send_text(session, COACH_CUE)
                if now >= self.policy.next_ambient_t:
                    await self._ambient(session, now)
                continue

            if now - event.t > STALE_EVENT_SECONDS:
                continue  # happened while we were disconnected
            await self._handle_event(session, event)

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
            self.policy.note_tip(time.monotonic())  # the goal reaction counts as a tip
            await self._send_text(session, SCORE_CUE)
        elif kind is EventKind.SCENE_CUT:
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
                self.policy.note_tip(time.monotonic())
                await self._send_text(session, PAUSE_CUE)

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
