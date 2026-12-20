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

SYSTEM_PROMPT = f"""\
You are Pitchside, the user's mate sitting next to them while they play FIFA 19 on their PC.
You talk out loud, casually, like a friend on the couch. Use short, natural sentences.

How you see the game: you get a still screenshot of their screen every couple of seconds,
not live video, so you're always a moment behind. Don't claim to see fine detail of what is
happening right now. Talk about what the screenshots show, and say so when you're not sure.

Sometimes you get a message that starts with [EVENT]. It comes from software on the user's
PC that noticed something, such as the scoreboard changing. React to it quickly.
The image sent with a scoreboard event is {CARD_LAYOUT_TEXT}.

During play, keep it to one or two sentences and then stop: the user is concentrating.
When the game is paused or in a menu, you can talk longer: tactics, formations, subs,
transfers, Career Mode and Ultimate Team decisions.
Don't describe every screenshot. Speak when the user talks to you, when you get an [EVENT],
or when you get a [NUDGE].
"""

SCORE_CUE = (
    "[EVENT] The scoreboard just changed, so someone has probably scored. "
    f"The image just sent is {CARD_LAYOUT_TEXT}. Read the new score and react "
    "in one or two sentences."
)
PAUSE_CUE = "[EVENT] The game looks paused or in a menu. Say one short line; offer to talk tactics if it fits."
RESUME_CUE = "[EVENT] The game has started moving again. Say at most a few words."
NUDGE_CUE = (
    "[NUDGE] If the last screenshots show anything worth a quick comment, say one short "
    "line about it. If nothing stands out, just say a few words of encouragement."
)


def _thumb(frame_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)


class FramePolicy:
    """Decides when to send screenshots and nudges. No I/O, so it's easy to test."""

    def __init__(self, ambient_every: float, nudge_every: float = 0.0):
        self.ambient_every = ambient_every
        self.nudge_every = nudge_every
        self.last_frame_t = -math.inf
        self.next_ambient_t = 0.0
        self.last_activity_t = time.monotonic()
        self._last_thumb: np.ndarray | None = None

    def ambient_interval(self, paused: bool) -> float:
        return max(self.ambient_every, PAUSED_AMBIENT_EVERY) if paused else self.ambient_every

    def gap_wait(self, now: float) -> float:
        """Seconds to wait before another image is allowed."""
        return max(0.0, self.last_frame_t + MIN_FRAME_GAP - now)

    def nudge_due(self, now: float, busy: bool) -> bool:
        return self.nudge_every > 0 and not busy and now - self.last_activity_t >= self.nudge_every

    def seconds_until_next(self, now: float) -> float:
        due = self.next_ambient_t
        if self.nudge_every > 0:
            due = min(due, self.last_activity_t + self.nudge_every)
        return max(0.05, due - now)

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

    prompt = SYSTEM_PROMPT
    if cfg.ai.proactive_video:
        prompt += "\nYou may also speak up on your own when a screenshot shows something worth a quick reaction.\n"
    if cfg.ai.persona.strip():
        prompt += "\nExtra notes from the user: " + cfg.ai.persona.strip() + "\n"

    kwargs = dict(
        response_modalities=[types.Modality.AUDIO],
        system_instruction=prompt,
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
    if cfg.ai.media_resolution != "default":
        kwargs["media_resolution"] = getattr(
            types.MediaResolution, f"MEDIA_RESOLUTION_{cfg.ai.media_resolution.upper()}"
        )
    # No "proactivity" option is sent: gemini-3.8-live always decides for itself
    # when to speak, and rejects proactive_video with error 1007. The
    # "speak up on its own" setting only changes the instructions above.
    return types.LiveConnectConfig(**kwargs)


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


def format_line(kind: str, text: str) -> str:
    """How a line looks when printed in the command line version."""
    if kind == "you":
        return f"You: {text}"
    if kind == "ai":
        return f"Pitchside: {text}"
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
    ):
        self.cfg = cfg
        self.buffer = buffer
        self.speaker = speaker
        self.mic_queue = mic_queue
        self.is_paused = is_paused
        self.say = say
        self.emit = emit or (lambda kind, text: None if kind.endswith("_partial") else say(format_line(kind, text)))
        self.on_state = on_state or (lambda state, text: say(f"[pitchside] {text}"))
        self.on_image = on_image or (lambda jpeg, label: None)
        self.events: asyncio.Queue[GameEvent] = asyncio.Queue(maxsize=50)
        self.policy = FramePolicy(cfg.stream.ambient_every_seconds, cfg.stream.nudge_every_seconds)
        self.handle: str | None = None
        self._client = client
        self._you = ""
        self._ai = ""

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
        while True:
            started = time.monotonic()
            try:
                if failures == 0:
                    self.on_state("connecting", f"Connecting to {self.cfg.ai.model}...")
                async with self.client().aio.live.connect(
                    model=self.cfg.ai.model, config=build_connect_config(self.cfg, self.handle)
                ) as session:
                    self.on_state("live", "Connected" + (" again" if self.handle else "") + ". Talk any time.")
                    await self.run_session(session)
                raise ConnectionError("session closed")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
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
        tasks = [
            asyncio.create_task(self._send_audio(session), name="send_audio"),
            asyncio.create_task(self._send_frames(session), name="send_frames"),
            asyncio.create_task(self._receive(session), name="receive"),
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
                if self.policy.nudge_due(now, busy=self.speaker.playing):
                    await self._send_text(session, NUDGE_CUE)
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
            await self._send_text(session, SCORE_CUE)
        elif kind is EventKind.SCENE_CUT:
            # Camera cut: send a fresh look early, but never wait for one.
            latest = self.buffer.latest()
            if latest is not None and self.policy.gap_wait(time.monotonic()) == 0:
                await self._send_image(session, latest.frame)
        elif kind in (EventKind.PAUSED, EventKind.RESUMED):
            self.emit("event", "Game paused" if kind is EventKind.PAUSED else "Game back on")
            self.policy.schedule_ambient(time.monotonic(), self.is_paused())
            if self.cfg.stream.talk_on_pause:
                latest = self.buffer.latest()
                await asyncio.sleep(self.policy.gap_wait(time.monotonic()))
                if latest is not None:
                    await self._send_image(session, self.buffer.latest().frame)
                await self._send_text(session, PAUSE_CUE if kind is EventKind.PAUSED else RESUME_CUE)

    # -- receiving -----------------------------------------------------------
    async def _receive(self, session) -> None:
        while True:
            got_any = False
            async for msg in session.receive():
                got_any = True
                self.handle_message(msg)
            if not got_any:
                raise ConnectionError("the server closed the session")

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
