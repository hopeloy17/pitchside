"""Runs pitchside in a background thread so a window can stay responsive.

The window starts an Engine, reads messages from engine.messages, and calls
engine.stop(). Messages are tuples:

    ("status", state, text)   state: starting, watching, connecting, live,
                                     reconnecting, stopped, error
    ("line", kind, text)      kind: you, ai, you_partial, ai_partial, event, info, notice, error
    ("image", jpeg, label)    what the AI was just shown (or, when testing, the screen)
    ("capture", backend, None)
    ("names", ai_name, user_name)   you renamed the AI or yourself by voice
    ("analyst", state, text)  the match analyst: "watching", "limited", "offline" or "off",
                              and what it last saw, or why it can't look
    ("score", text, None)     the score as read from the scoreboard
    ("score_box", box, None)  found where the scoreboard is: worth saving
    ("metrics", Metrics, None) only when testing detection
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time

import cv2

from .cards import FrameBuffer, encode_jpeg
from .capture import CaptureError, CaptureThread
from .clips import Footage
from .config import Config
from .events import EventKind, GameEvent

log = logging.getLogger("pitchside")

PREVIEW_EVERY = 0.5  # seconds between preview images while testing detection


def friendly_error(exc: BaseException) -> str:
    text = str(exc)
    low = text.lower()
    name = type(exc).__name__
    if "no gemini api key" in low:
        return "Add your Gemini API key in Settings first."
    from .session import handshake_status

    status = handshake_status(exc)
    if status in (400, 401, 403):
        return f"Google refused the connection (HTTP {status}). Check your Gemini API key in Settings."
    if status == 404:
        return (
            "Google couldn't find the live voice service (HTTP 404). "
            "Check the model name in Settings, and make sure you have the latest Pitchside."
        )
    if status is not None:
        return f"Google refused the connection (HTTP {status}). Try again in a minute."
    if "api key" in low or "api_key" in low:
        return "Google didn't accept your Gemini API key. Check it in Settings."
    if "portaudio" in low or name == "PortAudioError" or "device" in low and ("input" in low or "output" in low):
        return f"Couldn't open your microphone or speakers ({text}). Pick them in Settings > Audio."
    if "not supported" in low and ("model" in low or "1007" in low):
        return (
            f"Google says a setting isn't supported by this model: {text}. "
            "Check Settings, or tell the Pitchside developer."
        )
    if isinstance(exc, CaptureError):
        return f"Couldn't capture the screen: {text}"
    if "not found" in low and "model" in low:
        return f"Google doesn't know that model name. Check Settings > General > Model. ({text})"
    return f"{name}: {text}"


def draw_score_box(frame_bgr, box):
    """Copy of the frame with the score box outlined (for the test preview)."""
    out = frame_bgr.copy()
    if not box:
        return out
    h, w = out.shape[:2]
    x0, y0 = int(box[0] * w), int(box[1] * h)
    x1, y1 = int((box[0] + box[2]) * w), int((box[1] + box[3]) * h)
    thickness = max(2, w // 400)
    cv2.rectangle(out, (x0 - thickness, y0 - thickness), (x1 + thickness, y1 + thickness), (0, 215, 255), thickness)
    return out


def default_audio(cfg: Config, loop):
    from .audio import EchoFilter, Microphone, Speaker, SpeechGate

    speaker = Speaker(cfg.audio.output_device)
    echo = EchoFilter() if cfg.audio.echo_filter else None
    mic = Microphone(
        loop,
        cfg.audio.input_device,
        muted=lambda: cfg.audio.mute_mic_while_ai_speaks and speaker.playing,
        gate=SpeechGate(cfg.audio.mic_filter, after_echo=echo is not None and echo.running),
        echo=echo,
    )
    return mic, speaker


class Engine:
    def __init__(
        self,
        cfg: Config,
        watch_only: bool = False,
        client=None,
        audio_factory=default_audio,
        capture_factory=CaptureThread,
        notebook=None,
    ):
        self.cfg = cfg
        self.watch_only = watch_only
        self.messages: queue.Queue = queue.Queue()
        self.buffer = FrameBuffer()
        studying = cfg.analyst.enabled and not watch_only
        self.footage = Footage() if studying else None
        self._client = client
        self._audio_factory = audio_factory
        self._capture_factory = capture_factory
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._stop_requested = False
        self.mic = None
        self.speaker = None
        self.capture = None
        self.notebook = notebook
        self._buddy = None

    # -- called from the window ----------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._thread_main, name="pitchside-engine", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested = True
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None:
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:
                pass  # already finished

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def mic_level(self) -> float:
        return float(getattr(self.mic, "level", 0.0) or 0.0)

    def feedback(self, comment: str, liked: bool) -> None:
        """Good call / Not useful from the window."""
        loop, buddy = self._loop, self._buddy
        if loop is not None and buddy is not None and self.running:
            try:
                loop.call_soon_threadsafe(buddy.feedback, comment, liked)
                return
            except RuntimeError:
                pass
        if self.notebook is not None and comment:
            self.notebook.add(f'"{comment[:160]}"', "liked" if liked else "disliked")

    def hearing_speech(self) -> bool:
        return bool(getattr(self.mic, "hearing_speech", True))

    def ai_speaking(self) -> bool:
        return bool(self.speaker is not None and self.speaker.playing)

    def paused(self) -> bool:
        return bool(self.capture is not None and self.capture.detector.paused)

    # -- background thread -----------------------------------------------------
    def _post(self, kind, a=None, b=None) -> None:
        self.messages.put((kind, a, b))

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._main())
        except Exception as exc:  # anything that stops the engine
            log.exception("engine stopped with an error")
            self._post("status", "error", friendly_error(exc))
        else:
            self._post("status", "stopped", "Stopped")

    async def _main(self) -> None:
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._stop = asyncio.Event()
        if self._stop_requested:
            return
        cfg = self.cfg
        self._post("status", "starting", "Starting screen capture...")

        sink = {"event": lambda ev: None}

        def on_event(ev: GameEvent) -> None:  # capture thread
            loop.call_soon_threadsafe(sink["event"], ev)

        def on_error(msg: str) -> None:  # capture thread
            self._post("line", "error", msg.replace("[capture] ", ""))

        metrics_at = [0.0]

        def on_metrics(detector) -> None:  # capture thread
            now = time.monotonic()
            if self.watch_only and now - metrics_at[0] >= 0.25:
                metrics_at[0] = now
                self._post("metrics", detector.metrics)

        cap = self._capture_factory(
            cfg.capture, cfg.events, self.buffer, on_event, on_error=on_error, on_metrics=on_metrics,
            footage=self.footage, checked=self.footage is not None,
        )
        self.capture = cap
        cap.start()
        await loop.run_in_executor(None, cap.ready.wait)
        if cap.failed:
            raise CaptureError(cap.failed)
        self._post("capture", cap.backend_name)
        try:
            if self.watch_only:
                await self._watch(sink)
            else:
                await self._live(sink)
        finally:
            cap.stop()
            await loop.run_in_executor(None, cap.join, 2.0)
            for thing in (self.mic, self.speaker):
                if thing is not None:
                    try:
                        thing.close()
                    except Exception:
                        log.exception("closing audio")

    async def _watch(self, sink) -> None:
        names = {
            EventKind.SCORE_CHANGED: "Scoreboard changed (a goal would be announced here)",
            EventKind.PAUSED: "Game paused",
            EventKind.RESUMED: "Game back on",
            EventKind.SCENE_CUT: "Camera cut",
        }

        def show(ev: GameEvent) -> None:
            self._post("line", "event", names.get(ev.kind, ev.kind.value))

        sink["event"] = show
        self._post("status", "watching", "Testing detection: no AI, no cost")
        if not self.cfg.events.score_box:
            self._post(
                "line", "info",
                "Pitchside doesn't know where your scoreboard is yet, so goals can't be tested. It finds it by itself "
                "the first time you press Start during a match, or you can set it by hand.",
            )
        while not self._stop.is_set():
            latest = self.buffer.latest()
            if latest is not None:
                frame = latest.frame
                # the buffer keeps a smaller copy; draw the box on it
                preview = draw_score_box(frame, self.cfg.events.score_box)
                caption = "your screen (yellow box = where it looks for the score)" if self.cfg.events.score_box else "your screen"
                self._post("image", encode_jpeg(preview, 768, 75), caption)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=PREVIEW_EVERY)
            except asyncio.TimeoutError:
                pass

    async def _live(self, sink) -> None:
        from .session import LiveBuddy

        loop = asyncio.get_running_loop()
        self.mic, self.speaker = self._audio_factory(self.cfg, loop)
        buddy = LiveBuddy(
            self.cfg,
            self.buffer,
            self.speaker,
            self.mic.queue,
            is_paused=self.paused,
            client=self._client,
            emit=lambda kind, text: self._post("line", kind, text),
            on_state=lambda state, text: self._post("status", state, text),
            on_image=lambda jpeg, label: self._post("image", jpeg, label),
            on_names=lambda name, user_name: self._post("names", name, user_name),
            on_analyst=lambda state, text: self._post("analyst", state, text),
            on_score=lambda text: self._post("score", text),
            on_box=lambda box: self._post("score_box", box),
            notebook=self.notebook,
            footage=self.footage,
            detector=lambda: self.capture.detector if self.capture is not None else None,
        )
        self._buddy = buddy
        buddy.client()  # fails here if there's no API key
        sink["event"] = buddy.push_event
        self.speaker.start()
        self.mic.start()
        echo = getattr(self.mic, "echo", None)
        if echo is not None and echo.problem:
            self._post("line", "notice", f"The echo filter isn't running: {echo.problem}. Headphones avoid the problem.")
        run = asyncio.create_task(buddy.run_forever())
        stopper = asyncio.create_task(self._stop.wait())
        try:
            done, _ = await asyncio.wait({run, stopper}, return_when=asyncio.FIRST_COMPLETED)
            if run in done:
                stopper.cancel()
                run.result()  # raises the error that ended the session
                return
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
        finally:
            try:
                summary = buddy.finish()
                if summary:
                    self._post("line", "info", summary)
            except Exception:
                log.exception("finishing the session")
            self._buddy = None

