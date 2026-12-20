"""The live session logic, tested against a fake Gemini session (no network)."""

import asyncio
import contextlib
import time

import cv2
import numpy as np
import pytest
from google.genai import types

from pitchside.cards import FrameBuffer
from pitchside.config import Config
from pitchside.events import EventKind, GameEvent
from pitchside.session import (
    SCORE_CUE,
    FramePolicy,
    LiveBuddy,
    build_connect_config,
    is_fatal,
)

from helpers import draw_score, pitch


class FakeSpeaker:
    def __init__(self):
        self.data = bytearray()
        self.cleared = 0

    @property
    def playing(self):
        return False

    def write(self, pcm):
        self.data.extend(pcm)

    def clear(self):
        self.cleared += 1


class FakeSession:
    def __init__(self):
        self.sent = []  # (time, kwargs)
        self.incoming: asyncio.Queue = asyncio.Queue()

    async def send_realtime_input(self, **kwargs):
        self.sent.append((time.monotonic(), kwargs))

    def receive(self):
        async def gen():
            while True:
                msg = await self.incoming.get()
                if msg is None:
                    return
                yield msg
                if msg.server_content and msg.server_content.turn_complete:
                    return

        return gen()

    def images(self):
        return [(t, kw["video"]) for t, kw in self.sent if "video" in kw]

    def texts(self):
        return [kw["text"] for _, kw in self.sent if "text" in kw]

    def audio(self):
        return [kw["audio"] for _, kw in self.sent if "audio" in kw]


def reply(text, audio=b"\x01\x00" * 240, turn_complete=True):
    return types.LiveServerMessage(
        server_content=types.LiveServerContent(
            model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(data=audio, mime_type="audio/pcm;rate=24000"))]),
            output_transcription=types.Transcription(text=text),
            turn_complete=turn_complete,
        )
    )


def filled_buffer():
    buf = FrameBuffer()
    now = time.monotonic()
    for i in range(30):
        frame = draw_score(pitch(i), "1 - 0")
        buf.add(now - 2 + i / 15, frame, frame[30:80, 100:300])
    return buf


@pytest.fixture
def cfg():
    c = Config()
    c.stream.ambient_every_seconds = 1.0
    return c


def test_session_sends_frames_events_audio_and_plays_replies(cfg):
    async def scenario():
        buf = filled_buffer()
        speaker = FakeSpeaker()
        mic_q = asyncio.Queue()
        said = []
        buddy = LiveBuddy(cfg, buf, speaker, mic_q, say=said.append)
        session = FakeSession()
        task = asyncio.create_task(buddy.run_session(session))

        await asyncio.sleep(0.1)
        await mic_q.put(b"\x00\x00" * 800)  # you start talking
        await asyncio.sleep(0.2)
        buddy.push_event(GameEvent(EventKind.SCORE_CHANGED, time.monotonic(), "test"))
        await asyncio.sleep(2.5)
        await session.incoming.put(reply("Get in! One-nil!"))
        await asyncio.sleep(0.2)
        await session.incoming.put(None)  # server closes the session
        with pytest.raises(ConnectionError):
            await task
        return session, speaker, said

    session, speaker, said = asyncio.run(scenario())

    # mic audio went out in Gemini's format
    assert session.audio() and session.audio()[0].mime_type == "audio/pcm;rate=16000"

    images = session.images()
    assert len(images) >= 2
    for blob in (b for _, b in images):
        assert blob.mime_type == "image/jpeg"
        assert cv2.imdecode(np.frombuffer(blob.data, np.uint8), cv2.IMREAD_COLOR) is not None
    # never more than one image per second
    times = [t for t, _ in images]
    assert all(b - a >= 0.99 for a, b in zip(times, times[1:]))

    # the goal produced the 2x2 card followed by the text cue
    assert SCORE_CUE in session.texts()
    card_shapes = [
        cv2.imdecode(np.frombuffer(b.data, np.uint8), cv2.IMREAD_COLOR).shape[:2] for _, b in images
    ]
    assert (432, 768) in card_shapes

    assert len(speaker.data) == 480
    assert "Pitchside: Get in! One-nil!" in said


def test_interruption_stops_playback(cfg):
    buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None)
    buddy.handle_message(reply("I was saying", turn_complete=False))
    buddy.handle_message(types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)))
    assert buddy.speaker.cleared == 1


def test_resumption_handle_is_kept(cfg):
    buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None)
    buddy.handle_message(
        types.LiveServerMessage(
            session_resumption_update=types.LiveServerSessionResumptionUpdate(new_handle="abc", resumable=True)
        )
    )
    assert buddy.handle == "abc"
    config = build_connect_config(cfg, buddy.handle)
    assert config.session_resumption.handle == "abc"


def test_connect_config(cfg):
    cfg.ai.persona = "I support Arsenal."
    cfg.ai.media_resolution = "low"
    c = build_connect_config(cfg, None)
    assert c.response_modalities == [types.Modality.AUDIO]
    assert c.context_window_compression.sliding_window is not None
    assert "Arsenal" in c.system_instruction
    assert c.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_LOW
    assert c.speech_config.voice_config.prebuilt_voice_config.voice_name == "Kore"
    assert c.proactivity is None


def test_stale_events_are_dropped(cfg):
    async def scenario():
        buddy = LiveBuddy(cfg, filled_buffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None)
        session = FakeSession()
        buddy.push_event(GameEvent(EventKind.SCORE_CHANGED, time.monotonic() - 60))
        task = asyncio.create_task(buddy._send_frames(session))
        await asyncio.sleep(0.3)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return session

    session = asyncio.run(scenario())
    assert SCORE_CUE not in session.texts()


def test_policy_skips_unchanged_screens_and_respects_gap():
    policy = FramePolicy(ambient_every=2.0)
    frame = pitch(0)
    policy.record_frame(frame, 100.0, paused=False)
    assert policy.gap_wait(100.4) == pytest.approx(0.6)
    assert policy.gap_wait(101.5) == 0
    assert policy.ambient_unchanged(frame.copy(), 102.0)
    assert not policy.ambient_unchanged(pitch(5), 102.0)
    assert not policy.ambient_unchanged(frame, 111.0)  # resend now and then anyway
    policy.schedule_ambient(200.0, paused=True)
    assert policy.next_ambient_t == pytest.approx(210.0)


def test_policy_nudges():
    policy = FramePolicy(ambient_every=2.0, nudge_every=30.0)
    policy.note_activity(0.0)
    assert not policy.nudge_due(10.0, busy=False)
    assert policy.nudge_due(31.0, busy=False)
    assert not policy.nudge_due(31.0, busy=True)
    assert not FramePolicy(2.0, 0.0).nudge_due(1e9, busy=False)


def test_fatal_errors():
    class E(Exception):
        def __init__(self, code, msg):
            super().__init__(msg)
            self.code = code

    assert is_fatal(E(1008, "API key not valid. Please pass a valid API key."))
    assert is_fatal(E(404, "models/gemini-x is not found"))
    assert not is_fatal(E(1011, "Internal error"))
    assert not is_fatal(ConnectionError("the server closed the session"))


class FakeClient:
    """client.aio.live.connect(...) that fails `fail_times` times, then hands out sessions."""

    def __init__(self, fail_times=0, error=None):
        self.fail_times = fail_times
        self.error = error or ConnectionError("network blip")
        self.calls = 0
        self.sessions = []
        self.aio = self
        self.live = self

    @contextlib.asynccontextmanager
    async def connect(self, model, config):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        s = FakeSession()
        self.sessions.append(s)
        yield s


def test_reconnects_after_a_blip(cfg):
    async def scenario():
        client = FakeClient(fail_times=1)
        buddy = LiveBuddy(cfg, filled_buffer(), FakeSpeaker(), asyncio.Queue(), client=client, say=lambda s: None)
        task = asyncio.create_task(buddy.run_forever())
        await asyncio.sleep(1.5)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return client

    client = asyncio.run(scenario())
    assert client.calls == 2 and len(client.sessions) == 1


def test_bad_api_key_stops_right_away(cfg):
    class KeyError_(Exception):
        code = 1008

    async def scenario():
        client = FakeClient(fail_times=99, error=KeyError_("API key not valid"))
        buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), client=client, say=lambda s: None)
        with pytest.raises(KeyError_):
            await asyncio.wait_for(buddy.run_forever(), timeout=2)
        return client

    assert asyncio.run(scenario()).calls == 1


def test_client_always_uses_the_live_api_version(cfg, monkeypatch):
    """google-genai 3.x defaults to API v1, where the live endpoint doesn't
    exist (HTTP 404). The app must pin v1beta, even if env vars say otherwise."""
    from google.genai import live

    monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    cfg.ai.api_key = "test-key"
    buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None)
    api = buddy.client()._api_client
    assert not api.vertexai
    opts = live._merge_live_http_options(api._http_options, None)
    assert opts.api_version == "v1beta"
    assert api._websocket_base_url(opts).startswith("wss://generativelanguage.googleapis.com")


def test_refused_handshakes_are_fatal_except_busy():
    assert is_fatal(Exception("server rejected WebSocket connection: HTTP 404"))
    assert is_fatal(Exception("server rejected WebSocket connection: HTTP 403"))
    assert not is_fatal(Exception("server rejected WebSocket connection: HTTP 429"))
    assert not is_fatal(Exception("server rejected WebSocket connection: HTTP 503"))


def test_404_handshake_stops_with_a_clear_message(cfg):
    from pitchside.engine import friendly_error

    class InvalidStatus(Exception):
        pass

    async def scenario():
        client = FakeClient(fail_times=99, error=InvalidStatus("server rejected WebSocket connection: HTTP 404"))
        buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), client=client, say=lambda s: None)
        with pytest.raises(InvalidStatus) as info:
            await asyncio.wait_for(buddy.run_forever(), timeout=2)
        return client, info.value

    client, exc = asyncio.run(scenario())
    assert client.calls == 1  # no pointless retries
    assert "HTTP 404" in friendly_error(exc) and "live voice service" in friendly_error(exc)


def test_speak_up_setting_never_sends_the_unsupported_proactivity_option(cfg):
    """gemini-3.8-live closes the session with 1007 if proactive_video is sent."""
    from google.genai import _common, _live_converters as lc
    from google import genai
    from google.genai import live

    cfg.ai.proactive_video = True
    conf = build_connect_config(cfg, None)
    assert conf.proactivity is None
    assert "speak up on your own" in conf.system_instruction

    client = genai.Client(api_key="x", vertexai=False, http_options={"api_version": "v1beta"})
    model = asyncio.run(live._t_live_connect_config(client._api_client, conf))
    setup = _common.convert_to_dict(
        lc._LiveConnectParameters_to_mldev(
            api_client=client._api_client,
            from_object=types.LiveConnectParameters(model="models/gemini-3.8-live", config=model).model_dump(exclude_none=True),
        )
    )
    assert "proactiv" not in str(setup).lower()


def test_unsupported_setting_error_is_explained():
    from pitchside.engine import friendly_error

    msg = friendly_error(Exception("1007 None. Proactive video is not supported for this model."))
    assert "isn't supported by this model" in msg
