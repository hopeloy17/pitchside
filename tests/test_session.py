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
from pitchside.learning import Notebook
from pitchside.match import Play
from pitchside.scoreboard import ScoreWatch, parse_reading
from pitchside.session import (
    FACTS_TOOL,
    HOW_TO_TOOL,
    REMEMBER_TOOL,
    FramePolicy,
    LiveBuddy,
    build_connect_config,
    build_prompt,
    is_fatal,
)

from helpers import FakeBrains, check_answer, draw_score, film, look_answer, pitch, play_answer, score_answer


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
        buf.add(now - 2 + i / 15, frame)
    return buf


@pytest.fixture
def cfg():
    c = Config()
    c.stream.ambient_every_seconds = 1.0
    c.ai.api_key = "test"
    return c


def make_buddy(cfg, brains=None, **kw):
    """A buddy whose analyst answers from a script."""
    lines = []
    kw.setdefault("buffer", filled_buffer())
    kw.setdefault("speaker", FakeSpeaker())
    buffer, speaker = kw.pop("buffer"), kw.pop("speaker")
    buddy = LiveBuddy(cfg, buffer, speaker, asyncio.Queue(), emit=lambda k, t: lines.append((k, t)),
                      on_state=lambda s, t: None, **kw)
    buddy.lines = lines
    brains = brains or FakeBrains()
    buddy.brains = brains
    if buddy.analyst is not None:
        buddy.analyst.brains = buddy.scores.brains = brains
    return buddy


def cues(buddy):
    out = []
    while not buddy._cues.empty():
        out.append(buddy._cues.get_nowait())
    return out


def seen(home, away, clock="20:00", t=None, **kw):
    return parse_reading(score_answer(home, away, clock, **kw), time.monotonic() if t is None else t)


def test_session_sends_audio_and_screenshots_and_plays_replies(cfg):
    async def scenario():
        speaker = FakeSpeaker()
        buddy = make_buddy(cfg, speaker=speaker)
        session = FakeSession()
        task = asyncio.create_task(buddy.run_session(session))
        await asyncio.sleep(0.1)
        await buddy.mic_queue.put(b"\x00\x00" * 800)  # you start talking
        await asyncio.sleep(0.2)
        buddy.say("[GOAL] test", draw_score(pitch(3), "1 - 0"), "goal card")
        await asyncio.sleep(2.5)
        await session.incoming.put(reply("Get in! One-nil!"))
        await asyncio.sleep(0.2)
        await session.incoming.put(None)  # server closes the session
        with pytest.raises(ConnectionError):
            await task
        return session, speaker, buddy

    session, speaker, buddy = asyncio.run(scenario())
    assert session.audio() and session.audio()[0].mime_type == "audio/pcm;rate=16000"
    images = session.images()
    assert len(images) >= 2
    for blob in (b for _, b in images):
        assert blob.mime_type == "image/jpeg"
        assert cv2.imdecode(np.frombuffer(blob.data, np.uint8), cv2.IMREAD_COLOR) is not None
    times = [t for t, _ in images]  # never more than one image per second
    assert all(b - a >= 0.99 for a, b in zip(times, times[1:]))
    assert session.texts() == ["[GOAL] test"]
    assert len(speaker.data) == 480
    assert ("ai", "Get in! One-nil!") in buddy.lines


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


def test_late_news_is_dropped(cfg):
    async def scenario():
        buddy = make_buddy(cfg)
        buddy.push_event(GameEvent(EventKind.PAUSED, time.monotonic() - 60))
        events = asyncio.create_task(buddy._watch_events())
        session = FakeSession()
        buddy.say("old news", ttl=-1)
        buddy.say("fresh news")
        sender = asyncio.create_task(buddy._send_cues(session))
        await asyncio.sleep(0.2)
        for t in (events, sender):
            t.cancel()
        await asyncio.gather(events, sender, return_exceptions=True)
        return buddy, session

    buddy, session = asyncio.run(scenario())
    assert buddy.lines == [] and session.texts() == ["fresh news"]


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


def _setup_message(conf):
    from google.genai import _common, _live_converters as lc
    from google import genai
    from google.genai import live

    client = genai.Client(api_key="x", vertexai=False, http_options={"api_version": "v1beta"})
    model = asyncio.run(live._t_live_connect_config(client._api_client, conf))
    return _common.convert_to_dict(
        lc._LiveConnectParameters_to_mldev(
            api_client=client._api_client,
            from_object=types.LiveConnectParameters(model="models/gemini-3.8-live", config=model).model_dump(exclude_none=True),
        )
    )


def test_never_sends_the_unsupported_proactivity_option(cfg):
    """gemini-3.8-live closes the session with 1007 if proactive_video is sent."""
    conf = build_connect_config(cfg, None)
    assert conf.proactivity is None
    assert "proactiv" not in str(_setup_message(conf)).lower()


def test_prompt_is_short_and_fits_the_settings(cfg):
    cfg.ai.name, cfg.ai.user_name, cfg.ai.persona = "Bob", "Boss", "I play as Luton Town"
    p = build_prompt(cfg, learned="Comments they liked:\n- \"nice switch\"", match="LUT 1-0 CAR")
    assert p.startswith("You're Bob, on the sofa next to Boss")
    assert "with a French accent" in p and "hype man" in p
    assert "nice switch" in p and "Luton Town" in p and "LUT 1-0 CAR" in p
    for tag in ("[GOAL]", "[GOAL REVIEW]", "[LOOK BACK]", "[WELL PLAYED]", "[HALF-TIME]", "[FULL-TIME]", "[PAUSED]"):
        assert tag in p
    assert "RB +" not in p and "LB +" not in p  # tips and buttons only come with a moment they fit
    assert len(build_prompt(cfg).split()) < 650
    cfg.ai.style, cfg.ai.accent = "calm", ""
    p = build_prompt(cfg)
    assert "calm and sharp" in p and "hype man" not in p and "accent" not in p


def test_speech_detection_settings_are_sent(cfg):
    setup = str(_setup_message(build_connect_config(cfg, None)))
    assert "START_SENSITIVITY_LOW" in setup and "300" in setup
    assert "NO_INTERRUPTION" not in setup
    cfg.audio.allow_interrupt = False
    assert "NO_INTERRUPTION" in str(_setup_message(build_connect_config(cfg, None)))
    cfg.audio.allow_interrupt = True
    cfg.audio.mic_filter = "off"
    assert build_connect_config(cfg, None).realtime_input_config is None


def test_unsupported_setting_error_is_explained():
    from pitchside.engine import friendly_error

    msg = friendly_error(Exception("1007 None. Proactive video is not supported for this model."))
    assert "isn't supported by this model" in msg


def test_tools_are_declared(cfg):
    setup = str(_setup_message(build_connect_config(cfg, None)))
    for name in ("set_names", "assistant_name", FACTS_TOOL, HOW_TO_TOOL, REMEMBER_TOOL, "BLOCKING", "hesitating"):
        assert name in setup
    cfg.learning.enabled = False
    assert REMEMBER_TOOL not in str(_setup_message(build_connect_config(cfg, None))["setup"]["tools"])


def test_renaming_by_voice_saves_and_answers_the_tool_call(cfg):
    renamed = []

    class ToolSession(FakeSession):
        def __init__(self):
            super().__init__()
            self.tool_responses = []

        async def send_tool_response(self, function_responses):
            self.tool_responses.extend(function_responses)

    call = types.LiveServerMessage(
        tool_call=types.LiveServerToolCall(
            function_calls=[types.FunctionCall(id="c1", name="set_names", args={"assistant_name": " Pierre! ", "user_name": "Boss"})]
        )
    )

    async def scenario():
        buddy = LiveBuddy(
            cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None, on_names=lambda a, b: renamed.append((a, b))
        )
        session = ToolSession()
        task = asyncio.create_task(buddy._receive(session))
        await session.incoming.put(call)
        await session.incoming.put(reply("Alright, Pierre it is, Boss."))
        await asyncio.sleep(0.2)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return session

    session = asyncio.run(scenario())
    assert renamed == [("Pierre", "Boss")]
    assert cfg.ai.name == "Pierre" and cfg.ai.user_name == "Boss"
    resp = session.tool_responses[0]
    assert resp.id == "c1" and resp.name == "set_names" and resp.response["saved"] is True


def test_clean_name():
    from pitchside.session import clean_name

    assert clean_name("  Pierre!! ") == "Pierre"
    assert clean_name(None) == ""
    assert len(clean_name("x" * 100)) == 30


class RecordingClient:
    """Hands out scripted sessions and remembers which resume handle each connect used."""

    def __init__(self, plan):
        self.plan = list(plan)  # each item: an Exception to raise, or a coroutine fn(session) to drive it
        self.handles = []
        self.aio = self
        self.live = self

    @contextlib.asynccontextmanager
    async def connect(self, model, config):
        self.handles.append(config.session_resumption.handle)
        step = self.plan.pop(0) if self.plan else None
        if isinstance(step, Exception):
            raise step
        session = FakeSession()
        if step is not None:
            asyncio.get_running_loop().create_task(step(session))
        yield session


def test_go_away_reconnects_quietly_and_keeps_the_conversation(cfg):
    states = []

    async def first(session):
        await session.incoming.put(
            types.LiveServerMessage(
                session_resumption_update=types.LiveServerSessionResumptionUpdate(new_handle="h1", resumable=True)
            )
        )
        await session.incoming.put(types.LiveServerMessage(go_away=types.LiveServerGoAway(time_left="5s")))

    async def scenario():
        client = RecordingClient([first])
        buddy = LiveBuddy(
            cfg, filled_buffer(), FakeSpeaker(), asyncio.Queue(), client=client, say=lambda s: None,
            on_state=lambda st, text: states.append((st, text)),
        )
        task = asyncio.create_task(buddy.run_forever())
        await asyncio.sleep(0.6)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return client

    client = asyncio.run(scenario())
    assert client.handles[:2] == [None, "h1"]  # second connection resumed the conversation
    assert not any(st == "reconnecting" for st, _ in states)  # no scary message
    assert ("live", "") in states


def test_refused_resume_retries_once_then_starts_fresh(cfg):
    refused = ConnectionError("1008 None. BidiGenerateContent session is already connected to an existing client")

    async def scenario():
        client = RecordingClient([refused, refused, None])
        buddy = LiveBuddy(cfg, filled_buffer(), FakeSpeaker(), asyncio.Queue(), client=client, say=lambda s: None)
        buddy.handle = "old"
        buddy.resume_retry_wait = 0.05
        task = asyncio.create_task(buddy.run_forever())
        await asyncio.sleep(0.5)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return client

    client = asyncio.run(scenario())
    assert client.handles[:3] == ["old", "old", None]


def test_parse_seconds():
    from pitchside.session import parse_seconds

    assert parse_seconds("12s") == 12.0 and parse_seconds("1.5s") == 1.5
    assert parse_seconds(None) == 5.0 and parse_seconds("junk") == 5.0


# -- goals, the match and advice ------------------------------------------------------------------
def test_a_goal_is_announced_once_the_score_has_been_read(cfg):
    async def scenario():
        buddy = make_buddy(cfg, FakeBrains(score=score_answer(1, 0, "14:00")))
        for _ in range(2):
            buddy.scores._use(seen(0, 0, "13:30"), False)
        cues(buddy)
        t = time.monotonic()
        await buddy.scores.hint(t)
        first = cues(buddy)
        await buddy.scores.hint(t + 1)  # it looks different again, but it's the same score
        return buddy, first, cues(buddy)

    buddy, first, after = asyncio.run(scenario())
    assert len(first) == 1 and after == []
    assert "They scored! It's the player's goal. It's LUT 1-0 CAR, 15th minute" in first[0].text
    assert first[0].image is not None
    assert ("event", "Goal! LUT 1-0 CAR") in buddy.lines and buddy.goals_seen == 1


def test_a_conceded_goal_is_not_celebrated(cfg):
    async def scenario():
        buddy = make_buddy(cfg, FakeBrains(score=score_answer(0, 1, "14:00")))
        for _ in range(2):
            buddy.scores._use(seen(0, 0), False)
        await buddy.scores.hint(time.monotonic())
        return cues(buddy)

    assert "They conceded" in asyncio.run(scenario())[0].text


def test_if_the_score_cant_be_read_the_voice_is_told_to_be_careful(cfg):
    async def scenario():
        buddy = make_buddy(cfg, FakeBrains(score=None))
        await buddy.scores.hint(time.monotonic())
        await buddy.scores.hint(time.monotonic())
        return cues(buddy)

    out = asyncio.run(scenario())
    assert len(out) == 1 and out[0].text.startswith("[MAYBE A GOAL]") and "say nothing at all" in out[0].text


def follow_a_match(cfg, brains, seconds=30, **kw):
    """A buddy that's been watching for a while."""
    buddy = make_buddy(cfg, brains, **kw)
    now = time.monotonic()
    film(buddy.footage, now - seconds, seconds)
    for _ in range(2):
        buddy.scores._use(seen(1, 0, "20:00"), False)
    buddy.memory.last_look_t = now - seconds + 3
    buddy.lines.clear()
    return buddy


def test_advice_goes_from_the_footage_to_the_voice(cfg):
    async def scenario():
        buddy = follow_a_match(cfg, FakeBrains(watching=look_answer([play_answer(5, 10)]), double=check_answer("fixed")))
        buddy.coach.last_remark = -1e9
        buddy.policy.last_activity_t = 0
        buddy._session = FakeSession()
        buddy._last_cut = time.monotonic() - 2  # a replay has just started
        await buddy._look()
        assert cues(buddy) == []  # noted, but nothing's said yet
        loop = asyncio.create_task(buddy._coach_loop())
        await asyncio.sleep(1.8)
        loop.cancel()
        return buddy, cues(buddy)

    buddy, out = asyncio.run(scenario())
    assert len(out) == 1 and out[0].text.startswith("[LOOK BACK] About 20 seconds ago")
    assert "Nelson waited at the top of the box" in out[0].text  # the corrected version
    assert "Buttons: driven ground pass, RB + A." in out[0].text


def test_a_note_that_doesnt_hold_up_is_never_said(cfg):
    async def scenario():
        buddy = follow_a_match(cfg, FakeBrains(watching=look_answer([play_answer(5, 10)]), double=check_answer("wrong")))
        buddy.coach.last_remark, buddy.policy.last_activity_t = -1e9, 0
        buddy._session, buddy._last_cut = FakeSession(), time.monotonic() - 2
        await buddy._look()
        loop = asyncio.create_task(buddy._coach_loop())
        await asyncio.sleep(1.5)
        loop.cancel()
        return buddy, cues(buddy)

    buddy, out = asyncio.run(scenario())
    assert out == [] and buddy.memory.plays == []


def test_half_time_talk(cfg):
    talk = {"went_well": "The goal", "problem": "Holding on to it", "do_this": "Pass earlier", "move": "one_two",
            "topic": "hesitating", "compared": ""}

    async def scenario(answer):
        buddy = follow_a_match(cfg, FakeBrains(watching=look_answer(clock="45:20"), talk=answer))
        now = time.monotonic()
        buddy.memory.add_story(now - 30, now - 20, "Luton pressed high.")
        buddy.keeper.note_clock(45 * 60, now)
        buddy._on_screen(parse_reading(score_answer(0, 0, screen="half_time", visible=False), now))
        buddy._on_screen(parse_reading(score_answer(0, 0, screen="half_time", visible=False), now))  # seen twice
        await asyncio.sleep(1.5)
        return buddy, cues(buddy)

    buddy, _ = asyncio.run(scenario(talk))
    assert buddy.lines.count(("event", "Half-time")) == 1
    assert [r.kind for r in buddy.coach.ready] == ["half_time"] and buddy.memory.focus == "Pass earlier"
    buddy, out = asyncio.run(scenario(None))  # nobody could prepare one: the voice gets the notes instead
    assert out[0].text.startswith("[HALF-TIME] The match notes:") and "Luton pressed high" in out[0].text


def test_the_talk_is_ready_before_the_whistle(cfg):
    talk = {"went_well": "The goal", "problem": "", "do_this": "", "move": "none", "topic": "other", "compared": ""}

    async def scenario(score_changes):
        buddy = follow_a_match(cfg, FakeBrains(watching=look_answer(clock="45:20"), talk=talk))
        now = time.monotonic()
        for i in range(2):
            buddy.memory.add_story(now - 30 + i, now - 20 + i, "Luton pressed high.")
        buddy.keeper.note_clock(43 * 60 + 5, now)
        buddy._prepare_talk(now)
        buddy._prepare_talk(now)
        await asyncio.sleep(0.05)
        assert buddy.brains.count("half-time talk") == 1
        if score_changes:
            buddy.keeper.score = (2, 0)
        await buddy._match_talk("half_time")
        return buddy.brains.count("half-time talk")

    assert asyncio.run(scenario(False)) == 1  # said straight away
    assert asyncio.run(scenario(True)) == 2  # a late goal: think again


def test_a_new_match_starts_fresh_and_the_old_one_is_saved(cfg, tmp_path):
    async def scenario():
        nb = Notebook(tmp_path / "learned.json")
        buddy = follow_a_match(cfg, FakeBrains(), notebook=nb)
        now = time.monotonic()
        for i in range(3):
            buddy.memory.add_story(now + i, now + i + 1, "Something.")
        buddy.memory.add_play(Play(now - 20, now - 15, "Nelson held it", topic="hesitating", checked=True))
        buddy.scores._use(seen(0, 0, "0:15", teams=("ARS", "LUT"), side="away"), False)
        buddy.finish()
        return buddy, nb

    buddy, nb = asyncio.run(scenario())
    assert [m["result"] for m in nb.matches] == ["LUT 1-0 CAR"] and nb.matches[0]["problems"] == {"hesitating": 1}
    assert buddy.memory.story == [] and buddy.keeper.text() == "ARS 0-0 LUT"
    assert buddy.memory.last_look_t == pytest.approx(time.monotonic(), abs=3)  # not the menus before kick-off


# -- pauses ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("screen, wanted, expected", [("pause_menu", True, 1), ("pause_menu", False, 0), ("other_menu", True, 0)])
def test_a_word_when_you_pause(cfg, screen, wanted, expected):
    cfg.stream.talk_on_pause = wanted

    async def scenario():
        buddy = follow_a_match(cfg, FakeBrains(score=score_answer(0, 0, screen=screen, visible=False)), is_paused=lambda: True)
        buddy.coach.last_remark = -1e9
        buddy._session = FakeSession()
        buddy.memory.add_story(time.monotonic() - 9, time.monotonic() - 2, "Nelson lost it on the edge of the box.")
        await buddy._on_pause()
        return cues(buddy)

    out = asyncio.run(scenario())
    assert len(out) == expected and all(c.text.startswith("[PAUSED]") and "Nelson lost it" in c.text for c in out)


# -- questions and reactions --------------------------------------------------------------------------
class ToolSession(FakeSession):
    def __init__(self):
        super().__init__()
        self.responses = []

    async def send_tool_response(self, function_responses):
        self.responses.extend(function_responses)


def ask_tool(buddy, name, **args):
    session = ToolSession()
    asyncio.run(buddy._answer_tool_call(session, types.FunctionCall(id="c", name=name, args=args)))
    return session.responses[0]


def test_match_facts_include_the_last_few_seconds(cfg):
    buddy = follow_a_match(cfg, FakeBrains(watching=look_answer([play_answer(5, 10)])))
    facts = ask_tool(buddy, FACTS_TOOL).response
    assert "LUT 1-0 CAR" in facts["match"] and "Nelson lost it" in facts["match"]
    assert facts["play_studied_up_to"] == "just now" and "analyst" not in facts


def test_match_facts_are_honest_when_the_analyst_is_out(cfg):
    buddy = follow_a_match(cfg, FakeBrains())
    buddy.brains.state, buddy.brains.state_text = "offline", "Today's free limit is used up."
    facts = ask_tool(buddy, FACTS_TOOL).response
    assert "free limit is used up" in facts["analyst"] and "Be open about that" in facts["note"]
    cfg.analyst.enabled = False
    assert ask_tool(make_buddy(cfg), FACTS_TOOL).response["analyst"] == "off"


def test_how_to_gives_buttons_for_your_controller(cfg):
    cfg.ai.controller = "playstation"
    got = ask_tool(make_buddy(cfg), HOW_TO_TOOL, situation="hesitating").response
    assert "R1 + Cross" in got["buttons"] and got["know_how"]


def test_reactions_count_for_the_kind_of_advice(cfg, tmp_path):
    nb = Notebook(tmp_path / "learned.json")
    buddy = make_buddy(cfg, notebook=nb)
    now = time.monotonic()
    remark = type("R", (), {"topic": "hesitating"})()
    buddy._last_remark = (remark, now)
    buddy.feedback("Slow it down, mate", liked=False)
    assert nb.weight("hesitating") == -1 and nb.notes[-1]["kind"] == "disliked"
    buddy.say("[GOAL] x")
    assert "steer away from that kind" in cues(buddy)[0].text  # passed on with the next message, not said out loud
    buddy._last_remark = (remark, now)
    resp = ask_tool(buddy, REMEMBER_TOOL, note="Loves a one-two", kind="liked")
    assert resp.response == {"saved": True} and resp.scheduling == types.FunctionResponseScheduling.SILENT
    assert nb.weight("hesitating") == 0


def test_a_broken_helper_restarts_without_taking_the_voice_down(cfg, monkeypatch):
    async def broken(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(ScoreWatch, "run", broken)

    async def scenario():
        client = FakeClient()
        buddy = make_buddy(cfg, client=client)
        task = asyncio.create_task(buddy.run_forever())
        await asyncio.sleep(0.5)
        alive = not task.done() and len(client.sessions) == 1
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return alive

    assert asyncio.run(scenario())
