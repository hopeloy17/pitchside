"""The background engine, settings saving and shortcuts, without a screen or audio."""

import asyncio
import contextlib
import json
import os
import threading
import time
from pathlib import Path

import pytest
from google.genai import types

from pitchside.cards import FrameBuffer
from pitchside.config import Config, load, save, update_text
from pitchside.engine import Engine, friendly_error
from pitchside.events import EventDetector, EventKind, GameEvent
from pitchside.shortcuts import shortcut_env

from helpers import draw_score, pitch, score_answer

ROOT = Path(__file__).resolve().parent.parent


class FakeCapture(threading.Thread):
    """Stands in for CaptureThread: feeds fake frames, can fire events."""

    def __init__(self, capture_cfg, events_cfg, buffer: FrameBuffer, on_event, on_error=None, on_metrics=None,
                 footage=None, checked=False):
        super().__init__(daemon=True)
        self.buffer, self.on_event, self.on_metrics, self.footage = buffer, on_event, on_metrics, footage
        self.detector = EventDetector(events_cfg, checked=checked)
        self.ready = threading.Event()
        self.failed = None
        self.backend_name = "fake"
        self._halt = threading.Event()
        FakeCapture.last = self

    def run(self):
        self.ready.set()
        step = 0
        while not self._halt.is_set():
            frame = draw_score(pitch(step), "0 - 0")
            now = time.monotonic()
            self.buffer.add(now, frame)
            self.detector.update(frame, now)
            if self.footage is not None:
                self.footage.add(now, frame)
            if self.on_metrics:
                self.on_metrics(self.detector)
            step += 1
            self._halt.wait(1 / 15)

    def stop(self):
        self._halt.set()


class FakeMic:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.level = 0.5
        self.closed = False

    def start(self):
        pass

    def close(self):
        self.closed = True


class FakeSpeaker:
    playing = False

    def __init__(self):
        self.data = bytearray()

    def write(self, pcm):
        self.data.extend(pcm)

    def clear(self):
        pass

    def start(self):
        pass

    def close(self):
        pass


class EchoSession:
    """Answers the goal cue with a reply."""

    def __init__(self):
        self.q = asyncio.Queue()
        self.texts = []

    async def send_realtime_input(self, **kw):
        if "text" in kw:
            self.texts.append(kw["text"])
            if kw["text"].startswith("[GOAL]"):
                await self.q.put(
                    types.LiveServerMessage(
                        server_content=types.LiveServerContent(
                            model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(data=b"\x01\x00" * 10, mime_type="audio/pcm"))]),
                            output_transcription=types.Transcription(text="Goal!"),
                            turn_complete=True,
                        )
                    )
                )

    def receive(self):
        async def gen():
            while True:
                m = await self.q.get()
                yield m
                if m.server_content and m.server_content.turn_complete:
                    return

        return gen()


class Client:
    """The voice, plus a score reader that sees 0-0 first and 1-0 from then on."""

    def __init__(self):
        self.aio = self.live = self.models = self
        self.reads = 0

    async def generate_content(self, model, contents, config):
        assert "read the scoreboard" in config.system_instruction
        self.reads += 1
        data = score_answer(0 if self.reads == 1 else 1, 0, side="home", box=[250, 100, 550, 150])
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=json.dumps(data))]))]
        )

    @contextlib.asynccontextmanager
    async def connect(self, model, config):
        yield EchoSession()


def wait_for_frames(engine, timeout=3):
    end = time.monotonic() + timeout
    while engine.buffer.latest() is None and time.monotonic() < end:
        time.sleep(0.02)
    assert engine.buffer.latest() is not None


def drain(engine, seconds, until=None):
    out = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            msg = engine.messages.get(timeout=0.05)
        except Exception:
            continue
        out.append(msg)
        if until and until(msg):
            break
    return out


def test_engine_live_session_end_to_end():
    cfg = Config()
    cfg.ai.api_key = "test"
    cfg.stream.ambient_every_seconds = 1.0
    audio = {}

    def audio_factory(cfg, loop):
        audio["mic"], audio["spk"] = FakeMic(), FakeSpeaker()
        return audio["mic"], audio["spk"]

    engine = Engine(cfg, client=Client(), audio_factory=audio_factory, capture_factory=FakeCapture)
    engine.start()
    msgs = drain(engine, 6, until=lambda m: m[0] == "score")
    assert ("capture", "fake", None) in msgs
    assert any(m[0] == "status" and m[1] == "live" for m in msgs)
    assert msgs[-1] == ("score", "LUT 0-0 CAR", None)
    assert any(m[0] == "score_box" for m in msgs)
    assert engine.mic_level() == 0.5

    FakeCapture.last.on_event(GameEvent(EventKind.SCORE_CHANGED, time.monotonic()))
    msgs = drain(engine, 4, until=lambda m: m[:2] == ("line", "ai"))
    assert ("line", "event", "Goal. LUT 1-0 CAR") in msgs or ("line", "event", "Goal! LUT 1-0 CAR") in msgs
    assert ("line", "ai", "Goal!") in msgs
    assert any(m[0] == "image" and m[2] == "goal card" for m in msgs)
    assert audio["spk"].data

    engine.stop()
    msgs = drain(engine, 3, until=lambda m: m[0] == "status" and m[1] in ("stopped", "error"))
    assert msgs[-1] == ("status", "stopped", "Stopped")
    assert any(m[0] == "line" and "1 goal read from the scoreboard" in m[2] for m in msgs if m[2])
    engine.join(2)
    assert not engine.running and audio["mic"].closed


def test_engine_watch_mode_sends_previews_and_metrics():
    engine = Engine(Config(), watch_only=True, capture_factory=FakeCapture)
    engine.start()
    msgs = drain(engine, 2)
    engine.stop()
    msgs += drain(engine, 2, until=lambda m: m[0] == "status" and m[1] == "stopped")
    kinds = {m[0] for m in msgs}
    assert {"status", "capture", "image", "metrics"} <= kinds
    assert any(m[0] == "status" and m[1] == "watching" for m in msgs)
    assert msgs[-1][:2] == ("status", "stopped")


def test_engine_reports_missing_key():
    engine = Engine(Config(), audio_factory=lambda c, l: (FakeMic(), FakeSpeaker()), capture_factory=FakeCapture)
    old = {k: os.environ.pop(k, None) for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
    try:
        engine.start()
        msgs = drain(engine, 3, until=lambda m: m[0] == "status" and m[1] == "error")
    finally:
        for k, v in old.items():
            if v is not None:
                os.environ[k] = v
    assert msgs[-1] == ("status", "error", "Add your Gemini API key in Settings first.")


def test_friendly_errors():
    assert "API key" in friendly_error(Exception("API key not valid. Please pass a valid API key."))
    assert "microphone" in friendly_error(Exception("Error querying device -1 (input)"))


def test_settings_save_keeps_comments_and_roundtrips(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text((ROOT / "config.example.toml").read_text())
    cfg = load(p)
    cfg.ai.api_key = 'my "secret" key'
    cfg.ai.persona = "Support Arsenal.\nBe cheeky."
    cfg.stream.ambient_every_seconds = 2.5
    cfg.stream.talk_on_pause = True
    cfg.capture.monitor = 1
    cfg.events.score_box = [0.1, 0.2, 0.05, 0.03]
    save(cfg, p)
    text = p.read_text()
    assert "Copy this file to config.toml" in text  # comments kept
    assert text.count("api_key =") == 1
    again = load(p)
    assert again == cfg


def test_update_text_adds_missing_settings_and_sections():
    cfg = Config()
    cfg.audio.input_device = "Headset Microphone (USB), MME"
    out = update_text("[ai]\nvoice = \"Puck\"\n# a comment\n", cfg)
    assert '# a comment' in out
    assert 'voice = "Kore"' in out and "[audio]" in out
    assert 'input_device = "Headset Microphone (USB), MME"' in out
    import tomllib

    data = tomllib.loads(out)
    assert data["ai"]["model"] == cfg.ai.model and data["events"]["score_box"] == cfg.events.score_box


def test_shortcut_points_at_pythonw_in_the_app_folder(tmp_path):
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    (scripts / "python.exe").write_text("")
    (scripts / "pythonw.exe").write_text("")
    env = shortcut_env(scripts / "python.exe")
    assert env["PITCHSIDE_TARGET"].endswith("pythonw.exe")
    assert env["PITCHSIDE_ARGS"] == "-m pitchside.gui"
    assert Path(env["PITCHSIDE_WORKDIR"]) == ROOT
    assert env["PITCHSIDE_ICON"].endswith("icon.ico") and Path(env["PITCHSIDE_ICON"]).exists()
    assert shortcut_env(scripts / "python.exe", remove=True)["PITCHSIDE_REMOVE"] == "1"


def test_install_script_has_windows_line_endings():
    data = (ROOT / "install-windows.bat").read_bytes()
    assert b"\r\n" in data and b"\n" not in data.replace(b"\r\n", b"")


def test_gui_opens_and_runs_a_session():
    pytest.importorskip("tkinter")
    pytest.importorskip("customtkinter")
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("no display")
    from pitchside import gui

    app = gui.PitchsideApp(
        Path("/nonexistent/config.toml") if os.name != "nt" else Path("C:/nonexistent/config.toml"),
        engine_kwargs={"client": Client(), "audio_factory": lambda c, l: (FakeMic(), FakeSpeaker()), "capture_factory": FakeCapture},
    )
    errors = []
    app.report_callback_exception = lambda *a: errors.append(a)
    try:
        app.cfg.ai.api_key = "test"
        app._load_config = lambda: app.cfg
        app.save_config = lambda cfg: None
        app.toggle_live()
        end = time.monotonic() + 4
        while time.monotonic() < end and app.status_pill.cget("text").strip() != "Live":
            app.update()
            time.sleep(0.02)
        assert app.status_pill.cget("text").strip() == "Live"
        end = time.monotonic() + 6
        while time.monotonic() < end and app.score_label.cget("text") != "LUT 0-0 CAR":
            app.update()
            time.sleep(0.02)
        assert app.score_label.cget("text") == "LUT 0-0 CAR"
        FakeCapture.last.on_event(GameEvent(EventKind.SCORE_CHANGED, time.monotonic()))
        end = time.monotonic() + 4
        while time.monotonic() < end and "Goal!" not in app.convo.get("1.0", "end"):
            app.update()
            time.sleep(0.02)
        assert "Goal!" in app.convo.get("1.0", "end")
        assert app.score_label.cget("text") == "LUT 1-0 CAR"
        assert app._preview_image is not None
        app._handle("analyst", "limited", "Today's free limit for Gemini 3.6 Flash is used up.")
        assert "free limit" in app.analyst_label.cget("text")
        app.toggle_live()  # stop
        end = time.monotonic() + 4
        while time.monotonic() < end and app.engine is not None:
            app.update()
            time.sleep(0.02)
        assert app.engine is None and app.start_btn.cget("text") == "Start"

        # renaming by voice is saved and shown
        saved = []
        app.save_config = lambda cfg: (saved.append((cfg.ai.name, cfg.ai.user_name)), setattr(app, "cfg", cfg))
        app._handle("names", "Pierre", "Boss")
        assert saved == [("Pierre", "Boss")]
        app._refresh_names()
        assert "Pierre" in app.subtitle.cget("text") and "Boss" in app.subtitle.cget("text")
        assert not errors
    finally:
        app.destroy()


def test_every_setting_in_the_window_is_saved(tmp_path):
    pytest.importorskip("tkinter")
    pytest.importorskip("customtkinter")
    if not os.environ.get("DISPLAY") and os.name != "nt":
        pytest.skip("no display")
    from pitchside import gui

    p = tmp_path / "config.toml"
    p.write_text((ROOT / "config.example.toml").read_text())
    app = gui.PitchsideApp(p)
    try:
        before = load(p)
        app.open_settings()
        app.update()
        window = next(w for w in app.winfo_children() if isinstance(w, gui.SettingsWindow))
        window._save()
        app.update()
        assert load(p) == before  # opening Settings and pressing Save changes nothing by itself

        app.open_calibrate()
        app.update()
        window = next(w for w in app.winfo_children() if isinstance(w, gui.CalibrateWindow))
        window.box = [0.1, 0.05, 0.05, 0.04]
        window._save()
        assert load(p).events.score_box == [0.1, 0.05, 0.05, 0.04] and not load(p).events.find_score_box
        app.open_calibrate()
        app.update()
        next(w for w in app.winfo_children() if isinstance(w, gui.CalibrateWindow))._automatic()
        assert load(p).events.score_box == [] and load(p).events.find_score_box
    finally:
        app.destroy()
