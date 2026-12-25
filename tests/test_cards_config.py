from pathlib import Path

import cv2
import numpy as np
import pytest

from pitchside.calibrate import box_from_selection, set_score_box
from pitchside.cards import FrameBuffer, encode_jpeg, expand_box, make_event_card
from pitchside.config import OLD_SCORE_BOX_GUESS, Config, ConfigError, load, save

from helpers import BOX, draw_score, pitch

ROOT = Path(__file__).resolve().parent.parent


def test_encode_jpeg_shrinks_to_send_size():
    jpeg = encode_jpeg(pitch(0), 768)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (432, 768)


def test_frame_buffer_keeps_recent_frames_only():
    buf = FrameBuffer(seconds=3.0, keep_every=0.2)
    for i in range(100):  # 10 seconds at 10 fps
        buf.add(i / 10, pitch(i))
    assert buf.latest().t == pytest.approx(9.9)
    assert buf.at(9.0).t == pytest.approx(9.0, abs=0.11)
    assert buf.at(0.0).t >= 6.8  # older frames were dropped
    assert buf.latest().frame.shape[1] == 960
    assert buf.latest().strip.shape[:2] == (int(720 * 0.17), 1280)  # the scoreboard part stays sharp


def test_event_card_layout():
    buf = FrameBuffer()
    for i in range(20):
        frame = draw_score(pitch(i), "1 - 0")
        buf.add(i / 15, frame)
    card = make_event_card(buf, 19 / 15, 768, BOX)
    assert card.shape == (432, 768, 3)
    assert make_event_card(FrameBuffer(), 0.0) is None


def test_example_config_loads_and_matches_defaults(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    cfg = load(ROOT / "config.example.toml")
    defaults = Config()
    assert cfg.events == defaults.events
    assert cfg.stream == defaults.stream
    assert cfg.capture == defaults.capture
    assert cfg.ai == defaults.ai
    assert cfg.audio == defaults.audio
    assert cfg.analyst == defaults.analyst
    assert cfg.learning == defaults.learning
    assert cfg.api_key() == ""


def test_env_api_key_wins(monkeypatch, tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[ai]\napi_key = "from-file"\n')
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert load(p).api_key() == "from-env"
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert load(p).api_key() == "from-file"


@pytest.mark.parametrize(
    "text",
    [
        "[events]\nscore_box = [0.9, 0.1, 0.2, 0.1]\n",  # off the screen
        "[events]\nscore_box = [0.1, 0.1]\n",
        "[stream]\nambient_every_seconds = 0.5\n",  # faster than Gemini allows
        '[capture]\nbackend = "obs"\n',
        "[stream]\ntalk_on_pause = 1\n",
        '[analyst]\nmode = "best"\n',
        "[analyst]\nevery_seconds = 5\n",
    ],
)
def test_bad_settings_are_rejected(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text)
    with pytest.raises(ConfigError):
        load(p)


def test_unknown_settings_are_ignored(tmp_path, capsys):
    p = tmp_path / "c.toml"
    p.write_text("[events]\nbanana = 1\n[nope]\nx = 1\n")
    load(p)
    err = capsys.readouterr().err
    assert "banana" in err and "nope" in err


def test_calibrate_writes_score_box(tmp_path):
    text = (ROOT / "config.example.toml").read_text()
    out = set_score_box(text, [0.1, 0.2, 0.05, 0.03])
    assert "score_box = [0.1000, 0.2000, 0.0500, 0.0300]" in out
    assert out.count("\nscore_box =") == 1 and out.count("find_score_box =") == 1
    p = tmp_path / "c.toml"
    p.write_text(out)
    assert load(p).events.score_box == [0.1, 0.2, 0.05, 0.03]
    assert load(p).events.find_score_box is False  # set by hand, so leave it there

    # a config without the line gets it added to its [events] section
    p.write_text(set_score_box("[events]\npause_seconds = 5\n", [0.1, 0.2, 0.05, 0.03]))
    cfg = load(p)
    assert cfg.events.score_box == [0.1, 0.2, 0.05, 0.03] and cfg.events.pause_seconds == 5
    p.write_text(set_score_box("", [0.1, 0.2, 0.05, 0.03]))
    assert load(p).events.score_box == [0.1, 0.2, 0.05, 0.03]


def test_selection_on_scaled_preview_maps_back_to_screen():
    # preview is the 1920x1080 screen shown at 1280x720 (scale 2/3)
    box = box_from_selection(128, 36, 64, 18, 2 / 3, 1920, 1080)
    assert box == pytest.approx([0.1, 0.05, 0.05, 0.025])


def test_expand_box_stays_on_screen():
    left, top, w, h = expand_box([0.0, 0.0, 0.1, 0.1], 2.5, 1.6)
    assert left == 0.0 and top == 0.0 and w == pytest.approx(0.25) and h == pytest.approx(0.16)
    left, top, w, h = expand_box([0.95, 0.95, 0.05, 0.05], 3, 3)
    assert left + w <= 1.0 + 1e-9 and top + h <= 1.0 + 1e-9


def test_settings_from_the_version_before_carry_over(tmp_path, capsys):
    p = tmp_path / "config.toml"
    p.write_text(
        '[ai]\nproactive_video = true\nvoice = "Puck"\npersona = "I am Luton Town"\n'
        f"[events]\nscore_box = {OLD_SCORE_BOX_GUESS}\ncooldown_seconds = 8.0\nscore_stable_seconds = 1.0\n"
        '[analyst]\nmodel = "gemini-3.6-flash"\nspan_seconds = 30.0\nframes = 10\nevery_seconds = 30.0\n'
        "[stream]\ntips_every_seconds = 60.0\n"
    )
    cfg = load(p)
    assert "proactive_video" in capsys.readouterr().err  # only truly unknown keys are mentioned
    assert cfg.ai.voice == "Puck" and cfg.ai.persona == "I am Luton Town" and cfg.stream.tips_every_seconds == 60
    assert cfg.events.score_box == []  # that was a guess, so it's found properly now
    assert cfg.events.score_stable_seconds == Config().events.score_stable_seconds
    assert cfg.analyst.mode == "auto" and cfg.analyst.every_seconds == 30
    save(cfg, p)
    text = p.read_text()
    for gone in ("proactive_video", "cooldown_seconds", "span_seconds", "frames"):
        assert gone not in text
    assert 'voice = "Puck"' in text and 'quick_model = "gemini-3.5-flash-lite"' in text
    assert load(p) == cfg


def test_a_scoreboard_marked_by_hand_is_kept_when_updating(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text("[events]\nscore_box = [0.12, 0.05, 0.04, 0.03]\n")
    assert load(p).events.score_box == [0.12, 0.05, 0.04, 0.03]
