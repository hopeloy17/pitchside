"""Settings for pitchside, loaded from config.toml (all keys are optional)."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]


@dataclass
class AIConfig:
    model: str = "gemini-3.8-live"
    # Google serves the live voice API on v1beta. Only change this if Google
    # moves it.
    api_version: str = "v1beta"
    voice: str = "Kore"
    # Leave empty and set the GEMINI_API_KEY environment variable instead (safer).
    api_key: str = ""
    # About you and how you play, in your own words. The voice and the match
    # analyst both read this, e.g. "I'm Arsenal. I rush my passes near the box."
    persona: str = ""
    # Detail level for images: "default", "low", "medium" or "high".
    # "low" costs less but the AI may struggle to read the scoreboard.
    media_resolution: str = "default"
    # What you call the AI (it answers to this name), and what it calls you.
    # You can also change both by voice: "call yourself Pierre", "call me Boss".
    name: str = "Pitchside"
    user_name: str = ""
    # "hype" = hype man who celebrates goals and gives tips; "calm" = calm coach.
    style: str = "hype"
    # Which buttons tips should name: "xbox" or "playstation".
    controller: str = "xbox"
    # Accent for the AI's English, e.g. "French". Empty = no particular accent.
    accent: str = "French"


@dataclass
class CaptureConfig:
    # "auto" tries dxcam (fast, works with most games on Windows), then mss.
    backend: str = "auto"
    # 0 = your main monitor, 1 = second monitor, ...
    monitor: int = 0
    # How often your PC checks the screen for goals and pauses (cheap, local).
    detect_fps: float = 15.0
    # Longest side of the images sent to the AI. Gemini works best at 768.
    send_size: int = 768


@dataclass
class StreamConfig:
    # Seconds between "background" frames sent to the AI so it keeps up with
    # the match. Lower = more aware but more expensive. Never below 1.0.
    ambient_every_seconds: float = 2.0
    # At most one unprompted tip or look-back this often, and only after it has
    # been double-checked against the footage. 0 = only when you ask.
    tips_every_seconds: float = 90.0
    # Say something about the match when you pause the game.
    talk_on_pause: bool = False


@dataclass
class EventsConfig:
    # Box around the two score numbers in the scoreboard, as fractions of the
    # screen: [left, top, width, height]. Empty = Pitchside finds it by itself
    # when a match starts. Keep the match clock OUT of the box if you set it.
    score_box: list = field(default_factory=list)
    # Look for it again in every match, because some competitions put it in a
    # slightly different place. Turned off when you mark it by hand.
    find_score_box: bool = True
    # Percent of the score box's pixels that must differ from the last score
    # to count as a new score.
    score_change_threshold: float = 3.0
    # The score box counts as "still" when less than this percent of it changes
    # between checks. Raise it if the scoreboard is see-through.
    score_still_threshold: float = 1.0
    # The box must stay still this long before the score is read (filters replays).
    score_stable_seconds: float = 0.6
    # Whole-screen change (0-255 average) between two checks that counts as a
    # camera cut, such as the start of a replay.
    scene_cut_threshold: float = 30.0
    # Screen frozen this long = paused / in a menu.
    pause_seconds: float = 2.5
    # Whole-screen movement below this counts as "frozen".
    pause_threshold: float = 1.0


@dataclass
class AnalystConfig:
    # The match analyst watches video clips of your play and reads the score.
    # Off = the voice only has its own small screenshots: no advice on plays.
    enabled: bool = True
    # Who does the work:
    # "auto"  = the quick model watches all the time, the smart ones double-check
    #           advice and study goals. Fits Google's free limits.
    # "smart" = the smart models do everything (needs billing turned on).
    # "cheap" = the quick model does everything.
    mode: str = "auto"
    quick_model: str = "gemini-3.5-flash-lite"
    # Tried in this order. Each has its own free daily limit.
    smart_models: list = field(default_factory=lambda: ["gemini-3.8-flash", "gemini-3.6-flash"])
    # The longest it goes without studying play. It also looks when play stops.
    every_seconds: float = 40.0
    # Watch a play a second time before giving advice on it.
    double_check: bool = True
    # A short team talk at half-time and full-time.
    match_talks: bool = True


@dataclass
class LearningConfig:
    # Remember what you liked, what annoyed you, and how you play, for next time.
    enabled: bool = True


@dataclass
class AudioConfig:
    # Device number or part of its name; run `python -m pitchside devices`.
    # Leave empty for the Windows default.
    input_device: str = ""
    output_device: str = ""
    # Turn on if you use speakers instead of headphones, so the AI doesn't
    # hear itself. You won't be able to interrupt it while it talks.
    mute_mic_while_ai_speaks: bool = False
    # Filters out clicks, taps and background noise so only your voice reaches
    # the AI: "strong", "normal" or "off".
    mic_filter: str = "strong"
    # Talking over the AI makes it stop and listen. Turn off so it always finishes.
    allow_interrupt: bool = True
    # Takes the sound your PC is playing (FIFA's commentators, the crowd, the AI
    # itself) out of your mic, like a phone on speaker does. Windows only.
    echo_filter: bool = True


@dataclass
class Config:
    ai: AIConfig = field(default_factory=AIConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    events: EventsConfig = field(default_factory=EventsConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    analyst: AnalystConfig = field(default_factory=AnalystConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)

    def api_key(self) -> str:
        return (
            os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or self.ai.api_key
        ).strip()


class ConfigError(ValueError):
    pass


# Before 0.5.0 this guess was written into everyone's config.toml. It was never a
# real calibration, so it's treated as "not set".
OLD_SCORE_BOX_GUESS = [0.105, 0.045, 0.045, 0.035]


def _update_old_settings(data: dict) -> dict:
    """Settings files written by earlier versions."""
    data = {name: dict(values) if isinstance(values, dict) else values for name, values in data.items()}
    events = data.get("events")
    if isinstance(events, dict):
        box = events.get("score_box")
        if isinstance(box, list) and all(isinstance(v, (int, float)) for v in box):
            if [round(v, 4) for v in box] == OLD_SCORE_BOX_GUESS:
                events["score_box"] = []
        if events.pop("cooldown_seconds", None) is not None and events.get("score_stable_seconds") == 1.0:
            del events["score_stable_seconds"]  # the old default: the new one is quicker
    analyst = data.get("analyst")
    if isinstance(analyst, dict):
        old = analyst.pop("model", None)
        if "mode" not in analyst and isinstance(old, str) and "lite" in old:
            analyst["mode"] = "cheap"
        for gone in ("span_seconds", "frames"):
            analyst.pop(gone, None)
    return data


def _apply(section_obj, values: dict, section_name: str) -> None:
    known = {f.name: f for f in fields(section_obj)}
    for key, value in values.items():
        if key not in known:
            print(f"[config] ignoring unknown setting [{section_name}] {key}", file=sys.stderr)
            continue
        default = getattr(section_obj, key)
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise ConfigError(f"[{section_name}] {key} must be true or false")
        elif isinstance(default, (int, float)) and not isinstance(default, bool):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigError(f"[{section_name}] {key} must be a number")
            value = type(default)(value) if isinstance(default, float) else value
        elif isinstance(default, list):
            if not isinstance(value, list):
                raise ConfigError(f"[{section_name}] {key} must be a list")
        elif isinstance(default, str):
            value = str(value)
        setattr(section_obj, key, value)


def validate(cfg: Config) -> None:
    box = cfg.events.score_box
    if box:  # empty = find it automatically
        if len(box) != 4 or not all(isinstance(v, (int, float)) for v in box):
            raise ConfigError("[events] score_box must be four numbers: [left, top, width, height], or empty")
        left, top, width, height = box
        if not (0 <= left < 1 and 0 <= top < 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ConfigError("[events] score_box values must be fractions between 0 and 1")
        if left + width > 1 or top + height > 1:
            raise ConfigError("[events] score_box goes off the edge of the screen")
    if cfg.stream.ambient_every_seconds < 1.0:
        raise ConfigError("[stream] ambient_every_seconds can't be below 1.0 (Gemini Live takes 1 frame per second at most)")
    if cfg.capture.detect_fps <= 0:
        raise ConfigError("[capture] detect_fps must be above 0")
    if cfg.capture.backend not in ("auto", "dxcam", "mss"):
        raise ConfigError('[capture] backend must be "auto", "dxcam" or "mss"')
    if cfg.ai.media_resolution not in ("default", "low", "medium", "high"):
        raise ConfigError('[ai] media_resolution must be "default", "low", "medium" or "high"')
    if cfg.stream.tips_every_seconds < 0:
        raise ConfigError("[stream] tips_every_seconds can't be negative (use 0 for off)")
    if cfg.audio.mic_filter not in ("strong", "normal", "off"):
        raise ConfigError('[audio] mic_filter must be "strong", "normal" or "off"')
    if not 15 <= cfg.analyst.every_seconds <= 80:
        raise ConfigError("[analyst] every_seconds should be between 15 and 80")
    if cfg.analyst.mode not in ("auto", "smart", "cheap"):
        raise ConfigError('[analyst] mode must be "auto", "smart" or "cheap"')
    if not cfg.analyst.quick_model or not all(isinstance(m, str) and m for m in cfg.analyst.smart_models):
        raise ConfigError("[analyst] quick_model and smart_models must be model names")
    if cfg.ai.style not in ("hype", "calm"):
        raise ConfigError('[ai] style must be "hype" or "calm"')
    if cfg.ai.controller not in ("xbox", "playstation"):
        raise ConfigError('[ai] controller must be "xbox" or "playstation"')
    if cfg.capture.send_size < 256:
        raise ConfigError("[capture] send_size should be at least 256")


APP_DIR = Path(__file__).resolve().parent.parent  # the folder you downloaded pitchside into


def _writable(folder: Path) -> bool:
    try:
        probe = folder / ".pitchside_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def data_dir() -> Path:
    """Where the app keeps its settings and log: the pitchside folder itself,
    or your user profile if that folder can't be written to."""
    if _writable(APP_DIR):
        return APP_DIR
    base = Path(os.environ.get("APPDATA") or Path.home() / ".config")
    folder = base / "Pitchside"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def settings_path() -> Path:
    return data_dir() / "config.toml"


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(round(value, 6)) if isinstance(value, float) else str(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    text = str(value)
    escaped = (
        text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    )
    return f'"{escaped}"'


def update_text(text: str, cfg: Config) -> str:
    """Write cfg's values into existing config text, keeping comments and layout.
    Settings that aren't in the text yet are added to their section."""
    lines = text.splitlines()
    wanted = {
        section.name: {f.name: getattr(getattr(cfg, section.name), f.name) for f in fields(getattr(cfg, section.name))}
        for section in fields(cfg)
    }
    done: dict[str, set] = {name: set() for name in wanted}
    section_end: dict[str, int] = {}
    current = None
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        header = re.match(r"^\[([A-Za-z0-9_]+)\]\s*(#.*)?$", stripped)
        if header:
            current = header.group(1)
            out.append(line)
            section_end[current] = len(out)
            continue
        m = re.match(r"^(\s*)([A-Za-z0-9_]+)(\s*=\s*)(.*)$", line)
        if m and current in wanted and m.group(2) not in wanted[current]:
            continue  # a setting that no longer exists (e.g. after an update)
        if m and current in wanted and m.group(2) in wanted[current]:
            key = m.group(2)
            out.append(f"{m.group(1)}{key}{m.group(3)}{_toml_value(wanted[current][key])}")
            done[current].add(key)
            section_end[current] = len(out)
            continue
        out.append(line)
        if current is not None and stripped and not stripped.startswith("#"):
            section_end[current] = len(out)

    inserts: dict[int, list[str]] = {}
    tail: list[str] = []
    for name, values in wanted.items():
        missing = [f"{k} = {_toml_value(v)}" for k, v in values.items() if k not in done[name]]
        if not missing:
            continue
        if name in section_end:
            inserts.setdefault(section_end[name], []).extend(missing)
        else:
            tail += ["", f"[{name}]"] + missing
    for pos in sorted(inserts, reverse=True):
        out[pos:pos] = inserts[pos]
    result = "\n".join(out + tail).strip("\n") + "\n"
    return result


def save(cfg: Config, path: str | os.PathLike) -> None:
    validate(cfg)
    p = Path(path)
    text = p.read_text(encoding="utf-8") if p.exists() else ""
    if not text:
        example = APP_DIR / "config.example.toml"
        if example.exists():
            text = example.read_text(encoding="utf-8")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(update_text(text, cfg), encoding="utf-8")
    os.replace(tmp, p)


def load(path: str | os.PathLike | None = None) -> Config:
    cfg = Config()
    p = Path(path) if path else Path("config.toml")
    if p.exists():
        with p.open("rb") as fh:
            data = _update_old_settings(tomllib.load(fh))
        for section_name, values in data.items():
            section = getattr(cfg, section_name, None)
            if section is None or not is_dataclass(section) or not isinstance(values, dict):
                print(f"[config] ignoring unknown section [{section_name}]", file=sys.stderr)
                continue
            _apply(section, values, section_name)
    elif path:
        raise ConfigError(f"config file not found: {p}")
    validate(cfg)
    return cfg
