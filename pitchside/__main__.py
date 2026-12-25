"""Command line: python -m pitchside [run|watch|calibrate|devices]"""

from __future__ import annotations

import argparse
import queue
import sys
import time
from pathlib import Path

from . import __version__
from .cards import FrameBuffer, make_event_card
from .config import ConfigError, load


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m pitchside",
        description="A voice buddy that watches you play FIFA 19 and chats with you.",
    )
    p.add_argument("--config", default="config.toml", help="settings file (default: config.toml)")
    p.add_argument("--version", action="version", version=f"pitchside {__version__}")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("run", help="start the voice buddy in this terminal (the default)")
    sub.add_parser("app", help="open the Pitchside window")
    w = sub.add_parser("watch", help="test goal/pause detection without the AI (free)")
    w.add_argument("--debug", action="store_true", help="print the detection numbers twice a second")
    w.add_argument("--save-cards", metavar="FOLDER", help="save the image the AI would get for each goal")
    c = sub.add_parser("calibrate", help="mark where the score is on screen")
    c.add_argument("--image", help="use a saved screenshot instead of capturing the screen")
    c.add_argument("--delay", type=int, default=5, help="seconds before the screenshot (default 5)")
    sub.add_parser("devices", help="list microphones and speakers")
    return p


def _load(path: str):
    explicit = path != "config.toml"
    try:
        cfg = load(path if explicit or Path(path).exists() else None)
    except ConfigError as exc:
        raise SystemExit(f"Problem in {path}: {exc}")
    if not Path(path).exists():
        print(f"[pitchside] no {path} found, using default settings (copy config.example.toml to {path} to change them)")
    return cfg


def cmd_devices() -> None:
    from .audio import list_devices

    print(list_devices())
    print("\nPut a device's number (or part of its name) in [audio] in config.toml.")


def cmd_calibrate(args) -> None:
    from .calibrate import calibrate

    cfg = _load(args.config)
    calibrate(cfg, Path(args.config), image_path=args.image, delay=args.delay)


def cmd_watch(args) -> None:
    import cv2

    from .capture import CaptureThread

    cfg = _load(args.config)
    buffer = FrameBuffer()
    save_dir = Path(args.save_cards) if args.save_cards else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    last_print = [0.0]

    def on_event(ev) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {ev.kind.value}: {ev.detail}")
        if save_dir and ev.kind.value == "score_changed":
            card = make_event_card(buffer, time.monotonic(), cfg.capture.send_size)
            if card is not None:
                out = save_dir / f"goal_{time.strftime('%H%M%S')}.jpg"
                cv2.imwrite(str(out), card)
                print(f"    saved {out}")

    def on_metrics(det) -> None:
        now = time.monotonic()
        if args.debug and now - last_print[0] >= 0.5:
            last_print[0] = now
            m = det.metrics
            print(
                f"    screen change {m.scene_diff:5.1f} (cut at {cfg.events.scene_cut_threshold:.0f}, "
                f"frozen below {cfg.events.pause_threshold:.1f}) | score box moving {m.roi_motion:5.1f}% "
                f"(still below {cfg.events.score_still_threshold:.1f}%) | score box vs last score "
                f"{m.roi_vs_baseline:5.1f}% (new score at {cfg.events.score_change_threshold:.1f}%)"
                + (" | PAUSED" if m.paused else "")
            )

    cap = CaptureThread(cfg.capture, cfg.events, buffer, on_event, on_metrics=on_metrics)
    cap.start()
    cap.ready.wait()
    if cap.failed:
        raise SystemExit(f"[pitchside] {cap.failed}")
    print(f"[pitchside] watching the screen with {cap.backend_name}. Score a goal or pause the game. Ctrl+C to stop.")
    try:
        while cap.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        cap.stop()
        cap.join(timeout=2)


def cmd_run(args) -> None:
    from .engine import Engine
    from .session import format_line

    cfg = _load(args.config)
    if not cfg.api_key():
        raise SystemExit(
            "[pitchside] No Gemini API key found. Set the GEMINI_API_KEY environment "
            "variable (see the README), or put api_key in config.toml."
        )
    from .learning import Notebook

    notebook = Notebook(Path(args.config).resolve().parent / "learned.json", enabled=cfg.learning.enabled)
    engine = Engine(cfg, notebook=notebook)
    engine.start()
    exit_code = 0
    try:
        while True:
            try:
                kind, a, b = engine.messages.get(timeout=0.2)
            except queue.Empty:
                if not engine.running:
                    break
                continue
            if kind == "status":
                if b:
                    print(f"[pitchside] {b}")
                if a == "error":
                    exit_code = 1
                if a in ("stopped", "error"):
                    break
            elif kind == "line" and not a.endswith("_partial"):
                print(format_line(a, b, cfg.ai.name or "Pitchside"))
            elif kind == "names":
                _save(args.config, lambda c, n=a, u=b: (setattr(c.ai, "name", n), setattr(c.ai, "user_name", u)), "the names")
                print(f"[pitchside] names saved: it's called {a}" + (f", and it calls you {b}" if b else ""))
            elif kind == "capture":
                print(f"[pitchside] watching the screen with {a}")
            elif kind == "analyst" and b:
                print(f"[analyst] {b}")
            elif kind == "score_box":
                _save(args.config, lambda c, box=a: setattr(c.events, "score_box", [round(v, 4) for v in box]), "the scoreboard")
    except KeyboardInterrupt:
        print("\n[pitchside] bye!")
        engine.stop()
        engine.join(timeout=5)
    if exit_code:
        raise SystemExit(exit_code)


def _save(path: str, change, what: str) -> None:
    """Change something in the settings file while running."""
    from .config import save

    try:
        cfg = load(path) if Path(path).exists() else load(None)
        change(cfg)
        save(cfg, path)
    except Exception as exc:
        print(f"[pitchside] couldn't save {what}: {exc}")


def cmd_app(args) -> None:
    from .gui import main as gui_main

    gui_main(args.config if args.config != "config.toml" else None)


def main(argv=None) -> None:
    args = _parser().parse_args(argv)
    cmd = args.cmd or "run"
    if cmd == "devices":
        cmd_devices()
    elif cmd == "calibrate":
        cmd_calibrate(args)
    elif cmd == "watch":
        cmd_watch(args)
    elif cmd == "app":
        cmd_app(args)
    else:
        cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
