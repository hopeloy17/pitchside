"""`python -m pitchside calibrate`: draw a box around the score so pitchside
knows where to look for goals."""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

import cv2

from .capture import CaptureError, ScreenGrabber
from .config import Config

EXAMPLE = Path(__file__).resolve().parent.parent / "config.example.toml"


def format_box(box) -> str:
    return "score_box = [" + ", ".join(f"{v:.4f}" for v in box) + "]"


def _set_line(text: str, key: str, line: str) -> str:
    pattern = re.compile(rf"^[ \t]*{key}[ \t]*=.*$", re.MULTILINE)
    if pattern.search(text):
        return pattern.sub(line, text, count=1)
    header = re.compile(r"^\[events\][ \t]*$", re.MULTILINE)
    m = header.search(text)
    if m:
        return text[: m.end()] + "\n" + line + text[m.end():]
    sep = "" if text.endswith("\n") or not text else "\n"
    return text + sep + "\n[events]\n" + line + "\n"


def set_score_box(text: str, box) -> str:
    """Return config text with the box set by hand, keeping everything else."""
    return _set_line(_set_line(text, "score_box", format_box(box)), "find_score_box", "find_score_box = false")


def box_from_selection(x: int, y: int, w: int, h: int, scale: float, frame_w: int, frame_h: int):
    """Convert a selection on the scaled-down preview to screen fractions."""
    return [
        (x / scale) / frame_w,
        (y / scale) / frame_h,
        (w / scale) / frame_w,
        (h / scale) / frame_h,
    ]


def grab_screenshot(cfg: Config):
    """One screenshot of the configured monitor (BGR)."""
    grabber = ScreenGrabber(cfg.capture.backend, cfg.capture.monitor)
    try:
        for _ in range(40):  # dxcam can return nothing for the first moment
            frame = grabber.grab()
            if frame is not None:
                return frame.copy()
            time.sleep(0.05)
    finally:
        grabber.close()
    raise CaptureError("couldn't capture the screen")


def calibrate(cfg: Config, config_path: Path, image_path: str | None = None, delay: int = 5) -> None:
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            raise SystemExit(f"couldn't open image {image_path}")
    else:
        print(f"Switch to FIFA with a match on screen. Taking a screenshot in {delay} seconds...")
        for i in range(delay, 0, -1):
            print(f"  {i}...")
            time.sleep(1)
        try:
            frame = grab_screenshot(cfg)
        except CaptureError as exc:
            raise SystemExit(str(exc))

    fh, fw = frame.shape[:2]
    scale = min(1.0, 1280 / fw)
    preview = cv2.resize(frame, (int(fw * scale), int(fh * scale))) if scale < 1 else frame.copy()
    print("Drag a tight box around the TWO SCORE NUMBERS only (not the clock), then press Enter.")
    print("Press C to cancel.")
    title = "pitchside calibrate - box the score, then Enter"
    x, y, w, h = cv2.selectROI(title, preview, showCrosshair=True)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        print("Cancelled; nothing changed.")
        return

    box = box_from_selection(x, y, w, h, scale, fw, fh)
    if not config_path.exists():
        if EXAMPLE.exists():
            shutil.copyfile(EXAMPLE, config_path)
        else:
            config_path.write_text("", encoding="utf-8")
    text = config_path.read_text(encoding="utf-8")
    config_path.write_text(set_score_box(text, box), encoding="utf-8")
    print(f"Saved to {config_path}: {format_box(box)}")
    print("Now check it: python -m pitchside watch --debug, then score a goal.")
