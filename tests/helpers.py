"""Fake FIFA-ish frames for testing the detectors without a game."""

from __future__ import annotations

import cv2
import numpy as np

W, H = 1280, 720
FPS = 15
BOX = [0.10, 0.05, 0.08, 0.05]  # where the fake score sits


def pitch(step: int) -> np.ndarray:
    """A green pitch with mowing stripes and a few 'players' that move each step."""
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:] = (40, 140, 40)
    offset = (step * 14) % 160  # camera panning
    for x in range(-160, W + 160, 160):
        x0 = x + offset
        cv2.rectangle(frame, (x0, 0), (x0 + 80, H), (50, 165, 50), -1)
    for i in range(6):
        px = int((200 + i * 170 + step * (8 + i)) % W)
        py = int(250 + 50 * np.sin(step / 10 + i))
        cv2.circle(frame, (px, py), 14, (255, 255, 255) if i % 2 else (30, 30, 200), -1)
    return frame


def draw_score(frame: np.ndarray, text: str, box=BOX) -> np.ndarray:
    x0, y0 = int(box[0] * W), int(box[1] * H)
    x1, y1 = int((box[0] + box[2]) * W), int((box[1] + box[3]) * H)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.putText(frame, text, (x0 + 6, y1 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def noise_in_box(frame: np.ndarray, rng: np.random.Generator, box=BOX) -> np.ndarray:
    x0, y0 = int(box[0] * W), int(box[1] * H)
    x1, y1 = int((box[0] + box[2]) * W), int((box[1] + box[3]) * H)
    frame[y0:y1, x0:x1] = rng.integers(0, 255, size=(y1 - y0, x1 - x0, 3), dtype=np.uint8)
    return frame
