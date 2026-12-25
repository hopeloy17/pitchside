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


class FakeBrains:
    """Answers the analyst's and score reader's questions from a script.

    answers maps a word in the question's name ("score", "watching", "double", "goal",
    "talk") to a list of replies (the last one repeats). None = nobody could answer."""

    def __init__(self, **answers):
        self.answers = {k: list(v) if isinstance(v, list) else [v] for k, v in answers.items()}
        self.asked = []  # (what, parts, options)
        self.video_ok = True
        self.state, self.state_text = "ok", ""

    def available(self, tier="quick", fallback=True):
        return True

    async def ask(self, what, parts, system, schema, **options):
        from pitchside.brains import Answer

        self.asked.append((what, parts, options))
        for word, replies in self.answers.items():
            if word in what:
                data = replies.pop(0) if len(replies) > 1 else replies[0]
                return None if data is None else Answer(data, "fake", 0.1)
        return None

    def count(self, word):
        return sum(word in what for what, _, _ in self.asked)

    def summary(self):
        return f"{len(self.asked)} analyst requests"


def score_answer(home, away, clock="12:30", screen="live_match", teams=("LUT", "CAR"), side="home", box=None, visible=True):
    out = {"screen": screen, "scoreboard_visible": visible}
    if visible:
        out.update(home_team=teams[0], away_team=teams[1], home_score=home, away_score=away, clock=clock, player_side=side)
        if box is not None:
            out["score_box"] = box
    return out


def look_answer(plays=(), story="Luton kept it and Nelson lost it on the edge of the box.", **over):
    return {
        "screen": "live_match", "story": story, "clock": "20:10", "score": "1-0", "player_side": "home",
        "ball_mostly": "midfield", "on_top": "even", "pressing": "high", "plays": list(plays), **over,
    }


def play_answer(start=5, end=10, topic="hesitating", **over):
    return {
        "from": start, "to": end, "finished": True, "who": "Nelson", "what": "Nelson held it and the gap closed",
        "better": "Slide it to Brereton early", "good": False, "topic": topic, "matters": 3, **over,
    }


def check_answer(verdict="right", **over):
    return {
        "verdict": verdict, "what_happened": "Nelson waited at the top of the box and Morrison took it.",
        "better": "Brereton was free on the left", "why": "He had two yards.", "move": "driven_pass", **over,
    }


def film(footage, start, seconds, live=True, picture=None):
    """Put some match footage in, 5 frames a second."""
    for i in range(int(seconds * 5) + 1):
        t = start + i / 5
        footage.add(t, draw_score(pitch(i), "1 - 0") if picture is None else picture, live)
