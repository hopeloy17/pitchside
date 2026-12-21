"""Pitchside's notebook: what it has learned about you, kept between sessions.

This isn't retraining a model. Pitchside writes short notes when you react to
what it says ("that tip was useless", "nice one"), when you press Good call or
Not useful in the app, and when you tell it how you play. The notes go into
its instructions next time, so it coaches you the way you like.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

KINDS = ("liked", "disliked", "player", "preference")
KIND_TITLES = {
    "liked": "Comments the player liked",
    "disliked": "Comments the player didn't find useful",
    "player": "About how the player plays",
    "preference": "How the player wants to be coached",
}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


class Notebook:
    def __init__(self, path: Path | str, max_notes: int = 40, enabled: bool = True):
        self.path = Path(path)
        self.max_notes = max_notes
        self.enabled = enabled
        self._lock = threading.Lock()
        self._notes: list[dict] = []
        self.load()

    def load(self) -> None:
        with self._lock:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                notes = data.get("notes", []) if isinstance(data, dict) else []
                self._notes = [
                    n for n in notes if isinstance(n, dict) and n.get("kind") in KINDS and str(n.get("text", "")).strip()
                ]
            except (OSError, ValueError):
                self._notes = []

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"notes": self._notes}, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)

    @property
    def notes(self) -> list[dict]:
        with self._lock:
            return [dict(n) for n in self._notes]

    def add(self, text: str, kind: str, tag: str | None = None) -> bool:
        """Save a note. Returns False if learning is off, the note is empty, or it's a repeat.
        A note with a tag replaces an older note with the same tag."""
        text = " ".join(str(text or "").split())[:240]
        if not self.enabled or not text or kind not in KINDS:
            return False
        with self._lock:
            if any(_norm(n["text"]) == _norm(text) for n in self._notes):
                return False
            if tag:
                self._notes = [n for n in self._notes if n.get("tag") != tag]
            note = {"text": text, "kind": kind, "at": time.strftime("%Y-%m-%d %H:%M")}
            if tag:
                note["tag"] = tag
            self._notes.append(note)
            while len(self._notes) > self.max_notes:
                # forget the oldest "liked"/"disliked" reactions first, keep facts about the player
                for i, n in enumerate(self._notes):
                    if n["kind"] in ("liked", "disliked"):
                        del self._notes[i]
                        break
                else:
                    del self._notes[0]
            try:
                self._save()
            except OSError:
                return False
        return True

    def remove(self, index: int) -> None:
        with self._lock:
            if 0 <= index < len(self._notes):
                del self._notes[index]
                self._save()

    def forget_all(self) -> None:
        with self._lock:
            self._notes = []
            try:
                self._save()
            except OSError:
                pass

    def for_prompt(self, kinds=KINDS, limit: int = 30) -> str:
        """The notes as short bullet lists, newest last."""
        if not self.enabled:
            return ""
        notes = self.notes[-limit:]
        out = []
        for kind in kinds:
            items = [n["text"] for n in notes if n["kind"] == kind]
            if items:
                out.append(KIND_TITLES[kind] + ":\n" + "\n".join(f"- {t}" for t in items))
        return "\n".join(out)
