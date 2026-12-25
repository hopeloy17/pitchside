"""Pitchside's notebook: what it has learned about you, kept between sessions.

This isn't retraining a model. It keeps three things in learned.json:

- notes: what you tell it about how you play and how you like to be coached,
  and what you thought of its comments
- topics: a running score for each kind of advice. Good call moves it up, Not
  useful moves it down, and that changes what the coach picks to talk about
- matches: a line or two about each match, so it can tell if you're improving

Both AIs read it: the voice, and the match analyst that picks out plays.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from .playbook import TOPICS, label

KIND_TITLES = {
    "player": "What they've said about how they play",
    "focus": "What they want to work on",
    "preference": "How they like to be coached",
    "liked": "Comments they liked",
    "disliked": "Comments they didn't find useful",
}
KINDS = tuple(KIND_TITLES)
MOST_MATCHES = 30


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


class Notebook:
    def __init__(self, path: Path | str, max_notes: int = 60, enabled: bool = True):
        self.path = Path(path)
        self.max_notes = max_notes
        self.enabled = enabled
        self._lock = threading.Lock()
        self._notes: list[dict] = []
        self._topics: dict[str, int] = {}
        self._matches: list[dict] = []
        self.load()

    def load(self) -> None:
        with self._lock:
            self._notes, self._topics, self._matches = [], {}, []
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            if not isinstance(data, dict):
                return
            for n in data.get("notes") or []:
                # notes with a tag were the app's own guesses, from before 0.5.0;
                # matches keep track of that now
                if isinstance(n, dict) and n.get("kind") in KINDS and str(n.get("text", "")).strip() and not n.get("tag"):
                    self._notes.append(n)
            topics = data.get("topics")
            if isinstance(topics, dict):
                self._topics = {k: max(-3, min(3, v)) for k, v in topics.items() if k in TOPICS and isinstance(v, int)}
            self._matches = [m for m in data.get("matches") or [] if isinstance(m, dict) and m.get("result")]

    def _save(self) -> bool:
        tmp = self.path.with_suffix(".tmp")
        data = {"notes": self._notes, "topics": self._topics, "matches": self._matches}
        try:
            tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path)
            return True
        except OSError:
            return False

    # -- notes --------------------------------------------------------------------
    @property
    def notes(self) -> list[dict]:
        with self._lock:
            return [dict(n) for n in self._notes]

    def add(self, text: str, kind: str) -> bool:
        """Save a note. False if learning is off, the note is empty, or it's already there."""
        text = " ".join(str(text or "").split())[:240]
        if not self.enabled or not text or kind not in KINDS:
            return False
        with self._lock:
            if any(_norm(n["text"]) == _norm(text) for n in self._notes):
                return False
            self._notes.append({"text": text, "kind": kind, "at": time.strftime("%Y-%m-%d %H:%M")})
            while len(self._notes) > self.max_notes:
                # forget the oldest reactions first; keep facts about the player
                oldest = next((i for i, n in enumerate(self._notes) if n["kind"] in ("liked", "disliked")), 0)
                del self._notes[oldest]
            return self._save()

    def _bullets(self, kinds, per_kind: int) -> str:
        out = []
        notes = self.notes
        for kind in kinds:
            # newest of each kind, so a pile of reactions can't push out how you play
            items = [n["text"] for n in notes if n["kind"] == kind][-per_kind:]
            if items:
                out.append(KIND_TITLES[kind] + ":\n" + "\n".join(f"- {t}" for t in items))
        return "\n".join(out)

    # -- what kinds of advice they want ------------------------------------------------
    def rate(self, topic: str, liked: bool) -> None:
        """Good call or Not useful, for the kind of advice it was about."""
        if not self.enabled or topic not in TOPICS or topic == "other":
            return
        with self._lock:
            self._topics[topic] = max(-3, min(3, self._topics.get(topic, 0) + (1 if liked else -1)))
            self._save()

    def weight(self, topic: str) -> int:
        """-3 (never again) to 3 (more of this)."""
        return self._topics.get(topic, 0) if self.enabled else 0

    def taste_text(self) -> str:
        if not self.enabled:
            return ""
        good = [label(t) for t, v in self._topics.items() if v > 0]
        bad = [label(t) for t, v in self._topics.items() if v < 0]
        out = []
        if good:
            out.append("Advice they found useful: " + "; ".join(good) + ".")
        if bad:
            out.append("Advice they don't want more of: " + "; ".join(bad) + ".")
        return "\n".join(out)

    # -- past matches ---------------------------------------------------------------------
    @property
    def matches(self) -> list[dict]:
        with self._lock:
            return [dict(m) for m in self._matches]

    def add_match(self, record: dict | None, replace_last: bool = False) -> bool:
        """replace_last: the last match went on after all (extra time), so this is the full story of it."""
        if not self.enabled or not record:
            return False
        with self._lock:
            if replace_last and self._matches:
                self._matches.pop()
            self._matches.append({"at": time.strftime("%Y-%m-%d %H:%M"), **record})
            del self._matches[:-MOST_MATCHES]
            return self._save()

    def last_focus(self) -> tuple[str, str]:
        """What the last talk said to work on: (in words, topic)."""
        for m in reversed(self.matches if self.enabled else []):
            if m.get("focus"):
                return str(m["focus"]), str(m.get("focus_topic") or "")
        return "", ""

    def history_text(self, count: int = 4) -> str:
        """The last few matches, newest last."""
        if not self.enabled:
            return ""
        out = []
        for m in self.matches[-count:]:
            bits = [f"{str(m.get('at', ''))[:10]}: {m['result']}" + ("" if m.get("finished") else " (not finished)")]
            problems = m.get("problems") or {}
            if problems:
                bits.append("trouble with " + ", ".join(f"{label(t)} ({n}x)" for t, n in problems.items()))
            well = m.get("did_well") or {}
            if well:
                bits.append("did well at " + ", ".join(label(t, good=True) for t in well))
            if m.get("focus"):
                bits.append(f"told to work on: {m['focus']}")
            out.append("- " + "; ".join(bits).rstrip(".") + ".")
        return "\n".join(out)

    # -- for the AIs ---------------------------------------------------------------------------
    def about_player(self) -> str:
        """For the match analyst: how they play, what they're working on, what they want to hear about."""
        if not self.enabled:
            return ""
        return "\n".join(t for t in (self._bullets(("player", "focus"), 10), self.taste_text()) if t)

    def for_prompt(self) -> str:
        """For the voice: everything, briefly."""
        if not self.enabled:
            return ""
        bits = [self._bullets(("player", "focus", "preference"), 10), self._bullets(("liked", "disliked"), 5), self.taste_text()]
        history = self.history_text(3)
        if history:
            bits.append("Their last matches:\n" + history)
        return "\n".join(t for t in bits if t)

    def forget_all(self) -> None:
        with self._lock:
            self._notes, self._topics, self._matches = [], {}, []
            self._save()
