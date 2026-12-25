"""Requests to Gemini's thinking models: the eyes and brain of the match analyst.

Two kinds of model share the work:

- the quick model is cheap, fast and has a much bigger free allowance. It does
  the constant watching: every look at play and every scoreboard reading.
- the smart models only get the moments that matter: double-checking advice
  before it's said, goals, and the half-time and full-time talks.

Google limits how many free requests each model gets per day. When one runs out
or is too busy, the next one takes over, and the player is told what changed.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass, field

from .config import Config

log = logging.getLogger("pitchside")

NICE_NAMES = {
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
}


def nice(model: str) -> str:
    return NICE_NAMES.get(model, model)


class NoVideo(Exception):
    """The model wouldn't take a video clip; ask again with still pictures."""


@dataclass
class Problem:
    kind: str  # "daily", "minute", "busy", "timeout", "missing", "key" or "bad_request"
    wait: float  # seconds before this model is worth trying again
    text: str = ""
    limit: int | None = None  # requests per day, when Google says


@dataclass
class Answer:
    data: dict
    model: str
    seconds: float


@dataclass
class _ModelState:
    blocked_until: float = 0.0
    problem: Problem | None = None
    misses: int = 0  # failures in a row
    no_thinking: bool = False
    no_schema: bool = False
    no_detail: bool = False
    told: set = field(default_factory=set)


def _error_details(exc) -> list[dict]:
    body = getattr(exc, "details", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        found = inner.get("details") if isinstance(inner, dict) else None
        if isinstance(found, list):
            return [d for d in found if isinstance(d, dict)]
    return []


def _seconds(text, default: float | None = None) -> float | None:
    """Google writes waits as "23565s" or "6h32m45.3s"."""
    s = str(text or "").strip()
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", s)
    if not s or not m or not any(m.groups()):
        return default
    h, mi, se = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + se


def classify(exc: BaseException) -> Problem:
    """What went wrong with a request, and how long to leave that model alone."""
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or "timeout" in type(exc).__name__.lower():
        return Problem("timeout", 8.0, "Google took too long to answer")
    text = str(exc)
    low = text.lower()
    code = getattr(exc, "code", None)
    if not isinstance(code, int):
        m = re.match(r"\s*(\d{3})\b", text)
        code = int(m.group(1)) if m else None

    if code == 429 or "resource_exhausted" in low:
        wait, limit, daily = None, None, "per day" in low or "perday" in low
        for d in _error_details(exc):
            if "retryDelay" in d:
                wait = _seconds(d["retryDelay"])
            for v in d.get("violations") or []:
                if "PerDay" in str(v.get("quotaId", "")):
                    daily = True
                    if str(v.get("quotaValue", "")).isdigit():
                        limit = int(v["quotaValue"])
        if wait is None:
            m = re.search(r"retry in ([0-9hms.]+)", low)
            wait = _seconds(m.group(1).rstrip(".")) if m else None
        if limit is None:
            m = re.search(r"limit: (\d+)", low)
            limit = int(m.group(1)) if m else None
        if daily:
            return Problem("daily", max(60.0, wait or 3600.0), text, limit)
        return Problem("minute", min(max(wait or 20.0, 2.0), 120.0), text, limit)
    if code in (401, 403) or "api key" in low or "api_key" in low or "permission_denied" in low:
        return Problem("key", 600.0, text)
    if code == 404 or "not found" in low:
        return Problem("missing", 86400.0, text)
    if code == 400 or "invalid_argument" in low:
        return Problem("bad_request", 600.0, text)
    return Problem("busy", 15.0, text)


def parse_json(text: str) -> dict | None:
    """One JSON object from a model's reply, tolerating code fences or extra words."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except ValueError:
            return None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]
    return data if isinstance(data, dict) else None


def clock_time(seconds_from_now: float) -> str:
    """Local time that many seconds from now, like "3:00 AM"."""
    return time.strftime("%I:%M %p", time.localtime(time.time() + seconds_from_now)).lstrip("0")


class Brains:
    """on_status(state, text) is called when things change for the player:
    state is "ok", "limited" (smart models used up, quick one still fine) or
    "offline" (nothing available, so no advice about plays)."""

    OFFLINE_AFTER = 90.0  # seconds of nothing but failures before saying so

    def __init__(self, cfg: Config, client_getter, on_status=None):
        self.cfg = cfg
        self._client = client_getter
        self.on_status = on_status or (lambda state, text: None)
        self.states: dict[str, _ModelState] = {}
        self.used: Counter = Counter()  # answers per model this session
        self.failed: Counter = Counter()  # failures per kind this session
        self.state = "ok"
        self.state_text = ""
        self.video_ok = True
        self._first_failure: float | None = None
        self._gate: asyncio.Semaphore | None = None

    # -- which model does what ------------------------------------------------
    def chain(self, tier: str, fallback: bool = True) -> list[str]:
        a = self.cfg.analyst
        quick, smart = [a.quick_model], list(a.smart_models)
        if a.mode == "cheap":
            order = quick
        elif a.mode == "smart":
            order = smart + quick
        elif tier == "smart":
            order = smart + quick
        else:
            # if the quick model is out for the day, the smart ones watch while they last
            order = quick + (smart if fallback or self._gone(a.quick_model) else [])
        return list(dict.fromkeys(m for m in order if m))

    def _gone(self, model: str) -> bool:
        """Out of free requests for today, or not offered at all."""
        state = self.states.get(model)
        return bool(
            state
            and state.problem
            and state.problem.kind in ("daily", "missing")
            and state.blocked_until > time.monotonic()
        )

    def _state_of(self, model: str) -> _ModelState:
        return self.states.setdefault(model, _ModelState())

    def available(self, tier: str = "quick", fallback: bool = True) -> bool:
        now = time.monotonic()
        return any(self._state_of(m).blocked_until <= now for m in self.chain(tier, fallback))

    # -- asking ------------------------------------------------------------------
    async def ask(
        self,
        what: str,
        parts: list,
        system: str,
        schema: dict,
        *,
        tier: str = "quick",
        timeout: float = 20.0,
        thinking: str = "low",
        detail: bool = False,
        fallback: bool = True,
        has_video: bool = False,
        urgent: bool = False,
    ) -> Answer | None:
        """Ask the best available model. None means nobody could answer.
        Urgent questions (is that a goal?) don't queue behind slower ones.

        Raises NoVideo if the model refuses the clip, so the caller can send
        still pictures instead."""
        if self._gate is None:
            self._gate = asyncio.Semaphore(3)  # slow answers must not pile up
        async with contextlib.nullcontext() if urgent else self._gate:
            tried: set[str] = set()
            while True:
                # worked out again after each failure, because a model running
                # out for the day can change who's next
                model = next(
                    (
                        m
                        for m in self.chain(tier, fallback)
                        if m not in tried and self._state_of(m).blocked_until <= time.monotonic()
                    ),
                    None,
                )
                if model is None:
                    break
                tried.add(model)
                answer = await self._try(model, what, parts, system, schema, timeout, thinking, detail, has_video)
                if answer is not None:
                    return answer
        self._maybe_offline()
        return None

    async def _try(self, model, what, parts, system, schema, timeout, thinking, detail, has_video) -> Answer | None:
        state = self._state_of(model)
        for _ in range(4):  # retried only to drop an option this model doesn't take
            started = time.monotonic()
            try:
                response = await asyncio.wait_for(
                    self._generate(model, state, parts, system, schema, timeout, thinking, detail), timeout + 2.0
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                problem = classify(exc)
                if problem.kind == "bad_request" and self._drop_option(model, state, problem, has_video):
                    continue
                self._failed(model, state, problem, what)
                return None
            seconds = time.monotonic() - started
            data = parse_json(getattr(response, "text", "") or "")
            if data is None:
                log.warning("%s: %s gave no usable answer after %.1fs", what, model, seconds)
                self.failed["unreadable"] += 1
                return None
            self._worked(model, state)
            log.info("%s: answered by %s in %.1fs", what, model, seconds)
            return Answer(data, model, seconds)
        return None

    async def _generate(self, model, state, parts, system, schema, timeout, thinking, detail):
        from google.genai import types

        options = dict(
            system_instruction=system,
            response_mime_type="application/json",
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),
        )
        if state.no_schema:
            options["system_instruction"] = (
                system + "\n\nReply with one JSON object that follows this JSON schema:\n" + json.dumps(schema)
            )
        else:
            options["response_json_schema"] = schema
        if thinking and not state.no_thinking:
            options["thinking_config"] = types.ThinkingConfig(thinking_level=thinking.upper())
        if detail and not state.no_detail:
            options["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_HIGH
        return await self._client().aio.models.generate_content(
            model=model,
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(**options),
        )

    def _drop_option(self, model: str, state: _ModelState, problem: Problem, has_video: bool) -> bool:
        """After a 400: turn off whatever this model objected to. True = try again."""
        low = problem.text.lower()
        if "thinking" in low and not state.no_thinking:
            state.no_thinking = True
        elif "schema" in low and not state.no_schema:
            state.no_schema = True
        elif "resolution" in low and not state.no_detail:
            state.no_detail = True
        elif has_video and any(w in low for w in ("video", "mp4", "mime", "fps", "media", "inline")):
            log.warning("%s refused a video clip, so still pictures are used instead: %s", model, problem.text[:200])
            self.video_ok = False
            raise NoVideo(problem.text)
        else:
            return False
        log.info("%s doesn't take one of the options; trying without it (%s)", model, problem.text[:160])
        return True

    # -- keeping track -------------------------------------------------------------
    def _worked(self, model: str, state: _ModelState) -> None:
        self.used[model] += 1
        state.misses = 0
        state.blocked_until = 0.0
        state.problem = None
        state.told.clear()
        self._first_failure = None
        everyone = not any(self._gone(m) for m in self.chain("smart"))
        if self.state == "offline":
            self._set("ok" if everyone else "limited", "The match analyst is back.")
        elif self.state == "limited" and everyone:
            self._set("ok", "")

    def _failed(self, model: str, state: _ModelState, problem: Problem, what: str) -> None:
        state.misses += 1
        self.failed[problem.kind] += 1
        wait = problem.wait
        if problem.kind in ("busy", "timeout"):
            wait = min(120.0, wait * 2 ** min(state.misses - 1, 3))
        state.blocked_until = time.monotonic() + wait
        state.problem = problem
        if self._first_failure is None:
            self._first_failure = time.monotonic()
        # one short line each; Google's quota errors run to a page
        log.warning("%s: %s failed (%s), leaving it for %.0fs: %s", what, model, problem.kind, wait, problem.text[:200])
        if problem.kind in ("daily", "missing", "key") and problem.kind not in state.told:
            state.told.add(problem.kind)
            self._explain(model, problem)

    def _explain(self, model: str, problem: Problem) -> None:
        now = time.monotonic()
        until = clock_time(min(self._state_of(m).blocked_until - now for m in self.chain("smart") if self._gone(m) or m == model))
        if problem.kind == "key":
            self._set("offline", "Google didn't accept your API key for the match analyst. Check it in Settings.")
            return
        # a model that's only busy for a moment still counts
        others = [m for m in self.chain("smart") if m != model and not self._gone(m)]
        if problem.kind == "missing":
            why = f"Google doesn't offer {nice(model)} to your key"
        else:
            count = f" ({problem.limit} requests)" if problem.limit else ""
            why = f"Today's free limit for {nice(model)} is used up{count}"
        if not others:
            self._set(
                "offline",
                f"{why}. The match analyst is off until about {until}, so there's no advice on plays until then.",
            )
        elif others == [self.cfg.analyst.quick_model]:
            tail = f" until about {until}" if problem.kind == "daily" else ""
            self._set("limited", f"{why}. {nice(others[0])} does everything{tail}.")
        elif model == self.cfg.analyst.quick_model:
            self._set("limited", f"{why}. Using {nice(others[0])} while it lasts.")
        else:
            # another smart model takes over: nothing changes for the player
            log.info("%s. Using %s instead.", why, nice(others[0]))

    def _maybe_offline(self) -> None:
        if self.state == "offline" or self._first_failure is None or self.available("quick"):
            return
        if time.monotonic() - self._first_failure >= self.OFFLINE_AFTER:
            self._set("offline", "Google's AI is very busy, so the match analyst is taking a break. It keeps retrying.")

    def _set(self, state: str, text: str) -> None:
        self.state, self.state_text = state, text
        log.info("match analyst is %s: %s", state, text)
        self.on_status(state, text)

    def summary(self) -> str:
        """For the end of a session, like "31 requests (28 Flash-Lite, 3 3.8 Flash)"."""
        total = sum(self.used.values())
        if not total:
            return "no analyst requests"
        each = ", ".join(f"{n} {nice(m)}" for m, n in self.used.most_common())
        failed = sum(self.failed.values())
        return f"{total} analyst request{'s' if total != 1 else ''} ({each})" + (f", {failed} failed" if failed else "")
