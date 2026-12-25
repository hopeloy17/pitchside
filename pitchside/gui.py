"""The Pitchside window.

Open it with the desktop shortcut, or:  python -m pitchside app
"""

from __future__ import annotations

import io
import logging
import os
import queue
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image, ImageTk

from . import __version__
from .config import Config, ConfigError, load, save, settings_path
from .engine import Engine
from .learning import KIND_TITLES, Notebook
from .logs import setup as setup_logging

log = logging.getLogger("pitchside")

ASSETS = Path(__file__).resolve().parent / "assets"
PREVIEW_W, PREVIEW_H = 448, 252
GEMINI_KEY_URL = "https://aistudio.google.com/apikey"
VOICES = ["Kore", "Puck", "Charon", "Fenrir", "Aoede", "Leda", "Orus", "Zephyr"]
TIP_CHOICES = {
    "Off: only goals and when I ask": 0,
    "At most every minute": 60,
    "At most every 2 minutes": 120,
    "At most every 3 minutes": 180,
    "At most every 5 minutes": 300,
}
STYLE_CHOICES = {"Hype man who knows the game": "hype", "Calm coach": "calm"}
CONTROLLER_CHOICES = {"Xbox (A, B, X, Y, RB...)": "xbox", "PlayStation (Cross, Circle, R1...)": "playstation"}
ACCENTS = ["French", "No particular accent", "British", "Nigerian", "American", "Spanish", "Italian", "Brazilian"]
ANALYST_CHOICES = {
    "Automatic (recommended)": "auto",
    "Smart models for everything": "smart",
    "Cheap model for everything": "cheap",
    "Off: no analyst": "",
}
ANALYST_EVERY = {"At least every 30 seconds": 30, "At least every 40 seconds": 40, "At least every minute": 60}
FILTER_CHOICES = {
    "Strong: only clear speech (recommended)": "strong",
    "Normal": "normal",
    "Off: send everything the mic hears": "off",
}
DETAIL_CHOICES = {"Normal": "default", "Low (cheaper)": "low", "Medium": "medium", "High": "high"}
DEFAULT_DEVICE = "Windows default"

STATUS_STYLE = {
    "stopped": ("Not running", "#4b5563"),
    "starting": ("Starting", "#b45309"),
    "connecting": ("Connecting", "#b45309"),
    "reconnecting": ("Reconnecting", "#b45309"),
    "live": ("Live", "#15803d"),
    "watching": ("Testing detection", "#1d4ed8"),
    "error": ("Stopped with a problem", "#b91c1c"),
}

COLORS = {
    "you": "#60a5fa",
    "ai": "#4ade80",
    "event": "#fbbf24",
    "error": "#f87171",
    "info": "#9ca3af",
    "notice": "#fb923c",
    "time": "#6b7280",
}
ANALYST_COLORS = {"watching": "#9ca3af", "limited": "#fbbf24", "offline": "#fb923c"}


def _font(size=13, weight="normal"):
    return ctk.CTkFont(size=size, weight=weight)


def _set_window_icon(win) -> None:
    try:
        if sys.platform == "win32":
            # customtkinter sets its own icon shortly after a window opens; set ours after it
            win.after(300, lambda: win.iconbitmap(str(ASSETS / "icon.ico")))
        else:
            photo = tk.PhotoImage(file=str(ASSETS / "icon.png"))
            win.iconphoto(True, photo)
            win._pitchside_icon = photo  # keep a reference
    except Exception:
        log.exception("couldn't set the window icon")


def _ago(seconds: float) -> str:
    if seconds < 1.5:
        return "just now"
    if seconds < 60:
        return f"{int(seconds)}s ago"
    return f"{int(seconds // 60)} min ago"


class PitchsideApp(ctk.CTk):
    def __init__(self, config_path: Path | None = None, engine_kwargs: dict | None = None):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("green")
        super().__init__()
        self.config_path = Path(config_path) if config_path else settings_path()
        self.engine_kwargs = engine_kwargs or {}
        self.engine: Engine | None = None
        self.mode: str | None = None  # "live" or "watch" while running
        self._stopping = False
        self._last_image_at: float | None = None
        self._image_label_text = ""
        self._preview_image = None
        self._last_ai_text = ""
        self.cfg = self._load_config()
        self.notebook = Notebook(self.config_path.parent / "learned.json", enabled=self.cfg.learning.enabled)

        self.title("Pitchside")
        self.geometry("1100x720")
        self.minsize(980, 660)
        _set_window_icon(self)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(2, weight=1)
        self._build_header()
        self._build_banner()
        self._build_left()
        self._build_conversation()
        self._set_status("stopped", "Press Start, then talk to Pitchside while you play.")
        self._refresh_hints()
        self._refresh_names()
        self.after(50, self._poll)
        self.after(1000, self._tick)

    # -- config ----------------------------------------------------------------
    def _load_config(self) -> Config:
        try:
            return load(self.config_path) if self.config_path.exists() else Config()
        except ConfigError as exc:
            messagebox.showwarning(
                "Pitchside settings",
                f"There's a problem in your settings file, so the defaults are being used:\n\n{exc}\n\n{self.config_path}",
            )
            return Config()

    def save_config(self, cfg: Config) -> None:
        save(cfg, self.config_path)
        self.cfg = cfg
        self._refresh_hints()
        if hasattr(self, "subtitle"):
            self._refresh_names()

    # -- layout ----------------------------------------------------------------
    def _build_header(self) -> None:
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.grid(row=0, column=0, columnspan=2, sticky="ew", padx=20, pady=(16, 6))
        head.grid_columnconfigure(1, weight=1)
        try:
            logo = ctk.CTkImage(Image.open(ASSETS / "icon.png"), size=(40, 40))
            ctk.CTkLabel(head, image=logo, text="").grid(row=0, column=0, rowspan=2, padx=(0, 12))
        except Exception:
            pass
        ctk.CTkLabel(head, text="Pitchside", font=_font(24, "bold"), anchor="w").grid(row=0, column=1, sticky="w")
        self.subtitle = ctk.CTkLabel(head, text="", font=_font(13), text_color=COLORS["info"], anchor="w")
        self.subtitle.grid(row=1, column=1, sticky="w")
        self.status_pill = ctk.CTkLabel(head, text="", corner_radius=12, height=28, font=_font(13, "bold"), padx=14)
        self.status_pill.grid(row=0, column=2, rowspan=2, padx=10)
        self.settings_btn = ctk.CTkButton(
            head, text="Settings", width=100, height=34, fg_color="#374151", hover_color="#4b5563", command=self.open_settings
        )
        self.settings_btn.grid(row=0, column=3, rowspan=2)

    def _build_banner(self) -> None:
        self.banner = ctk.CTkFrame(self, fg_color="#3f2d0c", corner_radius=10)
        self.banner.grid_columnconfigure(0, weight=1)
        self.banner_text = ctk.CTkLabel(self.banner, text="", anchor="w", justify="left", wraplength=820, font=_font(13))
        self.banner_text.grid(row=0, column=0, sticky="ew", padx=14, pady=10)
        self.banner_btn = ctk.CTkButton(self.banner, text="", width=150)
        self.banner_btn.grid(row=0, column=1, padx=10, pady=8)

    def _show_banner(self, text: str, button: str | None = None, command=None, color: str = "#3f2d0c") -> None:
        self.banner.configure(fg_color=color)
        self.banner_text.configure(text=text)
        if button:
            self.banner_btn.configure(text=button, command=command)
            self.banner_btn.grid()
        else:
            self.banner_btn.grid_remove()
        self.banner.grid(row=1, column=0, columnspan=2, sticky="ew", padx=20, pady=(4, 6))

    def _hide_banner(self) -> None:
        self.banner.grid_forget()

    def _build_left(self) -> None:
        left = ctk.CTkFrame(self, corner_radius=14)
        left.grid(row=2, column=0, sticky="nsew", padx=(20, 10), pady=(6, 20))
        left.grid_columnconfigure(0, weight=1)

        buttons = ctk.CTkFrame(left, fg_color="transparent")
        buttons.grid(row=0, column=0, sticky="ew", padx=16, pady=(16, 8))
        buttons.grid_columnconfigure((0, 1), weight=1)
        self.start_btn = ctk.CTkButton(buttons, text="Start", height=46, font=_font(17, "bold"), command=self.toggle_live)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.test_btn = ctk.CTkButton(
            buttons,
            text="Test detection (free)",
            height=46,
            fg_color="#374151",
            hover_color="#4b5563",
            command=self.toggle_watch,
        )
        self.test_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        ctk.CTkLabel(left, text="What Pitchside sees", font=_font(14, "bold"), anchor="w").grid(
            row=1, column=0, sticky="ew", padx=16, pady=(10, 0)
        )
        self.preview_caption = ctk.CTkLabel(left, text="", font=_font(12), text_color=COLORS["info"], anchor="w")
        self.preview_caption.grid(row=2, column=0, sticky="ew", padx=16)
        holder = ctk.CTkFrame(left, width=PREVIEW_W, height=PREVIEW_H, fg_color="#111827", corner_radius=10)
        holder.grid(row=3, column=0, padx=16, pady=(4, 10))
        holder.grid_propagate(False)
        holder.pack_propagate(False)
        self.preview = ctk.CTkLabel(
            holder,
            text="Nothing yet.\nPress Start during a match, or Test detection\nto check that Pitchside can see FIFA.",
            fg_color="transparent",
            text_color=COLORS["info"],
        )
        self.preview.pack(expand=True, fill="both", padx=4, pady=4)

        meters = ctk.CTkFrame(left, fg_color="transparent")
        meters.grid(row=4, column=0, sticky="ew", padx=16, pady=(4, 0))
        meters.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(meters, text="Your mic", width=90, anchor="w").grid(row=0, column=0, sticky="w")
        # the bar turns green while your voice is getting through the mic filter
        self.mic_bar = ctk.CTkProgressBar(meters, height=12)
        self.mic_bar.set(0)
        self.mic_bar.grid(row=0, column=1, sticky="ew", pady=6)
        self.talk_name = ctk.CTkLabel(meters, text="Pitchside", width=90, anchor="w")
        self.talk_name.grid(row=1, column=0, sticky="w")
        self.talk_label = ctk.CTkLabel(meters, text="quiet", text_color=COLORS["info"], anchor="w")
        self.talk_label.grid(row=1, column=1, sticky="w")

        self.info_label = ctk.CTkLabel(
            left, text="", font=_font(12), text_color=COLORS["info"], anchor="w", justify="left", wraplength=PREVIEW_W
        )
        self.info_label.grid(row=5, column=0, sticky="ew", padx=16, pady=(6, 0))

        bottom = ctk.CTkFrame(left, fg_color="transparent")
        bottom.grid(row=6, column=0, sticky="ew", padx=16, pady=(10, 16))
        bottom.grid_columnconfigure(0, weight=1)
        self.calib_btn = ctk.CTkButton(
            bottom, text="Calibrate scoreboard", fg_color="#374151", hover_color="#4b5563", command=self.open_calibrate
        )
        self.calib_btn.grid(row=0, column=0, sticky="ew")
        left.grid_rowconfigure(7, weight=1)

    def _build_conversation(self) -> None:
        right = ctk.CTkFrame(self, corner_radius=14)
        right.grid(row=2, column=1, sticky="nsew", padx=(10, 20), pady=(6, 20))
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(right, fg_color="transparent")
        top.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 4))
        top.grid_columnconfigure(0, weight=1)
        title = ctk.CTkFrame(top, fg_color="transparent")
        title.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(title, text="Conversation", font=_font(14, "bold"), anchor="w").pack(side="left")
        # the score as Pitchside reads it, so you can see at a glance that it's right
        self.score_label = ctk.CTkLabel(title, text="", font=_font(14, "bold"), text_color=COLORS["event"], anchor="w")
        self.score_label.pack(side="left", padx=(14, 0))
        self.good_btn = ctk.CTkButton(
            top, text="Good call", width=84, height=26, state="disabled", command=lambda: self.rate_last(True)
        )
        self.good_btn.grid(row=0, column=1, padx=(0, 6))
        self.bad_btn = ctk.CTkButton(
            top, text="Not useful", width=84, height=26, state="disabled", fg_color="#7f1d1d", hover_color="#991b1b",
            command=lambda: self.rate_last(False),
        )
        self.bad_btn.grid(row=0, column=2, padx=(0, 6))
        ctk.CTkButton(
            top, text="Clear", width=64, height=26, fg_color="#374151", hover_color="#4b5563", command=self.clear_conversation
        ).grid(row=0, column=3)
        self.analyst_label = ctk.CTkLabel(
            top, text="", font=_font(12), text_color=COLORS["info"], anchor="w", justify="left", wraplength=560
        )
        self.analyst_label.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(4, 0))
        self.convo = ctk.CTkTextbox(right, wrap="word", font=_font(14), activate_scrollbars=True)
        self.convo.grid(row=1, column=0, sticky="nsew", padx=12, pady=(4, 6))
        for name, color in COLORS.items():
            self.convo.tag_config(name, foreground=color)
        self.convo.configure(state="disabled")
        self.live_label = ctk.CTkLabel(
            right, text="", font=_font(13), text_color=COLORS["info"], anchor="w", justify="left", wraplength=560
        )
        self.live_label.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 12))
        right.bind(
            "<Configure>",
            lambda e: (
                self.live_label.configure(wraplength=max(200, e.width - 40)),
                self.analyst_label.configure(wraplength=max(200, e.width - 40)),
            ),
        )
        self._add_line("info", "Talk any time once you press Start. What you both say shows up here.")

    # -- conversation ----------------------------------------------------------
    def _add_line(self, kind: str, text: str) -> None:
        tb = self.convo
        tb.configure(state="normal")
        stamp = time.strftime("%H:%M")
        tb.insert("end", f"{stamp}  ", "time")
        if kind == "you":
            tb.insert("end", "You  ", "you")
            tb.insert("end", text + "\n\n")
        elif kind == "ai":
            tb.insert("end", f"{self.ai_name}  ", "ai")
            tb.insert("end", text + "\n\n")
            self._last_ai_text = text
            self.good_btn.configure(state="normal")
            self.bad_btn.configure(state="normal")
        else:
            tb.insert("end", text + "\n\n", kind if kind in COLORS else "info")
        tb.configure(state="disabled")
        tb.see("end")

    def rate_last(self, liked: bool) -> None:
        """Good call / Not useful on the last thing Pitchside said: saved so it learns."""
        text = self._last_ai_text
        if not text:
            return
        if self.engine is not None and self.engine.running:
            self.engine.feedback(text, liked)
        else:
            self.notebook.add(f'"{text[:160]}"', "liked" if liked else "disliked")
        self._add_line("info", "Noted: it'll do more of that." if liked else "Noted: it'll steer away from that.")
        self.good_btn.configure(state="disabled")
        self.bad_btn.configure(state="disabled")

    def clear_conversation(self) -> None:
        self.convo.configure(state="normal")
        self.convo.delete("1.0", "end")
        self.convo.configure(state="disabled")

    # -- status ----------------------------------------------------------------
    def _set_status(self, state: str, text: str = "") -> None:
        label, color = STATUS_STYLE.get(state, (state, "#4b5563"))
        self.status_pill.configure(text=f"  {label}  ", fg_color=color)
        self._status_text = text

    def _refresh_hints(self) -> None:
        if self.engine is not None and self.engine.running:
            return
        if not self.cfg.api_key():
            self._show_banner(
                "Add your Gemini API key to start. It's free to get one from Google AI Studio.",
                "Add API key",
                lambda: self.open_settings(focus_key=True),
            )
        else:
            self._hide_banner()
        # only needed if Pitchside can't find the scoreboard by itself
        needs_hand = not self.cfg.events.score_box and not self.cfg.analyst.enabled
        self.calib_btn.configure(
            text="Set the scoreboard by hand" + (" (needed while the analyst is off)" if needs_hand else ""),
            border_width=2 if needs_hand else 0,
            border_color=COLORS["event"],
        )

    def _set_running_ui(self, mode: str | None) -> None:
        self.mode = mode
        if mode == "live":
            self.start_btn.configure(text="Stop", fg_color="#b91c1c", hover_color="#991b1b", state="normal")
            self.test_btn.configure(state="disabled")
        elif mode == "watch":
            self.test_btn.configure(text="Stop test", fg_color="#b91c1c", hover_color="#991b1b", state="normal")
            self.start_btn.configure(state="disabled")
        else:
            green = ctk.ThemeManager.theme["CTkButton"]["fg_color"]
            green_hover = ctk.ThemeManager.theme["CTkButton"]["hover_color"]
            self.start_btn.configure(text="Start", fg_color=green, hover_color=green_hover, state="normal")
            self.test_btn.configure(text="Test detection (free)", fg_color="#374151", hover_color="#4b5563", state="normal")
        busy = mode is not None
        self.calib_btn.configure(state="disabled" if busy else "normal")

    # -- start / stop ----------------------------------------------------------
    def toggle_live(self) -> None:
        if self.mode == "live":
            self._stop_engine()
            return
        self.cfg = self._load_config()
        if not self.cfg.api_key():
            self.open_settings(focus_key=True)
            return
        self._start_engine(watch_only=False)

    def toggle_watch(self) -> None:
        if self.mode == "watch":
            self._stop_engine()
            return
        self.cfg = self._load_config()
        self._start_engine(watch_only=True)

    def _start_engine(self, watch_only: bool) -> None:
        self._hide_banner()
        self._stopping = False
        self.notebook.enabled = self.cfg.learning.enabled
        kwargs = dict(self.engine_kwargs)
        kwargs.setdefault("notebook", self.notebook)
        self.engine = Engine(self.cfg, watch_only=watch_only, **kwargs)
        self.engine.start()
        self._set_running_ui("watch" if watch_only else "live")
        self.info_label.configure(text="")
        if watch_only:
            self._add_line("info", "Testing detection. Score a goal or pause FIFA and watch for messages here. Nothing is sent to the AI.")

    def _stop_engine(self) -> None:
        if self.engine is None:
            return
        self._stopping = True
        self.engine.stop()
        btn = self.start_btn if self.mode == "live" else self.test_btn
        btn.configure(text="Stopping...", state="disabled")

    def _engine_finished(self) -> None:
        self._set_running_ui(None)
        self.engine = None
        self.mic_bar.set(0)
        self.talk_label.configure(text="quiet", text_color=COLORS["info"])
        self.live_label.configure(text="")
        self.analyst_label.configure(text="")
        self.score_label.configure(text="")
        self._refresh_hints()

    # -- messages from the engine ----------------------------------------------
    def _poll(self) -> None:
        engine = self.engine
        if engine is not None:
            for _ in range(200):
                try:
                    kind, a, b = engine.messages.get_nowait()
                except queue.Empty:
                    break
                try:
                    self._handle(kind, a, b)
                except Exception:
                    log.exception("handling %s", kind)
            if self.engine is not None:
                self.mic_bar.set(engine.mic_level())
                hearing = engine.hearing_speech()
                if hearing != getattr(self, "_mic_hearing", None):
                    self._mic_hearing = hearing
                    self.mic_bar.configure(progress_color=COLORS["ai"] if hearing else "#6b7280")
                if engine.ai_speaking():
                    self.talk_label.configure(text="talking", text_color=COLORS["ai"])
                else:
                    self.talk_label.configure(text="quiet", text_color=COLORS["info"])
                if self.mode == "live":
                    self.info_label.configure(text=self._live_info())
        self.after(50, self._poll)

    def _live_info(self) -> str:
        engine = self.engine
        parts = []
        if engine and engine.capture is not None and engine.capture.backend_name:
            parts.append(f"Screen capture: {engine.capture.backend_name}")
        if engine and engine.capture is not None:
            parts.append("Game: paused" if engine.paused() else "Game: playing")
        return "   ·   ".join(parts) + (f"\n{self._status_text}" if self._status_text else "")

    def _handle(self, kind, a, b) -> None:
        if kind == "status":
            self._set_status(a, b or "")
            if a == "error":
                self._add_line("error", b)
                if "api key" in (b or "").lower():
                    self._show_banner(b, "Open Settings", lambda: self.open_settings(focus_key=True), color="#4c1414")
                else:
                    self._show_banner(b, None, None, color="#4c1414")
                self._engine_finished()
            elif a == "stopped":
                self._engine_finished()
                self._set_status("stopped", "")
            elif a in ("live", "reconnecting") and b:
                quiet_retry = b == "Reconnecting..."
                self._add_line("info" if a == "live" or quiet_retry else "error", b)
        elif kind == "line":
            if a == "you_partial":
                self.live_label.configure(text=f"You: {b}", text_color=COLORS["you"])
            elif a == "ai_partial":
                self.live_label.configure(text=f"{self.ai_name}: {b}", text_color=COLORS["ai"])
            else:
                if a in ("you", "ai"):
                    self.live_label.configure(text="")
                self._add_line(a, b)
        elif kind == "image":
            self._show_preview(a, b)
        elif kind == "names":
            self._names_changed(a, b)
        elif kind == "analyst":
            self._show_analyst(a, b or "")
        elif kind == "score":
            self.score_label.configure(text=a or "")
        elif kind == "score_box":
            self._save_score_box(a)
        elif kind == "capture":
            self._add_line("info", f"Watching your screen (capture method: {a}).")
        elif kind == "metrics":
            m = a
            ev = self.cfg.events
            self.info_label.configure(
                text=(
                    f"Screen movement {m.scene_diff:4.1f}  (frozen below {ev.pause_threshold:g})\n"
                    f"Score box changing {m.roi_motion:4.1f}%  (still below {ev.score_still_threshold:g}%)\n"
                    f"Score box vs last score {m.roi_vs_baseline:4.1f}%  (new score at {ev.score_change_threshold:g}%)"
                    + ("\nGame looks paused" if m.paused else "")
                )
            )

    def _show_analyst(self, state: str, text: str) -> None:
        """What the match analyst last saw, or why it isn't looking."""
        name = {"offline": "Match analyst (not available)", "limited": "Match analyst (cheap model only)"}.get(state, "Match analyst")
        self.analyst_label.configure(
            text=f"{name}: {text}" if state != "off" and text else "", text_color=ANALYST_COLORS.get(state, COLORS["info"])
        )

    def _save_score_box(self, box: list) -> None:
        """Pitchside found the scoreboard by itself: remember where, for next time."""
        try:
            cfg = self._load_config()
            cfg.events.score_box = [round(v, 4) for v in box]
            self.save_config(cfg)
        except (ConfigError, OSError) as exc:
            log.warning("couldn't save where the scoreboard is: %s", exc)

    @property
    def ai_name(self) -> str:
        return self.cfg.ai.name or "Pitchside"

    def _refresh_names(self) -> None:
        name = self.ai_name
        sub = "Your FIFA 19 voice buddy"
        if name != "Pitchside":
            sub = f"{name}, your FIFA 19 hype man"
        if self.cfg.ai.user_name:
            sub += f"  ·  calls you {self.cfg.ai.user_name}"
        self.subtitle.configure(text=sub)
        self.talk_name.configure(text=name if len(name) <= 12 else name[:11] + "…")

    def _names_changed(self, name: str, user_name: str) -> None:
        """You renamed the AI (or yourself) by voice: save it for next time."""
        try:
            cfg = self._load_config()
            cfg.ai.name, cfg.ai.user_name = name, user_name
            self.save_config(cfg)
        except (ConfigError, OSError) as exc:
            self._add_line("error", f"Couldn't save the new names: {exc}")
            return
        self._refresh_names()
        line = f"Saved: it's called {name}"
        if user_name:
            line += f", and it calls you {user_name}"
        self._add_line("info", line + ". Change them any time by asking, or in Settings.")

    def _show_preview(self, jpeg: bytes, label: str) -> None:
        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        scale = min((PREVIEW_W - 8) / img.width, (PREVIEW_H - 8) / img.height)
        size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
        self._preview_image = ctk.CTkImage(img, size=size)
        self.preview.configure(image=self._preview_image, text="")
        self._last_image_at = time.monotonic()
        self._image_label_text = label
        self._update_caption()

    def _update_caption(self) -> None:
        if self._last_image_at is None:
            self.preview_caption.configure(text="")
            return
        if self.mode == "watch":
            self.preview_caption.configure(text=self._image_label_text)
        else:
            ago = _ago(time.monotonic() - self._last_image_at)
            self.preview_caption.configure(text=f"Last {self._image_label_text} sent to the AI {ago}")

    def _tick(self) -> None:
        self._update_caption()
        self.after(1000, self._tick)

    # -- windows -----------------------------------------------------------------
    def open_settings(self, focus_key: bool = False) -> None:
        SettingsWindow(self, focus_key=focus_key)

    def open_calibrate(self) -> None:
        if self.engine is not None and self.engine.running:
            return
        CalibrateWindow(self)

    def on_close(self) -> None:
        if self.engine is not None and self.engine.running:
            self.engine.stop()
            self.engine.join(timeout=3)
        self.destroy()

    def report_callback_exception(self, exc, val, tb) -> None:
        log.error("UI error", exc_info=(exc, val, tb))
        messagebox.showerror("Pitchside", f"Something went wrong:\n\n{val}\n\nDetails are in pitchside.log.")


class _Dialog(ctk.CTkToplevel):
    def __init__(self, app: PitchsideApp, title: str, size: str):
        super().__init__(app)
        self.app = app
        self.title(title)
        w, h = (int(v) for v in size.split("x"))
        app.update_idletasks()
        x = app.winfo_rootx() + max(0, (app.winfo_width() - w) // 2)
        y = app.winfo_rooty() + max(0, (app.winfo_height() - h) // 3)
        self.geometry(f"{size}+{x}+{y}")
        self.transient(app)
        _set_window_icon(self)
        self.after(150, self._grab)

    def _grab(self) -> None:
        try:
            self.lift()
            self.focus_force()
            self.grab_set()
        except tk.TclError:
            self.after(150, self._grab)


class SettingsWindow(_Dialog):
    def __init__(self, app: PitchsideApp, focus_key: bool = False):
        super().__init__(app, "Pitchside settings", "700x740")
        self.resizable(False, False)
        cfg = app._load_config()
        self.cfg = cfg
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        tabs = ctk.CTkTabview(self)
        tabs.grid(row=0, column=0, sticky="nsew", padx=16, pady=(8, 0))
        general = tabs.add("General")
        coaching = tabs.add("Coaching")
        game = tabs.add("Game")
        audio = tabs.add("Audio")
        learning = tabs.add("Learning")
        for tab in (general, coaching, game, audio, learning):
            tab.grid_columnconfigure(1, weight=1)

        # General
        r = 0
        ctk.CTkLabel(general, text="Gemini API key", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(10, 2))
        r += 1
        self.key_entry = ctk.CTkEntry(general, show="•", placeholder_text="Paste your key here")
        self.key_entry.insert(0, cfg.ai.api_key)
        self.key_entry.grid(row=r, column=0, columnspan=2, sticky="ew")
        self.show_key = ctk.CTkCheckBox(general, text="Show", width=60, command=self._toggle_key)
        self.show_key.grid(row=r, column=2, padx=(8, 0))
        r += 1
        key_row = ctk.CTkFrame(general, fg_color="transparent")
        key_row.grid(row=r, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        ctk.CTkButton(key_row, text="Get a free key", width=120, height=26, command=lambda: webbrowser.open(GEMINI_KEY_URL)).pack(side="left")
        env_note = (
            "The GEMINI_API_KEY environment variable is set on this PC and is used instead of this box."
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            else "Saved in config.toml on this PC only. It's never uploaded to GitHub."
        )
        ctk.CTkLabel(key_row, text=env_note, font=_font(11), text_color=COLORS["info"], wraplength=400, justify="left").pack(
            side="left", padx=10
        )
        r += 1
        ctk.CTkLabel(general, text="Its name (it answers to this)", font=_font(13, "bold")).grid(
            row=r, column=0, sticky="w", pady=(18, 2)
        )
        ctk.CTkLabel(general, text="What it calls you", font=_font(13, "bold")).grid(
            row=r, column=1, columnspan=2, sticky="w", pady=(18, 2), padx=(16, 0)
        )
        r += 1
        self.ai_name = ctk.CTkEntry(general, placeholder_text="Pitchside")
        self.ai_name.insert(0, cfg.ai.name)
        self.ai_name.grid(row=r, column=0, sticky="ew")
        self.user_name = ctk.CTkEntry(general, placeholder_text="Your name or nickname", width=220)
        if cfg.ai.user_name:
            self.user_name.insert(0, cfg.ai.user_name)
        self.user_name.grid(row=r, column=1, columnspan=2, sticky="w", padx=(16, 0))
        r += 1
        ctk.CTkLabel(
            general,
            text='You can also change these by voice: "call yourself Pierre", "call me Boss".',
            font=_font(11),
            text_color=COLORS["info"],
        ).grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        ctk.CTkLabel(general, text="Voice", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        ctk.CTkLabel(general, text="Accent (it always speaks English)", font=_font(13, "bold")).grid(
            row=r, column=1, columnspan=2, sticky="w", pady=(18, 2), padx=(16, 0)
        )
        r += 1
        self.voice = ctk.CTkComboBox(general, values=VOICES)
        self.voice.set(cfg.ai.voice)
        self.voice.grid(row=r, column=0, sticky="w")
        self.accent = ctk.CTkComboBox(general, values=ACCENTS, width=220)
        self.accent.set(cfg.ai.accent or "No particular accent")
        self.accent.grid(row=r, column=1, columnspan=2, sticky="w", padx=(16, 0))
        r += 1
        ctk.CTkLabel(
            general, text="Pick one or type your own, like \"Parisian\".", font=_font(11), text_color=COLORS["info"]
        ).grid(row=r, column=1, columnspan=2, sticky="w", padx=(16, 0))
        r += 1
        ctk.CTkLabel(general, text="About you and how you play", font=_font(13, "bold")).grid(
            row=r, column=0, columnspan=3, sticky="w", pady=(18, 2)
        )
        r += 1
        self.persona = ctk.CTkTextbox(general, height=80, wrap="word")
        self.persona.insert("1.0", cfg.ai.persona)
        self.persona.grid(row=r, column=0, columnspan=3, sticky="ew")
        r += 1
        ctk.CTkLabel(
            general,
            text='The voice and the match analyst both read this. For example: "My career is with Leeds. '
            'I rush my passes near the box, and I want to win the ball higher up."',
            wraplength=640,
            justify="left",
            font=_font(11),
            text_color=COLORS["info"],
        ).grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        ctk.CTkLabel(general, text="Model", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        r += 1
        self.model = ctk.CTkEntry(general)
        self.model.insert(0, cfg.ai.model)
        self.model.grid(row=r, column=0, columnspan=2, sticky="ew")

        # Coaching
        r = 0
        ctk.CTkLabel(coaching, text="Personality", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(10, 2))
        self.style = ctk.CTkOptionMenu(coaching, values=list(STYLE_CHOICES), width=280)
        self.style.set(next((k for k, v in STYLE_CHOICES.items() if v == cfg.ai.style), list(STYLE_CHOICES)[0]))
        self.style.grid(row=r, column=1, sticky="e", pady=(10, 2))
        r += 1
        ctk.CTkLabel(
            coaching,
            text="Celebrates your goals, backs you up when you concede, and only talks when it has\n"
            "something real to say. No random filler.",
            font=_font(11),
            text_color=COLORS["info"],
            justify="left",
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ctk.CTkLabel(coaching, text="Your controller", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        self.controller = ctk.CTkOptionMenu(coaching, values=list(CONTROLLER_CHOICES), width=280)
        self.controller.set(next((k for k, v in CONTROLLER_CHOICES.items() if v == cfg.ai.controller), list(CONTROLLER_CHOICES)[0]))
        self.controller.grid(row=r, column=1, sticky="e", pady=(18, 2))
        r += 1
        ctk.CTkLabel(
            coaching, text="Tips name the buttons for this controller (FIFA 19 Classic controls).", font=_font(11), text_color=COLORS["info"]
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ctk.CTkLabel(coaching, text="Coaching tips during play", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        self.tips = ctk.CTkOptionMenu(coaching, values=list(TIP_CHOICES), width=280)
        tips = cfg.stream.tips_every_seconds
        self.tips.set(next((k for k, v in TIP_CHOICES.items() if v == tips), f"At most every {tips:g} seconds"))
        self.tips.grid(row=r, column=1, sticky="e", pady=(18, 2))
        r += 1
        ctk.CTkLabel(
            coaching,
            text="Advice is checked against the footage a second time before it's said, and waits for a\n"
            "calm moment like a replay or a stoppage.",
            font=_font(11),
            text_color=COLORS["info"],
            justify="left",
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ctk.CTkLabel(coaching, text="Match analyst", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        self.analyst = ctk.CTkOptionMenu(coaching, values=list(ANALYST_CHOICES), width=280)
        current = cfg.analyst.mode if cfg.analyst.enabled else ""
        self.analyst.set(next((k for k, v in ANALYST_CHOICES.items() if v == current), list(ANALYST_CHOICES)[0]))
        self.analyst.grid(row=r, column=1, sticky="e", pady=(18, 2))
        r += 1
        ctk.CTkLabel(coaching, text="Studies your play", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(10, 2))
        self.analyst_every = ctk.CTkOptionMenu(coaching, values=list(ANALYST_EVERY), width=280)
        self.analyst_every.set(
            next((k for k, v in ANALYST_EVERY.items() if v == cfg.analyst.every_seconds), "At least every 40 seconds")
        )
        self.analyst_every.grid(row=r, column=1, sticky="e", pady=(10, 2))
        r += 1
        ctk.CTkLabel(
            coaching,
            text="Automatic: a cheap, quick model watches video of your play and reads the score, and smarter\n"
            "ones double-check advice and study goals. It's made to fit Google's free daily limits.\n"
            "Smart models for everything only works with billing turned on.",
            font=_font(11),
            text_color=COLORS["info"],
            justify="left",
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        self.talks = ctk.CTkSwitch(coaching, text="A short team talk at half-time and full-time")
        if cfg.analyst.match_talks:
            self.talks.select()
        self.talks.grid(row=r, column=0, columnspan=2, sticky="w", pady=(16, 2))
        r += 1
        self.talk_pause = ctk.CTkSwitch(coaching, text="Give me a quick review when I pause")
        if cfg.stream.talk_on_pause:
            self.talk_pause.select()
        self.talk_pause.grid(row=r, column=0, columnspan=2, sticky="w", pady=(8, 2))

        # Game
        r = 0
        ctk.CTkLabel(game, text="Send a screenshot every", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(10, 2))
        self.interval_value = ctk.CTkLabel(game, text="")
        self.interval_value.grid(row=r, column=1, sticky="e", pady=(10, 2))
        r += 1
        self.interval = ctk.CTkSlider(game, from_=1, to=5, number_of_steps=8, command=self._interval_changed)
        self.interval.set(min(5, max(1, cfg.stream.ambient_every_seconds)))
        self.interval.grid(row=r, column=0, columnspan=2, sticky="ew")
        self._interval_changed(self.interval.get())
        r += 1
        ctk.CTkLabel(
            game, text="More often = Pitchside keeps up better, but costs more.", font=_font(11), text_color=COLORS["info"]
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ctk.CTkLabel(game, text="Image detail", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        self.detail = ctk.CTkOptionMenu(game, values=list(DETAIL_CHOICES))
        self.detail.set(next((k for k, v in DETAIL_CHOICES.items() if v == cfg.ai.media_resolution), "Normal"))
        self.detail.grid(row=r, column=1, sticky="e", pady=(18, 2))
        r += 1
        ctk.CTkLabel(game, text="Monitor FIFA is on", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        monitors = ["Main monitor", "Monitor 2", "Monitor 3", "Monitor 4"]
        self.monitor = ctk.CTkOptionMenu(game, values=monitors)
        self.monitor.set(monitors[min(cfg.capture.monitor, 3)])
        self.monitor.grid(row=r, column=1, sticky="e", pady=(18, 2))

        # Audio
        from .audio import device_names

        r = 0
        ins = [DEFAULT_DEVICE] + device_names("input")
        outs = [DEFAULT_DEVICE] + device_names("output")
        ctk.CTkLabel(audio, text="Microphone", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(10, 2))
        r += 1
        self.mic = ctk.CTkOptionMenu(audio, values=ins, dynamic_resizing=False, width=520)
        self.mic.set(cfg.audio.input_device or DEFAULT_DEVICE)
        self.mic.grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ctk.CTkLabel(audio, text="Speakers or headphones", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        r += 1
        self.spk = ctk.CTkOptionMenu(audio, values=outs, dynamic_resizing=False, width=520)
        self.spk.set(cfg.audio.output_device or DEFAULT_DEVICE)
        self.spk.grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ctk.CTkLabel(audio, text="Mic filter", font=_font(13, "bold")).grid(row=r, column=0, sticky="w", pady=(18, 2))
        self.filter = ctk.CTkOptionMenu(audio, values=list(FILTER_CHOICES), width=300)
        self.filter.set(next((k for k, v in FILTER_CHOICES.items() if v == cfg.audio.mic_filter), list(FILTER_CHOICES)[0]))
        self.filter.grid(row=r, column=1, sticky="e", pady=(18, 2))
        r += 1
        ctk.CTkLabel(
            audio,
            text="Stops controller clicks and background noise from making Pitchside stop talking.",
            font=_font(11),
            text_color=COLORS["info"],
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        self.echo = ctk.CTkSwitch(audio, text="Echo filter: keep the game's sound out of my mic")
        if cfg.audio.echo_filter:
            self.echo.select()
        self.echo.grid(row=r, column=0, columnspan=2, sticky="w", pady=(18, 2))
        r += 1
        ctk.CTkLabel(
            audio,
            text="For speakers: takes out FIFA's commentators, the crowd and Pitchside's own voice, like a phone does.",
            font=_font(11),
            text_color=COLORS["info"],
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        self.interrupt = ctk.CTkSwitch(audio, text="Talking over Pitchside makes it stop and listen")
        if cfg.audio.allow_interrupt:
            self.interrupt.select()
        self.interrupt.grid(row=r, column=0, columnspan=2, sticky="w", pady=(14, 2))
        r += 1
        self.mute = ctk.CTkSwitch(audio, text="Mute my mic while Pitchside talks")
        if cfg.audio.mute_mic_while_ai_speaks:
            self.mute.select()
        self.mute.grid(row=r, column=0, columnspan=2, sticky="w", pady=(14, 2))
        r += 1
        ctk.CTkLabel(
            audio,
            text="Only if it still hears itself with the echo filter on. You can't talk over it while it's muted.",
            font=_font(11),
            text_color=COLORS["info"],
            wraplength=520,
            justify="left",
        ).grid(row=r, column=0, columnspan=2, sticky="w")

        # Learning
        r = 0
        self.learn = ctk.CTkSwitch(learning, text="Learn from my reactions and how I play")
        if cfg.learning.enabled:
            self.learn.select()
        self.learn.grid(row=r, column=0, columnspan=2, sticky="w", pady=(10, 2))
        r += 1
        ctk.CTkLabel(
            learning,
            text="It remembers what you tell it about how you play, what you thought of its advice, and how your\n"
            "matches went. Good call and Not useful change what it brings up, right away.",
            font=_font(11),
            text_color=COLORS["info"],
            justify="left",
        ).grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ctk.CTkLabel(learning, text="What it has learned so far", font=_font(13, "bold")).grid(
            row=r, column=0, sticky="w", pady=(16, 2)
        )
        ctk.CTkButton(
            learning, text="Forget everything", width=140, fg_color="#7f1d1d", hover_color="#991b1b", command=self._forget
        ).grid(row=r, column=1, sticky="e", pady=(16, 2))
        r += 1
        self.notes_box = ctk.CTkTextbox(learning, height=330, wrap="word")
        self.notes_box.grid(row=r, column=0, columnspan=2, sticky="nsew")
        self._show_notes()

        # footer
        foot = ctk.CTkFrame(self, fg_color="transparent")
        foot.grid(row=1, column=0, sticky="ew", padx=16, pady=12)
        foot.grid_columnconfigure(0, weight=1)
        self.error = ctk.CTkLabel(foot, text="", text_color=COLORS["error"], anchor="w", wraplength=330, justify="left")
        self.error.grid(row=0, column=0, sticky="ew")
        ctk.CTkButton(foot, text="Cancel", width=90, fg_color="#374151", hover_color="#4b5563", command=self.destroy).grid(
            row=0, column=1, padx=6
        )
        ctk.CTkButton(foot, text="Save", width=90, command=self._save).grid(row=0, column=2)
        if app.engine is not None and app.engine.running:
            self.error.configure(text="Changes apply the next time you press Start.", text_color=COLORS["info"])
        if focus_key:
            self.after(250, self.key_entry.focus_set)

    def _show_notes(self) -> None:
        book = self.app.notebook
        notes = book.notes
        self.notes_box.configure(state="normal")
        self.notes_box.delete("1.0", "end")
        for kind, title in KIND_TITLES.items():
            items = [n for n in notes if n["kind"] == kind]
            if items:
                self.notes_box.insert("end", title.replace("they've", "you've").replace("they", "you") + "\n")
                for n in items:
                    self.notes_box.insert("end", f"  - {n['text']}  ({n.get('at', '')})\n")
                self.notes_box.insert("end", "\n")
        for title, text in (("Advice you want more or less of", book.taste_text()), ("Your last matches", book.history_text(10))):
            if text:
                self.notes_box.insert("end", title + "\n" + text.replace("they", "you") + "\n\n")
        if self.notes_box.get("1.0", "end").strip() == "":
            self.notes_box.insert("end", "Nothing yet. Play a match and react to what it says.")
        self.notes_box.configure(state="disabled")

    def _forget(self) -> None:
        if messagebox.askyesno("Pitchside", "Forget everything it has learned about you?", parent=self):
            self.app.notebook.forget_all()
            self._show_notes()

    def _toggle_key(self) -> None:
        self.key_entry.configure(show="" if self.show_key.get() else "•")

    def _interval_changed(self, value) -> None:
        self.interval_value.configure(text=f"{float(value):g} seconds")

    def _save(self) -> None:
        cfg = self.cfg
        from .session import clean_name

        cfg.ai.api_key = self.key_entry.get().strip()
        cfg.ai.name = clean_name(self.ai_name.get()) or "Pitchside"
        cfg.ai.user_name = clean_name(self.user_name.get())
        cfg.ai.voice = self.voice.get().strip() or "Kore"
        cfg.ai.persona = self.persona.get("1.0", "end").strip()
        cfg.ai.model = self.model.get().strip() or Config().ai.model
        cfg.ai.media_resolution = DETAIL_CHOICES.get(self.detail.get(), "default")
        accent = self.accent.get().strip()
        cfg.ai.accent = "" if accent.lower() in ("", "no particular accent", "none") else accent
        cfg.ai.style = STYLE_CHOICES.get(self.style.get(), "hype")
        cfg.ai.controller = CONTROLLER_CHOICES.get(self.controller.get(), "xbox")
        cfg.stream.ambient_every_seconds = round(float(self.interval.get()) * 2) / 2
        if self.tips.get() in TIP_CHOICES:
            cfg.stream.tips_every_seconds = float(TIP_CHOICES[self.tips.get()])
        cfg.stream.talk_on_pause = bool(self.talk_pause.get())
        mode = ANALYST_CHOICES.get(self.analyst.get(), "auto")
        cfg.analyst.enabled = bool(mode)
        if mode:
            cfg.analyst.mode = mode
        cfg.analyst.every_seconds = float(ANALYST_EVERY.get(self.analyst_every.get(), 40))
        cfg.analyst.match_talks = bool(self.talks.get())
        cfg.learning.enabled = bool(self.learn.get())
        self.app.notebook.enabled = cfg.learning.enabled
        cfg.audio.mic_filter = FILTER_CHOICES.get(self.filter.get(), "strong")
        cfg.audio.allow_interrupt = bool(self.interrupt.get())
        cfg.audio.echo_filter = bool(self.echo.get())
        cfg.capture.monitor = ["Main monitor", "Monitor 2", "Monitor 3", "Monitor 4"].index(self.monitor.get())
        cfg.audio.input_device = "" if self.mic.get() == DEFAULT_DEVICE else self.mic.get()
        cfg.audio.output_device = "" if self.spk.get() == DEFAULT_DEVICE else self.spk.get()
        cfg.audio.mute_mic_while_ai_speaks = bool(self.mute.get())
        try:
            self.app.save_config(cfg)
        except (ConfigError, OSError) as exc:
            self.error.configure(text=f"Couldn't save: {exc}", text_color=COLORS["error"])
            return
        self.destroy()


class CalibrateWindow(_Dialog):
    """Take a screenshot, then drag a box around the score."""

    CANVAS_W, CANVAS_H = 960, 540
    DELAY = 5

    def __init__(self, app: PitchsideApp):
        super().__init__(app, "Set the scoreboard by hand", "1000x760")
        self.frame = None
        self.photo = None
        self.scale = 1.0
        self.offset = (0, 0)
        self.start = None
        self.rect = None
        self.box = None
        self.grid_columnconfigure(0, weight=1)

        self.step = ctk.CTkLabel(self, text="", font=_font(14), justify="left", anchor="w", wraplength=940)
        self.step.grid(row=0, column=0, sticky="ew", padx=20, pady=(16, 8))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.grid(row=1, column=0, sticky="ew", padx=20)
        self.capture_btn = ctk.CTkButton(row, text=f"Capture in {self.DELAY} seconds", command=self._capture)
        self.capture_btn.pack(side="left")
        ctk.CTkButton(
            row, text="Use a screenshot file...", fg_color="#374151", hover_color="#4b5563", command=self._open_file
        ).pack(side="left", padx=10)

        self.canvas = tk.Canvas(self, width=self.CANVAS_W, height=self.CANVAS_H, bg="#111827", highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=2, column=0, padx=20, pady=12)
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)

        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.grid(row=3, column=0, sticky="ew", padx=20, pady=(0, 16))
        bottom.grid_columnconfigure(1, weight=1)
        self.zoom = ctk.CTkLabel(bottom, text="", width=240, height=70, fg_color="#111827", corner_radius=8)
        self.zoom.grid(row=0, column=0, rowspan=2)
        self.zoom_text = ctk.CTkLabel(bottom, text="", anchor="w", justify="left", text_color=COLORS["info"], wraplength=440)
        self.zoom_text.grid(row=0, column=1, sticky="ew", padx=14)
        ctk.CTkButton(bottom, text="Cancel", width=90, fg_color="#374151", hover_color="#4b5563", command=self.destroy).grid(
            row=0, column=2, padx=6
        )
        self.save_btn = ctk.CTkButton(bottom, text="Save", width=90, state="disabled", command=self._save)
        self.save_btn.grid(row=0, column=3)
        if not app.cfg.events.find_score_box:  # it was set by hand before
            ctk.CTkButton(
                row, text="Find it automatically again", fg_color="#374151", hover_color="#4b5563", command=self._automatic
            ).pack(side="right")
        self._intro()

    def _intro(self) -> None:
        self.step.configure(
            text="Pitchside normally finds the scoreboard by itself. If it keeps getting it wrong, show it here.\n"
            "1. Start a match in FIFA 19 so the scoreboard is on screen.\n"
            f"2. Press Capture, then switch to FIFA. Pitchside takes a screenshot after {self.DELAY} seconds and comes back.\n"
            "3. Drag a tight box around the two score numbers. Leave the match clock out."
        )
        self.canvas.delete("all")
        self.canvas.create_text(
            self.CANVAS_W // 2, self.CANVAS_H // 2, text="Your screenshot will appear here", fill="#6b7280", font=("TkDefaultFont", 14)
        )

    # -- getting a screenshot ----------------------------------------------------
    def _capture(self) -> None:
        self.capture_btn.configure(state="disabled")
        self.grab_release()
        self.withdraw()
        self.app.iconify()
        self.after(self.DELAY * 1000, self._do_capture)

    def _do_capture(self) -> None:
        from .calibrate import grab_screenshot

        result: dict = {}

        def work() -> None:
            try:
                result["frame"] = grab_screenshot(self.app.cfg)
            except Exception as exc:
                result["error"] = exc

        t = threading.Thread(target=work, daemon=True)
        t.start()

        def check() -> None:
            if t.is_alive():
                self.after(50, check)
                return
            self.app.deiconify()
            self.deiconify()
            self.capture_btn.configure(state="normal")
            self._grab()
            if "error" in result:
                self.step.configure(text=f"Couldn't take a screenshot: {result['error']}")
            else:
                self._show(result["frame"])

        check()

    def _open_file(self) -> None:
        import cv2

        path = filedialog.askopenfilename(
            parent=self, title="Pick a FIFA screenshot", filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return
        frame = cv2.imread(path)
        if frame is None:
            self.step.configure(text="Couldn't open that image.")
            return
        self._show(frame)

    # -- drawing the box -----------------------------------------------------------
    def _show(self, frame_bgr) -> None:
        self.frame = frame_bgr
        h, w = frame_bgr.shape[:2]
        self.scale = min(self.CANVAS_W / w, self.CANVAS_H / h)
        dw, dh = int(w * self.scale), int(h * self.scale)
        self.offset = ((self.CANVAS_W - dw) // 2, (self.CANVAS_H - dh) // 2)
        rgb = Image.fromarray(frame_bgr[:, :, ::-1]).resize((dw, dh), Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(rgb)
        self.canvas.delete("all")
        self.canvas.create_image(self.offset[0], self.offset[1], image=self.photo, anchor="nw")
        self.step.configure(
            text="Drag a tight box around the two score numbers only (not the clock). "
            + ("The yellow box is where Pitchside looks now. " if self.app.cfg.events.score_box else "")
            + "Then press Save."
        )
        self.box = None
        self.save_btn.configure(state="disabled")
        now = self.app.cfg.events.score_box
        if now:
            self.canvas.create_rectangle(*self._box_to_canvas(now), outline="#fbbf24", width=2, dash=(4, 3))
            self._update_zoom(now, "Current box")

    def _box_to_canvas(self, box):
        h, w = self.frame.shape[:2]
        ox, oy = self.offset
        return (
            ox + box[0] * w * self.scale,
            oy + box[1] * h * self.scale,
            ox + (box[0] + box[2]) * w * self.scale,
            oy + (box[1] + box[3]) * h * self.scale,
        )

    def _canvas_to_box(self, x0, y0, x1, y1):
        h, w = self.frame.shape[:2]
        ox, oy = self.offset
        fx0 = (min(x0, x1) - ox) / (w * self.scale)
        fy0 = (min(y0, y1) - oy) / (h * self.scale)
        fx1 = (max(x0, x1) - ox) / (w * self.scale)
        fy1 = (max(y0, y1) - oy) / (h * self.scale)
        fx0, fy0 = max(0.0, fx0), max(0.0, fy0)
        fx1, fy1 = min(1.0, fx1), min(1.0, fy1)
        return [fx0, fy0, fx1 - fx0, fy1 - fy0]

    def _press(self, e) -> None:
        if self.frame is None:
            return
        self.start = (e.x, e.y)
        if self.rect:
            self.canvas.delete(self.rect)
        self.rect = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="#22d3ee", width=2)

    def _drag(self, e) -> None:
        if self.start and self.rect:
            self.canvas.coords(self.rect, self.start[0], self.start[1], e.x, e.y)

    def _release(self, e) -> None:
        if not self.start or self.frame is None:
            return
        x0, y0 = self.start
        self.start = None
        if abs(e.x - x0) < 4 or abs(e.y - y0) < 4:
            return
        box = self._canvas_to_box(x0, y0, e.x, e.y)
        if box[2] <= 0 or box[3] <= 0:
            return
        self.box = box
        self.save_btn.configure(state="normal")
        self._update_zoom(box, "Your new box")

    def _update_zoom(self, box, title: str) -> None:
        from .events import crop_fraction

        crop = crop_fraction(self.frame, box)
        if crop.size == 0:
            return
        img = Image.fromarray(crop[:, :, ::-1])
        scale = min(240 / img.width, 70 / img.height)
        size = (max(1, int(img.width * scale)), max(1, int(img.height * scale)))
        self._zoom_img = ctk.CTkImage(img, size=size)
        self.zoom.configure(image=self._zoom_img, text="")
        self.zoom_text.configure(
            text=f"{title}, zoomed in. It should show just the score numbers, for example 1 - 0."
        )

    def _save(self) -> None:
        if not self.box:
            return
        self._store([round(v, 4) for v in self.box], False, "Scoreboard position saved. Try Test detection and score a goal to check it.")

    def _automatic(self) -> None:
        self._store([], True, "Pitchside will find the scoreboard by itself again when a match starts.")

    def _store(self, box: list, find: bool, line: str) -> None:
        cfg = self.app._load_config()
        cfg.events.score_box, cfg.events.find_score_box = box, find
        try:
            self.app.save_config(cfg)
        except (ConfigError, OSError) as exc:
            self.zoom_text.configure(text=f"Couldn't save: {exc}", text_color=COLORS["error"])
            return
        self.app._add_line("info", line)
        self.destroy()


def _windows_app_id() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("hopeloy17.pitchside")
        except Exception:
            pass


def main(config_path: str | None = None, engine_kwargs: dict | None = None) -> None:
    path = Path(config_path) if config_path else settings_path()
    setup_logging(path.parent / "pitchside.log")
    log.info("Pitchside %s starting (settings: %s)", __version__, path)
    _windows_app_id()
    app = PitchsideApp(path, engine_kwargs=engine_kwargs)
    app.mainloop()


if __name__ == "__main__":
    main()
