# pitchside

A voice buddy that watches you play FIFA 19 on your PC and talks with you about the match.

You talk, it talks back. It sees your screen, notices when someone scores, and reacts out loud,
like a friend on the couch. When you pause, you can ask it about tactics, subs or transfers.

It runs on Windows with Python and uses Google's **Gemini Live API** for the voice conversation.

## How it works

```
 your screen ──► [ capture, 15x a second ] ──► [ local event detector ] ──► goal! / paused / camera cut
                          │                                                     │
                          │ one screenshot every ~2 s                           │ 2x2 "goal card" + a note
                          ▼                                                     ▼
 your mic ───────────────────────────────►  Gemini Live (voice + images)  ◄─────┘
                                                    │
 your headphones ◄──────────────────────────────────┘  spoken reply
```

The AI can't watch smooth video. Gemini Live takes at most one image per second, and it takes a
moment to answer. So pitchside does the fast watching on your own PC:

- **Goal detection:** it watches the score on the scoreboard. When those pixels change and settle,
  it tells the AI "the scoreboard just changed" and sends one image that holds the last second of
  play plus a zoomed-in scoreboard. The AI reads the new score and reacts.
- **Replays are ignored:** when the scoreboard disappears behind moving replay footage, nothing fires.
- **Pause detection:** when the whole screen freezes, it knows you're paused or in a menu, and it
  sends far fewer screenshots (cheaper).
- **Camera cuts** make it send a fresh screenshot early, so the AI catches up faster.
- **Background screenshots** every 2 seconds keep the AI roughly aware of the match. A screenshot
  that looks the same as the last one isn't sent again.

What to expect: it reacts to goals within a couple of seconds and chats well about what's on
screen. It is **not** a live play-by-play commentator. It's always a moment behind and can miss fast
moments.

## Setup (Windows)

1. **Install Python 3.11 or newer** from <https://www.python.org/downloads/>. In the installer, tick
   "Add python.exe to PATH".

2. **Get a Gemini API key** from Google AI Studio: <https://aistudio.google.com/apikey>.
   Using the API costs money once you go past the free allowance; check Google's pricing page.

3. **Download pitchside and install what it needs.** In PowerShell:

   ```powershell
   git clone https://github.com/hopeloy17/pitchside.git
   cd pitchside
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   copy config.example.toml config.toml
   ```

   If PowerShell refuses to run `Activate.ps1`, run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

4. **Save your API key** (once; then open a new PowerShell window):

   ```powershell
   setx GEMINI_API_KEY "paste-your-key-here"
   ```

5. **Set FIFA 19 to Borderless or Windowed** display mode in its graphics settings. In
   exclusive fullscreen, screen capture can come out black.

6. **Use headphones.** Otherwise the mic hears the game and the AI's own voice. If you must use
   speakers, set `mute_mic_while_ai_speaks = true` in `config.toml`.

## First run

Each time, open PowerShell in the `pitchside` folder and run `.venv\Scripts\Activate.ps1` first.

1. **Show it where the score is.** Start a match in FIFA, then run:

   ```powershell
   python -m pitchside calibrate
   ```

   Switch to FIFA within 5 seconds. A window then shows the screenshot: drag a tight box around
   **the two score numbers only, not the match clock**, and press Enter. This is saved in `config.toml`.

2. **Test goal detection for free** (no AI, no cost):

   ```powershell
   python -m pitchside watch --debug --save-cards cards
   ```

   Score a goal. You should see `score_changed`, and the `cards` folder gets the image the AI would
   receive. Pause the game and you should see `paused`. Press Ctrl+C to stop.

3. **Start your buddy:**

   ```powershell
   python -m pitchside
   ```

   Talk whenever you like. What you both say is printed in the window. Press Ctrl+C to quit.

## Commands

| Command | What it does |
| --- | --- |
| `python -m pitchside` | Start the voice buddy |
| `python -m pitchside watch [--debug] [--save-cards FOLDER]` | Test detection without the AI |
| `python -m pitchside calibrate [--image FILE]` | Mark where the score is (or use a saved screenshot) |
| `python -m pitchside devices` | List microphones and speakers |
| `--config FILE` | Use a different settings file |

## Settings

Everything is in `config.toml` (copied from `config.example.toml`, where each setting is explained).
The ones you're most likely to change:

| Setting | Default | What it does |
| --- | --- | --- |
| `[ai] persona` | empty | Anything your buddy should know: "I support Arsenal. Be cheeky." |
| `[ai] voice` | `Kore` | Gemini voice name |
| `[ai] media_resolution` | `default` | `low` is cheaper but reads the scoreboard worse |
| `[stream] ambient_every_seconds` | `2.0` | Seconds between background screenshots (1.0 minimum). Lower = more aware, more expensive |
| `[stream] nudge_every_seconds` | `0` (off) | After this many quiet seconds, invite the AI to say something |
| `[stream] talk_on_pause` | `false` | Say something when you pause or unpause |
| `[events] score_box` | a guess | Where the score is. Set it with `calibrate` |
| `[audio] input_device` / `output_device` | Windows default | Device number or part of its name |

## Troubleshooting

- **No goals detected:** run `watch --debug` and score. "score box vs last score" should jump above
  the "new score at" number. If "score box moving" never drops below its "still below" number, your
  box includes the clock or something animated: recalibrate tighter, or raise `score_still_threshold`.
- **False goals:** raise `score_change_threshold` a little.
- **"screen capture is coming out black":** switch FIFA to Borderless/Windowed, or try
  `backend = "mss"` under `[capture]`.
- **The AI hears itself or the game:** use headphones, or turn on `mute_mic_while_ai_speaks`.
- **Wrong mic or speakers:** `python -m pitchside devices`, then set `[audio]` in `config.toml`.
- **Something else went wrong:** run with `$env:PITCHSIDE_DEBUG=1` to see the full error.

## Costs

Every screenshot and every second of audio uses Gemini tokens. A 90-minute session at one
screenshot every 2 seconds is up to about 2,700 images (fewer, because unchanged screens and
paused time are skipped). To spend less, raise `ambient_every_seconds`, use
`media_resolution = "low"`, and quit when you're not playing.

## Developing

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests use fake match frames and a fake Gemini session, so they need no game, no key and no
network.

## Project layout

```
pitchside/
  __main__.py   command line (run, watch, calibrate, devices)
  capture.py    screen capture (dxcam or mss) and the background watcher thread
  events.py     goal / pause / camera-cut detection
  cards.py      frame buffer, JPEG encoding, the 2x2 goal card
  session.py    the Gemini Live conversation, reconnects, when to send images
  audio.py      microphone and speaker streams
  calibrate.py  the score-box picker
  config.py     settings and their defaults
tests/          tests with fake frames and a fake session
```
