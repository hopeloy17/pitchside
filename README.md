# pitchside

A voice buddy that watches you play FIFA 19 on your PC and talks with you about the match.

You talk, it talks back. It sees your screen, notices when someone scores, and reacts out loud,
like a friend on the couch. When you pause, you can ask it about tactics, subs or transfers.

It's a Windows app (open it from your Desktop or Start menu) built with Python, and it uses Google's
**Gemini Live API** for the voice conversation.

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

## Install (Windows)

1. **Install Python 3.11 or newer** from <https://www.python.org/downloads/>. In the installer, tick
   **"Add python.exe to PATH"**.

2. **Download Pitchside.** On this page, click **Code > Download ZIP** and unzip it somewhere like
   your Documents folder, or clone it with git.

3. **Double-click `install-windows.bat`** in the Pitchside folder. It installs what Pitchside needs
   (a few minutes the first time) and adds **Pitchside** to your Desktop and Start menu.
   If Windows shows "Windows protected your PC", click **More info > Run anyway**: the script is
   in this repo, so you can read it first.

4. **Set FIFA 19 to Borderless or Windowed** display mode in its graphics settings. In exclusive
   fullscreen, screen capture can come out black.

5. **Use headphones.** Otherwise the mic hears the game and Pitchside's own voice.

## Using the app

Open **Pitchside** from your Desktop or Start menu.

1. **Add your Gemini API key.** Click **Add API key** (or **Settings**), then **Get a free key**,
   which opens Google AI Studio. Paste the key and press **Save**. Using the API costs money once
   you go past the free allowance; check Google's pricing page.

2. **Calibrate the scoreboard.** Start a match in FIFA, click **Calibrate scoreboard**, then
   **Capture in 5 seconds**, and switch to FIFA. Pitchside takes a screenshot and comes back. Drag
   a tight box around **the two score numbers only, not the match clock**, and press **Save**.

3. **Test detection (free).** Click **Test detection**, go back to FIFA, and score a goal or pause.
   "Scoreboard changed" and "Game paused" should appear in the conversation. The preview shows
   your screen with a yellow box where Pitchside looks for the score. Nothing is sent to the AI.

4. **Press Start** and talk. The conversation fills in as you both speak, the preview shows the
   last image the AI was sent, and the mic meter shows Pitchside can hear you. Press **Stop** when
   you're done.

**What it talks about.** Pitchside is a hype man who knows the game. Two AIs work together:

- The **voice** (Gemini Live) talks with you. It reacts instantly only to things it can't misread
  from one screenshot: the score changing, a penalty, being caught short at the back on a
  counter. Otherwise it stays quiet.
- The **match analyst** (Gemini 3.6 Flash) studies the last 30 seconds of screenshots together
  every 40 seconds. It keeps a running log of the match (who did what, where, the clock, who's
  on top) and spots key plays and repeated problems, with how sure it is.

Advice only comes when the analyst is confident about what happened, and it waits for a calm
moment, like a replay or a pause, to bring it up as a look back: "that attack a minute ago, when
Saka cut inside, the overlap was on". Ask "how am I doing?" and it checks with the analyst before
answering. Both AIs also know a playbook of practical FIFA 19 tips from experienced players. It
covers things like pulling centre-backs out, rushing the build-up, beating a high press, opponents
camping in your half, and hesitating in the final third. They use a tip only when it fits what
they actually saw.

**It learns.** When you react to what it says ("that was useless", "nice one"), press **Good call**
or **Not useful** in the app, or tell it how you play, it saves a short note and reads its notes
at the start of every session. Problems that keep coming up in a match are noted too. See or clear
everything in Settings > Learning. (This isn't retraining a model, but it means it adapts to you
over time.)

**Names.** Give it a name in Settings and it answers to it, and tell it what to call you. You can
also change both mid-game just by saying so: "call yourself Pierre", "call me Boss". It saves the
change for next time.

**Settings** has four tabs:
- **General:** your API key, its name and what it calls you, the voice, the accent (French by
  default; it always speaks English), and a box to tell it about you ("I support Arsenal").
- **Coaching:** hype man or calm coach, your controller (Xbox or PlayStation button names), how
  often it may give tips, the match analyst (smart, cheaper, or off) and how often it studies
  play, and a quick review when you pause.
- **Learning:** turn learning on or off, see what it has learned, or make it forget everything.
- **Game:** how often it takes screenshots, image detail, and which monitor FIFA is on.
- **Audio:** microphone and speakers, the **mic filter** (on Strong, controller clicks and
  background noise don't reach the AI, so it doesn't stop mid-sentence), and whether talking
  over it makes it stop.

Your settings are saved in `config.toml` in the Pitchside folder. It's in `.gitignore`, so your
API key is never committed. If something goes wrong, `pitchside.log` in the same folder says what.

To remove the shortcuts, run `.venv\Scripts\python -m pitchside.shortcuts --remove` in the
Pitchside folder, then delete the folder.

## Command line (optional)

Everything also works from a terminal. In the Pitchside folder:

```powershell
.venv\Scripts\Activate.ps1
python -m pitchside calibrate
python -m pitchside watch --debug --save-cards cards
python -m pitchside
```

The command line reads the same `config.toml`. Instead of putting your key in Settings you can set
the `GEMINI_API_KEY` environment variable (`setx GEMINI_API_KEY "your-key"`, then open a new
terminal); it takes priority over the key in Settings.

## Commands

| Command | What it does |
| --- | --- |
| `python -m pitchside app` | Open the Pitchside window |
| `python -m pitchside` | Start the voice buddy in the terminal |
| `python -m pitchside watch [--debug] [--save-cards FOLDER]` | Test detection without the AI |
| `python -m pitchside calibrate [--image FILE]` | Mark where the score is (or use a saved screenshot) |
| `python -m pitchside devices` | List microphones and speakers |
| `--config FILE` | Use a different settings file |

## Settings

The app's **Settings** window covers the common ones. Everything is also in `config.toml`
(`config.example.toml` explains each setting), including the detection numbers below:

| Setting | Default | What it does |
| --- | --- | --- |
| `[ai] name` / `user_name` | `Pitchside` / empty | Its name (it answers to it) and what it calls you |
| `[ai] style` | `hype` | `hype` = hype man who knows the game, `calm` = calm coach |
| `[ai] controller` | `xbox` | `xbox` or `playstation`: which button names tips use |
| `[ai] accent` | `French` | Accent for its English. Empty = no particular accent |
| `[ai] persona` | empty | Anything your buddy should know: "I support Arsenal. Be cheeky." |
| `[ai] voice` | `Kore` | Gemini voice name |
| `[ai] media_resolution` | `default` | `low` is cheaper but reads the scoreboard worse |
| `[stream] ambient_every_seconds` | `2.0` | Seconds between background screenshots (1.0 minimum). Lower = more aware, more expensive |
| `[stream] tips_every_seconds` | `120` | At most one unprompted tip or look-back this often. 0 = only when you ask |
| `[analyst] model` | `gemini-3.6-flash` | The match analyst; `gemini-3.5-flash-lite` is cheaper. `enabled = false` turns it off |
| `[analyst] every_seconds` | `40` | How often the analyst studies the last 30 seconds |
| `[learning] enabled` | `true` | Learn from your reactions and how you play (notes in `learned.json`) |
| `[stream] talk_on_pause` | `false` | Quick review when you pause |
| `[events] score_box` | a guess | Where the score is. Set it with `calibrate` |
| `[audio] input_device` / `output_device` | Windows default | Device number or part of its name |
| `[audio] mic_filter` | `strong` | `strong`, `normal` or `off`: keeps clicks and background noise away from the AI |
| `[audio] allow_interrupt` | `true` | Talking over it makes it stop and listen |

## Troubleshooting

- **No goals detected:** click **Test detection** (or run `watch --debug`) and score. "score box vs last score" should jump above
  the "new score at" number. If "score box moving" never drops below its "still below" number, your
  box includes the clock or something animated: recalibrate tighter, or raise `score_still_threshold`.
- **False goals:** raise `score_change_threshold` a little.
- **"screen capture is coming out black":** switch FIFA to Borderless/Windowed, or try
  `backend = "mss"` under `[capture]`.
- **"Connection dropped ... HTTP 404" or "Google couldn't find the live voice service":** update to
  the latest Pitchside. Older versions connected to the wrong version of Google's API.
  If it still happens, check the model name in Settings (it should be `gemini-3.8-live`).
- **"Google refused the connection (HTTP 400/401/403)":** your API key is wrong or turned off.
  Make a new one in Google AI Studio and paste it in Settings.
- **"Connection dropped" every 10 minutes or so, or "already connected to an existing client":**
  update to the latest Pitchside. Google ends each live connection after about 10 minutes; the app
  now reconnects at a quiet moment and carries on the conversation.
- **It stops talking when you press buttons or there's background noise:** set the mic filter
  to Strong in Settings > Audio. If you still can't get a word in, try Normal.
- **It talks too much or too little:** change "Coaching tips during play" in Settings > Coaching.
- **The AI hears itself or the game:** use headphones, or turn on `mute_mic_while_ai_speaks`.
- **Wrong mic or speakers:** `python -m pitchside devices`, then set `[audio]` in `config.toml`.
- **The app closes or does nothing:** look in `pitchside.log` in the Pitchside folder.
- **Something else went wrong in the terminal version:** run with `$env:PITCHSIDE_DEBUG=1` to see the full error.

## Costs

Every screenshot and every second of audio uses Gemini tokens, and each look by the match
analyst is a small extra request (ten screenshots plus its notes). A 90-minute session at one
screenshot every 2 seconds is up to about 2,700 images (fewer, because unchanged screens and
paused time are skipped). To spend less, raise `ambient_every_seconds`, use
`media_resolution = "low"`, pick the cheaper analyst or have it look less often, and quit when
you're not playing.

## Developing

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests use fake match frames, a fake Gemini session and fake audio, so they need no game, no
key and no network. The window test is skipped when there's no screen.

## Project layout

```
install-windows.bat   one-click setup: installs packages, adds the shortcuts
pitchside/
  gui.py        the app window, settings and calibration screens
  engine.py     runs everything in the background for the window
  shortcuts.py  Desktop and Start menu shortcuts
  __main__.py   command line (app, run, watch, calibrate, devices)
  capture.py    screen capture (dxcam or mss) and the background watcher thread
  events.py     goal / pause / camera-cut detection
  cards.py      frame buffer, JPEG encoding, the 2x2 goal card
  session.py    the Gemini Live conversation, its instructions and tools, reconnects
  analyst.py    the match analyst and the coach's timing (what's worth saying, and when)
  playbook.py   practical FIFA 19 tips from experienced players, by situation
  learning.py   the notebook of what it has learned about you
  audio.py      microphone and speaker streams
  calibrate.py  the score-box picker
  config.py     settings, their defaults, and saving them
  assets/       app icon (drawn by tools/make_icon.py)
tests/          tests with fake frames, a fake session and the window
```
