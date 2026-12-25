# pitchside

A voice buddy that watches you play FIFA 19 on your PC and talks with you about the match.

You talk, it talks back. It reads the score, celebrates with you, watches how you play, and brings up
real moments when there's a break: "that one a minute ago, Nelson had Brereton free on the left".

It's a Windows app (open it from your Desktop or Start menu) built with Python, and it uses Google's
**Gemini Live API** for the voice conversation.

## How it works

```
 your screen ──► [ your PC: 15 checks a second, last 90 seconds kept as footage ]
                      │ score box changed?            │ short video clips
                      ▼                               ▼
               [ score reader ]              [ match analyst: watches play, takes notes ]
                      │ "it's 1-0"                    │ notes on plays
                      │                               ▼
                      │                      [ second look: a smarter model tries to prove each note wrong ]
                      │                               │ only what holds up
                      ▼                               ▼
                 [ the coach: picks what's worth saying, and waits for a break in play ]
                                          │
 your mic ─► [ echo + noise filter ] ─► Gemini Live (the voice) ─► your headphones or speakers
```

- **The score is read, not guessed.** Your PC notices when the score box looks different, a quick model
  reads the numbers, and only a number that went up is a goal. Replays, menus and kick-offs don't count.
  It finds the scoreboard by itself.
- **It watches video.** The match analyst gets real clips of your play at 5 frames a second plus a few sharp
  stills, usually when play has just stopped. It notes plays that are finished, with the time they happened.
- **Advice is checked before you hear it.** A second model watches that one play again, in more detail, and
  tries to prove the note wrong. If it can't tell, nothing is said.
- **It waits for a calm moment:** a replay, a stoppage or a pause. Advice that gets too old is dropped.
- **It remembers the match:** goals, the story so far, and things that keep happening. There's a short team
  talk at half-time and full-time, and the next match knows what you were working on.
- **The voice** (Gemini Live) does the talking, in its own words. It also sees a small screenshot every
  couple of seconds.

What to expect: it calls goals a couple of seconds after the score changes, and talks about plays a little
after they happen. It is **not** a live play-by-play commentator, and AI models do still get football
wrong sometimes. The double-check catches a lot of that, not all of it.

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

5. **Headphones are best.** With speakers, the echo filter takes FIFA's commentators, the crowd and
   Pitchside's own voice out of your mic, but headphones leave nothing to filter.

**Updating:** download the ZIP again (or `git pull`), then **run `install-windows.bat` again**, because new
versions can need new packages. If you unzip to a new folder, copy `config.toml` and `learned.json` over
from the old one to keep your settings and what it has learned.

## Using the app

Open **Pitchside** from your Desktop or Start menu.

1. **Add your Gemini API key.** Click **Add API key** (or **Settings**), then **Get a free key**,
   which opens Google AI Studio. Paste the key and press **Save**. See [Limits and costs](#limits-and-costs).

2. **Tell it how you play.** In **Settings > General**, fill in **About you and how you play**: your team, and
   what goes wrong. "My career is with Leeds. I rush my passes near the box, and I want to win the ball higher up." Both
   AIs read it, and it's how Pitchside knows which team is yours.

3. **Test detection (free, optional).** Click **Test detection** and go back to FIFA to check that it sees
   your screen and notices when you pause. Nothing is sent to the AI.

4. **Press Start** and talk. The conversation fills in as you both speak. Above it you see the
   score as Pitchside reads it, and what the match analyst last saw. The mic meter shows it can hear you.
   Press **Stop** when you're done.

**What it talks about.** Goals straight away, with you. Then, at most once every 90 seconds and usually in a break,
one thing that really happened: what, when, the better option and the buttons for it. Ask "how am I doing?" or
"what should I change?" any time and it answers from its notes on this match.

**It learns.** Press **Good call** or **Not useful** after a comment, or just say what you think. That changes
which kinds of advice it brings up, right away: two "Not useful" and it stops bringing up that kind. It also
keeps what you tell it about how you play, and a line about each match. See or clear everything in Settings >
Learning. (This isn't retraining a model, but it does adapt to you.)

**Names.** Give it a name in Settings and it answers to it, and tell it what to call you. You can
also change both mid-game just by saying so: "call yourself Pierre", "call me Boss". It saves the
change for next time.

**Settings** has five tabs:
- **General:** your API key, its name and what it calls you, the voice, the accent (French by default; it
  always speaks English), and about you and how you play.
- **Coaching:** hype man or calm coach, your controller (Xbox or PlayStation button names), how often it may
  give tips, which models the match analyst uses and how often it looks, and the team talks.
- **Game:** how often it takes screenshots, image detail, and which monitor FIFA is on.
- **Audio:** microphone and speakers, the **mic filter** (keeps out controller clicks and background noise),
  the **echo filter** (keeps out the sound your PC is playing), and whether talking over it makes it stop.
- **Learning:** turn learning on or off, see what it has learned, or make it forget everything.

Your settings are saved in `config.toml` in the Pitchside folder. It's in `.gitignore`, so your
API key is never committed. If something goes wrong, `pitchside.log` in the same folder says what. The log also
holds what you and the AI said, so odd comments can be looked into; have a look before you share it.

To remove the shortcuts, run `.venv\Scripts\python -m pitchside.shortcuts --remove` in the
Pitchside folder, then delete the folder.

## Command line (optional)

Everything also works from a terminal. In the Pitchside folder:

```powershell
.venv\Scripts\Activate.ps1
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
| `[ai] persona` | empty | About you and how you play. Both AIs read it |
| `[ai] voice` | `Kore` | Gemini voice name |
| `[ai] media_resolution` | `default` | `low` is cheaper but reads the scoreboard worse |
| `[stream] ambient_every_seconds` | `2.0` | Seconds between background screenshots (1.0 minimum). Lower = more aware, more expensive |
| `[stream] tips_every_seconds` | `90` | At most one unprompted tip or look-back this often. 0 = only when you ask |
| `[analyst] mode` | `auto` | `auto` fits Google's free limits; `smart` uses the smart models for everything (needs billing); `cheap` only uses the quick one |
| `[analyst] every_seconds` | `40` | The longest it goes without studying play (15 to 80) |
| `[analyst] double_check` | `true` | Watch a play a second time before giving advice on it |
| `[analyst] match_talks` | `true` | A short talk at half-time and full-time |
| `[learning] enabled` | `true` | Learn from your reactions and how you play (notes in `learned.json`) |
| `[stream] talk_on_pause` | `false` | Quick review when you pause |
| `[events] score_box` | empty | Where the score is. Empty = found automatically |
| `[audio] input_device` / `output_device` | Windows default | Device number or part of its name |
| `[audio] mic_filter` | `strong` | `strong`, `normal` or `off`: keeps clicks and background noise away from the AI |
| `[audio] echo_filter` | `true` | Takes the sound your PC plays out of your mic (Windows) |
| `[audio] allow_interrupt` | `true` | Talking over it makes it stop and listen |

## Troubleshooting

- **The score isn't shown, or goals are missed:** the score as Pitchside reads it is shown above the
  conversation. If it stays empty during a match, or it's wrong, click **Set the scoreboard by hand**. "Find it
  automatically again" in the same window undoes that.
- **"Today's free limit ... is used up":** see [Limits and costs](#limits-and-costs). The voice keeps working.
- **"The echo filter isn't running":** run `install-windows.bat` again. Without it, use headphones.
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
- **The AI hears itself or the game:** check that the echo filter is on in Settings > Audio, or use headphones.
  As a last resort, turn on "Mute my mic while Pitchside talks".
- **Wrong mic or speakers:** `python -m pitchside devices`, then set `[audio]` in `config.toml`.
- **The app closes or does nothing:** look in `pitchside.log` in the Pitchside folder.
- **Something else went wrong in the terminal version:** run with `$env:PITCHSIDE_DEBUG=1` to see the full error.

## Limits and costs

Pitchside works on Google's free tier, with daily limits per model. In December 2026 those were about 20
requests a day for each smart model (Gemini 3.8 Flash and 3.6 Flash) and about 500 for the quick one (Gemini 3.5
Flash-Lite). They reset at midnight Pacific time, and Google can change them.

In the default **Automatic** mode the quick model does the constant watching and score reading, and the smart
ones only double-check advice, study goals and prepare the talks. In a simulated session that came to about 50
requests in 14 minutes, so expect roughly two hours of play a day. When a model runs out, the next one takes over
and Pitchside tells you. If they all run out, you can still talk to it, but it won't give advice on plays.

With billing turned on in Google AI Studio the limits are much higher and you pay per use:
[Google's prices](https://aistudio.google.com/docs/pricing). To spend less, have it take screenshots less often,
use `media_resolution = "low"`, and press Stop when you're not playing.

**Privacy:** on the free tier, Google may use what's sent to it to improve its products. On the paid tier it
doesn't. Pitchside sends your voice, screenshots and clips of the monitor you picked while it's running, so close
anything private on that screen.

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
  events.py     notices score box changes, pauses and camera cuts
  cards.py      frame buffer, JPEG encoding, the 2x2 goal card
  clips.py      the last 90 seconds of footage, and turning it into short video clips
  brains.py     asks Google's models, and switches when one is busy or out of free requests
  scoreboard.py reads the real score, finds the scoreboard, follows the clock and new matches
  analyst.py    the match analyst: looks at play, the second look, goals and team talks
  match.py      everything remembered about the match being played
  coach.py      what's worth saying, and when
  session.py    the voice: the Gemini Live conversation, its instructions and tools, reconnects
  playbook.py   practical FIFA 19 know-how by situation, and the buttons for each move
  learning.py   the notebook of what it has learned about you, kept between sessions
  audio.py      microphone and speaker streams
  calibrate.py  the score-box picker
  config.py     settings, their defaults, and saving them
  assets/       app icon (drawn by tools/make_icon.py)
tests/          tests with fake frames, a fake session and the window
```
