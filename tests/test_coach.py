"""The match analyst, the coach's timing, the playbook and learning."""

import asyncio
import json
import time

from google.genai import types

from pitchside.analyst import Analyst, CoachBrain, parse_analysis
from pitchside.cards import FrameBuffer
from pitchside.config import Config
from pitchside.learning import Notebook
from pitchside.playbook import PLAYBOOK, playbook_text
from pitchside.session import ANALYSIS_TOOL, REMEMBER_TOOL, LiveBuddy, insight_cue

from helpers import draw_score, pitch


def analysis_json(**over):
    data = {
        "user_team": "Arsenal",
        "score": "1 - 0",
        "phase_now": "building_up",
        "summary": "Arsenal kept it at the back, then lost it in midfield.",
        "confidence": 0.85,
        "key_play": {
            "what_happened": "the left back passed inside under pressure and it was cut out",
            "when": "about 15 seconds ago",
            "better_option": "the winger was free down the line",
            "why": "their press was all on the inside",
            "move": "driven ground pass",
            "worth_mentioning": True,
            "confidence": 0.8,
        },
        "pattern": {"type": "losing_ball", "description": "losing it in midfield under pressure", "confidence": 0.8},
        "highlight": "",
        "opponent_pressing": "high",
        "events": ["Saka lost it on the left after a heavy touch", "Rice won it back in midfield"],
        "momentum": "Arsenal on top, pinning them back",
        "match_clock": "34:10",
    }
    data.update(over)
    return json.dumps(data)


def make(t=0.0, **over):
    a = parse_analysis(analysis_json(**over), t=t)
    assert a is not None
    return a


# -- parsing -------------------------------------------------------------------
def test_parse_analysis_handles_fences_and_junk():
    a = parse_analysis("```json\n" + analysis_json() + "\n```", t=1.0)
    assert a.summary.startswith("Arsenal") and a.confidence == 0.85 and a.opponent_pressing == "high"
    assert parse_analysis("no idea", t=1.0) is None
    b = parse_analysis(analysis_json(pattern={"type": "nonsense", "confidence": 2}, confidence=7), t=1.0)
    assert b.pattern_type == "none" and b.confidence == 1.0


# -- when the coach speaks -------------------------------------------------------
def test_unsure_analysis_says_nothing():
    brain = CoachBrain(tip_every=60)
    brain.consider(make(confidence=0.3), now=0)
    assert brain.pending is None
    weak = make(key_play={"what_happened": "x", "better_option": "y", "worth_mentioning": True, "confidence": 0.5},
                pattern={"type": "none", "confidence": 0})
    brain.consider(weak, now=1)
    assert brain.pending is None


def test_key_play_waits_for_a_calm_moment_then_respects_the_gap():
    brain = CoachBrain(tip_every=60)
    brain.consider(make(pattern={"type": "none", "confidence": 0}), now=100)
    assert brain.pending.kind == "key_play"
    assert brain.ready(now=105, calm=False, busy=False) is None  # ball in play: wait
    assert brain.ready(now=106, calm=True, busy=True) is None  # someone's talking
    insight = brain.ready(now=107, calm=True, busy=False)
    assert insight is not None and "winger was free" in insight.text
    brain.spoken(insight, 107)
    brain.consider(make(pattern={"type": "none", "confidence": 0}), now=120)
    assert brain.ready(now=130, calm=True, busy=False) is None  # too soon after the last one
    assert brain.ready(now=168, calm=True, busy=False) is not None


def test_says_it_anyway_if_no_calm_moment_comes_and_drops_stale_ones():
    brain = CoachBrain(tip_every=60)
    brain.consider(make(pattern={"type": "none", "confidence": 0}), now=0)
    assert brain.ready(now=10, calm=False, busy=False) is None
    assert brain.ready(now=CoachBrain.MAX_WAIT + 1, calm=False, busy=False) is not None
    brain2 = CoachBrain(tip_every=60)
    brain2.consider(make(pattern={"type": "none", "confidence": 0}), now=0)
    assert brain2.ready(now=CoachBrain.STALE_AFTER + 1, calm=True, busy=False) is None


def test_a_repeated_problem_beats_a_single_play_and_isnt_repeated_soon():
    brain = CoachBrain(tip_every=30)
    brain.consider(make(), now=0)
    assert brain.pending.kind == "key_play"  # seen once: not a pattern yet
    brain.consider(make(), now=40)
    assert brain.pending.kind == "pattern" and "losing it in midfield" in brain.pending.text
    insight = brain.ready(now=41, calm=True, busy=False)
    brain.spoken(insight, 41)
    brain.consider(make(key_play={"what_happened": "", "better_option": "", "worth_mentioning": False, "confidence": 0}), now=100)
    assert brain.pending is None  # same pattern within 5 minutes: not again


def test_goal_review_comes_after_the_celebration():
    brain = CoachBrain(tip_every=120)
    brain.last_spoken = 0  # the instant goal reaction
    review = make(t=5)
    review.focus = "goal"
    brain.consider(review, now=5)
    assert brain.pending.kind == "goal_review" and "How the goal came about" in brain.pending.text
    assert brain.ready(now=10, calm=True, busy=False) is None
    assert brain.ready(now=21, calm=True, busy=False).kind == "goal_review"


def test_tips_off_means_quiet():
    brain = CoachBrain(tip_every=0)
    brain.consider(make(), now=0)
    brain.consider(make(), now=40)
    assert brain.pending is None


def test_insight_cue_wording():
    brain = CoachBrain(tip_every=60)
    brain.consider(make(pattern={"type": "none", "confidence": 0}), now=0)
    cue = insight_cue(brain.pending)
    assert cue.startswith("[ANALYST]") and "look back" in cue and "say nothing" in cue


# -- the analyst itself -------------------------------------------------------------
def filled_timeline(seconds=35):
    buf = FrameBuffer()
    now = time.monotonic()
    for i in range(int(seconds * 15)):
        frame = draw_score(pitch(i), "1 - 0")
        buf.add(now - seconds + i / 15, frame, frame[30:80, 100:300])
    return buf


def test_timeline_keeps_a_minute_of_spaced_frames():
    buf = filled_timeline(70)
    frames = buf.timeline_frames(30, 10)
    assert len(frames) == 10
    times = [t for t, _ in frames]
    assert times == sorted(times) and times[-1] - times[0] <= 30.5 and times[-1] - times[0] > 25
    assert frames[0][1].shape[1] == 768


class FakeModels:
    def __init__(self, text, fail=None):
        self.text, self.fail, self.calls = text, fail, []

    async def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        if self.fail:
            raise self.fail
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=self.text)]))]
        )


class FakeClient:
    def __init__(self, models):
        self.aio = self
        self.models = models


def test_analyst_sends_a_timeline_and_keeps_history():
    cfg = Config()
    models = FakeModels(analysis_json())
    analyst = Analyst(cfg, filled_timeline(), lambda: FakeClient(models), notes_getter=lambda: "Plays 4-3-3.")
    a = asyncio.run(analyst.analyze())
    assert a is not None and analyst.latest is a
    model, contents, config = models.calls[0]
    assert model == "gemini-3.6-flash"
    parts = contents[0].parts
    images = [p for p in parts if p.inline_data is not None]
    labels = [p.text for p in parts if p.text and p.text.startswith("Screenshot from")]
    assert len(images) == 11 and len(labels) == 10  # 10 frames + zoomed scoreboard
    assert "Plays 4-3-3." in parts[-1].text
    assert config.response_mime_type == "application/json" and config.response_json_schema
    assert "- When:" in config.system_instruction  # the playbook
    # it keeps a running log of the match and feeds it back in
    assert list(analyst.match_log) == [
        "[34:10] Saka lost it on the left after a heavy touch",
        "[34:10] Rice won it back in midfield",
    ]
    asyncio.run(analyst.analyze())
    context = models.calls[1][1][0].parts[-1].text
    assert "The match so far" in context and "Saka lost it" in context and "Momentum: Arsenal on top" in context
    assert len(analyst.match_log) == 4


def test_analyst_failure_is_quiet():
    analyst = Analyst(Config(), filled_timeline(), lambda: FakeClient(FakeModels("", fail=RuntimeError("503"))))
    assert asyncio.run(analyst.analyze()) is None and analyst.failures == 1


def test_analyst_waits_for_enough_screenshots():
    analyst = Analyst(Config(), FrameBuffer(), lambda: FakeClient(FakeModels(analysis_json())))
    assert asyncio.run(analyst.analyze()) is None


# -- playbook -----------------------------------------------------------------------
def test_playbook_uses_the_right_buttons():
    xbox = playbook_text("xbox")
    ps = playbook_text("playstation")
    assert xbox.count("- When:") == len(PLAYBOOK)
    assert "hold LT" in xbox and "RB + Y" in xbox and "L2" not in xbox
    assert "hold L2" in ps and "R1 + Triangle" in ps and "RB" not in ps
    assert "{" not in xbox and "{" not in ps
    assert "presses high" in xbox and "camped in your half" in xbox and "hesitating" in xbox


# -- learning -------------------------------------------------------------------------
def test_notebook(tmp_path):
    nb = Notebook(tmp_path / "learned.json", max_notes=4)
    assert nb.add("Hates being told to slow down", "disliked")
    assert not nb.add("hates being told  to slow down", "disliked")  # same note
    assert not nb.add("", "player") and not nb.add("x", "bogus")
    nb.add("Plays 4-3-3", "player")
    nb.add("Came up 3 times: losing it in midfield", "player", tag="losing_ball")
    nb.add("Came up 4 times: losing it in midfield again", "player", tag="losing_ball")
    assert sum(1 for n in nb.notes if n.get("tag") == "losing_ball") == 1  # replaced
    nb.add("Liked the through-ball tip", "liked")
    nb.add("Wants fewer comments", "preference")
    assert len(nb.notes) == 4 and not any(n["text"].startswith("Hates") for n in nb.notes)  # oldest reaction went first
    again = Notebook(tmp_path / "learned.json")
    assert again.notes == nb.notes
    text = again.for_prompt()
    assert "About how the player plays:" in text and "- Plays 4-3-3" in text
    assert "Plays 4-3-3" in again.for_prompt(kinds=("player",)) and "Liked" not in again.for_prompt(kinds=("player",))
    again.enabled = False
    assert again.for_prompt() == "" and not again.add("new", "player")
    again.enabled = True
    again.forget_all()
    assert Notebook(tmp_path / "learned.json").notes == []


# -- tools the voice can use ------------------------------------------------------------
class FakeSpeaker:
    playing = False

    def write(self, pcm):
        pass

    def clear(self):
        pass


class ToolSession:
    def __init__(self):
        self.responses = []
        self.texts = []

    async def send_tool_response(self, function_responses):
        self.responses.extend(function_responses)

    async def send_realtime_input(self, **kw):
        if "text" in kw:
            self.texts.append(kw["text"])


def call(name, **args):
    return types.LiveServerToolCall(function_calls=[types.FunctionCall(id="c", name=name, args=args)])


def test_match_analysis_tool_and_remember_tool(tmp_path):
    cfg = Config()
    nb = Notebook(tmp_path / "learned.json")
    buddy = LiveBuddy(cfg, filled_timeline(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None, notebook=nb)
    buddy.analyst.history.append(make(t=time.monotonic()))
    session = ToolSession()

    asyncio.run(buddy._answer_tool_call(session, call(ANALYSIS_TOOL)))
    briefing = session.responses[-1].response
    assert briefing["latest"]["what_happened"].startswith("Arsenal")
    assert briefing["latest"]["opponent_pressing"] == "high"
    assert briefing["latest"]["events"][0].startswith("Saka") and "match_log" in briefing

    asyncio.run(buddy._answer_tool_call(session, call(REMEMBER_TOOL, note="Loves a one-two", kind="liked")))
    resp = session.responses[-1]
    assert resp.response == {"saved": True} and resp.scheduling == types.FunctionResponseScheduling.SILENT
    assert nb.notes[-1]["text"] == "Loves a one-two"


def test_match_analysis_tool_when_the_analyst_is_off():
    cfg = Config()
    cfg.analyst.enabled = False
    buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None)
    session = ToolSession()
    asyncio.run(buddy._answer_tool_call(session, call(ANALYSIS_TOOL)))
    assert session.responses[-1].response["analyst"] == "off"


def test_insight_is_shared_at_a_calm_moment(tmp_path):
    cfg = Config()
    cfg.stream.tips_every_seconds = 30
    buddy = LiveBuddy(cfg, filled_timeline(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None)
    buddy.policy.last_activity_t = 0
    buddy.brain.last_spoken = -1e9
    buddy._use_analysis(make(t=time.monotonic(), pattern={"type": "none", "confidence": 0}))
    session = ToolSession()
    asyncio.run(buddy._maybe_share_insight(session))
    assert session.texts == []  # ball in play, nothing calm yet
    buddy._last_cut = time.monotonic()  # a replay starts
    asyncio.run(buddy._maybe_share_insight(session))
    assert len(session.texts) == 1 and session.texts[0].startswith("[ANALYST]")


def test_feedback_is_saved_and_dislike_tells_the_voice(tmp_path):
    cfg = Config()
    nb = Notebook(tmp_path / "learned.json")
    buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None, notebook=nb)

    async def scenario():
        session = ToolSession()
        buddy._session = session
        buddy.feedback("Slow it down, mate", liked=False)
        await asyncio.sleep(0.05)
        return session

    session = asyncio.run(scenario())
    assert nb.notes[-1]["kind"] == "disliked" and "Slow it down" in nb.notes[-1]["text"]
    assert session.texts and session.texts[0].startswith("[FEEDBACK]")


def test_session_notes_remember_recurring_problems(tmp_path):
    cfg = Config()
    nb = Notebook(tmp_path / "learned.json")
    buddy = LiveBuddy(cfg, FrameBuffer(), FakeSpeaker(), asyncio.Queue(), say=lambda s: None, notebook=nb)
    for _ in range(3):
        buddy._use_analysis(make(t=time.monotonic()))
    buddy.session_notes()
    assert any(n.get("tag") == "losing_ball" and "losing it in midfield" in n["text"] for n in nb.notes)
