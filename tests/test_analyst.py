"""The match analyst: clips, the models it asks, and what it does with the answers."""

import asyncio
import io
import time

import numpy as np
import pytest
from google.genai import errors, types

from pitchside.analyst import Analyst, parse_look
from pitchside.brains import Brains, NoVideo, classify, clock_time, parse_json
from pitchside.cards import FrameBuffer
from pitchside.clips import FPS, Clip, Footage, render
from pitchside.config import Config
from pitchside.match import Goal, MatchMemory, Play
from pitchside.scoreboard import ScoreKeeper, parse_reading

from helpers import FakeBrains, check_answer, draw_score, film, look_answer, pitch, play_answer, score_answer

LITE, SMART, SMART2 = "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash"


# -- clips -------------------------------------------------------------------------------
def test_footage_keeps_a_steady_five_a_second_and_forgets_old_play():
    footage = Footage(keep=20)
    for i in range(15 * 30):  # 30 seconds from a 15 fps capture
        footage.add(i / 15, pitch(i))
    shots = footage.between(0, 100)
    assert shots[0].t >= 9.9 and len(shots) == pytest.approx(20 * FPS, abs=2)


def test_a_clip_is_real_video_and_knows_when_things_happened():
    av = pytest.importorskip("av")
    footage = Footage()
    film(footage, 100, 10)
    film(footage, 110.2, 5, live=False)  # a replay
    film(footage, 115.4, 5)
    clip = render(footage.cut(100, 121, stills=3, live_only=True))
    assert clip.length == pytest.approx(15.4, abs=0.5)  # the replay is left out
    assert clip.when(5) == pytest.approx(105, abs=0.25)
    assert clip.when(12) == pytest.approx(117.2, abs=0.4)  # and the times still come out right
    assert clip.second_of(clip.when(12)) == pytest.approx(12, abs=0.25)
    with av.open(io.BytesIO(clip.video)) as video:
        assert video.streams.video[0].codec_context.name == "h264"
        assert sum(1 for _ in video.decode(video=0)) == len(clip.shots)
    parts = clip.parts()
    assert parts[1].inline_data.mime_type == "video/mp4" and parts[1].video_metadata.fps == FPS
    assert sum(p.inline_data is not None and p.inline_data.mime_type == "image/jpeg" for p in parts) == 3
    stills_only = clip.parts(use_video=False)
    assert all(p.inline_data is None or p.inline_data.mime_type == "image/jpeg" for p in stills_only)


# -- which model answers ---------------------------------------------------------------------
def quota_error(per_day=True, limit=20):
    kind = "PerDay" if per_day else "PerMinute"
    return errors.ClientError(429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": f"You exceeded your current quota. limit: {limit}, model: x",
        "details": [
            {"violations": [{"quotaId": f"GenerateRequests{kind}PerProjectPerModel-FreeTier", "quotaValue": str(limit)}]},
            {"retryDelay": "23565s" if per_day else "12s"},
        ],
    }})


BUSY = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})


def test_problems_are_told_apart():
    p = classify(quota_error())
    assert (p.kind, p.wait, p.limit) == ("daily", 23565, 20)
    p = classify(quota_error(per_day=False))
    assert p.kind == "minute" and p.wait == 12
    assert classify(BUSY).kind == "busy" and classify(asyncio.TimeoutError()).kind == "timeout"
    assert classify(Exception("403 PERMISSION_DENIED")).kind == "key"
    assert classify(Exception("404 models/x is not found")).kind == "missing"
    assert classify(Exception("400 INVALID_ARGUMENT. bad schema")).kind == "bad_request"


def test_json_is_found_in_a_messy_reply():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json("sorry") is None and parse_json("") is None


class Models:
    """replies: model -> list of answers or errors, the last one repeating."""

    def __init__(self, replies):
        self.replies, self.calls = {m: list(r) for m, r in replies.items()}, []

    async def generate_content(self, model, contents, config):
        self.calls.append((model, config))
        queue = self.replies[model]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text=reply)]))]
        )


def make_brains(replies, mode="auto"):
    cfg = Config()
    cfg.analyst.mode = mode
    models, told = Models(replies), []
    client = type("Client", (), {})()
    client.aio, client.models = client, models
    return Brains(cfg, lambda: client, on_status=lambda state, text: told.append((state, text))), models, told


def ask(brains, tier="quick", **options):
    return asyncio.run(brains.ask("a test", [types.Part(text="?")], "system", {"type": "object"}, tier=tier, **options))


def test_the_quick_model_watches_and_the_smart_one_checks():
    brains, models, _ = make_brains({LITE: ['{"a": 1}'], SMART: ['{"a": 2}']})
    assert ask(brains).model == LITE and ask(brains, "smart").model == SMART
    cheap, _, _ = make_brains({LITE: ['{"a": 1}']}, mode="cheap")
    assert ask(cheap, "smart").model == LITE
    smart, _, _ = make_brains({SMART: ['{"a": 1}']}, mode="smart")
    assert ask(smart).model == SMART


def test_when_a_free_limit_runs_out_the_next_model_takes_over_and_you_are_told():
    brains, models, told = make_brains({SMART: [quota_error()], SMART2: ["{}", quota_error()], LITE: ['{"a": 3}']})
    assert ask(brains, "smart").model == SMART2
    assert told == []  # nothing changed for the player yet
    assert ask(brains, "smart").model == LITE
    assert told[0][0] == "limited" and "20 requests" in told[0][1] and "Flash-Lite does everything until about" in told[0][1]
    ask(brains, "smart")
    assert [m for m, _ in models.calls].count(SMART) == 1  # no more knocking on a closed door


def test_all_limits_used_up_means_offline_and_says_so_once():
    brains, _, told = make_brains({SMART: [quota_error()], SMART2: [quota_error()], LITE: [quota_error(limit=500)]})
    assert ask(brains, "smart") is None and ask(brains) is None
    assert brains.state == "offline" and not brains.available()
    offline = [text for state, text in told if state == "offline"]
    assert len(offline) == 1 and "no advice on plays" in offline[0]


def test_a_model_thats_busy_for_a_moment_isnt_reported_as_off():
    brains, _, told = make_brains({SMART: [quota_error()], SMART2: [quota_error()], LITE: [BUSY]})
    assert ask(brains) is None  # Flash-Lite is busy
    assert ask(brains, "smart") is None  # and now the smart ones run out
    assert [state for state, _ in told] == ["limited"]
    assert clock_time(23565) in told[0][1] or clock_time(23560) in told[0][1]  # when the limit resets, not when Lite is free


def test_options_a_model_refuses_are_dropped():
    brains, models, _ = make_brains({LITE: [Exception("400 INVALID_ARGUMENT thinking level not supported"), '{"a": 1}']})
    assert ask(brains).data == {"a": 1}
    assert models.calls[0][1].thinking_config is not None and models.calls[1][1].thinking_config is None


def test_no_video_support_falls_back_to_pictures():
    brains, _, _ = make_brains({LITE: [Exception("400 INVALID_ARGUMENT video/mp4 mime type not supported")]})
    with pytest.raises(NoVideo):
        ask(brains, has_video=True)
    assert not brains.video_ok


# -- reading a look --------------------------------------------------------------------------------
def shots_clip(t0=100.0, seconds=20):
    footage = Footage()
    film(footage, t0, seconds)
    return footage.cut(t0, t0 + seconds + 1)


def test_plays_get_real_times_and_unfinished_ones_wait():
    look = parse_look(look_answer([
        play_answer(5, 10),
        play_answer(12, 19.9),  # runs into the end of the clip, so nobody knows how it ends
        play_answer(-3, 4), play_answer(8, 2), {"what": "no times"}, "junk",
    ]), shots_clip())
    assert [(round(p.t0), round(p.t1)) for p in look.plays] == [(105, 110)]
    assert look.open_t == pytest.approx(112, abs=0.3)
    assert look.score == (1, 0) and look.clock == 20 * 60 + 10


def make_analyst(**answers):
    cfg = Config()
    cfg.ai.persona = "I play as Luton Town and I rush it near the box."
    footage, buffer = Footage(), FrameBuffer()
    now = time.monotonic()
    film(footage, now - 40, 40)
    buffer.add(now, draw_score(pitch(1), "1 - 0"))
    keeper = ScoreKeeper()
    keeper.read(parse_reading(score_answer(1, 0, "20:00"), now))
    memory = MatchMemory(keeper)
    brains = FakeBrains(**answers)
    analyst = Analyst(cfg, footage, buffer, brains, memory, about=lambda: cfg.ai.persona, history=lambda: "- LUT 0-2 CAR")
    return analyst, brains, memory, now


def test_a_look_is_remembered_and_knows_whats_been_seen():
    analyst, brains, memory, now = make_analyst(watching=look_answer([play_answer(5, 10)]))
    look = asyncio.run(analyst.look())
    assert look.plays[0].topic == "hesitating" and memory.plays == look.plays and look.plays[0].shots
    assert "Nelson lost it" in memory.card()
    what, parts, options = brains.asked[0]
    text = " ".join(p.text for p in parts if p.text)
    assert "rush it near the box" in text and "LUT 1-0 CAR" in text  # who you are, and the match so far
    assert any(p.inline_data and p.inline_data.mime_type == "video/mp4" for p in parts)
    assert options["tier"] == "quick"
    assert asyncio.run(analyst.look()) is None  # nothing new since
    assert len(brains.asked) == 1


def test_the_next_look_starts_where_an_unfinished_play_began():
    analyst, _, memory, now = make_analyst(watching=look_answer([play_answer(30, 39.9)]))
    asyncio.run(analyst.look())
    assert memory.plays == []
    assert memory.last_look_t - analyst.OVERLAP == pytest.approx(now - 10, abs=0.5)


def test_an_unanswered_look_covers_the_same_play_again_later():
    analyst, _, memory, _ = make_analyst(watching=None)
    assert asyncio.run(analyst.look()) is None and memory.last_look_t is None


def checkable(now):
    return Play(now - 20, now - 14, "Nelson held it", topic="hesitating", better="Pass", matters=3)


def test_the_second_look_corrects_or_throws_out_a_note():
    analyst, brains, memory, now = make_analyst(double=[
        check_answer("fixed"), check_answer("wrong"), check_answer("cant_tell"), check_answer("right", better=""), None,
    ])
    good = checkable(now)
    memory.add_play(good)
    assert asyncio.run(analyst.check(good)) is True
    assert good.checked and good.what.startswith("Nelson waited") and good.move == "driven_pass"
    assert brains.asked[0][2]["tier"] == "smart" and brains.asked[0][2]["detail"]
    for _ in range(3):  # wrong, can't tell, or with nothing better to suggest
        bad = checkable(now)
        memory.plays = [bad]
        assert asyncio.run(analyst.check(bad)) is False and memory.plays == [] and not bad.checked
    assert asyncio.run(analyst.check(checkable(now))) is None  # nobody could look


def test_goals_are_explained_only_if_the_footage_is_clear():
    how = {"clear": True, "how": "Brereton slid it through.", "scorer": "Hudson-Odoi", "better": "", "why": "",
           "move": "through_ball", "topic": "other"}
    analyst, brains, memory, now = make_analyst(goal=[how, {**how, "clear": False}])
    goal = Goal(now - 4, "LUT 1-0 CAR", True, 21)
    play = asyncio.run(analyst.goal(goal))
    assert play.checked and play.good and play.t1 == goal.t and goal.how == "Brereton slid it through."
    assert asyncio.run(analyst.goal(Goal(now - 4, "LUT 1-0 CAR", True, 21))) is None


def test_half_time_talk_uses_this_match_and_the_last_ones():
    talk = {"went_well": "The goal", "problem": "Holding on to it", "do_this": "Pass earlier", "move": "one_two",
            "topic": "hesitating", "compared": "unknown"}
    analyst, brains, memory, now = make_analyst(talk=talk)
    assert asyncio.run(analyst.talk("half_time")) is None  # nothing seen yet, so nothing to say
    memory.add_story(now - 30, now - 20, "Luton pressed high.")
    memory.add_story(now - 20, now - 10, "Nelson lost it.")
    out = asyncio.run(analyst.talk("half_time"))
    assert out["do_this"] == "Pass earlier" and out["compared"] == ""
    assert memory.focus == "Pass earlier" and memory.focus_topic == "hesitating"
    text = brains.asked[0][1][0].text
    assert "Luton pressed high" in text and "LUT 0-2 CAR" in text and "rush it near the box" in text


def test_empty_footage_gives_no_clip():
    assert Footage().cut(0, 10) is None
    assert Clip([type("S", (), {"t": 1.0, "jpeg": b"", "live": True})()]).length == 1 / FPS
    assert np.isclose(Footage().live_seconds(0, 10), 0)
