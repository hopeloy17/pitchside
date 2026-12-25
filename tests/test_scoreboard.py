"""Reading the real score: goals are facts here, never guesses."""

import asyncio
import time

import numpy as np
import pytest

from pitchside.cards import STRIP_HEIGHT, FrameBuffer
from pitchside.config import Config
from pitchside.scoreboard import Reading, ScoreKeeper, ScoreWatch, parse_clock, parse_reading, pitch_share

from helpers import FakeBrains, draw_score, pitch, score_answer


def seen(home, away, clock="12:30", t=0.0, **kw):
    return parse_reading(score_answer(home, away, clock, **kw), t)


def kinds(changes):
    return [c.kind for c in changes]


# -- the readings themselves ---------------------------------------------------------
def test_clock():
    assert parse_clock("27:55") == 27 * 60 + 55 and parse_clock("90:00 +3") == 5400
    assert parse_clock("") is None and parse_clock("7:99") is None and parse_clock(None) is None


def test_reading_without_a_scoreboard_has_no_score():
    r = parse_reading(score_answer(0, 0, screen="replay_or_cutscene", visible=False), 1.0)
    assert not r.visible and r.score is None
    junk = parse_reading({"screen": "banana", "scoreboard_visible": True, "home_score": "2", "away_score": 1}, 1.0)
    assert not junk.visible and junk.screen == "other_menu"  # a score that isn't a number isn't a score


def test_box_is_turned_into_screen_fractions():
    r = seen(1, 0, box=[250, 100, 550, 150])
    left, top, w, h = r.box
    assert left == pytest.approx(0.0975, abs=0.001) and w == pytest.approx(0.055, abs=0.001)
    assert top == pytest.approx(0.25 * STRIP_HEIGHT - 0.3 * STRIP_HEIGHT * 0.08, abs=0.001) and h < 0.07
    assert seen(1, 0, box=[0, 0, 1000, 1000]).box is None  # the whole strip can't be right


# -- what counts as a goal ---------------------------------------------------------------
def test_a_goal_is_a_number_that_went_up():
    k = ScoreKeeper()
    assert kinds(k.read(seen(0, 0))) == ["first"]
    change = k.read(seen(1, 0, "14:00"), hinted=True)[0]
    assert (change.kind, change.side, change.goals) == ("goal", "home", 1)
    assert k.text() == "LUT 1-0 CAR"
    assert k.read(seen(1, 0, "14:30"), hinted=True) == []  # still the same score: nothing happened


def test_without_a_hint_a_new_score_has_to_be_read_twice():
    k = ScoreKeeper()
    k.read(seen(0, 0))
    assert k.read(seen(0, 1)) == [] and k.unsure
    assert kinds(k.read(seen(0, 1))) == ["goal"]


def test_one_misread_digit_is_not_a_goal():
    k = ScoreKeeper()
    k.read(seen(1, 0))
    assert k.read(seen(7, 0), hinted=True) == [] and k.unsure  # a jump of six
    assert k.read(seen(1, 0), hinted=True) == [] and k.score == (1, 0)


def test_replays_and_menus_change_nothing():
    k = ScoreKeeper()
    k.read(seen(1, 0))
    assert k.read(parse_reading(score_answer(0, 0, screen="pause_menu", visible=False), 5.0), hinted=True) == []
    assert k.score == (1, 0)


def test_a_new_match():
    k = ScoreKeeper()
    k.read(seen(2, 1, "80:00", 0))
    k.read(seen(2, 1, "85:00", 40))
    new = seen(0, 0, "0:20", 200, teams=("ARS", "LUT"), side="away")
    assert kinds(k.read(new)) == ["new_match"]
    assert k.text() == "ARS 0-0 LUT" and k.clock == 20
    assert k.player_side == "away"  # not the side from the match before


def test_teams_are_recognised_by_long_and_short_names():
    k = ScoreKeeper()
    k.read(seen(0, 0, teams=("LUT", "CAR")))
    assert k.read(seen(0, 0, teams=("Luton Town", "Cardiff City"))) == []


# -- the clock ---------------------------------------------------------------------------------
def test_minutes_are_worked_out_between_readings():
    k = ScoreKeeper()
    k.read(seen(0, 0, "10:00", 100))
    k.read(seen(0, 0, "15:00", 150))  # 300 match seconds in 50 real ones
    assert k.speed == pytest.approx(6.0)
    assert k.minute_at(160) == 17 and k.minute_at(140) == 15
    assert k.minute_at(900) is None  # too long ago to know


def test_the_clock_stands_still_during_a_pause():
    k = ScoreKeeper(live_between=lambda a, b: min(b, 160) - min(a, 160))  # paused from second 160
    k.read(seen(0, 0, "10:00", 100))
    k.read(seen(0, 0, "15:00", 150))
    assert k.minute_at(160) == k.minute_at(200) == 17


# -- watching the screen ----------------------------------------------------------------------------
class Detector:
    def __init__(self):
        self.box, self.accepted, self.held, self.visible = None, [], None, True

    def set_box(self, box):
        self.box = box

    def accept_look(self, t):
        self.accepted.append(t)

    def hold(self, until):
        self.held = until

    def score_visible(self, now):
        return self.visible


def make_watch(brains, picture=None, cfg=None, paused=False):
    buf = FrameBuffer()
    buf.add(time.monotonic(), draw_score(pitch(0), "0 - 0") if picture is None else picture)
    out = {"changes": [], "unread": [], "screens": [], "boxes": []}
    detector = Detector()
    watch = ScoreWatch(
        cfg or Config(), buf, brains, ScoreKeeper(), lambda: detector, lambda: "I play as Luton Town", lambda: paused,
        on_change=lambda c, t, r: out["changes"].append((c.kind, t)), on_unread=out["unread"].append,
        on_screen=lambda r: out["screens"].append(r.screen), on_box=out["boxes"].append,
    )
    return watch, detector, out


BOX_ANSWER = [250, 100, 550, 150]


def test_grass_tells_a_match_from_a_menu():
    assert pitch_share(pitch(3)) > 0.8
    assert pitch_share(np.full((720, 1280, 3), (90, 40, 20), np.uint8)) == 0.0


def test_finds_the_scoreboard_by_itself():
    async def scenario():
        brains = FakeBrains(score=score_answer(0, 0, box=BOX_ANSWER))
        watch, detector, out = make_watch(brains)
        task = asyncio.create_task(watch.run())
        await asyncio.sleep(2.8)
        task.cancel()
        return brains, watch, detector, out

    brains, watch, detector, out = asyncio.run(scenario())
    assert out["changes"] == [("first", None)] and len(out["boxes"]) == 1
    assert detector.box == out["boxes"][0] and not watch.need_box
    assert brains.count("score") == 1  # once it knows, it stops asking
    assert "Luton" in str([p.text for p in brains.asked[0][1]])  # that's how it knows whose team is whose


def test_sitting_in_the_menus_costs_next_to_nothing():
    async def scenario():
        brains = FakeBrains(score=score_answer(0, 0, screen="other_menu", visible=False))
        watch, _, _ = make_watch(brains, picture=np.full((720, 1280, 3), (90, 40, 20), np.uint8))
        task = asyncio.create_task(watch.run())
        await asyncio.sleep(2.5)
        await watch.hint(time.monotonic())  # something in the menu looks different
        task.cancel()
        return brains

    assert asyncio.run(scenario()).count("score") == 1


def test_a_hint_is_checked_before_anyone_shouts_goal():
    async def scenario(answers):
        brains = FakeBrains(score=answers)
        watch, detector, out = make_watch(brains)
        watch._use(seen(0, 0, box=BOX_ANSWER), False)
        out["changes"].clear()
        await watch.hint(50.0)
        return detector, out

    detector, out = asyncio.run(scenario([score_answer(1, 0)]))
    assert out["changes"] == [("goal", 50.0)] and detector.held > time.monotonic() + 10
    _, out = asyncio.run(scenario([score_answer(0, 0)]))
    assert out["changes"] == []
    _, out = asyncio.run(scenario([score_answer(0, 0, screen="replay_or_cutscene", visible=False)]))
    assert out["changes"] == [] and out["unread"] == []
    _, out = asyncio.run(scenario([None]))
    assert out["changes"] == [] and out["unread"] == [50.0]  # nobody could read it


def test_smart_models_are_only_spent_on_likely_goals():
    async def scenario():
        brains = FakeBrains(score=[
            score_answer(0, 0), score_answer(0, 0, screen="goal_celebration", visible=False), score_answer(0, 0),
        ])
        watch, _, _ = make_watch(brains)
        for _ in range(3):
            await watch.hint(1.0)
        return [options["fallback"] for _, _, options in brains.asked]

    assert asyncio.run(scenario()) == [True, True, False]  # not in the middle of a celebration


def test_a_box_that_isnt_on_the_score_is_looked_for_again():
    async def scenario():
        watch, detector, out = make_watch(FakeBrains(score=score_answer(0, 0)))
        watch._use(seen(0, 0, box=BOX_ANSWER), False)
        for _ in range(4):
            await watch.hint(1.0)
        return watch

    assert asyncio.run(scenario()).need_box


def test_a_trusted_box_stays_and_one_set_by_hand_is_never_moved():
    cfg = Config()
    cfg.events.score_box = [0.098, 0.039, 0.055, 0.058]
    watch, detector, out = make_watch(FakeBrains(), cfg=cfg)
    watch._use(seen(0, 0, box=BOX_ANSWER), False)
    assert out["boxes"] == [] and not watch.need_box  # as good as the same place
    cfg = Config()
    cfg.events.score_box, cfg.events.find_score_box = [0.3, 0.05, 0.05, 0.04], False
    watch, detector, out = make_watch(FakeBrains(), cfg=cfg)
    watch._use(seen(0, 0, box=BOX_ANSWER), False)
    assert out["boxes"] == [] and watch.box == [0.3, 0.05, 0.05, 0.04]


def test_the_analyst_noticing_another_score_triggers_a_reading():
    watch, _, _ = make_watch(FakeBrains())
    watch._use(seen(1, 0), False)
    assert watch.disagrees((1, 1)) and not watch.disagrees((1, 0)) and not watch.disagrees(None)
    assert isinstance(seen(1, 0), Reading)
