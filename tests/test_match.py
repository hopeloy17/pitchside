"""Match memory, the coach's choices and timing, the playbook and the notebook."""

import json
import time

import pytest

from pitchside.coach import Coach
from pitchside.learning import Notebook
from pitchside.match import Goal, MatchMemory, Play, ago
from pitchside.playbook import DONE_WELL, MOVES, TOPICS, controls_text, label, move_text, tip_for, topic_guide
from pitchside.scoreboard import ScoreKeeper, parse_reading

from helpers import score_answer


def memory(clock="20:00", t=None, score=(1, 0)):
    keeper = ScoreKeeper()
    now = time.monotonic() if t is None else t
    for _ in range(2):
        keeper.read(parse_reading(score_answer(*score, clock), now))
    m = MatchMemory(keeper)
    m.follow_clock()
    return m


def play(t, topic="hesitating", what="Nelson held it too long", better="Slide it to Brereton", **kw):
    kw.setdefault("matters", 3)
    return Play(t, t + 5, what, topic=topic, better=better, **kw)


# -- memory ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "seconds, words",
    [(4, "just now"), (22, "about 20 seconds ago"), (60, "about a minute ago"), (95, "about a minute and a half ago"),
     (130, "about 2 minutes ago")],
)
def test_ago(seconds, words):
    assert ago(seconds) == words


def test_the_whole_match_is_remembered_in_order():
    m = memory()
    now = time.monotonic()
    for i in range(30):
        m.add_story(now + i, now + i + 1, f"Moment {i}.")
    m.add_story(now - 5, now - 4, "An answer that came back late.")
    card = m.card(now)
    assert "Moment 0." in card and "Moment 29." in card
    assert card.index("came back late") < card.index("Moment 0.")
    assert card.startswith("LUT 1-0 CAR, 21st minute. The player is LUT (home).")


def test_habits_count_only_checked_plays_and_each_play_once():
    m = memory()
    now = time.monotonic()
    first, second, wrong = play(now - 90, checked=True), play(now - 30, checked=True), play(now, topic="wasted_finish")
    assert m.add_play(first) and m.add_play(second) and m.add_play(wrong)
    assert not m.add_play(play(now - 28))  # the overlap of two clips
    assert [(t, len(ps)) for t, ps in m.habits()] == [("hesitating", 2)]
    assert m.earlier("hesitating", second.t0) == [first]
    m.forget(first)
    assert m.habits() == [] and m.earlier("hesitating", second.t0) == []


def test_a_goal_replaces_the_quick_note_about_it():
    m = memory()
    now = time.monotonic()
    m.add_play(play(now - 6, topic="other", what="A shot"))
    m.add_goal(Goal(now, "LUT 1-0 CAR", True))
    assert m.plays == [] and not m.add_play(play(now - 4, topic="other"))
    m.add_goal(Goal(now + 50, "LUT 2-0 CAR", True, missed=True))  # nobody knows when exactly
    assert m.add_play(play(now + 40))


def test_stages():
    m = memory("20:00")
    assert m.stage == "first_half" and not m.set_stage("half_time")  # not at 20 minutes
    now = time.monotonic()
    m.keeper.note_clock(46 * 60, now)
    m.follow_clock()
    assert m.stage == "first_half"  # stoppage time
    assert m.set_stage("half_time")
    m.keeper.note_clock(47 * 60, now)  # a clip from before the whistle, studied after it
    m.follow_clock()
    assert m.stage == "half_time" and "half-time" in m.headline()
    m.keeper.note_clock(48 * 60, now + 30)
    m.follow_clock()
    assert m.stage == "second_half" and not m.set_stage("half_time")
    m.keeper.note_clock(92 * 60, now + 300)
    assert m.set_stage("full_time")
    m.saved = True
    m.keeper.note_clock(94 * 60, now + 330)
    m.follow_clock()
    assert m.stage == "extra_time" and not m.saved and m.saved_too_soon


def test_record_for_next_time():
    m = memory()
    assert m.record() is None  # nothing seen yet
    now = time.monotonic()
    for i in range(3):
        m.add_story(now + i, now + i + 1, "Something.")
    m.add_play(play(now, checked=True))
    m.add_play(play(now + 60, topic="win_it_and_go", good=True, checked=True))
    m.add_play(play(now + 120, topic="wasted_finish"))  # never checked, so not a fact
    assert m.record() == {
        "result": "LUT 1-0 CAR", "side": "home", "finished": False,
        "problems": {"hesitating": 1}, "did_well": {"win_it_and_go": 1},
    }


# -- the coach ------------------------------------------------------------------------------
def coach(every=60.0, weights=None, m=None):
    return Coach(every, m or memory(t=0.0), weight=lambda t: (weights or {}).get(t, 0))


def confirm(c, p, now):
    p.checked = True
    c.memory.plays.append(p)
    c.confirmed(p, now)


def test_advice_waits_for_a_calm_moment_and_then_for_its_turn():
    c = coach()
    first, second = play(100), play(140, topic="slow_against_press", what="Pearson lost it")
    confirm(c, first, 110)
    assert c.pick(112, calm=False, busy=False) is None  # the ball is in play
    assert c.pick(113, calm=True, busy=True) is None  # someone's talking
    remark = c.pick(114, calm=True, busy=False)
    assert remark.play is first
    c.said(remark, 114)
    confirm(c, second, 150)
    assert c.pick(160, calm=True, busy=False) is None  # one a minute is enough
    assert c.pick(175, calm=True, busy=False).play is second


def test_it_doesnt_wait_forever_but_old_plays_are_dropped():
    c = coach()
    confirm(c, play(100), 110)
    assert c.pick(145, calm=False, busy=False) is not None
    assert c.pick(300, calm=True, busy=False) is None and c.dropped == 1


def test_only_plays_worth_it_are_double_checked():
    c = coach()
    c.add(play(100, matters=1))
    c.add(play(100, better=""))  # nothing to suggest
    assert c.next_to_check(110) is None
    c.add(play(100, topic="dribbling_into_traffic", matters=2))
    best = play(98, matters=3)
    c.add(best)
    assert c.next_to_check(110) is best
    assert coach(every=0).next_to_check(110) is None  # tips are off


def test_reactions_change_what_gets_picked():
    a, b = play(100, topic="hesitating"), play(101, topic="wasted_finish")
    c = coach(weights={"wasted_finish": 2})
    c.add(a), c.add(b)
    assert c.next_to_check(110) is b
    c = coach(weights={"hesitating": -2, "wasted_finish": -2})
    c.add(a), c.add(b)
    assert c.next_to_check(110) is None  # "Not useful" twice: that kind stops


def test_a_goal_review_doesnt_wipe_out_other_advice():
    c = coach()
    other = play(100)
    confirm(c, other, 112)
    c.goal_scored(130, 129)
    review = play(110, topic="other", what="Brereton slid it through", better="", good=True, checked=True)
    review.t1 = 129
    c.goal_review(review, True, 140)
    assert c.pick(141, calm=True, busy=False) is None  # they're still celebrating
    remark = c.pick(146, calm=True, busy=False)
    assert remark.kind == "goal_review"
    c.said(remark, 146)
    assert c.pick(207, calm=True, busy=False).play is other


def test_the_time_is_worked_out_when_its_said():
    c = coach()
    p = play(100, minute=23, move="driven_pass")
    confirm(c, p, 112)
    early, late = c.brief(c.ready[0], 125), c.brief(c.ready[0], 200)
    assert early.startswith("[LOOK BACK] About 20 seconds ago, in the 23rd minute: Nelson held it too long")
    assert "About a minute and a half ago" in late
    assert "Better: Slide it to Brereton" in early and "Buttons: driven ground pass, RB + A." in early


def test_it_points_out_when_the_same_thing_happened_before():
    c = coach()
    confirm(c, play(20, minute=4), 30)
    c.said(c.ready[0], 31)
    again = play(120, minute=24)
    confirm(c, again, 130)
    assert "Same thing earlier: holding on to the ball too long in the final third (4th minute)." in c.brief(c.ready[0], 135)


def test_nothing_talks_over_a_team_talk():
    c = coach()
    confirm(c, play(100), 110)
    c.preparing_talk(112)
    assert c.pick(115, calm=True, busy=False) is None
    c.match_talk("half_time", {"went_well": "The goal", "problem": "Losing it near the box", "do_this": "Pass earlier",
                               "move": "one_two", "topic": "hesitating"}, 120)
    remark = c.pick(121, calm=False, busy=False)
    assert remark.kind == "half_time"
    text = c.brief(remark, 121)
    assert "Second half: Pass earlier" in text and "one-two (pass and go), LB + A" in text
    c.said(remark, 121)
    c.preparing_talk(130)
    c.match_talk("full_time", None, 131)  # nobody could prepare it
    assert c.talk_by == 0


def test_pinned_back_is_mentioned_once():
    c = coach()
    for t in range(4):
        c.memory.note_area(t, "own_half", "opponent")
        c.look_done(float(t + 100))
    assert [r.kind for r in c.ready] == ["pinned_back"]
    assert "own half" in c.brief(c.ready[0], 110)


# -- playbook -----------------------------------------------------------------------------------
def test_playbook_names_the_right_buttons():
    xbox, ps = controls_text("xbox"), controls_text("playstation")
    assert "RB + A" in xbox and "R1 + Cross" in ps and "RB" not in ps and "L2" not in xbox
    assert move_text("driven_pass", "playstation").endswith("R1 + Cross")
    for topic in TOPICS:
        for controller in ("xbox", "playstation"):
            assert "{" not in tip_for(topic, controller)
        assert topic in topic_guide()
    assert "hesitating" in TOPICS and "camped_in" in TOPICS and "none" not in MOVES
    assert set(DONE_WELL) == set(TOPICS) - {"other"}
    assert label("win_it_and_go") != label("win_it_and_go", good=True)


# -- learning --------------------------------------------------------------------------------------
def test_notes_survive_and_reactions_go_first(tmp_path):
    nb = Notebook(tmp_path / "learned.json", max_notes=4)
    assert nb.add("Hates being told to slow down", "disliked")
    assert not nb.add("hates being told  to slow down", "disliked")  # same note
    assert not nb.add("", "player") and not nb.add("x", "bogus")
    nb.add("Plays 4-3-3", "player")
    nb.add("Liked the through-ball tip", "liked")
    nb.add("Wants fewer comments", "preference")
    nb.add("Hesitates in the final third", "player")
    assert len(nb.notes) == 4 and not any(n["text"].startswith("Hates") for n in nb.notes)
    again = Notebook(tmp_path / "learned.json")
    assert again.notes == nb.notes
    assert "Plays 4-3-3" in again.for_prompt() and "Wants fewer comments" in again.for_prompt()
    assert "Plays 4-3-3" in again.about_player() and "fewer comments" not in again.about_player()
    again.enabled = False
    assert again.for_prompt() == again.about_player() == "" and not again.add("new", "player")


def test_how_they_play_isnt_pushed_out_by_reactions(tmp_path):
    nb = Notebook(tmp_path / "learned.json")
    nb.add("Hesitates in attack", "player")
    for i in range(30):
        nb.add(f"nice one {i}", "liked")
    assert "Hesitates in attack" in nb.about_player() and "Hesitates in attack" in nb.for_prompt()


def test_ratings_move_topics_up_and_down(tmp_path):
    nb = Notebook(tmp_path / "learned.json")
    nb.rate("hesitating", True)
    nb.rate("wasted_finish", False)
    nb.rate("other", False)  # says nothing about a kind of advice
    again = Notebook(tmp_path / "learned.json")
    assert (again.weight("hesitating"), again.weight("wasted_finish"), again.weight("other")) == (1, -1, 0)
    assert "found useful" in again.taste_text() and "don't want more of" in again.about_player()


def test_matches_are_kept_and_carry_the_focus_over(tmp_path):
    nb = Notebook(tmp_path / "learned.json")
    nb.add_match({"result": "LUT 1-1 CAR", "finished": True, "problems": {"hesitating": 3}, "focus": "Pass earlier",
                  "focus_topic": "hesitating"})
    nb.add_match({"result": "LUT 2-1 CAR", "finished": True, "problems": {"hesitating": 4}, "did_well": {"win_it_and_go": 1}, "focus": "Pass earlier.",
                  "focus_topic": "hesitating"}, replace_last=True)  # it went to extra time
    again = Notebook(tmp_path / "learned.json")
    assert [m["result"] for m in again.matches] == ["LUT 2-1 CAR"]
    assert again.last_focus() == ("Pass earlier.", "hesitating")
    assert "did well at going forward after winning it in midfield" in again.history_text() and ".." not in again.history_text()
    assert "LUT 2-1 CAR" in again.history_text() and "(4x)" in again.history_text()
    again.forget_all()
    assert Notebook(tmp_path / "learned.json").matches == []


def test_a_notebook_from_the_version_before_still_opens(tmp_path):
    p = tmp_path / "learned.json"
    p.write_text(json.dumps({"notes": [
        {"text": "Plays 4-3-3", "kind": "player", "at": "2026-12-20 18:00"},
        {"text": "Came up 3 times: losing it", "kind": "player", "tag": "losing_ball"},  # the app's own guess
    ]}))
    assert [n["text"] for n in Notebook(p).notes] == ["Plays 4-3-3"]
    p.write_text("not json")
    assert Notebook(p).notes == []
