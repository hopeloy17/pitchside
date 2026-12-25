import numpy as np

from pitchside.config import EventsConfig
from pitchside.events import EventDetector, EventKind

from helpers import BOX, FPS, draw_score, noise_in_box, pitch


def make_detector(checked=False, **overrides):
    cfg = EventsConfig(score_box=list(BOX))
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return EventDetector(cfg, checked=checked)


class Sim:
    """Feeds frames to a detector at 15 fps of simulated time."""

    def __init__(self, det):
        self.det = det
        self.step = 0
        self.events = []
        self.rng = np.random.default_rng(0)

    @property
    def t(self):
        return self.step / FPS

    def play(self, seconds, score="0 - 0", frozen=False, box_noise=False, overlay=None):
        frozen_frame = None
        for _ in range(int(seconds * FPS)):
            if frozen:
                if frozen_frame is None:
                    frozen_frame = draw_score(pitch(self.step), score)
                frame = frozen_frame.copy()
            else:
                frame = draw_score(pitch(self.step), overlay or score)
                if box_noise:
                    noise_in_box(frame, self.rng)
            self.events += [(e.kind, e.t) for e in self.det.update(frame, self.t)]
            self.step += 1

    def kinds(self, kind):
        return [t for k, t in self.events if k is kind]


def test_steady_play_gives_no_events():
    sim = Sim(make_detector())
    sim.play(4)
    assert sim.kinds(EventKind.SCORE_CHANGED) == []
    assert sim.kinds(EventKind.PAUSED) == []
    assert sim.kinds(EventKind.SCENE_CUT) == []
    # sanity: gameplay counts as moving but isn't a camera cut
    assert 1.5 < sim.det.metrics.scene_diff < 40


def test_goal_is_detected_once_after_it_settles():
    sim = Sim(make_detector())
    sim.play(2, "0 - 0")
    changed_at = sim.t
    sim.play(4, "1 - 0")
    goals = sim.kinds(EventKind.SCORE_CHANGED)
    assert len(goals) == 1
    assert 0.5 <= goals[0] - changed_at <= 1.6


def test_two_goals_far_apart_both_count():
    sim = Sim(make_detector())
    sim.play(2, "0 - 0")
    sim.play(10, "1 - 0")
    sim.play(3, "1 - 1")
    assert len(sim.kinds(EventKind.SCORE_CHANGED)) == 2


def test_replay_hiding_the_scoreboard_is_not_a_goal():
    sim = Sim(make_detector())
    sim.play(2, "0 - 0")
    sim.play(3, "0 - 0", box_noise=True)  # replay footage moving where the score was
    sim.play(3, "0 - 0")
    assert sim.kinds(EventKind.SCORE_CHANGED) == []


def test_overlay_that_goes_away_only_fires_once():
    sim = Sim(make_detector())
    sim.play(2, "0 - 0")
    sim.play(2.5, overlay="MENU")
    sim.play(3, "0 - 0")  # back to the real score: must not count as a goal
    goals = sim.kinds(EventKind.SCORE_CHANGED)
    assert len(goals) <= 1
    assert all(t < 4.6 for t in goals)


def test_pause_and_resume():
    sim = Sim(make_detector())
    sim.play(1)
    sim.play(4, frozen=True)
    sim.play(1)
    paused = sim.kinds(EventKind.PAUSED)
    resumed = sim.kinds(EventKind.RESUMED)
    assert len(paused) == 1 and 3.4 <= paused[0] <= 4.0
    assert len(resumed) == 1 and resumed[0] > paused[0]


def test_score_box_change_while_paused_is_ignored():
    sim = Sim(make_detector())
    sim.play(2, "0 - 0")
    sim.play(5, "PAUSE", frozen=True)  # pause menu covering the scoreboard
    assert sim.kinds(EventKind.SCORE_CHANGED) == []


def test_camera_cut():
    det = make_detector()
    frame = draw_score(pitch(0), "0 - 0")
    det.update(frame, 0.0)
    cut = 255 - frame  # completely different picture
    events = det.update(cut, 1 / FPS)
    assert [e.kind for e in events] == [EventKind.SCENE_CUT]


# -- with the AI running: a change is only a hint until the score has been read ----------------
def test_a_changed_score_is_asked_about_until_it_has_been_read():
    sim = Sim(make_detector(checked=True))
    sim.play(2, "0 - 0")
    sim.det.accept_look(sim.t)
    sim.play(2, "0 - 0")
    before = len(sim.kinds(EventKind.SCORE_CHANGED))
    changed_at = sim.t
    sim.play(12, "1 - 0")
    asked = [t - changed_at for t in sim.kinds(EventKind.SCORE_CHANGED)[before:]]
    assert asked[0] < 1.6 and len(asked) == 3  # then after about 3 and 6 more seconds
    assert sim.det.score_visible(sim.t) is False
    sim.det.accept_look(sim.t - 0.5)
    sim.play(5, "1 - 0")
    assert len(sim.kinds(EventKind.SCORE_CHANGED)) == before + 3
    assert sim.det.score_visible(sim.t) is True


def test_no_questions_during_a_celebration():
    sim = Sim(make_detector(checked=True))
    sim.play(1, "1 - 0")
    sim.det.accept_look(sim.t)
    sim.play(1, "1 - 0")
    before = len(sim.kinds(EventKind.SCORE_CHANGED))
    sim.det.hold(sim.t + 10)
    sim.play(8, overlay="HOORAY")
    assert len(sim.kinds(EventKind.SCORE_CHANGED)) == before


def test_no_box_means_no_goal_events_but_pauses_still_work():
    sim = Sim(make_detector(checked=True, score_box=[]))
    sim.play(2, "0 - 0")
    sim.play(4, "1 - 0")
    sim.play(4, frozen=True)
    assert sim.kinds(EventKind.SCORE_CHANGED) == [] and len(sim.kinds(EventKind.PAUSED)) == 1
    assert sim.det.score_visible(sim.t) is None


def test_a_quiet_moment_mistaken_for_a_pause_ends_when_told():
    sim = Sim(make_detector())
    sim.play(1)
    sim.play(4, frozen=True)
    assert sim.det.paused
    sim.det.still_playing()
    sim.play(0.2, frozen=True)
    assert not sim.det.paused


def test_a_repeated_frame_does_not_keep_it_paused():
    sim = Sim(make_detector())
    sim.play(1)
    sim.play(4, frozen=True)
    for _ in range(6):  # the screen grab now and then returns the same picture twice
        sim.play(0.2)
        sim.play(1 / FPS, frozen=True)
    assert not sim.det.paused
