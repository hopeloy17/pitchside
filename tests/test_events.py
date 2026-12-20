import numpy as np

from pitchside.config import EventsConfig
from pitchside.events import EventDetector, EventKind

from helpers import BOX, FPS, draw_score, noise_in_box, pitch


def make_detector(**overrides):
    cfg = EventsConfig(score_box=list(BOX))
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return EventDetector(cfg)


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
    assert 0.9 <= goals[0] - changed_at <= 1.6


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
    sim = Sim(make_detector(cooldown_seconds=0.5))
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
