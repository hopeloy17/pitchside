"""Practical FIFA 19 know-how, sorted by situation, plus the buttons for each move.

The analyst sorts what it sees into these topics, so a repeated problem can be
counted, and only the tip for that situation is looked up. The voice never gets
the whole list: reading it all out of context is what makes advice sound generic.

Sources: FIFA 19 guides from Red Bull Gaming and Sky Sports (both with pro Ryan
Pessoa), RealSport101 (with pro Zac), FIFA.com's pro tips, Twinfinite, Tom's
Guide, WhatCulture, balls.ie, FIFAUTeam and EA.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Topic:
    label: str  # how to say it: "you were ..."
    when: str  # what it looks like, for the analyst
    tip: str
    moves: tuple = ()


TOPICS: dict[str, Topic] = {
    # attacking
    "hesitating": Topic(
        "holding on to the ball too long in the final third",
        "The player has the ball near the opponent's box with a pass or shot on, waits, and the chance closes.",
        "Decide the next pass before the ball arrives: glance at the runner and the free winger as it's on its way. "
        "It helps to have one or two go-to patterns, like a one-two with the striker, or wide and cut it back, "
        "so there's nothing to think up on the spot.",
        ("one_two", "send_runner", "driven_pass"),
    ),
    "dribbling_into_traffic": Topic(
        "running into two or more defenders",
        "The player dribbles at two or more defenders and loses it.",
        "When a second defender comes across, somebody has just been left free. Lay it off then, or shield it until "
        "support arrives.",
        ("short_pass", "shield", "call_support"),
    ),
    "forcing_shots": Topic(
        "forcing shots that aren't on",
        "A shot from far out, from a tight angle, or straight into a defender, with a better option available.",
        "Be patient around the box in FIFA 19: work it square or cut it back until the shot is clear.",
        ("fake_shot", "short_pass"),
    ),
    "missed_runner": Topic(
        "missing the runner in behind",
        "A teammate runs, or is ready to run, behind the defence with space, and isn't found.",
        "Release it as he starts the run. The threaded through pass is driven into the gap between defenders, which "
        "suits a quick runner. You can also send him yourself first.",
        ("threaded_through", "send_runner", "lobbed_through"),
    ),
    "wasted_finish": Topic(
        "wasting a good chance",
        "A clear chance is missed or saved because of the kind of shot or a rushed one.",
        "One on one, a calm low shot or a finesse shot into the far corner beats power. Timed finishing sprays the "
        "ball when the timing is off, so leave it out until it clicks.",
        ("finesse", "low_shot"),
    ),
    "win_it_and_go": Topic(
        "going backwards after winning it in midfield",
        "The player wins the ball in midfield with the opponent out of shape, then slows down or passes back.",
        "That's the best moment there is to attack: their shape is broken. Turn, and go forward with the wingers "
        "straight away.",
        ("driven_pass", "threaded_through", "send_runner"),
    ),
    # building up
    "sloppy_passing": Topic(
        "giving it away with loose passes",
        "Passes are cut out because they're across the body, under pressure, or into a marked man.",
        "Play the way the man on the ball is facing, and take the simple one. Passes at awkward angles go astray "
        "a lot in FIFA 19.",
        ("short_pass", "shield"),
    ),
    "slow_against_press": Topic(
        "building slowly from the back against a high press",
        "The opponent presses high and well while the player passes it about at the back.",
        "Against a team that presses, get it into midfield or out to a winger early and do the work there. Keep "
        "the patient build-up for teams that sit off.",
        ("driven_pass", "switch_play"),
    ),
    "rushing_it": Topic(
        "rushing the build-up",
        "Long balls and hurried passes lose the ball quickly while the opponent isn't even pressing.",
        "If they sit off, take your time: keep it, move it from side to side, and wait for the gap.",
        ("short_pass", "switch_play"),
    ),
    "stuck_in_own_half": Topic(
        "not getting out of your own half",
        "The player keeps losing it before reaching midfield.",
        "Use the free man: the keeper, then the far side. Find the player who's facing forward instead of forcing "
        "it through the middle.",
        ("switch_play", "driven_pass", "shield"),
    ),
    # defending
    "camped_in": Topic(
        "letting them settle in your half",
        "The opponent keeps the ball in the player's half for long spells and the player sits deep.",
        "Don't let them settle: step up together and win it with the midfielders. When you get it, find midfield or "
        "a winger straight away instead of passing it around at the back.",
        ("team_press", "second_man", "driven_pass"),
    ),
    "defender_pulled_out": Topic(
        "pulling a centre-back out of the line",
        "A centre-back is dragged or sent out of the back line at the ball carrier and leaves a gap behind him.",
        "Hold the line. Jockey to slow the attacker down, and let a midfielder close him.",
        ("jockey", "second_man"),
    ),
    "diving_in": Topic(
        "diving in on tackles",
        "Slide tackles or mashed tackles that miss, and the attacker goes past.",
        "Get close with the jockey first, then time a standing tackle. In your own box a slide is the last resort.",
        ("jockey", "tackle"),
    ),
    "chasing_the_ball": Topic(
        "chasing the ball out of shape",
        "Defenders chase the ball or get switched around frantically, and the shape falls apart.",
        "Pick the defender who can cut out the next pass and keep everyone else in place.",
        ("switch_player", "jockey"),
    ),
    "caught_on_the_break": Topic(
        "getting caught on the counter",
        "The player loses it with too many men forward, and the opponent breaks into space.",
        "Keep two or three back when you attack. If it breaks down, jockey the first man to slow him while the rest "
        "get back, rather than diving in.",
        ("striker_drops", "jockey"),
    ),
    # managing the game
    "switching_off": Topic(
        "switching off when things look easy",
        "Careless passes or gaps while the player is ahead or clearly better.",
        "Keep doing what got you ahead: keep it simple at the back and stay in shape until the whistle.",
        ("short_pass",),
    ),
    "set_piece": Topic(
        "set pieces",
        "A free kick, corner or penalty, for or against, that could have been played better.",
        "Take the short one when they're all in the box, or bring an extra man over the ball to hide who takes it.",
        ("short_pass",),
    ),
    "other": Topic("", "Anything else.", ""),
}


# The same situations when they went well
DONE_WELL = {
    "hesitating": "deciding early in the final third",
    "dribbling_into_traffic": "beating or avoiding crowds of defenders",
    "forcing_shots": "picking the right moment to shoot",
    "missed_runner": "finding the runner in behind",
    "wasted_finish": "finishing",
    "win_it_and_go": "going forward after winning it in midfield",
    "sloppy_passing": "keeping the ball with clean passes",
    "slow_against_press": "playing through a high press",
    "rushing_it": "a patient build-up",
    "stuck_in_own_half": "getting out of your own half",
    "camped_in": "not letting them settle in your half",
    "defender_pulled_out": "keeping the back line in shape",
    "diving_in": "timing tackles",
    "chasing_the_ball": "holding your shape without the ball",
    "caught_on_the_break": "stopping the counter",
    "switching_off": "staying switched on",
    "set_piece": "set pieces",
}


def label(topic: str, good: bool = False) -> str:
    if good and topic in DONE_WELL:
        return DONE_WELL[topic]
    t = TOPICS.get(topic)
    return t.label if t and t.label else topic.replace("_", " ")


# What it's called, and the buttons in FIFA 19's Classic controls.
MOVES: dict[str, tuple[str, str, str]] = {
    "short_pass": ("ground pass", "A", "Cross"),
    "driven_pass": ("driven ground pass", "RB + A", "R1 + Cross"),
    "one_two": ("one-two (pass and go)", "LB + A", "L1 + Cross"),
    "through_ball": ("through ball", "Y", "Triangle"),
    "threaded_through": ("threaded through pass", "RB + Y", "R1 + Triangle"),
    "lobbed_through": ("lobbed through ball", "LB + Y", "L1 + Triangle"),
    "switch_play": ("switch it with a driven lob", "RB + X", "R1 + Square"),
    "cross": ("cross", "X", "Square"),
    "low_cross": ("low cross", "X twice", "Square twice"),
    "send_runner": ("send a teammate on a run", "tap LB", "tap L1"),
    "call_support": ("call a teammate closer", "tap RB", "tap R1"),
    "shield": ("shield the ball", "hold LT", "hold L2"),
    "shot": ("shot", "B", "Circle"),
    "finesse": ("finesse shot", "RB + B", "R1 + Circle"),
    "low_shot": ("low shot", "LB + RB + B", "L1 + R1 + Circle"),
    "chip": ("chip shot", "LB + B", "L1 + Circle"),
    "fake_shot": ("fake shot", "B then A", "Circle then Cross"),
    "jockey": ("jockey", "hold LT", "hold L2"),
    "tackle": ("standing tackle", "B", "Circle"),
    "slide": ("slide tackle", "X", "Square"),
    "second_man": ("second-man press", "hold RB", "hold R1"),
    "contain": ("contain", "hold A", "hold Cross"),
    "switch_player": ("change player", "LB or flick the right stick", "L1 or flick the right stick"),
    "team_press": ("team press", "Down then Right on the D-pad", "Down then Right on the D-pad"),
    "striker_drops": ("striker drops back", "Down then Up on the D-pad", "Down then Up on the D-pad"),
    "into_the_box": ("get in the box", "Up then Up on the D-pad", "Up then Up on the D-pad"),
    "full_backs_up": ("attacking full backs", "Up then Right on the D-pad", "Up then Right on the D-pad"),
    "stay_wide": ("hug the sideline", "Up then Left on the D-pad", "Up then Left on the D-pad"),
    "overload_ball": ("overload the ball side", "Down then Left on the D-pad", "Down then Left on the D-pad"),
    "extra_striker": ("extra striker", "Up then Down on the D-pad", "Up then Down on the D-pad"),
    "game_plan": ("change the game plan", "Left or Right on the D-pad", "Left or Right on the D-pad"),
}


def move_text(move: str, controller: str = "xbox") -> str:
    """Like "threaded through pass, RB + Y". The buttons come from here, never from an AI's memory."""
    m = MOVES.get(move)
    if m is None:
        return ""
    return f"{m[0]}, {m[2] if controller == 'playstation' else m[1]}"


def topic_guide() -> str:
    """The situations, for the analyst to sort plays into. No tips: it should watch, not recite."""
    return "\n".join(f"- {key}: {t.when}" for key, t in TOPICS.items())


def tip_for(topic: str, controller: str = "xbox") -> str:
    """The know-how for one situation."""
    t = TOPICS.get(topic)
    if t is None or not t.tip:
        return ""
    moves = "; ".join(move_text(m, controller) for m in t.moves)
    return t.tip + (f" Moves that help: {moves}." if moves else "")


def controls_text(controller: str = "xbox") -> str:
    """Every move with its buttons, for when the player asks how to do something."""
    return "\n".join(f"- {move_text(m, controller)}" for m in MOVES)
