"""Practical FIFA 19 know-how from experienced players and guides (the stuff the
game's own menus don't tell you), written as "when this happens, try that".

Both the match analyst and the voice get this as background knowledge. They're
told to use a tip only when the situation actually fits what they've seen.
Sources: FIFA 19 guides from Red Bull Gaming (with pro Ryan Pessoa), Sky Sports,
Twinfinite, RealSport101, Tom's Guide, WhatCulture, balls.ie, FIFAUTeam and EA.
"""

from __future__ import annotations

# {jockey}, {second_man}, {contain}, {tackle}, {slide}, {shield}, {switch},
# {through}, {finesse}, {driven} are filled in with the player's buttons.
PLAYBOOK = [
    # defending
    (
        "a centre-back charges out of the line at the ball carrier near the box",
        "Hold the line instead. Gaps open behind a centre-back who steps out. Jockey ({jockey}) to "
        "shepherd the attacker and let a midfielder or the second-man press ({second_man}) close him down.",
    ),
    (
        "pressing all the time, players pulled out of shape, getting played through",
        "Ease off the constant pressing unless you're chasing the game late. Keep your shape and "
        "pick your moment to step in.",
    ),
    (
        "slide tackles, especially in or near your own box",
        "Treat the slide ({slide}) as a last resort. In wide areas a miss doesn't cost much, "
        "but in the middle or the box it leaves you exposed or gives away fouls.",
    ),
    (
        "mashing tackle or chasing with sprint and getting skinned",
        "Get close with jockey ({jockey}) first, then time a standing tackle ({tackle}). Even "
        "a touch on the ball breaks up their attack.",
    ),
    (
        "relying on contain ({contain}) and being dragged around",
        "Contain commits your defender to following the man. Once you're close, jockeying and "
        "tackling yourself usually works better.",
    ),
    (
        "switching players frantically to whoever is nearest",
        "Don't panic-switch ({switch}). Pick the defender who can cut off the next pass and "
        "keep the others in position. One player out of position can undo the whole back line.",
    ),
    (
        "conceding on counter-attacks after committing players forward",
        "Keep a couple of players back when you attack. Use the D-pad tactics to drop deeper "
        "when you're ahead or tired. Down then Up has the striker drop back.",
    ),
    # building up and passing
    (
        "rushing the build-up, hitting long balls, losing it quickly",
        "Slow it down. Long balls and quick-fire passing are less reliable in FIFA 19. Work it "
        "short, think about each pass, and don't hand them a counter-attack.",
    ),
    (
        "misplaced passes, especially across the body or under pressure",
        "Keep passes simple and play the way your player is facing. Difficult angles are "
        "harder to pull off in FIFA 19.",
    ),
    (
        "under pressure on the ball with no pass on",
        "Shield the ball ({shield}) to hold off the defender until a teammate gets free, "
        "instead of forcing a pass.",
    ),
    (
        "a runner in behind the defence that wasn't used",
        "That's the moment for a threaded through pass ({through}). It's driven into space "
        "between defenders, so it suits a pacy runner.",
    ),
    (
        "stuck in your own half against a press",
        "Use your keeper and centre-backs, switch the play to the free side, and play the "
        "simple pass to whoever is facing forward rather than forcing it through the middle.",
    ),
    (
        "the opponent presses high and well while you're building slowly from the back",
        "Skip the slow build-up. Get it into midfield or out to a winger early with a driven "
        "ground pass ({driven}) and do the work there. Save the patient possession game for teams that "
        "sit off and don't press.",
    ),
    (
        "the opponent sits off and doesn't press",
        "That's when patient possession pays off. Keep the ball, move it side to side, and wait "
        "for the gap.",
    ),
    (
        "the opponent stays camped in your half for long spells",
        "Stop them settling. Win it higher up with your midfielders and step up as a unit (team "
        "press is Down then Right on the D-pad, or set Press After Possession Loss in your "
        "tactics). When you win it, get it forward into midfield or wide quickly instead of "
        "passing it about at the back.",
    ),
    (
        "hesitating on the ball in the final third, slowing the attack down",
        "Decide your next pass before the ball arrives: glance at where your runner and the "
        "free winger are. Pass first time when it's on, and have one or two go-to patterns, like "
        "a one-two with the striker or wide then cut back, so you're not thinking from scratch.",
    ),
    (
        "winning the ball in midfield",
        "This is your best moment to attack, so turn and go forward with the wingers straight "
        "away while their shape is broken, rather than recycling it to the back.",
    ),
    # attacking and finishing
    (
        "shooting from distance or from tight angles, wasting chances",
        "Be patient in the final third and only shoot from clear-cut chances. Work it into "
        "the box or across the face of goal.",
    ),
    (
        "missing chances with timed finishing",
        "Timed finishing (tap shoot again just as the player strikes) is deadly when the timing "
        "is right but sprays it when it's off. If it isn't clicking, use a normal or finesse "
        "shot ({finesse}).",
    ),
    (
        "attacks that ignore the team's strengths",
        "Play to your players. Use the fast ones in behind, the strong one to hold it up, and "
        "the good header in the box when crossing.",
    ),
    (
        "a direct free kick in a dangerous spot",
        "Bring extra players up to the ball to disguise who's taking it. A fake shot or a pass "
        "into the space it creates in the wall can work better than shooting straight at it.",
    ),
    # game management
    (
        "winning against a weaker side and getting careless",
        "Don't switch off just because you're ahead or they look weak. Keep the ball, keep your "
        "shape, and avoid risky passes in your own half. Most late goals come from carelessness.",
    ),
    (
        "chasing the game late on",
        "Now is the time to press harder and push numbers forward: team press is Down then Right "
        "on the D-pad, and get in the box is Up then Up.",
    ),
    (
        "the opponent keeps the ball with lots of short passes",
        "When they're passing it around patiently, stay compact and press as a unit, rather "
        "than one player chasing the ball.",
    ),
]

BUTTONS = {
    "xbox": dict(
        jockey="hold LT", second_man="hold RB", contain="hold A", tackle="B", slide="X",
        shield="hold LT", switch="LB or the right stick", through="RB + Y", finesse="RB + B", driven="RB + A",
    ),
    "playstation": dict(
        jockey="hold L2", second_man="hold R1", contain="hold Cross", tackle="Circle", slide="Square",
        shield="hold L2", switch="L1 or the right stick", through="R1 + Triangle", finesse="R1 + Circle",
        driven="R1 + Cross",
    ),
}


def playbook_text(controller: str = "xbox") -> str:
    buttons = BUTTONS.get(controller, BUTTONS["xbox"])
    lines = []
    for when, advice in PLAYBOOK:
        lines.append(f"- When: {when.format(**buttons)}. Try: {advice.format(**buttons)}")
    return "\n".join(lines)
