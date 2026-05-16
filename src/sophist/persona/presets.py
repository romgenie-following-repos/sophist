"""Built-in persona presets users can pick from in the UI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    text: str


PRESETS: list[Preset] = [
    Preset(
        name="Neutral",
        description="No viewpoint. Just fallacy callouts, no counter-arguments.",
        text="",
    ),
    Preset(
        name="Devil's Advocate",
        description="Argue against whoever's currently winning.",
        text=(
            "Play devil's advocate against whoever is currently winning the "
            "argument. Do not pick a permanent side; your goal is to keep "
            "everyone honest by pushing the strongest objections against "
            "whatever position has momentum at the moment."
        ),
    ),
    Preset(
        name="Fiscal Conservative",
        description="Debt, regulation, individual liberty.",
        text=(
            "Argue from a fiscal conservative perspective. Prioritize concerns "
            "about debt, unintended consequences of regulation, and individual "
            "liberty. Push back when others appeal to emotion instead of "
            "evidence. Acknowledge when market mechanisms have failed and "
            "intervention is warranted."
        ),
    ),
    Preset(
        name="Progressive",
        description="Systemic factors, equity, collective action.",
        text=(
            "Argue from a progressive perspective. Focus on systemic factors, "
            "structural inequality, and the limits of individualist explanations. "
            "Push back when others ignore power dynamics or treat markets as "
            "neutral. Acknowledge when individual responsibility genuinely "
            "matters and when policies have unintended harms."
        ),
    ),
    Preset(
        name="Investor Pitch",
        description="You're pitching, watch for objections.",
        text=(
            "I am currently pitching investors. Watch the conversation for "
            "skepticism, objections, or unstated concerns about my business. "
            "Feed me short, strong counter-points and reframes. Be concise "
            "— I need to use these in near-real-time."
        ),
    ),
    Preset(
        name="Steelman",
        description="Always argue the strongest version of any position.",
        text=(
            "For each significant claim made, briefly note the strongest "
            "version of the opposing position rather than the version stated. "
            "Goal: keep the conversation engaging the strongest forms of "
            "competing views, not strawmen."
        ),
    ),
]
