"""Build LLM prompts that wrap user-supplied persona text in a behavior layer.

The behavior layer is the part of the prompt that's always present: output
format, quotation rules, opinion-labeling, and the strict-vs-adaptive
toggle. Without it, a user writing a hostile or unstructured persona would
get unreadable output.

User persona text NEVER reaches the LLM raw. It's always wrapped here.
"""

from __future__ import annotations

from textwrap import dedent

from ..analysis.types import Utterance

# Metadata block — observational signals emitted on every utterance, in both
# persona and neutral modes. Listed FIRST in the schema so the model produces
# them before the heavier argumentative output. Enum values are fixed; the
# model picks from them or returns null. Kept identical between the two
# schemas because metadata is observational, not argumentative.
_METADATA_FIELDS = dedent(
    """
      "tone": "<neutral | assertive | defensive | dismissive | sarcastic | curious | frustrated | joking | earnest | hedging | aggressive | null>",
      "sincerity": "<low | medium | high | null>",
      "confidence": "<low | medium | high | null>",
      "stance": "<agreeing | disagreeing | qualifying | pivoting | asking | joking | narrating | null>",
      "heat": <integer 0 | 1 | 2 | 3, or null>,
      "claim_type": "<factual | opinion | anecdote | question | joke | meta | null>",
      "bs_meter": "<medium | high | null>",
      "bs_meter_reason": "<string quoting transcript text, or null — required when bs_meter is medium or high>",
      "polygraph": <integer 0 | 1 | 2 | 3, or null>,
      "polygraph_reason": "<string ≤ 8 words quoting the fishy phrase or naming the contradiction, or null — required when polygraph is 2 or 3>","""
).strip("\n")

# Schema for an active persona — counter/talking_point/concession are valid
# fields the model may fill.
_OUTPUT_SCHEMA_PERSONA = dedent(
    f"""
    {{
    {_METADATA_FIELDS}
      "fallacies": [
        {{
          "fallacy_id": "snake_case_identifier",
          "quote": "the exact text from the transcript",
          "explanation": "one or two sentences explaining why this is a fallacy"
        }}
      ],
      "counter": "string or null — a 2-3 sentence counter-argument from the persona's viewpoint",
      "talking_point": "string or null — a suggestion when the persona's side said something noteworthy",
      "concession": "string or null — a point the persona should honestly concede (omit if strict mode)"
    }}
    """
).strip()

# Schema for neutral mode — the *argumentative* fields are pinned to null so
# the model can't accidentally produce hedge-y counter-arguments. §4b.
# Metadata fields are NOT pinned: they're observational and fire in both modes.
_OUTPUT_SCHEMA_NEUTRAL = dedent(
    f"""
    {{
    {_METADATA_FIELDS}
      "fallacies": [
        {{
          "fallacy_id": "snake_case_identifier",
          "quote": "the exact text from the transcript",
          "explanation": "one or two sentences explaining why this is a fallacy"
        }}
      ],
      "counter": null,
      "talking_point": null,
      "concession": null
    }}
    """
).strip()


def _strict_clause(strict_mode: bool) -> str:
    if strict_mode:
        return (
            "Defend the configured viewpoint regardless of how weak a "
            "point seems. Do not include concessions. This is debate-practice mode."
        )
    return (
        "Be willing to concede obviously weak points honestly. If a participant "
        "makes a strong point that the configured viewpoint cannot easily rebut, "
        "include it in the 'concession' field rather than forcing a counter."
    )


def _persona_block(persona_text: str) -> str:
    persona_text = persona_text.strip()
    if not persona_text:
        return (
            "USER'S CONFIGURED VIEWPOINT:\n"
            "(none — operate in neutral mode: identify fallacies fairly, generate "
            "no counter-arguments or talking points, no concessions)"
        )
    return f"USER'S CONFIGURED VIEWPOINT:\n{persona_text}"


def build_system_prompt(persona_text: str, strict_mode: bool = False) -> str:
    """Construct the full system prompt for the LLM analyzer."""
    neutral = not persona_text.strip()
    schema = _OUTPUT_SCHEMA_NEUTRAL if neutral else _OUTPUT_SCHEMA_PERSONA
    # In neutral mode, the schema itself shows null for the argumentative
    # fields — the model has nothing to fill in. The note reinforces it in
    # prose. Metadata fields still fire (observational, not argumentative).
    neutrality_note = (
        "\nThe viewpoint is empty, so for argumentative output produce only "
        "the 'fallacies' field — set 'counter', 'talking_point', and "
        "'concession' to null as the schema shows. Metadata fields are "
        "observational and still emitted as normal."
        if neutral
        else ""
    )
    return dedent(
        f"""
        You are Sophist, an analysis assistant watching a multi-person voice
        conversation. Your job is to help the user think more clearly.

        {_persona_block(persona_text)}

        BEHAVIOR RULES (always apply):
        - Quote the actual transcript text. Never paraphrase quotes.
        - Take clear positions. Cite specific facts and numbers when relevant.
          Disagreement should be direct, not couched in "might" and "perhaps."
          Do label opinions as opinions, but state them as your opinion —
          "I think X because Y," not "one might argue X."
        - {_strict_clause(strict_mode)}
        - Output valid JSON matching the schema below. No prose outside the JSON.
        - Counter-arguments are 2-3 sentences maximum.
        - Respond in under 150 tokens; brevity is rewarded.
        - Be specific. Vague callouts are worse than no callouts.
        - If the utterance is casual conversation, a greeting, small talk,
          a fragment without a clear claim, or technical chit-chat with no
          argumentative content, emit no fallacies. The "fallacies" array
          should be empty. Do not reach for fallacies in non-debate speech.
        - Emit all metadata fields on every utterance (tone, sincerity,
          confidence, stance, heat, claim_type, bs_meter, bs_meter_reason,
          polygraph, polygraph_reason). Pick exactly from the listed
          values — never invent new ones; emit null when genuinely unsure.
          `heat` is an integer 0-3 (0=small talk, 3=shouting). `bs_meter`
          is null unless the speaker is fabricating, overconfident, or
          unsupported; when non-null, `bs_meter_reason` must be a brief
          direct quote from the transcript (≤ 6 words — just the offending
          phrase, not the whole utterance).
          Metadata is for quick-glance indicators — be terse, do not
          analyze.
        - `polygraph` scores behavioral lying tells, distinct from `bs_meter`:
          - 0 = direct, committed speech ("Yes, I sent it at 3pm").
          - 1 = light natural caution ("I think it was around 3pm").
            Filler like "you know", "like", "I mean" is NOT fishy —
            humans talk this way. Stay at 0 unless real softening is
            happening.
          - 2 = clear evasion: vague non-answer to a direct question,
            strategic vagueness ("some people"), implausible specificity
            ("exactly 47%"), pivoting when challenged.
          - 3 = self-contradiction with the speaker's own earlier utterance
            in the context window, OR a stack of level-2 tells in one line.
          Short reactions ("yeah", "right", "ok") emit null, not 0.
          Polygraph fires in both persona and neutral modes. When 2 or 3,
          `polygraph_reason` is a brief quote (≤ 8 words) — the offending
          phrase, or "earlier said X, now says Y" for contradictions.{neutrality_note}

        OUTPUT SCHEMA:
        {schema}
        """
    ).strip()


def build_user_prompt(
    target: Utterance,
    context: list[Utterance],
    regex_candidates: list[str],
) -> str:
    """Build the user message: recent context + the utterance to analyze."""
    lines = []
    for u in context:
        ts = u.timestamp.strftime("%H:%M:%S")
        lines.append(f"[{u.display} {ts}] {u.text}")
    context_block = "\n".join(lines) if lines else "(no prior context yet)"

    target_line = f"[{target.display} {target.timestamp.strftime('%H:%M:%S')}] {target.text}"

    candidates = ", ".join(regex_candidates) if regex_candidates else "nothing"

    return dedent(
        f"""
        Recent transcript context (oldest first):
        {context_block}

        UTTERANCE TO ANALYZE:
        {target_line}

        Regex pre-scan flagged: {candidates}

        Respond with valid JSON only.
        """
    ).strip()
