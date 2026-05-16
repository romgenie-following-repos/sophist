# Custom fallacy patterns

The built-in patterns live in `src/sophist/patterns/core.yaml` and ship
with Sophist. To add your own without forking the project, create
`config/patterns.yaml` and reference it in your `config.yaml`:

```yaml
analysis:
  patterns_file: "config/patterns.yaml"
```

Your patterns are merged on top of the built-ins. Any entry with the same
`fallacy_id` as a built-in overrides it; new IDs are added.

## Format

```yaml
my_custom_fallacy:
  name: "Custom fallacy name"
  description: "One-line explanation of the pattern."
  confidence: medium     # low | medium | high
  patterns:
    - "regex with python re syntax"
    - "another regex"
  examples:
    - "an example phrase that should match"
```

## Confidence semantics

- **high**: emit the fallacy callout directly, no LLM verification needed.
  Use for unambiguous stock phrases ("no true Scotsman", "look who's
  talking").
- **medium**: a candidate. The LLM is invoked to confirm before the callout
  is emitted. Default for most patterns.
- **low**: a hint to the LLM only. The pattern alone is never sufficient
  to emit a callout. Use for vague phrases that often signal a fallacy but
  also appear in non-fallacious speech ("studies show", "obviously").

## Pattern tips

- Use `\b` word boundaries to avoid mid-word matches.
- All patterns are case-insensitive (re.IGNORECASE).
- Don't try to match across sentences — patterns run against single
  utterances. For cross-utterance reasoning, leave it to the LLM.
- Prefer multiple specific patterns over one giant alternation.
- Test patterns with `sophist patterns test "your sentence here"` (TODO).

## When to add custom patterns

- You hear a stock phrase in your conversations that's clearly a fallacy
  but isn't being caught.
- You want to detect domain-specific bad reasoning (corporate-speak,
  philosophical jargon, etc.).
- A built-in pattern is too aggressive — override it with `confidence: low`
  or remove patterns.
