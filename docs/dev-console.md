# Dev console design

A hidden diagnostic surface that lives inline with the chat, opening as a
tabbed panel from the bottom of the page. Goal: answer "why isn't this
working?" without leaving the web UI or grepping logs.

## Activation

- Subtle pill button in the bottom-right corner: `⌥ console` (always
  visible, low-contrast)
- Keyboard shortcut: `` Ctrl+` `` (also `Cmd+\`` for Mac users on the LAN)
- URL fragment: `#console=open` for bookmarking

When opened, the panel slides up from the bottom and takes the bottom 40%
of the viewport. The chat stream remains visible above it. Closing slides
it back down.

## Layout (panel open)

```
┌──────────────────────────── chat stream ─────────────────────────────┐
│                                                                      │
│  ┌─ Speaker_H ──────────────────────────────── 14:43:01 ─┐           │
│  │ Look, the whole point is just...                      │           │
│  └───────────────────────────────────────────────────────┘           │
│                                                                      │
├──────────────────────────────────────────────────────────────────────┤
│ ┌─ Dev Console ──────────────────── [○] live  [⛶] expand  [✕] ──┐    │
│ │ [Pipeline] [Speakers] [LLM] [Logs] [Config]                    │    │
│ ├────────────────────────────────────────────────────────────────┤    │
│ │ (active tab content)                                            │    │
│ │                                                                 │    │
│ └────────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────────┘
```

Five tabs. Each is a focused diagnostic surface.

## Tab 1: Pipeline

Live throughput and latency per stage. Updates at 2Hz.

```
Capture          ●●●●●○○○○○  47%   44.1kHz → 16kHz mono
                                   queue depth: 12/256

VAD              ●●○○○○○○○○  18%   silero v5
                                   utterances/min: 38

Diarize          ●●●●●●●○○○  72%   pyannote 3.1 on cuda:0
                                   avg 1.4s per 5s window

Transcribe       ●●●●○○○○○○  41%   whisper large-v3 on cuda:0
                                   avg 0.7s/utterance · queue: 2

LLM              ●●●●●●●●●○  89%   qwen2.5:14b · 38 tok/s
                                   avg 4.2s/call · queue: 3

─────────────────────────────────────────────────────────────────
Last 60s: 23 utterances · 18 LLM calls · 2 rate-limited · 3 errors
```

Stage health bars are calculated as `(time spent processing) / (wall
time)` over a rolling 30s window. Anything over 85% is a bottleneck.

If a stage is at 0% for >10s while utterances are coming in, color the
bar red — something is stuck.

## Tab 2: Speakers

The speaker registry with cross-chunk identity confidence.

```
Active speakers (last 5 min)

  Speaker_A   "Coder"           confidence  0.91  ████████░░  segments: 47
  Speaker_C   ___________       confidence  0.87  ████████░░  segments: 31
  Speaker_D   ___________       confidence  0.89  ████████░░  segments: 28
  Speaker_H   ___________       confidence  0.85  ████████░░  segments: 22
  Speaker_M   ___________       confidence  0.71  ██████░░░░  segments: 4   ⚠
  Speaker_R   ___________       confidence  0.64  █████░░░░░  segments: 1   ⚠

⚠ Low-confidence labels — possibly fragments of another speaker.
  Click [merge ↗] to merge into best match.
```

Each row:
- Speaker label
- Editable text field for display name (rename inline)
- Cosine similarity score to its own centroid (how stable the embedding is)
- Bar visualization
- Segment count
- Warning icon for low confidence
- Merge action: prompts "merge Speaker_M into Speaker_A?" with the
  most-similar existing speaker

When merge happens, retroactively relabel all past utterances in the
chat stream from that speaker.

## Tab 3: LLM

What's being sent to the LLM and what's coming back. Useful for tuning
the prompt and seeing why responses are weak.

```
Recent LLM calls

  14:43:24.299  utterance_id: abc123…
                speaker: Speaker_H · "Look, the whole point is just..."
                regex candidates: [hyperbole]
                tokens in:  842   out: 187   time: 4.24s
                [view full prompt] [view raw response]

  14:43:21.402  utterance_id: def456…
                speaker: Speaker_A · "So basically you're saying that..."
                SKIPPED · reason: rate_limited
                budget: 20/min reached at 14:43:18

  (older calls collapse; click to expand)
```

Clicking "view full prompt" opens a modal showing:
- The full system prompt (persona + behavior layer)
- The user message (context window + target utterance)
- The raw LLM response (before JSON parsing)
- The parsed result

This is the single most useful screen for debugging weak rebuttals.

## Tab 4: Logs

The structlog stream, live, filterable.

```
[debug ▾]  [filter: ____________]  [pause] [download .jsonl] [clear]

14:43:21.234  INFO   pipeline.utterance   speaker=A text="So basically..."
14:43:21.401  DEBUG  regex.scan           candidates=[]
14:43:21.402  DEBUG  pipeline.skip        reason=no_candidates lines_since=3
14:43:24.122  INFO   pipeline.utterance   speaker=H text="Look, the..."
14:43:24.298  DEBUG  regex.scan           candidates=[hyperbole]
14:43:24.299  INFO   llm.call             ctx=20 tokens_in=842
14:43:28.541  INFO   llm.response         tokens_out=187 time=4.24s
14:43:28.612  WARN   speaker_registry     low_confidence speaker=M score=0.71
```

Implementation: server-side, structlog already produces JSON. Pipe a
copy to an asyncio.Queue with maxsize=2000 (older entries drop). The
dev console subscribes to a `/ws/logs` WebSocket that streams from that
queue.

Filter is a free-text substring match on the rendered line. Filtered
view doesn't drop entries from the underlying buffer.

## Tab 5: Config

Shows the active config (with secrets masked) and recent overrides.
Read-only in v1. Click any value to copy to clipboard.

```
capture:
  device_index: null  (using default: Speakers (2- Razer))
  sample_rate: 16000

transcription:
  model: large-v3
  english_only: true
  compute_type: float16
  vad_silence_seconds: 0.8

diarization:
  backend: pyannote
  hf_token: hf_*****************  (masked)
  max_speakers: 6
  ...
```

## Event bus additions

The dev console needs a few new events from the backend:

- `pipeline.stage_metrics` — published at 2Hz with all stage stats
- `llm.call_started` — `{utterance_id, tokens_in, prompt_hash}`
- `llm.call_finished` — `{utterance_id, tokens_out, time_seconds}`
- `llm.call_skipped` — `{utterance_id, reason}`
- `speaker.confidence_update` — `{speaker_label, score, segment_count}`

The server keeps a ring buffer of the last 200 of each event type so
late-opening clients see history.

## Implementation hints for Claude Code

- The pipeline tab uses CSS-only progress bars (no chart library). Bars
  are 10 character-cells of `●` and `○`.
- All updates over the existing `/ws/events` WebSocket — don't add a
  new connection. Filter client-side by topic.
- Add `/api/logs` REST endpoint that returns the ring buffer as JSON
  for the initial render of the Logs tab. Then subscribe to `/ws/logs`
  (or filtered events) for streaming.
- Keyboard shortcut handling: attach to `window` keydown, ignore if
  user is in a text input. `Ctrl+\`` toggles. `Esc` closes.
- The panel uses CSS `transform: translateY(100%)` for closed and
  `translateY(0)` for open. Animate with `transition: transform 200ms
  ease-out`. No JS animation library.
- Persist the open/closed state in `localStorage` so it survives reloads
  during debugging sessions.

## What this is NOT

- Not a settings UI. Config edits happen in `config.yaml`.
- Not a permanent feature. Power users only, tucked away.
- Not for non-developers. The Logs and LLM tabs are explicitly raw.
- Not an analytics dashboard. We track operational stats, not usage.
