![Dark teal speech bubble holding an audio waveform with a golden center bar](assets/intro.svg)

# Sophist

A local Windows desktop app that listens to whatever's playing through
your speakers — Discord, Zoom, YouTube, anything — transcribes it with
speaker separation, and analyzes the conversation from a viewpoint you
configure. Fallacy callouts, counter-arguments, talking points, and
per-utterance metadata (tone, stance, confidence, sincerity, BS-meter)
stream into a chat-style web UI in your browser.

Runs entirely on your machine. No bot, no API keys, no cloud.

> ⚠️ **Read this first:** Recording voice conversations is regulated. In
> two-party-consent jurisdictions (CA, FL, IL, MD, MA, MT, NV, NH, PA, WA
> in the US; most of the EU) every participant must consent. Sophist
> captures audio silently — there is no bot to announce itself. Telling
> the other participants is on you. Tell them.

## Requirements

This is a **Windows + NVIDIA** app. There's no Mac or Linux build.

- Windows 10 or 11
- NVIDIA GPU with CUDA support, 8GB+ VRAM (RTX 4090 is the reference)
- Python 3.11+
- [Ollama](https://ollama.com/download) installed and running
- A [Hugging Face token](https://huggingface.co/settings/tokens) (free) —
  required to download pyannote diarization + embedding models

## What it does

```
Discord call (or Zoom, or YouTube, or anything) plays through your speakers
                          │
                          ▼
                  Sophist captures it via WASAPI loopback
                          │
                          ▼
           ┌─────────────────────────────────────────────┐
           │  who said what  (pyannote + per-segment     │
           │                  voice embedding)           │
           │  what they said (faster-whisper on CUDA)    │
           │  what kind of   (regex + Ollama LLM, with   │
           │  thing it is    persona-driven analysis)    │
           └──────────────────────┬──────────────────────┘
                                  │
                                  ▼
                      http://localhost:8765
                      (chat-stream in your browser)
```

The persona you configure shapes the analysis — "argue from a libertarian
perspective", "play devil's advocate", "I'm pitching investors, help me
counter objections", whatever you want.

## Install

In PowerShell:

```powershell
git clone https://github.com/coder999999999/sophist
cd sophist
.\scripts\install.ps1
```

The installer checks for a GPU, installs uv + Python deps, pulls the LLM
model, and creates a default config. If PowerShell complains about scripts:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

After install:

1. Edit `config\config.yaml` and set `diarization.hf_token`.
2. Accept the pyannote model terms (one click each) at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM

## Run

```powershell
uv run sophist start
```

You'll see:

```
✓ Transcriber loaded (faster-whisper)
✓ Diarizer loaded (pyannote)
✓ Speaker embedder loaded (wespeaker)
✓ VAD loaded (silero, CPU)
✓ Ready. Web UI: http://localhost:8765
```

Browser opens automatically. Pick an audio source, type a persona, hit
Start, have your conversation. Stop when done.

## The web UI

A chat stream, one card per utterance. Each card carries a lot more
than just "who said what":

- **Speaker avatar** — colored circle with the speaker's initial.
  Color is hashed deterministically from the speaker label so the same
  person always gets the same color. Click in the speaker bar to rename
  (avatars switch to the initial of the new name).
- **Metadata indicator row** — `tone:sarcastic stance:disagreeing
  conf:high sinc:low heat:1 claim:opinion bs:medium`. Seven inferred
  signals per utterance: tone (eleven possibilities), stance, claim type,
  speaker confidence, sincerity, emotional heat (0-3), and a BS-meter
  that fires only on apparent fabrication / overconfidence (with the
  reason quoted from the transcript on hover). Each indicator is
  color-tinted by category — agreeing/earnest reads green, disagreeing/
  aggressive reads warm orange, questioning reads blue, sarcasm reads
  purple. Ordinal fields (conf/sinc/heat/bs) get magnitude pips after
  the value (`conf:high ▮▮▮`).
- **Card mood accent** — left edge of each card is colored by the
  dominant emotional signal: red glow for `bs:high` or `heat:3`,
  warm orange for general tension, purple for sarcasm/dismissiveness,
  blue for curiosity/questions, green for agreement/joking. Lets you
  scan a feed for "where's the conflict?" at a glance.
- **⚠ Fallacy tags** — hover for the model's explanation + the offending
  quote.
- **↪ Counter-arguments** — when there's something to push back on,
  per the configured persona.
- **💡 Talking points** — when your "side" said something noteworthy.

Top bar:

- **Persona editor** (⚙) — edit + save mid-conversation.
- **Audio source** (🎙) — change loopback device.
- **Strict toggle** — defend persona no matter what (no concessions).
- **Steelman** — flip and show the strongest case for the other side.
- **Pause/resume.**

### Dev console

Press **`` Ctrl+` ``** to slide up an inline diagnostic panel. Five tabs:

- **Pipeline** — live stage metrics: capture, diarize, transcribe, LLM.
  Shows wall-clock utilization, average latency per stage, and the
  per-minute LLM call count.
- **Speakers** — speaker registry table with each label's cosine
  similarity score to its own centroid (i.e. how stable the voice
  embedding is) and per-speaker segment count. Low-confidence rows
  flag as possible fragments of another speaker.
- **LLM** — recent LLM calls with their full prompts, raw responses,
  parsed results, and skip reasons (`overloaded`, `rate_limited`,
  `continuation`). The single most useful screen for tuning prompts.
- **Logs** — structlog stream, filterable, live.
- **Config** — read-only view of the active config (HF token masked).

## Persona examples

```
Argue from a libertarian perspective. Focus on individual liberty,
unintended consequences, and skepticism of centralized solutions.
```

```
Play devil's advocate against whoever's currently winning. Don't pick a
side; keep everyone honest.
```

```
I'm pitching an investor on a B2B SaaS deal. Watch for skepticism and
feed me strong counter-points. Be concise.
```

```
(blank)
```
→ neutral fallacy callouts, no side; metadata indicators still fire.

## Customizing

- **LLM model:** set `llm.model` in `config.yaml` to any model you've
  pulled with `ollama pull`. Default is `qwen2.5:14b-instruct-q4_K_M`
  (right pick on a 24GB card — strong rebuttal quality). Smaller
  alternatives: `qwen2.5:7b-instruct-q4_K_M`, `qwen2.5:3b-instruct`,
  `llama3.1:8b-instruct-q4_K_M`.
- **Whisper model:** set `transcription.model` (`tiny` / `base` / `small`
  / `medium` / `large-v3` / `distil-large-v3`). Default `large-v3` on a
  4090.
- **Fallacy patterns:** edit `config\patterns.yaml`. YAML regex format.
  See `src\sophist\patterns\README.md` for the schema.
- **Capacity tuning:** the analysis pipeline has three caps that bound
  LLM load — per-minute budget, in-flight concurrency, and a per-speaker
  cool-down so long monologues don't get over-analyzed. All configurable
  in `config.yaml` under `analysis:` with tradeoff comments inline.

## FAQ

**"Can I run this on Mac / Linux?"** No. It's Windows-only. The capture
pipeline uses WASAPI loopback and the diarizer / whisper / LLM all expect
CUDA. Porting is doable but not on the maintainer's roadmap.

**"Why a Hugging Face token? I thought there was no cloud."** The token
is used at first run to download the pyannote diarization + embedding
models from HuggingFace. After download the models live locally on disk
and Sophist never calls out to HuggingFace again. No telemetry, no API
keys to OpenAI/Anthropic/etc., no cloud LLM inference.

**"Can I use this in a Discord server I don't admin?"** Yes — that's the
whole point of the system-audio approach. You just need to be in the
voice channel yourself; Sophist hears whatever Discord plays through
your speakers.

**"It seems slow / queued / cards arrive late."** Open the dev console
(`` Ctrl+` ``) → Pipeline tab. If `LLM` is pinned at 100%, you're
LLM-bound. Options: drop to `qwen2.5:7b` or `qwen2.5:3b` for faster
turnaround, raise `OLLAMA_NUM_PARALLEL` on your Ollama server and bump
`analysis.max_concurrent_llm_calls` to match, or accept the latency and
let the per-speaker cool-down do its thing on monologue-heavy
conversation.

**"How accurate is the diarization?"** It's good but not perfect.
Sophist uses per-segment voice embeddings (via
`pyannote/wespeaker-voxceleb-resnet34-LM`) matched against a
session-local registry, with cosine-similarity thresholds split between
long and short segments and a recency fallback for short backchannels
("yeah", "right"). In a 4-person conversation you'll typically get 4-5
distinct labels rather than the 9+ you'd get from naive per-chunk
clustering. Rename speakers as you go via the speaker bar at the top.

## Status

**v0.2.** Pipeline runs end-to-end with per-segment speaker embeddings,
per-utterance metadata, dev console, and a handful of UI niceties.
Expect rough edges around extreme audio (loud crosstalk, very quiet
voices, music in the background).

## License

MIT — see [LICENSE](LICENSE).
