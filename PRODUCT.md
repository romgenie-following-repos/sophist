# Sophist — Product Definition

## What it is

Sophist is a local Windows desktop app that listens to whatever's playing
through your speakers — Discord, Zoom, Google Meet, YouTube, anything — and
transcribes it with speaker separation. It analyzes the conversation from a
viewpoint you configure and streams fallacy callouts, counter-arguments,
and talking-point suggestions into a chat-style web UI you open in your
browser.

Runs entirely on your machine. No bot, no API keys, no cloud.

## Platform: Windows only

Sophist is a Windows + NVIDIA RTX application. It uses:

- **WASAPI loopback** for system audio capture (native to Windows, no
  virtual audio cable needed)
- **faster-whisper on CUDA** for transcription
- **pyannote.audio on CUDA** for speaker diarization
- **Ollama** for local LLM inference

There is no macOS support, no Linux support, no CPU-only mode. The system
requires a recent NVIDIA GPU (8GB+ VRAM minimum, 16GB+ recommended). If you
want to port it later, fine, but **the current product is Windows only and
the codebase should reflect that.**

## Who it's for

- People who get into arguments online and want a sharper thinking partner
  — political debates, philosophical disagreements, work decision-making,
  anything with structure.
- Podcasters, debate clubs, study groups.
- Solo users who want to analyze YouTube videos or recorded debates.

## Core principles

1. **Local-first.** No API keys. STT, diarization, and LLM all on the host.
2. **Works in any conversation, anywhere.** System audio capture, not a
   Discord bot. No "invite me to your server" friction.
3. **Persona-driven analysis.** The user sets a viewpoint via system prompt
   ("argue from a fiscal conservative perspective", "play devil's advocate
   against whoever's winning"). All analysis is filtered through that lens.
4. **Adaptive by default, strict on demand.** Default behavior defends the
   configured position but concedes obviously weak points. Strict-persona
   toggle defends no matter what.
5. **Hybrid analysis.** Regex catches obvious fallacies instantly. Local
   LLM handles subtle ones and generates counter-arguments.
6. **Speaker separation via diarization.** Mixed audio in, "Speaker_A,
   Speaker_B, ..." labels out. User renames them in the UI.

## The capture story

Why no Discord bot:

- Discord bots can't join servers you don't admin.
- Selfbots violate Discord ToS.

So instead, we capture system audio directly. WASAPI loopback lets us hear
whatever the OS is playing — Discord, Zoom, YouTube, anything — without any
virtual audio cable setup. The user just runs Discord and Sophist on the
same machine. Works in any server, any call type, even DMs.

```
                            YOUR PC
┌──────────────────────────────────────────────────────────────────────┐
│                                                                      │
│  Discord (or Zoom, Meet, etc.) ──► your speakers                     │
│                          │                                           │
│                          ▼                                           │
│              WASAPI loopback capture (pyaudiowpatch)                 │
│                          │                                           │
│                          ▼                                           │
│              ┌──────────────────────────┐                            │
│              │ Sophist capture pipeline │                            │
│              │  - VAD chunking          │                            │
│              │  - pyannote diarization  │                            │
│              │  - faster-whisper STT    │                            │
│              └─────────────┬────────────┘                            │
│                            ▼                                         │
│              ┌──────────────────────────┐                            │
│              │  Analysis pipeline       │ ◄── persona                │
│              │  - regex matcher         │                            │
│              │  - Ollama LLM            │                            │
│              └─────────────┬────────────┘                            │
│                            ▼                                         │
│              ┌──────────────────────────┐                            │
│              │  FastAPI + WebSocket     │                            │
│              └─────────────┬────────────┘                            │
│                            ▼                                         │
│              http://localhost:8765 (in your browser)                 │
└──────────────────────────────────────────────────────────────────────┘
```

## The chat-stream UX

Primary interface is a web UI served on `localhost:8765`. Layout:

```
┌────────────────────────────────────────────────────────────────────┐
│ Sophist          [⚙ persona] [🎙 audio: Discord ▾] [● recording]   │
├────────────────────────────────────────────────────────────────────┤
│  Speakers: [Speaker_A → Alice] [Speaker_B → Bob]                   │
├────────────────────────────────────────────────────────────────────┤
│                                                                    │
│  ┌─ Alice ────────────────────────────────────── 14:23:01 ─┐       │
│  │ I just think everyone agrees regulation is the only     │       │
│  │ way to fix this.                                        │       │
│  │ ⚠ appeal to popularity   ⚠ false dichotomy              │       │
│  │ ↪ Counter: "Everyone agrees" assumes the conclusion.    │       │
│  │   And it's not regulation vs nothing — market           │       │
│  │   mechanisms exist.                                     │       │
│  └─────────────────────────────────────────────────────────┘       │
│                                                                    │
│  ┌─ Bob ──────────────────────────────────────── 14:23:18 ─┐       │
│  │ Right, and we tried regulation in 2008 and it failed.   │       │
│  │ 💡 Strengthen by naming specific regulations.            │       │
│  └─────────────────────────────────────────────────────────┘       │
│                                                                    │
└────────────────────────────────────────────────────────────────────┘
```

Each card shows: speaker, timestamp, text, ⚠ fallacy tags, ↪ counter-
arguments, 💡 talking points. Top bar has the persona editor, audio source
picker, strict-mode toggle, steelman button, pause/resume.

## Persona system

**Persona layer (user-editable):** plain text examples:
- "Argue from a fiscal conservative perspective..."
- "Play devil's advocate against whoever's currently winning."
- "I'm pitching investors. Watch for objections and feed me counter-points."

**Behavior layer (built-in, non-user-facing):**
- Always quote actual transcript text.
- Label opinions as opinions.
- Concede weak points (unless strict mode).
- Output structured JSON.

**Strict toggle:** defend the persona no matter what.

## What "done" looks like for v1

1. User clones repo, runs `.\scripts\install.ps1`, pastes a Hugging Face
   token. <10 minutes.
2. User runs `uv run sophist start`. Browser opens automatically.
3. User picks an audio source, types a persona, hits Start.
4. User joins a Discord call (or any other audio source). Within ~5s of
   any utterance, the UI shows it with speaker tag + analysis.
5. User renames speakers as they go.
6. User clicks Stop when done.

## Architecture

```
src/sophist/
├── cli.py              # `sophist start`, `sophist doctor`, `sophist list-devices`
├── config.py
├── context.py          # shared dependency container
├── event_bus.py        # async in-memory pub/sub
│
├── capture/            # WASAPI loopback ONLY
│   ├── base.py
│   └── windows.py      # pyaudiowpatch
│
├── transcription/      # faster-whisper ONLY
│   ├── base.py
│   └── faster_whisper.py
│
├── diarization/        # pyannote.audio ONLY
│   ├── base.py
│   ├── pyannote.py
│   └── speaker_registry.py  # Speaker_A → "Bob" mapping
│
├── analysis/
│   ├── regex_matcher.py
│   ├── llm_analyzer.py # Ollama HTTP client
│   ├── pipeline.py
│   └── types.py
│
├── persona/
│   ├── prompt_builder.py
│   ├── presets.py
│   └── store.py
│
├── server/
│   ├── app.py
│   ├── routes_api.py
│   └── routes_ws.py    # WebSocket event stream
│
└── patterns/
    └── core.yaml
```

## Non-goals

- macOS support. Not in v1, not in v2. If someone wants to port it, fork.
- Linux support. Same.
- CPU-only mode. Same.
- Sub-second realtime. Target is 3–6s end-to-end.
- Long-term transcript storage. Ephemeral by default.
- Multi-language. English only.
- Sophist speaking back into the conversation.
- Discord bot or selfbot integration. Permanently out of scope.
- Cloud LLM APIs as default. Maybe as opt-in later.

## Legal / ethical notes

Recording voice conversations is regulated. Two-party-consent jurisdictions
in the US (CA, FL, IL, MD, MA, MT, NV, NH, PA, WA) and most of the EU
require all participants to consent. Sophist captures silently — there is
no bot to announce itself. **The user is fully responsible for disclosing
the recording to other participants.** The first-run UI shows a consent
reminder before listening can be started.

The persona system can be used to reinforce priors. A "steelman the other
side" button is available next to persona-driven output. We don't moralize
beyond that.
