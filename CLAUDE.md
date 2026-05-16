Read these files first, in this order:
   1. PRODUCT.md
   2. docs/issues.md  ← what's broken in v0.1 and the ranked fix plan
   3. docs/dev-console.md
   4. The rest of this file
   
# Claude Code instructions for Sophist

Read `PRODUCT.md` first. Source of truth.

## CRITICAL: this is a Windows-only project

Do NOT add macOS support. Do NOT add Linux support. Do NOT add CPU
fallback. Do NOT add platform detection. Do NOT suggest building a Mac
app. Do NOT add cross-platform abstractions.

The codebase assumes:
- Windows 10/11
- NVIDIA GPU with CUDA (RTX 4090 is the reference machine)
- Python 3.11+ via uv
- Ollama installed locally

If a user asks for macOS or Linux support, tell them it's an explicit
non-goal in v1 and point them at PRODUCT.md. Don't start sneaking in
platform-detection code or "just in case" abstractions.

## Project shape

- Python 3.11+, single package at `src/sophist/`
- `uv` for deps; lockfile is `uv.lock`
- `pyproject.toml` is the source of truth
- **No Discord library.** No bot. No selfbot. System audio capture only.
- Audio capture: `pyaudiowpatch` (WASAPI loopback)
- STT: `faster-whisper` on CUDA
- Diarization: `pyannote.audio` on CUDA
- LLM: Ollama over HTTP, default `llama3.1:8b-instruct-q4_K_M`
- Web: FastAPI + uvicorn + WebSocket
- Config: YAML in `config/`. Patterns in `src/sophist/patterns/*.yaml`.

## Conventions

- **Async everywhere.** Capture is sync at the portaudio layer; bridge to
  async via `asyncio.Queue` and `call_soon_threadsafe`.
- **Type hints + mypy strict.** `from __future__ import annotations`.
- **No global state.** Pass dependencies via the `Context` dataclass.
- **structlog** for logging. Pretty in dev, JSON in prod.
- **Errors should be loud, specific, actionable.** First-run users on a
  fresh Windows install need to know exactly what's wrong.
- **Quote, don't paraphrase.** LLM callouts must quote actual transcript text.

## Things NOT to do

- No macOS code. Not even "for future use."
- No Linux code.
- No CPU fallback.
- No Discord library. Not pycord, not discord.py, none of it.
- No cloud LLM as default.
- No database. Stateless v1.
- No multi-language support. English only.
- No platform detection (`platform.system()`, `sys.platform` etc.).
- Don't put user persona text directly in the LLM call. Always wrap it
  through `persona/prompt_builder.py`.
- Don't trust diarization labels too hard — they're "Speaker_A" until the
  user renames them.

## Module map

```
src/sophist/
├── __main__.py
├── cli.py                # sophist start | doctor | list-devices
├── config.py             # pydantic models
├── context.py            # shared Context
├── event_bus.py          # async pub/sub
│
├── capture/
│   ├── base.py           # AudioCapture interface + AudioFrame
│   └── windows.py        # WasapiLoopbackCapture (the only impl)
│
├── transcription/
│   ├── base.py           # Transcriber interface
│   └── faster_whisper.py # FasterWhisperTranscriber (the only impl)
│
├── diarization/
│   ├── base.py
│   ├── pyannote.py       # PyannoteDiarizer (the only impl)
│   └── speaker_registry.py  # Speaker_A → "Bob" across chunks
│
├── analysis/
│   ├── regex_matcher.py  # DONE — don't touch
│   ├── llm_analyzer.py   # DONE
│   ├── pipeline.py       # DONE
│   └── types.py
│
├── persona/
│   ├── prompt_builder.py # core flow DONE; metadata schema may grow
│   ├── presets.py
│   └── store.py
│
├── server/
│   ├── app.py
│   ├── routes_api.py
│   └── routes_ws.py
│
├── output/
│   └── (future)
│
└── patterns/
    ├── core.yaml         # DONE — has 13 working patterns
    └── README.md
```

## Implementation priority

These are the only TODOs. Do them in this order:

1. **`capture/windows.py`** — WasapiLoopbackCapture. Use pyaudiowpatch.
   This is the highest-priority TODO. Without it nothing works.
   See the docstring in that file for detailed implementation notes.

2. **`transcription/faster_whisper.py`** — FasterWhisperTranscriber.
   Should be ~50 lines. Load once, transcribe many times, run the actual
   call in a thread executor since faster-whisper is sync.

3. **`diarization/pyannote.py`** — PyannoteDiarizer. Same pattern.

4. **`diarization/speaker_registry.py`** — NEW FILE. Maps per-chunk
   pyannote labels (SPEAKER_00, SPEAKER_01) to stable cross-session
   labels (Speaker_A, Speaker_B). Then maps those to user-given display
   names (Alice, Bob). For v0.1 use a simple voice-embedding similarity
   approach: store a centroid embedding per Speaker_X, match new chunks
   to the closest centroid above a threshold, otherwise add a new
   Speaker_X.

5. **Wire-up in `cli.py start`** — currently the CLI starts the server
   but doesn't actually run capture → diarize → transcribe → analyze.
   Connect them. The flow:

   ```
   WasapiLoopbackCapture.frames()
     → VAD-based utterance segmenter (use silero-vad)
     → PyannoteDiarizer.diarize(chunk)
     → for each (start, end, speaker_label) segment:
         display_name = speaker_registry.resolve(speaker_label)
         text = FasterWhisperTranscriber.transcribe(audio[start:end])
         utterance = Utterance(speaker_label, display_name, text, ts)
         bus.publish(Topics.TRANSCRIPT_UTTERANCE, ...)
         await pipeline.handle_utterance(utterance)
   ```

6. **Update `routes_api.py`**:
   - `/api/devices` should call `WasapiLoopbackCapture.list_devices()`.
   - `/api/speakers/rename` should call into `speaker_registry`.
   - Add `/api/capture/start` and `/api/capture/stop` endpoints.

7. **Frontend wire-up**:
   - Device picker in the audio-source dropdown.
   - Speaker rename UI in the speaker bar (already has the dom for it).
   - Start/stop button at the bottom of the page.

## Event topics

- `transcript.utterance` — `{id, speaker_label, display_name, text, ts}`
- `analysis.result` — full combined result (preferred for the web UI)
- `analysis.fallacy_hit`, `analysis.counter`, `analysis.talking_point`,
  `analysis.concession` — granular events
- `persona.changed` — `{text, strict_mode}`
- `speaker.renamed` — `{speaker_label, display_name}`
- `capture.state` — `{state, device_name}`
- `error` — `{source, message}`

## Persona prompt template (don't deviate)

System prompt is built in `persona/prompt_builder.py`. It has three modes:

- **Neutral** (empty persona): identify fallacies fairly, no counter or
  talking points or concessions.
- **Adaptive** (persona set, strict off): argue from the viewpoint but
  concede honestly weak points.
- **Strict** (persona set, strict on): defend the viewpoint regardless;
  no concessions.

User persona text NEVER reaches the LLM raw. Always wrap via
`build_system_prompt(text, strict_mode)`.

## Testing

- pytest + pytest-asyncio
- Existing tests: `tests/test_regex_matcher.py`, `tests/test_prompt_builder.py`
- Capture/transcription/diarization are NOT tested in CI — they need real
  hardware and models. Manual checklist in `docs/manual-testing.md`.

## When in doubt

- Optimize for first-run experience on a fresh Windows install with a
  4090. Every error tells the user what to do.
- Patterns + prompts ARE the product. Tune from real conversations.
- This is a Windows app. Act like it.
