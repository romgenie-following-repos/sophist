# Changelog

## v0.2.0 — real-world hardening pass

Sophist v0.1 ran end-to-end. v0.2 fixes everything that broke once it
was pointed at actual multi-person conversation, and adds the
diagnostic + visual surfaces you need to keep tuning.

### Diarization (docs/issues.md §1)
- **Per-segment voice embeddings.** Replaced pyannote's per-chunk
  per-cluster centroids (which inherit clustering errors) with a
  dedicated `pyannote/wespeaker-voxceleb-resnet34-LM` model run per
  segment. Cuts the Speaker_A → Speaker_26/27/28 fragmentation pattern.
- **Cosine-similarity registry with split thresholds.** Default 0.70 for
  long segments, 0.85 for short ones. EWMA centroid updates (α=0.3).
- **Recency fallback for backchannels.** A short ("yeah", "right")
  utterance that fails the strict threshold inherits the most-recent
  speaker label rather than spawning a new one.
- **Postprocess.** Drop sub-500ms segments, merge consecutive
  same-speaker segments separated by <300ms gaps.

### Analysis throughput (docs/issues.md §2, §3)
- **Token-budget rate limiter.** Rolling-window per-minute LLM call
  budget (default 20/min). Low-confidence regex hints now escalate to
  the LLM rather than being dropped at the regex layer.
- **Hard concurrency cap.** Default 2 in-flight LLM calls. Without
  this, the per-minute budget alone fires faster than Ollama can drain,
  queueing requests past the 60s httpx timeout.
- **Per-speaker cool-down.** Default 15s. Skip LLM analysis on
  same-speaker continuation utterances unless the regex matcher caught
  a high-confidence hit. Long monologues no longer burn budget on every
  fragment; the LLM still sees the prior same-speaker lines via its
  context window.
- **VAD bypass for short chunks.** Chunks between 0.8s and 3.0s now
  skip full diarization (which is unstable on short audio) and get
  attributed to the recent speaker via the registry. Previously these
  were dropped entirely.
- **Parallel pipeline.** Analysis tasks fire via `asyncio.create_task`
  per utterance; transcription and LLM analysis can overlap with the
  next chunk's diarization.
- **Smaller max_tokens.** LLM `max_tokens` dropped from 512 to 200.
  Counter-arguments are 2-3 sentences anyway.
- **Truncated-JSON repair.** If the LLM response is cut off mid-value
  (e.g. budget exhausted during a long `bs_meter_reason`), the parser
  walks back to the last complete top-level field and closes the JSON,
  recovering the complete fields above the truncation.

### Per-utterance metadata layer
- **Seven inferred signals per utterance:** `tone` (eleven-value enum),
  `sincerity`, `confidence`, `stance`, `heat` (0-3), `claim_type`, and
  a `bs_meter` that only fires on apparent fabrication / overconfidence
  with a transcript-quoting `bs_meter_reason` for the hover.
- **Schema-locked.** The LLM picks from fixed enums; unknown values
  normalize to `None` rather than leaking into the UI.

### UI
- **Speaker avatars.** Replaced text speaker labels ("Speaker_A",
  "Speaker_L", etc.) with colored circles + an initial. Color is hashed
  deterministically from the stable label.
- **Metadata indicator row.** Monospace pill row above the transcript
  text: `tone:assertive stance:disagreeing conf:high sinc:high heat:1
  claim:opinion bs:medium ▮▮▯`. Color-tinted by category; ordinal
  fields get magnitude pips after the value.
- **Card mood accent.** Left edge of each card is colored by the
  dominant emotional signal. Red glow for `bs:high` / `heat:3`, warm
  for general tension, purple for sarcasm, blue for curiosity, green
  for agreement.
- **Steelman / Strict / Persona / Audio source** controls in the top bar.

### Dev console
Inline diagnostic panel toggled with `` Ctrl+` ``. Five tabs:
- **Pipeline** — live per-stage wall-clock utilization and latency.
- **Speakers** — registry table with per-speaker similarity scores
  and segment counts.
- **LLM** — recent LLM calls with full prompts, raw responses, parsed
  output, and skip reasons (`overloaded` / `rate_limited` /
  `continuation`).
- **Logs** — live structlog stream, filterable.
- **Config** — read-only active config with secrets masked.

### Bug fixes
- **WebSocket payload float corruption.** `_serialize` was using
  `hasattr(obj, "hex")` to detect UUIDs — but `float.hex()` also
  exists, so every float in the payload (LLM `duration_s`, similarity
  scores, stage latencies) was being stringified, breaking client code
  that called `.toFixed()`. Fixed with an explicit `isinstance(obj, UUID)`
  check.
- **Doctor false positive.** `sophist doctor` was reporting "LLM model
  present" when the family prefix matched (e.g. `qwen2.5:3b` satisfying
  a configured `qwen2.5:14b`). Now requires exact match; lists installed
  models if missing.
- **Heat field stringification.** qwen2.5 occasionally returned `heat`
  as a stringified int (`"1"` instead of `1`). Parser now accepts both.
- **Speaker registry `get_all_speakers` inconsistency.** Iterated
  `_centroids` only, silently dropping speakers created via the
  temporal-continuity fallback. Now unions with `_segment_counts`.

## v0.1.0 — first working build

Initial Windows-only release. Pipeline ran end-to-end:
- WASAPI loopback capture
- pyannote speaker diarization (3.1)
- faster-whisper transcription on CUDA
- Hybrid regex + Ollama analysis with persona system
- FastAPI web UI with WebSocket event stream
