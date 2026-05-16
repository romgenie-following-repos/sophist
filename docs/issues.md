# Known issues from real-world testing (v0.1)

Sophist is running end-to-end. Capture, diarization, transcription, and
analysis all work. But the real-world output has problems that show up
once you point it at an actual multi-person conversation. This doc is the
diagnosis and the prioritized fix plan. **Fix these in order.**

## Reality check

Tested against a 4-5 person group call on a generic policy topic. ~5
minutes of conversation. Web UI rendered cleanly. But:

- Diarization produced **9+ speaker labels** (A, C, D, H, M, N, O, R, S)
  for what was almost certainly 4-5 people.
- Same speaker mid-sentence got split across labels — e.g. "Look, the
  whole point is just..." (H) immediately followed by "Look, the whole
  point is..." (R) at the same timestamp, almost certainly one person.
- Analysis fired on roughly 1-in-10 utterances. Many obvious fallacy
  candidates passed unanalyzed (e.g. "So the solution is to just let
  everyone do whatever they want" — textbook strawman setup, no
  callout).
- LLM responses arrived 5-15 seconds late, by which point the
  conversation had moved on 2-3 turns.
- The few counter-arguments that rendered were hedged and non-committal:
  *"Speaker_C might be referring to a specific reading of the metrics
  involved, but not necessarily to the broader claim being made."*
  No specifics, no position, no actual push-back. That's not a rebuttal,
  that's a shrug.

## Priority 1: Diarization — too many speakers, fragmenting one person

**Symptoms:** 9 labels for 4-5 real people. Mid-sentence speaker changes
between adjacent same-timestamp utterances. Speaker_R showing up for 3
seconds and never again.

**Three root causes, fix all three:**

### 1a. Minimum segment duration is too short

pyannote-3.1 defaults to allowing arbitrarily short segments. Tiny pauses
between phrases create new "segments" that the registry then assigns new
speaker labels to.

Fix in `src/sophist/diarization/pyannote.py`:
```python
# When instantiating the pipeline, set:
pipeline.instantiate({
    "segmentation": {"min_duration_on": 0.5, "min_duration_off": 0.3},
    # ...
})
```
This drops sub-500ms speech segments and treats sub-300ms gaps as
within-utterance pauses rather than speaker boundaries.

### 1b. Speaker registry isn't doing embedding-based cross-chunk matching

Currently the registry (if it's working at all) is probably matching by
some loose heuristic. It needs to match by **speaker embedding cosine
similarity**.

The fix in `src/sophist/diarization/speaker_registry.py`:
- For each diarized segment, extract a speaker embedding using
  pyannote's embedding model (`pyannote/embedding`, or the embedding
  from the diarization pipeline directly via
  `pipeline.embedding_model`).
- Store a **running centroid** per assigned Speaker_X (exponentially-
  weighted moving average of embeddings).
- On new segments: compute cosine similarity to every existing
  centroid. If max similarity > 0.65, assign that label. If below,
  assign a new Speaker_X label.
- Surface the similarity score in the dev console so users can see
  "Speaker_M is at 0.71, probably a fragment of Speaker_A."

### 1c. Diarization windows are too short

Per-utterance diarization is unstable because pyannote needs context to
distinguish speakers. Switch to **5-10 second sliding windows**, diarize
the window, then split into per-segment transcripts:

```
[5 second audio buffer with VAD'd speech]
  → pyannote.diarize → [(0.0, 1.2, SPEAKER_00), (1.4, 3.8, SPEAKER_01), (4.0, 4.9, SPEAKER_00)]
  → for each segment:
       embedding = embedding_model(audio[start:end])
       speaker_label = registry.resolve(embedding)  # → "Speaker_A"
       text = whisper.transcribe(audio[start:end])
       publish Utterance(speaker_label, text, ts=start)
```

This also makes 1b work better because pyannote's own per-window labels
are stable within the window.

**Acceptance criteria:** in a 5-minute conversation with 4-5 people,
total distinct Speaker_X labels assigned ≤ actual_speakers + 1.

## Priority 2: Coverage — only some utterances get analyzed

**Symptoms:** Most utterances render with no annotations at all. Analysis
fires on roughly 1-in-10.

**Two root causes:**

### 2a. `min_lines_to_trigger: 6` is wrong for this use case

The gating logic in `analysis/pipeline.py` skips the LLM call unless
either (a) the regex matched something, or (b) 6 new lines have
accumulated since the last LLM call. With 13 regex patterns at medium+
confidence, most utterances don't trigger (a), so they wait for (b),
which means utterances 1-5 in any group of 6 get no LLM analysis at all.

Fix: replace line-count gating with a **token-budget rate limiter**:
- Maintain a rolling budget: max N LLM calls per 60 seconds (default
  N=20, configurable).
- Always attempt analysis on every utterance.
- If budget exhausted, skip the utterance and log it in the dev console
  with reason "rate_limited".
- Add a config option `analysis.max_llm_calls_per_minute: 20`.

This guarantees coverage when the conversation is sparse, and degrades
gracefully when it's rapid-fire.

### 2b. Low-confidence regex hits aren't escalating to LLM

The `min_confidence: "medium"` filter is dropping low-confidence regex
hints before the LLM ever sees them. But low-confidence regex hints are
*exactly what the LLM should arbitrate* — they're hints, not assertions.

Fix in `analysis/pipeline.py`: low-confidence regex hits should be
**passed to the LLM as candidates** but never emitted standalone. The
LLM either confirms them (and the hit is emitted at the LLM's confidence)
or drops them. The `min_confidence` config should only affect
**regex-only direct emission**, not LLM input.

**Acceptance criteria:** in a normal conversation, 70%+ of utterances
get analyzed. The dev console shows the others with explicit skip reasons.

## Priority 3: Latency — analysis lags the conversation

**Symptoms:** by the time a rebuttal renders, the conversation has moved
on 2-3 turns. Felt subjectively as "you're already past it."

**Three contributing factors:**

### 3a. LLM response length is too long

`max_tokens: 512` at llama3.1:8b on a 4090 ≈ 30-50 tok/s = 10-15 seconds
end to end.

Fix: drop `max_tokens` to **200** in `config.example.yaml`. Counter-
arguments should be 2-3 sentences anyway (this is already in the prompt).
Most useful responses are under 150 tokens. Update the prompt to
explicitly say "respond in under 150 tokens; brevity is rewarded."

### 3b. Pipeline is serial when it could be parallel

Currently the pipeline does capture → diarize → transcribe → analyze in
sequence per chunk. Transcription and the start of analysis can overlap:
the moment whisper finishes producing the transcript, the LLM call can
fire while the next audio chunk is still being captured and diarized.

Fix in the `cli.py start` wire-up: each utterance, once transcribed,
spawns an analysis task via `asyncio.create_task()` and the pipeline
moves on. Multiple analysis tasks can be in flight simultaneously. The
event bus already handles out-of-order completions because every event
is tagged with utterance_id.

### 3c. Whisper might not actually be on CUDA

If transcription latency is > 1s for a 5-second utterance on a 4090,
something is wrong. Add a startup log line showing the actual device
whisper loaded on, and surface it in the dev console. If it's on CPU,
fail loud at startup rather than silently degrading.

**Acceptance criteria:** median analysis-rendered-after-utterance-ended
latency under 3 seconds. p95 under 6 seconds.

## Priority 4: Rebuttal quality — weak, hedged, non-committal

**Symptoms:** counter-arguments hedge instead of arguing. "Maybe X meant
Y" instead of "X is wrong because Z." The current example output:

> "Speaker_C might be referring to a specific reading of the metrics
> involved, but not necessarily to the broader claim being made."

This isn't a rebuttal. It's a polite restatement.

**Three causes:**

### 4a. The behavior-layer prompt over-trains for hedging

`persona/prompt_builder.py` includes:
> "Label opinions as opinions; don't assert disputed claims as fact."

Llama-3 family models interpret this as "hedge everything." Combined with
"concede obviously weak points," the model defaults to mush.

Fix: rewrite the behavior layer to say:
> "Take clear positions. Cite specific facts and numbers when relevant.
> Disagreement should be direct, not couched in 'might' and 'perhaps.'
> Do label opinions as opinions, but state them as your opinion — 'I
> think X because Y,' not 'one might argue X.'"

### 4b. "Neutral" persona shouldn't be producing counters at all

In the screenshots, the persona is set to "neutral" yet counter-arguments
are being generated. That means the prompt builder's neutral-mode branch
is leaking, OR the LLM is ignoring the "produce only fallacies" clause.

Fix: when persona is empty, the prompt should explicitly null out the
counter/talking_point/concession fields in the schema — not just say
"don't produce them." Force the structure.

Also: surface this state clearly in the UI. The current top bar shows
"Persona: neutral" which is correct, but users seeing weak counters
might think Sophist is just bad. The neutral state should either
(a) hide the counter/talking-point UI entirely, or (b) show a banner:
"You're in neutral mode. Set a persona to get rebuttals."

### 4c. Llama-3.1 8B isn't great at argument

It's serviceable for fallacy *classification* but mediocre at *generating
strong counter-arguments*. Better options on a 4090:

- `qwen2.5:14b-instruct-q4_K_M` — better reasoning, similar speed
- `qwen2.5:7b-instruct-q4_K_M` — surprisingly strong for size, faster
- `gemma2:9b-instruct-q4_K_M` — different failure modes, worth A/B'ing

Update `config.example.yaml` to default to qwen2.5:14b and let users
downsize if they have less VRAM. Add a "model picker" comment block in
the config explaining tradeoffs.

**Acceptance criteria:** counter-arguments take a clear position, cite
specifics where available, and are 2-3 sentences. They should sound like
something you'd actually *say*, not like a wikipedia talk page comment.

## Priority 5: Dev/tech console

**What's wanted:** a hidden inline panel revealing pipeline state, logs,
and metrics. Toggle with a button or keyboard shortcut. Should answer
"why is X not working?" without leaving the UI.

See `docs/dev-console.md` for the full design.

---

## Things NOT to do while fixing these

- Don't reduce model sizes to fix latency without measuring first. A
  4090 should be running large-v3 + 8B-14B LLM in parallel without
  breaking a sweat. If it isn't, something is misconfigured.
- Don't add a "smart" diarization that tries to guess speaker count.
  Just fix the embedding similarity matching and let the count emerge.
- Don't try to make the LLM "more decisive" by raising temperature. The
  current 0.4 is fine. The problem is the prompt, not the temperature.
- Don't expose the dev console as a permanent panel. It's for debugging,
  not a feature. Keep it tucked away.
- Don't fix the rebuttal quality by stacking on more cloud-API calls or
  using a bigger model as the primary fix. Fix the prompt first.
