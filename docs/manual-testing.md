# Manual testing checklists

Audio capture, transcription, diarization, and the live web UI need real
hardware and aren't covered by CI. Run these by hand before tagging a release
or after touching the capture / orchestrator / speaker-registry code.

## Mic + loopback parallel capture

1. `sophist list-devices` — confirm two tables render (loopback + input).
   Your microphone should appear under the Input table.
2. With `mic_device_index: null` in `config.yaml` and the UI mic dropdown
   left on "None — no mic capture": start capture, play audio through your
   speakers. Behaves exactly like the pre-mic build — loopback utterances
   appear with `Speaker_A` / `Speaker_B` etc.
3. Pick a mic in the UI dropdown (or set `mic_device_index` in config). Mute
   your speakers. Speak into the mic. Utterances appear labeled "You" with
   the mic visual accent (left-edge stripe).
4. Speakers + mic together: play a YouTube video AND speak into the mic.
   Both streams produce utterances; turns flush on speaker change.
5. Sidetone / echo test: enable Windows sidetone (Sound Control Panel → mic
   → Listen to this device). Speak. After 1–2 mic chunks have seeded the
   user centroid, the loopback echo of your voice should be attributed to
   `Speaker_USER` ("You"), not a new `Speaker_B`. If it consistently spawns
   a phantom speaker, lower `embedding_threshold` in `config.yaml` to 0.55
   and retry.
6. Unplug the mic mid-session. Loopback keeps running; an `error` event
   surfaces in the dev console with `source: "mic_capture"`.
7. Stop capture, restart. Confirm `Speaker_USER` is reset and re-renamed
   to "You" on the first mic chunk (no leakage from previous session).
8. Legacy config: an old `config.yaml` with only `device_index: 5` set
   (no `loopback_device_index`) still works, with one deprecation warning
   in the logs.
9. Rename "You" via the dev console speakers tab. Confirm the new name
   appears on subsequent mic cards and survives until session end.
