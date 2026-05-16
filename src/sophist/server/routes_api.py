"""REST API routes: persona, speakers, devices, capture control, state."""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..context import Context
from ..event_bus import Topics
from ..persona.presets import PRESETS

logger = structlog.get_logger(__name__)


class PersonaUpdate(BaseModel):
    text: str | None = None
    strict_mode: bool | None = None


class PersonaSave(BaseModel):
    name: str


class SpeakerRename(BaseModel):
    speaker_label: str
    display_name: str


class CaptureStart(BaseModel):
    # Deprecated alias for loopback_device_index. Older frontends sent this
    # as the sole field; the handler promotes it forward.
    device_index: int | None = None
    loopback_device_index: int | None = None
    mic_device_index: int | None = None


class FollowupRequest(BaseModel):
    fallacy_name: str
    quote: str


class AnalyzeRequest(BaseModel):
    utterance_id: str
    speaker_label: str
    display_name: str = ""
    text: str
    timestamp: str = ""  # ISO format; server falls back to "now" if missing


def build_api_router(ctx: Context) -> APIRouter:
    router = APIRouter()

    @router.get("/state")
    async def state() -> dict:
        active = ctx.persona.active
        return {
            "persona": {
                "text": active.text,
                "strict_mode": active.strict_mode,
            },
            "version": "0.1.0",
        }

    @router.get("/persona")
    async def get_persona() -> dict:
        a = ctx.persona.active
        return {
            "text": a.text,
            "strict_mode": a.strict_mode,
            "history": [
                {"name": h.name, "text": h.text, "strict_mode": h.strict_mode}
                for h in ctx.persona.history
            ],
            "presets": [
                {"name": p.name, "description": p.description, "text": p.text}
                for p in PRESETS
            ],
        }

    @router.put("/persona")
    async def update_persona(update: PersonaUpdate) -> dict:
        snap = ctx.persona.update_active(text=update.text, strict_mode=update.strict_mode)
        await ctx.bus.publish(
            Topics.PERSONA_CHANGED,
            {"text": snap.text, "strict_mode": snap.strict_mode},
        )
        return {"text": snap.text, "strict_mode": snap.strict_mode}

    @router.post("/persona/save")
    async def save_persona(save: PersonaSave) -> dict:
        snap = ctx.persona.save(save.name)
        return {"name": snap.name, "saved_at": snap.updated_at.isoformat()}

    @router.post("/persona/load/{name}")
    async def load_persona(name: str) -> dict:
        snap = ctx.persona.load(name)
        if snap is None:
            raise HTTPException(404, f"No saved persona named {name!r}")
        await ctx.bus.publish(
            Topics.PERSONA_CHANGED,
            {"text": snap.text, "strict_mode": snap.strict_mode},
        )
        return {"text": snap.text, "strict_mode": snap.strict_mode}

    @router.post("/speakers/rename")
    async def rename_speaker(req: SpeakerRename) -> dict:
        if ctx.speaker_registry is not None:
            ctx.speaker_registry.rename(req.speaker_label, req.display_name)
        await ctx.bus.publish(
            Topics.SPEAKER_RENAMED,
            {"speaker_label": req.speaker_label, "display_name": req.display_name},
        )
        return {"ok": True}

    @router.get("/speakers")
    async def list_speakers() -> dict:
        """Current speaker registry state for the dev console."""
        if ctx.speaker_registry is None:
            return {"speakers": []}
        return {"speakers": ctx.speaker_registry.snapshot()}

    @router.get("/devices")
    async def list_devices() -> dict:
        devices: list[dict[str, Any]] = []
        if ctx.capture_loopback is not None:
            try:
                for d in await ctx.capture_loopback.list_devices():
                    devices.append({
                        "index": d.index,
                        "name": d.name,
                        "is_loopback": True,
                        "is_default": d.is_default,
                        "sample_rate": d.sample_rate,
                        "channels": d.channels,
                    })
            except RuntimeError as e:
                # Loopback enumeration is the primary path — surface this hard.
                raise HTTPException(500, str(e)) from e
        if ctx.capture_mic is not None:
            try:
                for d in await ctx.capture_mic.list_devices():
                    devices.append({
                        "index": d.index,
                        "name": d.name,
                        "is_loopback": False,
                        "is_default": d.is_default,
                        "sample_rate": d.sample_rate,
                        "channels": d.channels,
                    })
            except RuntimeError as e:
                # Mic is optional — don't fail the whole call. Frontend just
                # won't show any mic options if enumeration breaks.
                logger.warning("api.mic_enum_failed", error=str(e))
        return {"devices": devices}

    @router.post("/capture/start")
    async def start_capture(body: CaptureStart) -> dict:
        if ctx.orchestrator is None:
            raise HTTPException(500, "Pipeline not initialized.")
        loopback_idx = body.loopback_device_index
        if loopback_idx is None and body.device_index is not None:
            loopback_idx = body.device_index
        try:
            await ctx.orchestrator.start(
                loopback_device_index=loopback_idx,
                mic_device_index=body.mic_device_index,
            )
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e
        return {"ok": True}

    @router.post("/capture/stop")
    async def stop_capture() -> dict:
        if ctx.orchestrator is None:
            raise HTTPException(500, "Pipeline not initialized.")
        await ctx.orchestrator.stop()
        return {"ok": True}

    @router.get("/config")
    async def get_config() -> dict:
        """Active config with secrets masked. Read-only for the dev console."""
        return _serialize_config_masked(ctx.config.model_dump())

    @router.get("/logs")
    async def get_logs(limit: int = 500) -> dict:
        """Snapshot of the in-memory log ring buffer for the dev console."""
        if ctx.log_buffer is None:
            return {"entries": []}
        return {"entries": ctx.log_buffer.snapshot(limit=limit)}

    @router.get("/llm/calls")
    async def list_llm_calls(limit: int = 50) -> dict:
        """Recent LLM calls (without full prompts) for the dev console list view."""
        if ctx.llm_log is None:
            return {"calls": []}
        return {"calls": ctx.llm_log.list_recent(limit=limit)}

    @router.get("/llm/calls/{utterance_id}")
    async def get_llm_call(utterance_id: str) -> dict:
        """Full prompts + response for the dev console's modal."""
        if ctx.llm_log is None:
            raise HTTPException(404, "LLM log not initialized")
        entry = ctx.llm_log.get(utterance_id)
        if entry is None:
            raise HTTPException(404, f"No LLM call recorded for {utterance_id!r}")
        return entry

    @router.post("/analyze")
    async def force_analyze(req: AnalyzeRequest) -> dict:
        """User-initiated analysis for a card that didn't get one naturally.

        Bypasses the cool-down + rate limit (it's a deliberate click), but
        still respects the concurrency cap so spammy clicks can't blow past
        Ollama's timeout window. Returns 503 when the LLM is at capacity
        so the frontend can surface a 'try again' tooltip.
        """
        if ctx.pipeline is None:
            raise HTTPException(503, "Analysis pipeline not initialized")
        # Pre-check the concurrency cap so we can return 503 cleanly. There's
        # a small race here (another in-flight call may finish before we
        # actually fire), but worst case the pipeline emits a skip event
        # and the UI clears its shimmer — same as natural overload.
        if ctx.pipeline._inflight_llm >= ctx.pipeline.config.max_concurrent_llm_calls:
            raise HTTPException(503, "LLM is at capacity — retry in a moment")

        # Reconstruct an Utterance. The UUID has to round-trip cleanly so
        # the resulting analysis.result event attaches to the right card.
        from uuid import UUID
        from datetime import datetime
        try:
            uid = UUID(req.utterance_id)
        except ValueError as e:
            raise HTTPException(400, f"Invalid utterance_id: {e}") from e
        try:
            ts = datetime.fromisoformat(req.timestamp) if req.timestamp else datetime.utcnow()
        except ValueError:
            ts = datetime.utcnow()

        from ..analysis.types import Utterance
        utterance = Utterance(
            id=uid,
            speaker_label=req.speaker_label,
            display_name=req.display_name,
            text=req.text,
            timestamp=ts,
        )
        await ctx.pipeline.handle_utterance(utterance, force=True)
        return {"ok": True}

    @router.post("/followup")
    async def followup(req: FollowupRequest) -> dict:
        """Generate a short rebuttal question for a flagged fallacy.

        Used by the 'try angle' button on fallacy tags — turns Sophist from
        a passive observer into something the user can actually wield."""
        if ctx.pipeline is None or ctx.pipeline.llm is None:
            raise HTTPException(503, "LLM not initialized")
        question = await ctx.pipeline.llm.generate_followup(
            fallacy_name=req.fallacy_name,
            quote=req.quote,
            persona=ctx.persona.active,
        )
        if not question:
            raise HTTPException(502, "LLM did not return a question")
        return {"question": question}

    @router.get("/metrics")
    async def get_metrics() -> dict:
        """Current stage metrics snapshot for the dev console Pipeline tab."""
        if ctx.metrics is None:
            return {"stages": {}}
        return {"stages": ctx.metrics.snapshot()}

    return router


# Fields whose values are masked when surfaced to the dev console.
_MASKED_KEYS = frozenset({"hf_token", "auth_token", "api_key", "password"})


def _serialize_config_masked(obj: Any) -> Any:
    """Recursively walk the config dict, masking sensitive values."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _MASKED_KEYS and isinstance(v, str) and v:
                # Show enough prefix to confirm it's the right secret without leaking it.
                out[k] = v[:3] + "*" * max(0, len(v) - 3) if len(v) > 3 else "***"
            else:
                out[k] = _serialize_config_masked(v)
        return out
    if isinstance(obj, list):
        return [_serialize_config_masked(v) for v in obj]
    return obj
