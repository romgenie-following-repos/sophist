"""Sophist CLI."""

from __future__ import annotations

import asyncio
import sys
import webbrowser
from pathlib import Path

import click
import httpx
import structlog
import uvicorn
from rich.console import Console
from rich.table import Table

from .analysis.llm_analyzer import LLMAnalyzer
from .analysis.pipeline import AnalysisPipeline
from .analysis.regex_matcher import RegexMatcher
from .analysis.synthesizer import ConversationSynthesizer
from .analysis.turn_aggregator import TurnAggregator
from .capture.vad import VadSegmenter
from .capture.windows import WasapiCapture
from .config import load_config
from .context import Context
from .diarization.embedder import SpeakerEmbedder
from .diarization.pyannote import PyannoteDiarizer
from .diarization.speaker_registry import SpeakerRegistry
from .orchestrator import CaptureOrchestrator
from .server import create_app
from .server.llm_log import LLMCallLog
from .server.log_buffer import LogRingBuffer, build_log_processor
from .server.metrics import MetricsCollector
from .transcription.faster_whisper import FasterWhisperTranscriber

console = Console()
logger = structlog.get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_STATIC = REPO_ROOT / "web" / "static"
PATTERNS_BUILTIN = Path(__file__).parent / "patterns" / "core.yaml"


@click.group()
def main() -> None:
    """Sophist — local conversation analysis from a configurable viewpoint."""


def _require_windows() -> None:
    """Bail immediately if we're not on Windows. Sophist is Windows-only."""
    if sys.platform != "win32":
        console.print("[red]✗ Sophist is Windows-only.[/red]")
        console.print(f"  Detected platform: {sys.platform}")
        console.print("  See PRODUCT.md for the explicit non-goal policy.")
        sys.exit(1)


@main.command()
@click.option("--config", "config_path", default="config/config.yaml", show_default=True)
def start(config_path: str) -> None:
    """Start Sophist: load config, spin up the server, begin capture pipeline."""
    _require_windows()
    try:
        cfg = load_config(config_path)
    except FileNotFoundError as e:
        console.print(f"[red]✗[/red] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]✗ Invalid config:[/red] {e}")
        sys.exit(1)

    ctx = Context.create(cfg)

    try:
        asyncio.run(_run(ctx))
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down.[/yellow]")
    except RuntimeError as e:
        console.print(f"[red]✗[/red] {e}")
        sys.exit(1)


async def _run(ctx: Context) -> None:
    import os
    cfg = ctx.config

    # Share the HF token with all huggingface downloads (faster-whisper, pyannote)
    if cfg.diarization.hf_token and cfg.diarization.hf_token != "YOUR_HUGGINGFACE_TOKEN":
        os.environ.setdefault("HF_TOKEN", cfg.diarization.hf_token)

    # Wire the structlog log capture for the dev console (P5 §5c). Adding
    # the processor here means anything logged during model loading is
    # already in the buffer by the time the UI opens.
    ctx.log_buffer = LogRingBuffer(maxlen=2000)
    structlog.configure(
        processors=[
            *structlog.get_config()["processors"][:-1],
            build_log_processor(ctx.log_buffer, ctx.bus.publish),
            structlog.get_config()["processors"][-1],
        ]
    )

    console.print("[bold]Loading models...[/bold]")

    # Build both capture instances + both VADs unconditionally. Whether the
    # mic is actually opened is decided at start() time by mic_device_index;
    # this way the user can pick a mic from the UI without restarting the app
    # even if their config has mic_device_index: null.
    ctx.capture_loopback = WasapiCapture(sample_rate=cfg.capture.sample_rate, kind="loopback")
    ctx.capture_mic = WasapiCapture(sample_rate=cfg.capture.sample_rate, kind="input")

    ctx.transcriber = FasterWhisperTranscriber(cfg.transcription)
    await ctx.transcriber.load()
    console.print("[green]✓[/green] Transcriber loaded (faster-whisper)")

    ctx.diarizer = PyannoteDiarizer(cfg.diarization)
    await ctx.diarizer.load()
    console.print("[green]✓[/green] Diarizer loaded (pyannote)")

    ctx.embedder = SpeakerEmbedder(cfg.diarization)
    await ctx.embedder.load()
    console.print("[green]✓[/green] Speaker embedder loaded (wespeaker)")

    ctx.speaker_registry = SpeakerRegistry(
        threshold=cfg.diarization.embedding_threshold,
        threshold_short=cfg.diarization.embedding_threshold_short,
        short_segment_seconds=cfg.diarization.short_segment_seconds,
        recent_fallback_seconds=cfg.diarization.recent_fallback_seconds,
    )

    # Two VAD instances — one per stream. silero's `model.reset_states()` is
    # called at every silence boundary, so sharing one model between streams
    # would corrupt state. Each is ~17 MB on CPU, loads in well under a second.
    ctx.vad_loopback = VadSegmenter(
        silence_threshold_seconds=cfg.transcription.vad_silence_seconds,
        min_chunk_seconds=cfg.transcription.min_chunk_seconds,
        min_bypass_seconds=cfg.transcription.min_bypass_seconds,
    )
    ctx.vad_loopback.load()
    ctx.vad_mic = VadSegmenter(
        silence_threshold_seconds=cfg.transcription.vad_silence_seconds,
        min_chunk_seconds=cfg.transcription.min_chunk_seconds,
        min_bypass_seconds=cfg.transcription.min_bypass_seconds,
    )
    ctx.vad_mic.load()
    console.print("[green]✓[/green] VAD loaded (silero, CPU, x2)")

    user_patterns = Path(cfg.analysis.patterns_file) if cfg.analysis.patterns_file else None
    matcher = RegexMatcher.from_files(PATTERNS_BUILTIN, user_patterns)

    # Dev console (P5 §5e): track LLM calls server-side so the modal can
    # fetch full prompts. Bus + log are wired into both the analyzer and
    # the pipeline so started/finished/skipped are all captured.
    ctx.llm_log = LLMCallLog(maxlen=200)

    # Dev console (§5f): stage metrics collector. Tabs subscribe to its
    # pipeline.stage_metrics events at 2Hz.
    ctx.metrics = MetricsCollector(ctx.bus)
    # Static stage info — model names, devices, etc.
    ctx.metrics.stage("transcribe").set_info(model=cfg.transcription.model, device="cuda")
    ctx.metrics.stage("diarize").set_info(model="pyannote-3.1", device="cuda")
    ctx.metrics.stage("llm").set_info(model=cfg.llm.model)

    llm = LLMAnalyzer(
        config=cfg.llm,
        client=httpx.AsyncClient(),
        bus=ctx.bus,
        llm_log=ctx.llm_log,
        metrics=ctx.metrics,
    )

    ctx.pipeline = AnalysisPipeline(
        config=cfg.analysis,
        bus=ctx.bus,
        matcher=matcher,
        llm=llm,
        persona=ctx.persona,
        llm_log=ctx.llm_log,
    )

    ctx.turn_aggregator = TurnAggregator(
        config=cfg.analysis,
        pipeline=ctx.pipeline,
        bus=ctx.bus,
    )

    ctx.synthesizer = ConversationSynthesizer(
        config=cfg.analysis,
        bus=ctx.bus,
        llm=llm,
        persona=ctx.persona,
    )

    ctx.orchestrator = CaptureOrchestrator(ctx)

    app = create_app(ctx, static_dir=WEB_STATIC)

    url = f"http://localhost:{cfg.server.port}"
    console.print(f"\n[green]✓[/green] Ready. Web UI: [link]{url}[/link]")
    console.print("  Select an audio device and click Start in the browser.")

    if cfg.server.auto_open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    # Start the 2Hz metrics publisher for the Pipeline tab.
    await ctx.metrics.start()

    server_config = uvicorn.Config(
        app,
        host=cfg.server.host,
        port=cfg.server.port,
        log_level=cfg.logging.level.lower(),
    )
    server = uvicorn.Server(server_config)
    try:
        await server.serve()
    finally:
        # Shut down the metrics publisher cleanly when uvicorn exits.
        if ctx.metrics is not None:
            await ctx.metrics.stop()


@main.command()
@click.option("--config", "config_path", default="config/config.yaml", show_default=True)
def doctor(config_path: str) -> None:
    """Check the install: config valid? ollama reachable? models pulled?"""
    asyncio.run(_doctor(config_path))


async def _doctor(config_path: str) -> None:
    ok = True

    if sys.platform == "win32":
        console.print("[green]✓[/green] platform: Windows")
    else:
        console.print(f"[red]✗[/red] platform: {sys.platform} (Sophist is Windows-only)")
        ok = False

    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1024 / 1024
            console.print(f"[green]✓[/green] CUDA available: {name} ({vram:.0f} MB)")
        else:
            console.print("[red]✗[/red] CUDA not available. Install the CUDA build of torch.")
            ok = False
    except ImportError:
        console.print("[yellow]![/yellow] torch not installed yet. Run install.ps1 first.")
        ok = False

    try:
        cfg = load_config(config_path)
        console.print("[green]✓[/green] config loaded")
    except FileNotFoundError as e:
        console.print(f"[red]✗[/red] {e}")
        return
    except Exception as e:
        console.print(f"[red]✗ Invalid config:[/red] {e}")
        return

    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            r = await client.get(f"{cfg.llm.endpoint}/api/tags")
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            console.print(f"[green]✓[/green] ollama reachable at {cfg.llm.endpoint}")
            # Exact-match only. The old family-prefix fallback would happily
            # accept qwen2.5:3b when the config wanted qwen2.5:14b, then the
            # actual /api/chat call would 404 at runtime — the worst possible
            # false positive for a "doctor" command.
            if cfg.llm.model in models:
                console.print(f"[green]✓[/green] LLM model present: {cfg.llm.model}")
            else:
                console.print(f"[yellow]![/yellow] LLM model not found: {cfg.llm.model}")
                if models:
                    console.print(f"  Installed models: {', '.join(models)}")
                else:
                    console.print("  No models installed.")
                console.print(f"  Run: ollama pull {cfg.llm.model}")
                ok = False
        except Exception:
            console.print(f"[red]✗[/red] ollama not reachable at {cfg.llm.endpoint}. Is it running?")
            ok = False

    if not cfg.diarization.hf_token or cfg.diarization.hf_token == "YOUR_HUGGINGFACE_TOKEN":
        console.print(
            "[yellow]![/yellow] diarization.hf_token not set. "
            "Diarization will fail. Get a token at https://huggingface.co/settings/tokens"
        )
        ok = False
    else:
        console.print("[green]✓[/green] hf_token configured")

    if ok:
        console.print("\n[green]All checks passed. Ready to start.[/green]")
    else:
        console.print("\n[yellow]Fix the issues above before running 'sophist start'.[/yellow]")


@main.command("list-devices")
def list_devices() -> None:
    """List available WASAPI loopback and input (microphone) devices."""
    _require_windows()
    asyncio.run(_list_devices())


async def _list_devices() -> None:
    # Loopback (system audio / what you hear)
    try:
        loopback_cap = WasapiCapture(kind="loopback")
        loopback_devices = await loopback_cap.list_devices()
    except RuntimeError as e:
        console.print(f"[red]✗ Loopback:[/red] {e}")
        loopback_devices = []

    if loopback_devices:
        table = Table(title="WASAPI Loopback Devices (system audio)")
        table.add_column("Index", style="cyan")
        table.add_column("Name")
        table.add_column("Rate", justify="right")
        table.add_column("Ch", justify="right")
        table.add_column("Default", justify="center")
        for d in loopback_devices:
            table.add_row(
                str(d.index),
                d.name,
                str(d.sample_rate),
                str(d.channels),
                "✓" if d.is_default else "",
            )
        console.print(table)

    # Input (microphones)
    try:
        mic_cap = WasapiCapture(kind="input")
        mic_devices = await mic_cap.list_devices()
    except RuntimeError as e:
        console.print(f"[red]✗ Input:[/red] {e}")
        mic_devices = []

    if mic_devices:
        table = Table(title="WASAPI Input Devices (microphone)")
        table.add_column("Index", style="cyan")
        table.add_column("Name")
        table.add_column("Rate", justify="right")
        table.add_column("Ch", justify="right")
        table.add_column("Default", justify="center")
        for d in mic_devices:
            table.add_row(
                str(d.index),
                d.name,
                str(d.sample_rate),
                str(d.channels),
                "✓" if d.is_default else "",
            )
        console.print(table)


if __name__ == "__main__":
    main()
