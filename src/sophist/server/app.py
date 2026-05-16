"""FastAPI app factory and lifecycle."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from ..context import Context
from .routes_api import build_api_router
from .routes_ws import build_ws_router


def create_app(ctx: Context, static_dir: Path) -> FastAPI:
    app = FastAPI(
        title="Sophist",
        description="Local conversation analysis from a configurable viewpoint",
        version="0.1.0",
    )

    app.include_router(build_api_router(ctx), prefix="/api")
    app.include_router(build_ws_router(ctx))

    # Static files at /. index.html is the chat UI.
    if static_dir.exists():
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

    return app
