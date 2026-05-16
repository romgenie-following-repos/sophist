"""Web UI server: FastAPI app + WebSocket event stream."""

from .app import create_app

__all__ = ["create_app"]
