"""Compatibility shim for pyannote.audio 3.x + huggingface_hub 1.x.

pyannote.audio 3.4 passes `use_auth_token=` to huggingface_hub functions,
but huggingface_hub 1.0+ removed that parameter (replaced by `token=`).
This module patches the mismatch so both work together.

Apply by calling `patch()` before importing pyannote.audio.
"""

from __future__ import annotations

import functools

_patched = False


def patch() -> None:
    """Monkey-patch huggingface_hub to accept the deprecated use_auth_token kwarg."""
    global _patched
    if _patched:
        return
    _patched = True

    import huggingface_hub
    import huggingface_hub.file_download
    import huggingface_hub.hf_api

    targets = [
        (huggingface_hub, "hf_hub_download"),
        (huggingface_hub.file_download, "hf_hub_download"),
        (huggingface_hub, "model_info"),
        (huggingface_hub.hf_api, "model_info"),
    ]

    for module, func_name in targets:
        original = getattr(module, func_name, None)
        if original is None:
            continue
        if getattr(original, "_sophist_patched", False):
            continue

        @functools.wraps(original)
        def _wrapper(*args, _orig=original, **kwargs):
            if "use_auth_token" in kwargs:
                token = kwargs.pop("use_auth_token")
                kwargs.setdefault("token", token)
            return _orig(*args, **kwargs)

        _wrapper._sophist_patched = True  # type: ignore[attr-defined]
        setattr(module, func_name, _wrapper)
