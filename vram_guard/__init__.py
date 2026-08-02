"""Forge Neo VRAM Guard.

A pre-allocation guard for Forge Neo that refuses to launch a diffusion model
forward when the GPU does not have enough free memory to run it safely, then
unloads Forge-managed models once the sampling stack has unwound.

This is *prevention*, not out-of-memory recovery: the guard never waits for a
real CUDA OOM and never catches one.
"""

import logging

EXTENSION_NAME = "Forge Neo VRAM Guard"
LOGGER_NAME = "VRAM Guard"

# Forge Neo revision this extension was verified against. Forge's backend APIs
# are internal and may change; see README.md and vram_guard/compatibility.py.
TESTED_FORGE_NEO_COMMIT = "e847857c5307b99969678f0edfcd1242f769afc3"
TESTED_FORGE_NEO_DATE = "2026-08-02"

MB = 1024 * 1024


def _build_logger() -> logging.Logger:
    """Return the extension logger, wired into Forge's console renderer.

    Forge's root logger defaults to ERROR, so a bare child logger would drop
    every INFO/WARNING message. ``backend.logging.setup_logger`` attaches a
    handler and raises the level to INFO, exactly as Forge's own backend
    loggers do. Outside Forge (tests, tooling) fall back to a plain handler.
    """
    log = logging.getLogger(LOGGER_NAME)

    try:
        from backend.logging import setup_logger
    except Exception:
        if not log.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("[VRAM Guard] %(message)s"))
            log.addHandler(handler)
            log.propagate = False
        if log.level == logging.NOTSET:
            log.setLevel(logging.INFO)
    else:
        setup_logger(log)

    return log


logger = _build_logger()
