"""Logging configuration with credential masking on every handler."""

from __future__ import annotations

import logging
import sys

from .masking import MaskingFilter

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
# Level names ``setup_logging`` accepts (in any case): the names the logging module knows.
LOG_LEVELS: tuple[str, ...] = tuple(sorted(logging.getLevelNamesMapping()))


def setup_logging(level: str = "INFO", log_file: str | None = None, ffmpeg_level: str | None = "WARNING",
                  tag: str | None = None) -> None:
    """Configure root logging. Every handler gets the masking filter.

    ``level`` is a level name of the logging module (``LOG_LEVELS``) in any case; logging raises
    ValueError for an unknown one (the CLI checks the name first and exits 2).

    PyAV forwards FFmpeg's own log lines to Python loggers named ``libav.*`` once
    ``av.logging.set_level`` is called, so they pass through the same handlers and filter.
    ``ffmpeg_level=None`` leaves FFmpeg's logging alone and does not import PyAV (the stdlib-only
    evaluation harness, ``qsentry eval``). ``tag`` (e.g. ``ingest-w0`` in an ingest worker process)
    is put in front of the logger name.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(level.upper())

    fmt = _FORMAT if not tag else _FORMAT.replace("%(name)s", f"[{tag}] %(name)s")
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(logging.Formatter(fmt))
        handler.addFilter(MaskingFilter())
        root.addHandler(handler)

    if ffmpeg_level is None:
        return
    try:
        import av.logging as avlog

        avlog.set_level(getattr(avlog, ffmpeg_level.upper(), avlog.WARNING))
    except Exception:  # pragma: no cover - PyAV missing or API change
        logging.getLogger(__name__).warning("could not route FFmpeg logs through Python logging")
