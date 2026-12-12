"""Logging: console + rotating file in the user config folder."""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config.settings import user_config_dir

_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def log_dir() -> Path:
    return user_config_dir() / "logs"


def setup_logging(level: int = logging.INFO) -> Path:
    """Configure root logging once. Returns the log file path."""
    root = logging.getLogger()
    if getattr(root, "_acs_configured", False):
        return log_dir() / "anime_cutout_studio.log"

    root.setLevel(level)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)

    path = log_dir() / "anime_cutout_studio.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(fh)
    except OSError as exc:  # read-only profile etc. — keep console logging
        root.warning("Файловый лог недоступен (%s): %s", path, exc)

    def _excepthook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logging.getLogger("unhandled").critical("Необработанное исключение", exc_info=(exc_type, exc, tb))

    sys.excepthook = _excepthook
    root._acs_configured = True  # type: ignore[attr-defined]
    return path
