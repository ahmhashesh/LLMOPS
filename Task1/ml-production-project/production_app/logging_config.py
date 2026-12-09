"""Logging setup for the application."""

import logging

from production_app.config import LOG_LEVEL


def configure_logging(level: int | None = None) -> None:
    """Configure the application logger once using the configured level."""
    logging.basicConfig(
        level=LOG_LEVEL if level is None else level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
