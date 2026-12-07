import logging


def get_logger(name: str) -> logging.Logger:
    """Return a named logger; the runner configures output handlers."""
    return logging.getLogger(name)
