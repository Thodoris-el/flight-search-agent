"""Application events written as single-line JSON to the terminal."""

import json
import logging
import os
from functools import wraps
from time import perf_counter


logger = logging.getLogger("flight_search")


def configure_logging():
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(os.getenv("FLIGHT_LOG_LEVEL", "INFO").upper())


configure_logging()


def event(name, *, level=logging.INFO, **details):
    if not logger.handlers:
        configure_logging()
    if not logger.isEnabledFor(level):
        return
    logger.log(level, json.dumps({"event": name, **details}, default=str, ensure_ascii=True))


def logged_run(name):
    def decorate(function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            started = perf_counter()
            event(name + ".start")
            try:
                result = await function(*args, **kwargs)
            except Exception as error:
                event(name + ".error", level=logging.ERROR, error_type=type(error).__name__,
                      elapsed_ms=round((perf_counter() - started) * 1000, 2))
                raise
            event(name + ".complete", elapsed_ms=round((perf_counter() - started) * 1000, 2))
            return result
        return wrapped
    return decorate
