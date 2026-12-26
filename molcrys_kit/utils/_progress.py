"""One rate-limited INFO stream per outermost monitored operation."""

from contextlib import contextmanager
from contextvars import ContextVar
import logging
from threading import Event, Thread
from time import monotonic

from ..constants.config import PROGRESS_INTERVAL_SECONDS

_logger = logging.getLogger("molcrys_kit.progress")
_current = ContextVar("operation", default=None)


def progress(stage):
    """Name the active stage, including in nested calls."""
    state = _current.get()
    if state is not None:
        state[0] = stage


@contextmanager
def monitored(stage):
    """Report elapsed time even during long calls into numerical libraries."""
    if not _logger.isEnabledFor(logging.INFO):
        yield
        return
    parent = _current.get()
    if parent is not None:
        previous = parent[0]
        try:
            progress(stage)
            yield
        finally:
            progress(previous)
        return

    state = [stage]
    done = Event()
    start = monotonic()

    def report():
        while not done.wait(PROGRESS_INTERVAL_SECONDS):
            _logger.info("%s (%.0f s elapsed)", state[0], monotonic() - start)

    worker = Thread(target=report, daemon=True)
    worker.start()
    token = _current.set(state)
    try:
        yield
    finally:
        done.set()
        worker.join()
        _current.reset(token)
