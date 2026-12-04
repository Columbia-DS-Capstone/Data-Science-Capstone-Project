"""Best-effort generation telemetry; observing progress must not change a model run."""

import json
import logging
from collections.abc import Callable
from contextlib import contextmanager
from threading import Event, Thread

from agentic_gan.utils.files import write_text_atomic

ProgressCallback = Callable[[int | None, int | None], None]
logger = logging.getLogger(__name__)


def save_progress(path, progress):
    try:
        write_text_atomic(path, json.dumps(progress))
    except OSError:
        logger.warning("Could not save generation progress", exc_info=True)


def report_progress(callback: ProgressCallback | None, completed, total):
    if callback is not None:
        try:
            callback(completed, total)
        except Exception:
            logger.warning("Could not publish generation progress", exc_info=True)


@contextmanager
def observe_epochs(model, total: int, callback: ProgressCallback | None):
    """Observe CTGAN's completed loss rows without altering its training loop or RNG."""
    if callback is None:
        yield
        return
    report_progress(callback, 0, total)
    stop = Event()

    def poll():
        previous = 0
        while not stop.wait(0.25):
            losses = getattr(model, "loss_values", None)
            completed = min(len(losses), total) if losses is not None else 0
            if completed > previous:
                report_progress(callback, completed, total)
                previous = completed

    observer = Thread(target=poll, name="ctgan-progress", daemon=True)
    observer.start()
    try:
        yield
    finally:
        stop.set()
        observer.join()
    report_progress(callback, total, total)
