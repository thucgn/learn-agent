import functools
import logging
import time
from contextlib import contextmanager
from collections.abc import Callable

logger = logging.getLogger(__name__)


def timer(func: Callable):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__name__} took {elapsed:.3f} s")
        return result

    return wrapper


@contextmanager
def profiler(opname: str = "profile"):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.info(f"{opname} took: {elapsed:.3f} s")

