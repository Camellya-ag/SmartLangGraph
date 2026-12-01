"""Cancellation-safe handoff of results returned by synchronous callbacks."""

import asyncio
import contextvars
import inspect
from concurrent.futures import Executor
from threading import Lock
from typing import Any, Callable


def _close_unstarted_coroutine(value: Any) -> None:
    if inspect.iscoroutine(value) and inspect.getcoroutinestate(value) == inspect.CORO_CREATED:
        value.close()


async def call_in_executor(callback: Callable, argument: Any, executor: Executor | None = None) -> Any:
    """Close a coroutine produced after cancellation instead of losing it in a worker."""
    lock = Lock()
    context = contextvars.copy_context()
    missing = object()
    handoff = {"abandoned": False, "value": missing}

    def run() -> Any:
        value = context.run(callback, argument)
        with lock:
            abandoned = handoff["abandoned"]
            if not abandoned:
                handoff["value"] = value
        if abandoned:
            _close_unstarted_coroutine(value)
        return value

    future = asyncio.get_running_loop().run_in_executor(executor, run)
    try:
        result = await future
    except asyncio.CancelledError:
        with lock:
            handoff["abandoned"] = True
            value = handoff.pop("value", missing)
        if value is not missing:
            _close_unstarted_coroutine(value)
        raise
    else:
        with lock:
            handoff.pop("value", None)
        return result
