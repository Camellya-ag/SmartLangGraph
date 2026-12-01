"""A bounded fan-out/fan-in node for independent state transformations."""

import asyncio
import inspect
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any


class Parallel:
    """Run branches against isolated copies of one state, then merge their updates."""

    def __init__(self, branches: Mapping[str, Callable], *,
                 reducers: Mapping[str, Callable[[Any, Any], Any]] | None = None,
                 max_concurrency: int = 4) -> None:
        if not isinstance(branches, Mapping) or not branches:
            raise ValueError("branches must be a non-empty mapping")
        if any(not isinstance(name, str) or not name or not callable(branch)
               for name, branch in branches.items()):
            raise ValueError("branches must map non-empty names to callables")
        if reducers is not None and not isinstance(reducers, Mapping):
            raise TypeError("reducers must be a mapping")
        if reducers and any(not isinstance(key, str) or not key or not callable(reducer)
                            for key, reducer in reducers.items()):
            raise ValueError("reducers must map non-empty field names to callables")
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self._branches = dict(branches)
        self._reducers = dict(reducers or {})
        self._limit = max_concurrency

    def _merge(self, results: list[Any]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for name, result in zip(self._branches, results):
            if not isinstance(result, Mapping):
                raise TypeError(f"parallel branch {name!r} must return a mapping")
            for key, value in result.items():
                if key not in merged:
                    merged[key] = deepcopy(value)
                elif key not in self._reducers:
                    raise ValueError(f"parallel branches update {key!r} without a reducer")
                else:
                    value = self._reducers[key](deepcopy(merged[key]), deepcopy(value))
                    if inspect.isawaitable(value):
                        if inspect.iscoroutine(value):
                            value.close()
                        raise TypeError("parallel reducers must be synchronous")
                    merged[key] = deepcopy(value)
        return merged

    def __call__(self, state: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        with ThreadPoolExecutor(max_workers=min(self._limit, len(self._branches))) as executor:
            futures = [executor.submit(branch, deepcopy(dict(state))) for branch in self._branches.values()]
            results = []
            first_error = None
            for future in futures:
                try:
                    value = future.result()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
                    results.append(None)
                    continue
                if inspect.isawaitable(value):
                    if inspect.iscoroutine(value):
                        value.close()
                    if first_error is None:
                        first_error = TypeError("async branches require Parallel.ainvoke")
                results.append(value)
            if first_error is not None:
                raise first_error
        return self._merge(results)

    async def ainvoke(self, state: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        semaphore = asyncio.Semaphore(self._limit)
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=min(self._limit, len(self._branches)))

        async def run(branch: Callable) -> Any:
            async with semaphore:
                snapshot = deepcopy(dict(state))
                if inspect.iscoroutinefunction(branch) or inspect.iscoroutinefunction(getattr(branch, "__call__", None)):
                    value = branch(snapshot)
                else:
                    value = await loop.run_in_executor(executor, lambda: branch(snapshot))
                if inspect.isawaitable(value):
                    value = await value
                return value

        try:
            results = await asyncio.gather(*(run(branch) for branch in self._branches.values()),
                                           return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            return self._merge(results)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
