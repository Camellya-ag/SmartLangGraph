"""Sequential state graphs with explicit routing and bounded execution."""

import asyncio
import inspect
from html import escape
from copy import deepcopy
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from typing import Any
from ._async_utils import call_in_executor
from .checkpoint import Checkpoint, Checkpointer

START = "__start__"
END = "__end__"
State = dict[str, Any]
Node = Callable[[State], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]
Router = Callable[[State], str | Awaitable[str]]


def _sync_value(value: Any) -> Any:
    if inspect.isawaitable(value):
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError("async nodes and routers require async graph methods; reducers must be synchronous")
    return value


async def _async_call(callback: Callable, state: State) -> Any:
    if inspect.iscoroutinefunction(callback) or inspect.iscoroutinefunction(getattr(callback, "__call__", None)):
        result = callback(state)
    else:
        result = await call_in_executor(callback, state)
    return await result if inspect.isawaitable(result) else result


class GraphRecursionError(RuntimeError):
    """The execution exceeded its node-step limit."""


class StateGraph:
    """Build a graph in which each node returns a partial state update."""

    def __init__(self, *, reducers: Mapping[str, Callable[[Any, Any], Any]] | None = None) -> None:
        if reducers is not None and not isinstance(reducers, Mapping):
            raise TypeError("reducers must be a mapping")
        self._reducers = dict(reducers or {})
        if any(not isinstance(key, str) or not key or not callable(reducer)
               for key, reducer in self._reducers.items()):
            raise ValueError("reducers must map non-empty string keys to callables")
        self._nodes: dict[str, Node] = {}
        self._edges: dict[str, str] = {}
        self._routers: dict[str, tuple[Router, dict[str, str] | None]] = {}

    def add_node(self, name: str, node: Node) -> "StateGraph":
        if not isinstance(name, str) or not name or name in (START, END):
            raise ValueError("node name must be a non-empty, non-reserved string")
        if name in self._nodes or not callable(node):
            raise ValueError("node must be callable and its name must be unique")
        self._nodes[name] = node
        return self

    def add_edge(self, source: str, target: str) -> "StateGraph":
        self._check_source(source)
        if not isinstance(target, str) or not target or target == START:
            raise ValueError("invalid edge target")
        self._edges[source] = target
        return self

    def add_conditional_edges(self, source: str, router: Router,
                              path_map: Mapping[str, str] | None = None) -> "StateGraph":
        self._check_source(source)
        if not callable(router):
            raise TypeError("router must be callable")
        if path_map is not None:
            if not isinstance(path_map, Mapping):
                raise TypeError("path_map must be a mapping")
            if any(not isinstance(key, str) or not isinstance(value, str) for key, value in path_map.items()):
                raise TypeError("routing labels and targets must be strings")
        self._routers[source] = (router, dict(path_map) if path_map is not None else None)
        return self

    def _check_source(self, source: str) -> None:
        if not isinstance(source, str) or not source or source == END:
            raise ValueError("invalid edge source")
        if source in self._edges or source in self._routers:
            raise ValueError(f"source {source!r} already has an outgoing route")

    def compile(self, *, checkpointer: Checkpointer | None = None) -> "CompiledGraph":
        if START not in self._edges:
            raise ValueError("graph requires an edge from START")
        for source, target in self._edges.items():
            if source != START and source not in self._nodes:
                raise ValueError(f"unknown source: {source}")
            if target != END and target not in self._nodes:
                raise ValueError(f"unknown target: {target}")
        for source, (_, paths) in self._routers.items():
            if source not in self._nodes:
                raise ValueError(f"unknown source: {source}")
            if paths is not None:
                for target in paths.values():
                    if target != END and target not in self._nodes:
                        raise ValueError(f"unknown target: {target}")
        for name in self._nodes:
            if name not in self._edges and name not in self._routers:
                raise ValueError(f"node {name!r} has no outgoing route")
        return CompiledGraph(dict(self._nodes), dict(self._edges),
                             {k: (r, None if p is None else dict(p))
                              for k, (r, p) in self._routers.items()}, checkpointer,
                             dict(self._reducers))


class CompiledGraph:
    def __init__(self, nodes: dict[str, Node], edges: dict[str, str],
                 routers: dict[str, tuple[Router, dict[str, str] | None]],
                 checkpointer: Checkpointer | None = None,
                 reducers: dict[str, Callable[[Any, Any], Any]] | None = None) -> None:
        self._nodes, self._edges, self._routers = nodes, edges, routers
        self._checkpointer = checkpointer
        self._reducers = dict(reducers or {})

    def to_mermaid(self) -> str:
        """Describe the static graph without running nodes or evaluating routers."""
        names = [START, *self._nodes, END]
        ids = {name: f"n{i}" for i, name in enumerate(names)}

        def label(value: str) -> str:
            return (escape(value, quote=True).replace("|", "&#124;")
                    .replace("\n", "&#10;").replace("\r", "&#13;"))

        lines = ["flowchart TD"]
        for name in names:
            lines.append(f'    {ids[name]}["{label(name)}"]')
        for source, target in self._edges.items():
            lines.append(f"    {ids[source]} --> {ids[target]}")
        for source, (_, paths) in self._routers.items():
            if paths is None:
                dynamic_id = f"dynamic_{ids[source]}"
                lines.append(f'    {dynamic_id}["动态路由（运行时决定目标）"]')
                lines.append(f"    {ids[source]} -.-> {dynamic_id}")
            else:
                for decision, target in paths.items():
                    lines.append(f'    {ids[source]} -->|"{label(decision)}"| {ids[target]}')
        return "\n".join(lines)

    def _apply_update(self, current: State, update: Mapping[str, Any]) -> State:
        result = deepcopy(current)
        for key, value in update.items():
            if key in self._reducers and key in result:
                merged = self._reducers[key](deepcopy(result[key]), deepcopy(value))
                result[key] = deepcopy(_sync_value(merged))
            else:
                result[key] = deepcopy(value)
        return result

    def get_state(self, thread_id: str) -> Checkpoint | None:
        self._require_checkpoint(thread_id)
        return self._checkpointer.get(thread_id)

    def get_state_history(self, thread_id: str, *, limit: int = 20,
                          before_version: int | None = None) -> list[Checkpoint]:
        self._require_checkpoint(thread_id)
        history = getattr(self._checkpointer, "history", None)
        if not callable(history):
            raise NotImplementedError("this checkpointer does not support history")
        return history(thread_id, limit=limit, before_version=before_version)

    def prune_state_history(self, thread_id: str, *, keep: int) -> int:
        self._require_checkpoint(thread_id)
        prune = getattr(self._checkpointer, "prune_history", None)
        if not callable(prune):
            raise NotImplementedError("this checkpointer does not support history pruning")
        return prune(thread_id, keep=keep)

    def delete_state(self, thread_id: str) -> bool:
        self._require_checkpoint(thread_id)
        delete = getattr(self._checkpointer, "delete_thread", None)
        if not callable(delete):
            raise NotImplementedError("this checkpointer does not support thread deletion")
        return delete(thread_id)

    def _require_checkpoint(self, thread_id: str | None) -> None:
        if self._checkpointer is None:
            raise ValueError("a checkpointer is required")
        if not isinstance(thread_id, str) or not thread_id:
            raise ValueError("thread_id must be a non-empty string")

    def _normalize_interrupt_before(self, interrupt_before: Iterable[str]) -> tuple[str, ...]:
        if isinstance(interrupt_before, str):
            raise ValueError("interrupt_before must contain known node names")
        try:
            names = tuple(interrupt_before)
        except TypeError as exc:
            raise ValueError("interrupt_before must contain known node names") from exc
        if any(not isinstance(name, str) or name not in self._nodes for name in names):
            raise ValueError("interrupt_before must contain known node names")
        return names

    def _validate_execution(self, state: Mapping[str, Any] | None, thread_id: str | None,
                            resume: bool, max_steps: int, interrupt_before: tuple[str, ...]) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if (thread_id is not None or resume or interrupt_before):
            self._require_checkpoint(thread_id)
        if state is not None and not isinstance(state, Mapping):
            raise TypeError("state must be a mapping")
        if state is None and not resume:
            raise TypeError("state must be a mapping")

    def _route_target(self, name: str, decision: Any) -> str:
        if not isinstance(decision, str):
            raise TypeError("router must return a string")
        paths = self._routers[name][1]
        if paths is not None:
            if decision not in paths:
                raise ValueError(f"unknown routing decision: {decision!r}")
            target = paths[decision]
        else:
            target = decision
        if target != END and target not in self._nodes:
            raise ValueError(f"unknown target: {target!r}")
        return target

    def _run(self, state: Mapping[str, Any] | None, *, thread_id: str | None,
             resume: bool, max_steps: int, interrupt_before: Iterable[str],
             skip_interrupt_once: bool = True) -> Iterator[dict[str, State]]:
        interrupt_before = self._normalize_interrupt_before(interrupt_before)
        self._validate_execution(state, thread_id, resume, max_steps, interrupt_before)
        if not isinstance(skip_interrupt_once, bool):
            raise TypeError("skip_interrupt_once must be a bool")
        version = None
        if resume:
            checkpoint = self._checkpointer.get(thread_id)
            if checkpoint is None:
                raise ValueError(f"no checkpoint for {thread_id!r}")
            if checkpoint.next_node != END and checkpoint.next_node not in self._nodes:
                raise ValueError("checkpoint refers to an unknown node")
            current, next_node = deepcopy(checkpoint.state), checkpoint.next_node
            if state is not None:
                current.update(deepcopy(dict(state)))
            # Reserve the version before executing so simultaneous resumptions can conflict.
            checkpoint = self._checkpointer.put(thread_id, current, next_node, checkpoint.version)
            version = checkpoint.version
        else:
            current, next_node = deepcopy(dict(state)), self._edges[START]
            if thread_id is not None:
                checkpoint = self._checkpointer.put(thread_id, current, next_node, None)
                version = checkpoint.version
        steps = 0
        skip_interrupt = resume and skip_interrupt_once
        while next_node != END:
            if next_node in interrupt_before and not skip_interrupt:
                return
            skip_interrupt = False
            if steps >= max_steps:
                raise GraphRecursionError(f"graph exceeded {max_steps} node steps")
            name = next_node
            update = _sync_value(self._nodes[name](deepcopy(current)))
            if not isinstance(update, Mapping):
                raise TypeError(f"node {name!r} must return a mapping")
            current = self._apply_update(current, update)
            steps += 1
            if name in self._routers:
                router, _ = self._routers[name]
                decision = _sync_value(router(deepcopy(current)))
                next_node = self._route_target(name, decision)
            else:
                next_node = self._edges[name]
            if thread_id is not None:
                checkpoint = self._checkpointer.put(thread_id, current, next_node, version)
                version = checkpoint.version
            yield {name: deepcopy(current)}

    def stream(self, state: Mapping[str, Any], *, max_steps: int = 100,
               thread_id: str | None = None, interrupt_before: Iterable[str] = ()) -> Iterator[dict[str, State]]:
        """Yield detached snapshots; save each step before emitting its event."""
        yield from self._run(state, thread_id=thread_id, resume=False, max_steps=max_steps,
                             interrupt_before=interrupt_before)

    def resume_stream(self, thread_id: str, *, updates: Mapping[str, Any] | None = None,
                      max_steps: int = 100, interrupt_before: Iterable[str] = (),
                      skip_interrupt_once: bool = True) -> Iterator[dict[str, State]]:
        yield from self._run(updates, thread_id=thread_id, resume=True, max_steps=max_steps,
                             interrupt_before=interrupt_before, skip_interrupt_once=skip_interrupt_once)

    def invoke(self, state: Mapping[str, Any], *, max_steps: int = 100,
               thread_id: str | None = None, interrupt_before: Iterable[str] = ()) -> State:
        result = deepcopy(dict(state)) if isinstance(state, Mapping) else state
        for event in self.stream(state, max_steps=max_steps, thread_id=thread_id, interrupt_before=interrupt_before):
            result = next(iter(event.values()))
        return result

    def resume(self, thread_id: str, *, updates: Mapping[str, Any] | None = None,
               max_steps: int = 100, interrupt_before: Iterable[str] = (),
               skip_interrupt_once: bool = True) -> State:
        for _ in self.resume_stream(thread_id, updates=updates, max_steps=max_steps,
                                    interrupt_before=interrupt_before, skip_interrupt_once=skip_interrupt_once):
            pass
        return self.get_state(thread_id).state

    async def _astream(self, state: Mapping[str, Any] | None, *, thread_id: str | None,
                       resume: bool, max_steps: int,
                       interrupt_before: Iterable[str], skip_interrupt_once: bool = True) -> AsyncIterator[dict[str, State]]:
        """Execute graph steps without occupying a worker while awaiting async callbacks."""
        interrupt_before = self._normalize_interrupt_before(interrupt_before)
        self._validate_execution(state, thread_id, resume, max_steps, interrupt_before)
        if not isinstance(skip_interrupt_once, bool):
            raise TypeError("skip_interrupt_once must be a bool")
        version = None
        if resume:
            checkpoint = await asyncio.to_thread(self._checkpointer.get, thread_id)
            if checkpoint is None:
                raise ValueError(f"no checkpoint for {thread_id!r}")
            if checkpoint.next_node != END and checkpoint.next_node not in self._nodes:
                raise ValueError("checkpoint refers to an unknown node")
            current, next_node = deepcopy(checkpoint.state), checkpoint.next_node
            if state is not None:
                current.update(deepcopy(dict(state)))
            checkpoint = await asyncio.to_thread(self._checkpointer.put, thread_id, current,
                                                 next_node, checkpoint.version)
            version = checkpoint.version
        else:
            current, next_node = deepcopy(dict(state)), self._edges[START]
            if thread_id is not None:
                checkpoint = await asyncio.to_thread(self._checkpointer.put, thread_id, current, next_node, None)
                version = checkpoint.version
        steps = 0
        skip_interrupt = resume and skip_interrupt_once
        while next_node != END:
            if next_node in interrupt_before and not skip_interrupt:
                return
            skip_interrupt = False
            if steps >= max_steps:
                raise GraphRecursionError(f"graph exceeded {max_steps} node steps")
            name = next_node
            update = await _async_call(self._nodes[name], deepcopy(current))
            if not isinstance(update, Mapping):
                raise TypeError(f"node {name!r} must return a mapping")
            current = await asyncio.to_thread(self._apply_update, current, update)
            steps += 1
            if name in self._routers:
                router, _ = self._routers[name]
                decision = await _async_call(router, deepcopy(current))
                next_node = self._route_target(name, decision)
            else:
                next_node = self._edges[name]
            if thread_id is not None:
                checkpoint = await asyncio.to_thread(self._checkpointer.put, thread_id, current, next_node, version)
                version = checkpoint.version
            yield {name: deepcopy(current)}

    async def astream(self, state: Mapping[str, Any], *, max_steps: int = 100,
                      thread_id: str | None = None,
                      interrupt_before: Iterable[str] = ()) -> AsyncIterator[dict[str, State]]:
        async for event in self._astream(state, thread_id=thread_id, resume=False, max_steps=max_steps,
                                         interrupt_before=interrupt_before):
            yield event

    async def aresume_stream(self, thread_id: str, *, updates: Mapping[str, Any] | None = None,
                             max_steps: int = 100,
                             interrupt_before: Iterable[str] = (),
                             skip_interrupt_once: bool = True) -> AsyncIterator[dict[str, State]]:
        async for event in self._astream(updates, thread_id=thread_id, resume=True, max_steps=max_steps,
                                         interrupt_before=interrupt_before, skip_interrupt_once=skip_interrupt_once):
            yield event

    async def ainvoke(self, state: Mapping[str, Any], *, max_steps: int = 100,
                      thread_id: str | None = None, interrupt_before: Iterable[str] = ()) -> State:
        result = deepcopy(dict(state)) if isinstance(state, Mapping) else state
        async for event in self.astream(state, max_steps=max_steps, thread_id=thread_id,
                                        interrupt_before=interrupt_before):
            result = next(iter(event.values()))
        return result

    async def aget_state(self, thread_id: str) -> Checkpoint | None:
        return await asyncio.to_thread(self.get_state, thread_id)

    async def aget_state_history(self, thread_id: str, *, limit: int = 20,
                                 before_version: int | None = None) -> list[Checkpoint]:
        return await asyncio.to_thread(self.get_state_history, thread_id, limit=limit, before_version=before_version)

    async def aprune_state_history(self, thread_id: str, *, keep: int) -> int:
        return await asyncio.to_thread(self.prune_state_history, thread_id, keep=keep)

    async def adelete_state(self, thread_id: str) -> bool:
        return await asyncio.to_thread(self.delete_state, thread_id)

    async def aresume(self, thread_id: str, *, updates: Mapping[str, Any] | None = None,
                      max_steps: int = 100, interrupt_before: Iterable[str] = (),
                      skip_interrupt_once: bool = True) -> State:
        async for _ in self.aresume_stream(thread_id, updates=updates, max_steps=max_steps,
                                           interrupt_before=interrupt_before, skip_interrupt_once=skip_interrupt_once):
            pass
        checkpoint = await self.aget_state(thread_id)
        return checkpoint.state
