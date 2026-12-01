import asyncio
import contextvars
import inspect
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smartlanggraph import END, START, GraphRecursionError, MemorySaver, SQLiteSaver, StateGraph


class AsyncGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_sync_callback_receives_context_variables(self):
        request_id = contextvars.ContextVar("request_id", default="missing")
        request_id.set("request-123")
        graph = StateGraph().add_node("a", lambda state: {"request_id": request_id.get()})
        app = graph.add_edge(START, "a").add_edge("a", END).compile()
        self.assertEqual((await app.ainvoke({}))["request_id"], "request-123")

    async def test_cancelled_sync_adapter_closes_late_coroutine(self):
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        entered, release = threading.Event(), threading.Event()
        created = []
        async def result():
            return {"done": True}
        def adapter(state):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test timed out")
            coroutine = result()
            created.append(coroutine)
            return coroutine
        app = StateGraph().add_node("a", adapter).add_edge(START, "a").add_edge("a", END).compile()
        task = asyncio.create_task(app.ainvoke({}))
        try:
            for _ in range(200):
                if entered.is_set():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(entered.is_set())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        await asyncio.to_thread(lambda: None)
        try:
            self.assertEqual(len(created), 1)
            self.assertEqual(inspect.getcoroutinestate(created[0]), inspect.CORO_CLOSED)
        finally:
            for coroutine in created:
                coroutine.close()

    async def test_async_interrupt_accepts_one_shot_iterable(self):
        calls = []
        async def protected(state):
            calls.append("executed")
            return {}
        app = (StateGraph().add_node("protected", protected).add_edge(START, "protected")
               .add_edge("protected", END).compile(checkpointer=MemorySaver()))
        await app.ainvoke({}, thread_id="one", interrupt_before=iter(["protected"]))
        self.assertEqual(calls, [])
        self.assertEqual((await app.aget_state("one")).next_node, "protected")
        await app.aresume("one", interrupt_before=iter(["protected"]), skip_interrupt_once=False)
        self.assertEqual(calls, [])
        await app.aresume("one", interrupt_before=("protected",))
        self.assertEqual(calls, ["executed"])

    async def test_async_node_can_use_a_single_worker_executor(self):
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        async def node(state):
            value = await asyncio.to_thread(lambda: state["n"] + 1)
            return {"n": value}
        app = StateGraph().add_node("a", node).add_edge(START, "a").add_edge("a", END).compile()
        self.assertEqual(await asyncio.wait_for(app.ainvoke({"n": 1}), timeout=1), {"n": 2})

    async def test_mixed_nodes_async_router_and_stream(self):
        async def increment(state):
            await asyncio.sleep(0)
            return {"n": state["n"] + 1}

        async def route(state):
            await asyncio.sleep(0)
            return "more" if state["n"] < 2 else "done"

        graph = StateGraph().add_node("increment", increment).add_node("end", lambda s: {"ok": True})
        graph.add_edge(START, "increment")
        graph.add_conditional_edges("increment", route, {"more": "increment", "done": "end"})
        graph.add_edge("end", END)
        app = graph.compile()
        events = [event async for event in app.astream({"n": 0})]
        self.assertEqual([list(event)[0] for event in events], ["increment", "increment", "end"])
        self.assertEqual((await app.ainvoke({"n": 0})), {"n": 2, "ok": True})
        with self.assertRaises(TypeError):
            app.invoke({"n": 0})

    async def test_resume_async_after_pause_with_sqlite(self):
        async def approved(state):
            return {"result": state["approved"]}

        with tempfile.TemporaryDirectory() as folder:
            graph = StateGraph().add_node("approve", approved).add_edge(START, "approve").add_edge("approve", END)
            app = graph.compile(checkpointer=SQLiteSaver(Path(folder) / "state.db"))
            self.assertEqual(await app.ainvoke({"approved": False}, thread_id="a",
                                              interrupt_before=("approve",)), {"approved": False})
            self.assertEqual((await app.aget_state("a")).next_node, "approve")
            result = await app.aresume("a", updates={"approved": True}, interrupt_before=("approve",))
            self.assertTrue(result["result"])
            self.assertEqual((await app.aget_state("a")).next_node, END)
            self.assertEqual([cp.version for cp in await app.aget_state_history("a")], [3, 2, 1])
            self.assertEqual(await app.aprune_state_history("a", keep=1), 2)
            self.assertEqual([cp.version for cp in await app.aget_state_history("a")], [3])
            self.assertTrue(await app.adelete_state("a"))
            self.assertIsNone(await app.aget_state("a"))
            self.assertEqual(await app.aget_state_history("a"), [])

    async def test_sync_node_does_not_block_event_loop(self):
        entered, release = threading.Event(), threading.Event()
        def blocking(state):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("test timed out")
            return {"ok": True}
        app = StateGraph().add_node("a", blocking).add_edge(START, "a").add_edge("a", END).compile()
        task = asyncio.create_task(app.ainvoke({}))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
        finally:
            release.set()
        self.assertTrue((await task)["ok"])

    async def test_reducer_applies_in_async_execution(self):
        async def node(state):
            return {"items": [2]}
        graph = StateGraph(reducers={"items": lambda old, new: old + new})
        app = graph.add_node("a", node).add_edge(START, "a").add_edge("a", END).compile()
        self.assertEqual((await app.ainvoke({"items": [1]}))["items"], [1, 2])

    async def test_async_exception_and_step_limit_keep_checkpoint(self):
        async def node(state):
            if state.get("fail"):
                raise ValueError("broken")
            return {"n": state["n"] + 1}
        graph = StateGraph().add_node("a", node).add_edge(START, "a").add_edge("a", "a")
        app = graph.compile(checkpointer=MemorySaver())
        with self.assertRaises(ValueError):
            await app.ainvoke({"n": 0, "fail": True}, thread_id="x")
        with self.assertRaises(GraphRecursionError):
            await app.aresume("x", updates={"fail": False}, max_steps=2)
        self.assertEqual((await app.aget_state("x")).state["n"], 2)

    async def test_cancellation_cancels_async_node_and_retains_checkpoint(self):
        entered, cancelled = asyncio.Event(), asyncio.Event()
        async def node(state):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
            return {"done": True}
        app = (StateGraph().add_node("a", node).add_edge(START, "a").add_edge("a", END)
               .compile(checkpointer=MemorySaver()))
        task = asyncio.create_task(app.ainvoke({"n": 1}, thread_id="cancel"))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(cancelled.is_set())
        checkpoint = await app.aget_state("cancel")
        self.assertEqual(checkpoint.state, {"n": 1})
        self.assertEqual(checkpoint.next_node, "a")

    async def test_cancelling_sync_node_does_not_commit_its_late_result(self):
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        def node(state):
            entered.set()
            try:
                if not release.wait(3):
                    raise TimeoutError("test timed out")
                return {"done": True}
            finally:
                finished.set()
        app = (StateGraph().add_node("a", node).add_edge(START, "a").add_edge("a", END)
               .compile(checkpointer=MemorySaver()))
        task = asyncio.create_task(app.ainvoke({"n": 1}, thread_id="cancel"))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(finished.wait, 2))
        self.assertEqual((await app.aget_state("cancel")).state, {"n": 1})


if __name__ == "__main__":
    unittest.main()
