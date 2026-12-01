import asyncio
import inspect
import operator
import threading
import unittest

from smartlanggraph import END, START, MemorySaver, Parallel, StateGraph


class ParallelTests(unittest.TestCase):
    def test_branches_run_concurrently_merge_in_declared_order_and_isolate_state(self):
        barrier = threading.Barrier(2, timeout=3)

        def branch(name):
            def run(state):
                state["items"].append(name)
                barrier.wait()
                return {"output": [name]}
            return run

        parallel = Parallel({"first": branch("A"), "second": branch("B")},
                            reducers={"output": operator.add}, max_concurrency=2)
        graph = StateGraph(reducers={"output": operator.add})
        graph.add_node("parallel", parallel).add_edge(START, "parallel").add_edge("parallel", END)
        state = {"items": [], "output": ["initial"]}
        result = graph.compile().invoke(state)
        self.assertEqual(result["output"], ["initial", "A", "B"])
        self.assertEqual(result["items"], [])
        self.assertEqual(state, {"items": [], "output": ["initial"]})

    def test_conflicting_updates_are_rejected(self):
        parallel = Parallel({"first": lambda s: {"x": 1}, "second": lambda s: {"x": 2}})
        with self.assertRaisesRegex(ValueError, "without a reducer"):
            parallel({})

    def test_failure_does_not_commit_partial_state(self):
        calls = []
        def good(state):
            calls.append("good")
            return {"done": True}
        def bad(state):
            if not state["retry"]:
                raise RuntimeError("branch failed")
            return {"other": True}
        graph = StateGraph().add_node("parallel", Parallel({"good": good, "bad": bad}))
        graph.add_edge(START, "parallel").add_edge("parallel", END)
        app = graph.compile(checkpointer=MemorySaver())
        with self.assertRaises(RuntimeError):
            app.invoke({"retry": False}, thread_id="one")
        self.assertEqual(app.get_state("one").state, {"retry": False})
        self.assertEqual(app.get_state("one").next_node, "parallel")
        self.assertEqual(app.resume("one", updates={"retry": True})["done"], True)
        self.assertEqual(calls, ["good", "good"])

    def test_invalid_branch_output_and_async_in_sync(self):
        with self.assertRaises(TypeError):
            Parallel({"bad": lambda s: 1})({})
        async def async_branch(state):
            return {}
        with self.assertRaises(TypeError):
            Parallel({"bad": async_branch})({})


class AsyncParallelTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_branch_closes_late_coroutine(self):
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
        task = asyncio.create_task(Parallel({"a": adapter}).ainvoke({}))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        try:
            for _ in range(200):
                if created and inspect.getcoroutinestate(created[0]) == inspect.CORO_CLOSED:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(len(created), 1)
            self.assertEqual(inspect.getcoroutinestate(created[0]), inspect.CORO_CLOSED)
        finally:
            for coroutine in created:
                coroutine.close()

    async def test_async_branches_overlap_and_graph_uses_reducer(self):
        all_started = asyncio.Event()
        started = []
        async def branch(name):
            started.append(name)
            if len(started) == 2:
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=3)
            return {"values": [name]}
        parallel = Parallel({"a": lambda s: branch("A"), "b": lambda s: branch("B")},
                            reducers={"values": operator.add})
        graph = StateGraph(reducers={"values": operator.add})
        graph.add_node("parallel", parallel.ainvoke).add_edge(START, "parallel").add_edge("parallel", END)
        result = await graph.compile().ainvoke({"values": ["initial"]})
        self.assertEqual(result["values"], ["initial", "A", "B"])

    async def test_async_failure_waits_for_other_branches(self):
        finished = asyncio.Event()
        async def bad(state):
            raise ValueError("broken")
        async def good(state):
            await asyncio.sleep(0)
            finished.set()
            return {"ok": True}
        with self.assertRaisesRegex(ValueError, "broken"):
            await Parallel({"bad": bad, "good": good}).ainvoke({})
        self.assertTrue(finished.is_set())

    async def test_max_concurrency_is_enforced(self):
        running = 0
        peak = 0
        async def branch(state):
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            return {}
        await Parallel({str(i): branch for i in range(5)}, max_concurrency=2).ainvoke({})
        self.assertEqual(peak, 2)


if __name__ == "__main__":
    unittest.main()
