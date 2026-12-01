import tempfile
import unittest
import sqlite3
import threading
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from smartlanggraph import (END, START, CheckpointConflictError, GraphRecursionError,
                            MemorySaver, SQLiteSaver, StateGraph)


def make_graph(saver):
    graph = StateGraph()
    graph.add_node("draft", lambda s: {"draft": s["question"]})
    graph.add_node("publish", lambda s: {"result": s["draft"] if s["approved"] else "rejected"})
    graph.add_edge(START, "draft").add_edge("draft", "publish").add_edge("publish", END)
    return graph.compile(checkpointer=saver)


class CheckpointTests(unittest.TestCase):
    def test_interrupt_accepts_one_shot_iterable(self):
        calls = []
        graph = StateGraph().add_node("protected", lambda s: calls.append("executed") or {})
        graph.add_edge(START, "protected").add_edge("protected", END)
        app = graph.compile(checkpointer=MemorySaver())
        app.invoke({}, thread_id="one", interrupt_before=iter(["protected"]))
        self.assertEqual(calls, [])
        self.assertEqual(app.get_state("one").next_node, "protected")
        self.assertEqual(app.resume("one", interrupt_before=iter(["protected"]),
                                    skip_interrupt_once=False), {})
        self.assertEqual(calls, [])
        self.assertEqual(app.resume("one", interrupt_before=("protected",)), {})
        self.assertEqual(calls, ["executed"])

    def test_invalid_interrupts_are_rejected_before_work(self):
        calls = []
        graph = StateGraph().add_node("a", lambda s: calls.append(1) or {}).add_edge(START, "a").add_edge("a", END)
        app = graph.compile(checkpointer=MemorySaver())
        for invalid in ("a", None, iter(["missing"]), iter([[]])):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                app.invoke({}, thread_id="x", interrupt_before=invalid)
            self.assertIsNone(app.get_state("x"))
        self.assertEqual(calls, [])
        graph.compile().invoke({}, interrupt_before=iter([]))
        self.assertEqual(calls, [1])

    def test_resume_after_failure_can_apply_a_new_interrupt(self):
        calls = []
        def risky(state):
            calls.append("attempt")
            if len(calls) == 1:
                raise RuntimeError("failed")
            return {"done": True}
        graph = StateGraph().add_node("risky", risky).add_edge(START, "risky").add_edge("risky", END)
        app = graph.compile(checkpointer=MemorySaver())
        with self.assertRaises(RuntimeError):
            app.invoke({}, thread_id="one")
        with self.assertRaises(TypeError):
            app.resume("one", interrupt_before=("risky",), skip_interrupt_once=1)
        self.assertEqual(app.get_state("one").version, 1)
        self.assertEqual(app.resume("one", interrupt_before=("risky",), skip_interrupt_once=False), {})
        self.assertEqual(calls, ["attempt"])
        self.assertTrue(app.resume("one", interrupt_before=("risky",))["done"])

    def test_custom_checkpointer_can_omit_history(self):
        class SimpleSaver:
            def __init__(self):
                self.backend = MemorySaver()
            def get(self, thread_id):
                return self.backend.get(thread_id)
            def put(self, thread_id, state, next_node, expected_version):
                return self.backend.put(thread_id, state, next_node, expected_version)
        app = make_graph(SimpleSaver())
        app.invoke({"question": "hello", "approved": False}, thread_id="one")
        with self.assertRaises(NotImplementedError):
            app.get_state_history("one")
        with self.assertRaises(NotImplementedError):
            app.prune_state_history("one", keep=1)
        with self.assertRaises(NotImplementedError):
            app.delete_state("one")

    def test_delete_and_reuse_rejects_stale_writers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sessions.db"
            for saver in (MemorySaver(), SQLiteSaver(path)):
                app = make_graph(saver)
                app.invoke({"question": "private", "approved": False}, thread_id="one",
                           interrupt_before=("publish",))
                app.invoke({"question": "other", "approved": False}, thread_id="two",
                           interrupt_before=("publish",))
                old_version = app.get_state("one").version
                self.assertTrue(app.delete_state("one"))
                self.assertFalse(app.delete_state("one"))
                self.assertIsNone(app.get_state("one"))
                self.assertEqual(app.get_state_history("one"), [])
                self.assertEqual(app.get_state("two").state["question"], "other")
                with self.assertRaises(ValueError):
                    app.resume("one")
                if isinstance(saver, SQLiteSaver):
                    saver = SQLiteSaver(path)
                    app = make_graph(saver)
                app.invoke({"question": "new", "approved": True}, thread_id="one",
                           interrupt_before=("publish",))
                self.assertGreater(app.get_state("one").version, old_version)
                with self.assertRaises(CheckpointConflictError):
                    saver.put("one", {"question": "stale"}, END, old_version)
                self.assertEqual(app.resume("one")["result"], "new")

    def test_running_node_cannot_commit_into_recreated_thread(self):
        with tempfile.TemporaryDirectory() as folder:
            for saver in (MemorySaver(), SQLiteSaver(Path(folder) / "race.db")):
                entered, release = threading.Event(), threading.Event()
                def slow(state):
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("test timed out")
                    return {"result": "old"}
                graph = StateGraph().add_node("slow", slow).add_edge(START, "slow").add_edge("slow", END)
                app = graph.compile(checkpointer=saver)
                with ThreadPoolExecutor(max_workers=1) as executor:
                    old_run = executor.submit(app.invoke, {"value": "old"}, thread_id="one")
                    try:
                        self.assertTrue(entered.wait(3))
                        self.assertTrue(app.delete_state("one"))
                        app.invoke({"value": "new"}, thread_id="one", interrupt_before=("slow",))
                    finally:
                        release.set()
                    with self.assertRaises(CheckpointConflictError):
                        old_run.result(timeout=5)
                self.assertEqual(app.get_state("one").state, {"value": "new"})

    def test_pruning_keeps_current_state_and_other_threads(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.db"
            for saver in (MemorySaver(), SQLiteSaver(path)):
                app = make_graph(saver)
                app.invoke({"question": "hello", "approved": False}, thread_id="one",
                           interrupt_before=("publish",))
                app.invoke({"question": "other", "approved": False}, thread_id="two",
                           interrupt_before=("publish",))
                with self.assertRaises(ValueError):
                    app.prune_state_history("one", keep=0)
                with self.assertRaises(ValueError):
                    app.prune_state_history("one", keep=True)
                self.assertEqual(app.prune_state_history("missing", keep=1), 0)
                self.assertEqual(app.prune_state_history("one", keep=1), 1)
                self.assertEqual(app.prune_state_history("one", keep=1), 0)
                self.assertEqual([cp.version for cp in app.get_state_history("one")], [2])
                self.assertEqual(len(app.get_state_history("two")), 2)
                if isinstance(saver, SQLiteSaver):
                    app = make_graph(SQLiteSaver(path))
                    self.assertEqual([cp.version for cp in app.get_state_history("one")], [2])
                self.assertEqual(app.resume("one", updates={"approved": True})["result"], "hello")

    def test_pruning_during_writes_keeps_latest_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            for saver in (MemorySaver(), SQLiteSaver(Path(folder) / "concurrent.db")):
                saver.put("one", {"n": 0}, "node", None)
                barrier = threading.Barrier(2, timeout=3)
                def write():
                    barrier.wait()
                    for n in range(1, 21):
                        saver.put("one", {"n": n}, "node", n)
                def prune():
                    barrier.wait()
                    for _ in range(20):
                        saver.prune_history("one", keep=2)
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [executor.submit(write), executor.submit(prune)]
                    for future in futures:
                        future.result(timeout=10)
                self.assertEqual(saver.get("one").state, {"n": 20})
                self.assertEqual(saver.history("one")[0].version, 21)

    def test_history_is_paged_and_isolated_for_both_stores(self):
        with tempfile.TemporaryDirectory() as folder:
            for saver in (MemorySaver(), SQLiteSaver(Path(folder) / "history.db")):
                app = make_graph(saver)
                app.invoke({"question": "hello", "approved": False}, thread_id="one",
                           interrupt_before=("publish",))
                app.resume("one", updates={"approved": True}, interrupt_before=("publish",))
                app.invoke({"question": "separate", "approved": False}, thread_id="two",
                           interrupt_before=("publish",))
                page = app.get_state_history("one", limit=2)
                self.assertEqual([cp.version for cp in page], [4, 3])
                self.assertEqual([cp.version for cp in app.get_state_history("one", before_version=3)], [2, 1])
                self.assertEqual(len(app.get_state_history("two")), 2)
                self.assertEqual(app.get_state_history("absent"), [])
                page[0].state["question"] = "changed"
                self.assertEqual(app.get_state("one").state["question"], "hello")
                with self.assertRaises(ValueError):
                    app.get_state_history("one", limit=0)
                with self.assertRaises(ValueError):
                    app.get_state_history("one", before_version=True)
                with self.assertRaises(CheckpointConflictError):
                    saver.put("one", {}, END, 1)
                self.assertEqual([cp.version for cp in app.get_state_history("one")], [4, 3, 2, 1])

    def test_sqlite_migrates_latest_legacy_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.db"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY, state TEXT NOT NULL, "
                           "next_node TEXT NOT NULL, version INTEGER NOT NULL)")
                db.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?)", ("old", '{"n": 2}', "a", 3))
            saver = SQLiteSaver(path)
            self.assertEqual([(cp.version, cp.state) for cp in saver.history("old")], [(3, {"n": 2})])
            saver.put("old", {"n": 3}, END, 3)
            self.assertEqual([cp.version for cp in SQLiteSaver(path).history("old")], [4, 3])
            self.assertTrue(saver.delete_thread("old"))
            self.assertEqual(SQLiteSaver(path).put("old", {"n": 4}, END, None).version, 5)

    def test_sqlite_history_and_current_are_atomic(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "atomic.db"
            saver = SQLiteSaver(path)
            saver.put("one", {"n": 1}, "a", None)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("INSERT INTO checkpoint_history VALUES (?, ?, ?, ?)", ("one", '{}', END, 2))
            with self.assertRaises(sqlite3.IntegrityError):
                saver.put("one", {"n": 2}, END, 1)
            self.assertEqual(saver.get("one").state, {"n": 1})
            self.assertEqual(saver.get("one").version, 1)

    def test_sqlite_failed_deletion_rolls_back_history(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "delete.db"
            saver = SQLiteSaver(path)
            saver.put("one", {"n": 1}, "a", None)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TRIGGER block_delete BEFORE DELETE ON checkpoints "
                           "BEGIN SELECT RAISE(ABORT, 'blocked'); END")
            with self.assertRaises(sqlite3.IntegrityError):
                saver.delete_thread("one")
            self.assertEqual(saver.get("one").state, {"n": 1})
            self.assertEqual([(cp.version, cp.state) for cp in saver.history("one")], [(1, {"n": 1})])

    def test_pause_update_resume_after_reopening_database(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.sqlite"
            app = make_graph(SQLiteSaver(path))
            result = app.invoke({"question": "hello", "approved": False}, thread_id="one",
                                interrupt_before=("publish",))
            self.assertEqual(result["draft"], "hello")
            checkpoint = app.get_state("one")
            self.assertEqual(checkpoint.next_node, "publish")
            app = make_graph(SQLiteSaver(path))
            result = app.resume("one", updates={"approved": True}, interrupt_before=("publish",))
            self.assertEqual(result["result"], "hello")
            self.assertEqual(app.get_state("one").next_node, END)

    def test_isolation_conflicts_and_unknown_thread(self):
        for saver in (MemorySaver(),):
            original = saver.put("x", {"items": [1]}, "a", None)
            original.state["items"].append(2)
            self.assertEqual(saver.get("x").state, {"items": [1]})
            with self.assertRaises(CheckpointConflictError):
                saver.put("x", {}, END, None)
            saver.put("x", {}, END, 1)
            with self.assertRaises(CheckpointConflictError):
                saver.put("x", {}, END, 1)
            with self.assertRaises(ValueError):
                make_graph(saver).resume("missing")

    def test_sqlite_conflict_and_unsupported_state(self):
        with tempfile.TemporaryDirectory() as folder:
            first = SQLiteSaver(Path(folder) / "state.db")
            second = SQLiteSaver(Path(folder) / "state.db")
            first.put("x", {"a": 1}, "a", None)
            with self.assertRaises(CheckpointConflictError):
                second.put("x", {}, END, None)
            first.put("x", {"a": 2}, END, 1)
            with self.assertRaises(CheckpointConflictError):
                second.put("x", {}, END, 1)
            with self.assertRaises((TypeError, ValueError)):
                first.put("x", {"bad": {1, 2}}, END, 2)
            self.assertEqual(second.get("x").state, {"a": 2})

    def test_failed_node_can_resume_and_max_steps_do_not_lose_state(self):
        attempts = []
        def flaky(state):
            attempts.append(1)
            if len(attempts) == 1:
                raise RuntimeError("temporary")
            return {"count": state["count"] + 1}
        graph = StateGraph().add_node("step", flaky).add_edge(START, "step")
        graph.add_conditional_edges("step", lambda s: "step" if s["count"] < 3 else END)
        app = graph.compile(checkpointer=MemorySaver())
        with self.assertRaises(RuntimeError):
            app.invoke({"count": 0}, thread_id="retry")
        with self.assertRaises(GraphRecursionError):
            app.resume("retry", max_steps=2)
        self.assertEqual(app.get_state("retry").state["count"], 2)
        self.assertEqual(app.resume("retry")["count"], 3)

    def test_pause_at_first_node_and_again_on_loop(self):
        graph = StateGraph().add_node("a", lambda s: {"n": s["n"] + 1}).add_edge(START, "a")
        graph.add_conditional_edges("a", lambda s: "a" if s["n"] < 2 else END)
        app = graph.compile(checkpointer=MemorySaver())
        self.assertEqual(app.invoke({"n": 0}, thread_id="x", interrupt_before=("a",))["n"], 0)
        self.assertEqual(app.resume("x", interrupt_before=("a",))["n"], 1)
        self.assertEqual(app.resume("x", interrupt_before=("a",))["n"], 2)


if __name__ == "__main__":
    unittest.main()
