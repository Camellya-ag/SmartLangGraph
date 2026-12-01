"""Integration tests run when the optional smartLangChain project is installed."""
import importlib.util
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

from smartlanggraph import END, MemorySaver


@unittest.skipUnless(importlib.util.find_spec("smartlangchain"), "optional smartlangchain not installed")
class ToolGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from smartlangchain import Tool, ToolRegistry
        path = Path(__file__).resolve().parents[1] / "examples" / "tool_graph.py"
        spec = importlib.util.spec_from_file_location("tool_graph_example", path)
        cls.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.example)
        cls.registry = ToolRegistry([Tool(cls.example.add)])

    def test_pause_approve_and_finish(self):
        app = self.example.build_graph(self.example.DemoModel(), self.registry, checkpointer=MemorySaver())
        state = app.invoke(self.example.initial_state("12+30"), thread_id="one", interrupt_before=("tool",))
        self.assertEqual(state["pending"]["arguments"], {"a": 12, "b": 30})
        self.assertEqual(app.get_state("one").next_node, "tool")
        result = app.resume("one", updates={"approved": True}, interrupt_before=("tool",))
        self.assertEqual(result["answer"], "计算结果：42")
        self.assertEqual(app.get_state("one").next_node, END)

    def test_tool_cannot_run_without_approval(self):
        app = self.example.build_graph(self.example.DemoModel(), self.registry, checkpointer=MemorySaver())
        app.invoke(self.example.initial_state("12+30"), thread_id="one", interrupt_before=("tool",))
        with self.assertRaises(PermissionError):
            app.resume("one", interrupt_before=("tool",))

    def test_reject_duplicate_arguments_and_model_round_limit(self):
        from smartlangchain import AssistantTurn, ToolCall, ToolCallingModel
        class BadModel(ToolCallingModel):
            def complete(self, messages, tools):
                return AssistantTurn(None, (ToolCall("x", "add", '{"a":1,"a":2,"b":3}'),))
        app = self.example.build_graph(BadModel(), self.registry)
        with self.assertRaises(ValueError):
            app.invoke(self.example.initial_state("question"))
        app = self.example.build_graph(self.example.DemoModel(), self.registry, max_rounds=1,
                                       checkpointer=MemorySaver())
        app.invoke(self.example.initial_state("question"), thread_id="x", interrupt_before=("tool",))
        with self.assertRaises(RuntimeError):
            app.resume("x", updates={"approved": True})


@unittest.skipUnless(importlib.util.find_spec("smartlangchain"), "optional smartlangchain not installed")
class RagGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "examples" / "smartlangchain_rag.py"
        spec = importlib.util.spec_from_file_location("rag_graph_example", path)
        cls.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.example)

    def test_retrieval_context_and_answer(self):
        from smartlangchain import FakeChatModel
        app = self.example.build_graph(FakeChatModel("图通过节点和边组织工作流。"))
        result = app.invoke({"question": "图如何组织工作流？"})
        self.assertIn("节点和边", result["context"])
        self.assertEqual(result["answer"], "图通过节点和边组织工作流。")
        self.assertEqual(result["sources"], ["builtin:graph-demo"])

    def test_real_model_opt_in_sends_question_and_context(self):
        captured = []
        def respond(request, timeout):
            captured.append(request)
            body = {"choices": [{"message": {"role": "assistant", "content": "模型答复"},
                                 "finish_reason": "stop"}]}
            return io.BytesIO(json.dumps(body).encode("utf-8"))
        environment = {"SMARTLANGCHAIN_API_KEY": "test-only", "SMARTLANGCHAIN_BASE_URL": "https://example.invalid/v1",
                       "SMARTLANGCHAIN_MODEL": "demo-model"}
        output = io.StringIO()
        with patch.dict(os.environ, environment), patch("urllib.request.urlopen", side_effect=respond), redirect_stdout(output):
            self.example.main(["--real-model", "--question", "如何组织工作流？"])
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].full_url, "https://example.invalid/v1/chat/completions")
        payload = json.loads(captured[0].data)
        self.assertEqual(payload["model"], "demo-model")
        self.assertIn("节点和边", payload["messages"][0]["content"])
        self.assertIn("如何组织工作流", payload["messages"][0]["content"])
        self.assertIn("模型答复", output.getvalue())
        self.assertIn("builtin:graph-demo", output.getvalue())

    def test_default_is_offline_even_if_model_environment_is_present(self):
        environment = {"SMARTLANGCHAIN_API_KEY": "test-only", "SMARTLANGCHAIN_BASE_URL": "https://example.invalid/v1",
                       "SMARTLANGCHAIN_MODEL": "demo-model"}
        with patch.dict(os.environ, environment), patch("urllib.request.urlopen", side_effect=AssertionError("network")), \
             redirect_stdout(io.StringIO()):
            self.example.main([])

    def test_real_model_requires_configuration(self):
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.example.main(["--real-model"])
        self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
