import unittest

from smartlanggraph import END, START, GraphRecursionError, StateGraph


class StateGraphTests(unittest.TestCase):
    def test_loop_stream_and_isolation(self):
        graph = StateGraph()
        graph.add_node("step", lambda s: {"count": s["count"] + 1})
        graph.add_edge(START, "step")
        graph.add_conditional_edges("step", lambda s: "step" if s["count"] < 3 else END)
        app = graph.compile()
        initial = {"count": 0, "items": []}
        events = list(app.stream(initial))
        self.assertEqual([e["step"]["count"] for e in events], [1, 2, 3])
        events[0]["step"]["items"].append(1)
        self.assertEqual(initial["items"], [])
        self.assertEqual(events[1]["step"]["items"], [])
        self.assertEqual(app.invoke(initial)["count"], 3)

    def test_graph_validation_and_snapshot(self):
        graph = StateGraph().add_node("a", lambda s: {"x": 1}).add_edge(START, "a")
        with self.assertRaises(ValueError):
            graph.compile()
        graph.add_edge("a", END)
        app = graph.compile()
        graph.add_node("b", lambda s: {})
        self.assertEqual(app.invoke({}), {"x": 1})

    def test_invalid_result_and_route(self):
        graph = StateGraph().add_node("a", lambda s: None).add_edge(START, "a").add_edge("a", END)
        with self.assertRaises(TypeError):
            graph.compile().invoke({})
        graph = StateGraph().add_node("a", lambda s: {}).add_edge(START, "a")
        graph.add_conditional_edges("a", lambda s: "missing", {"ok": END})
        with self.assertRaises(ValueError):
            graph.compile().invoke({})

    def test_step_limit(self):
        graph = StateGraph().add_node("a", lambda s: {}).add_edge(START, "a").add_edge("a", "a")
        with self.assertRaises(GraphRecursionError):
            graph.compile().invoke({}, max_steps=2)

    def test_node_and_router_cannot_mutate_input(self):
        def node(state):
            state["items"].append("node")
            return {}
        def route(state):
            state["items"].append("router")
            return END
        graph = StateGraph().add_node("a", node).add_edge(START, "a").add_conditional_edges("a", route)
        self.assertEqual(graph.compile().invoke({"items": []}), {"items": []})

    def test_reducer_merges_updates_and_preserves_inputs(self):
        def append(old, new):
            old.extend(new)
            return old
        graph = StateGraph(reducers={"items": append})
        graph.add_node("a", lambda s: {"items": [2], "value": "new"})
        graph.add_edge(START, "a").add_edge("a", END)
        initial = {"items": [1], "value": "old"}
        result = graph.compile().invoke(initial)
        self.assertEqual(result, {"items": [1, 2], "value": "new"})
        self.assertEqual(initial, {"items": [1], "value": "old"})
        self.assertEqual(graph.compile().invoke({})["items"], [2])

    def test_mermaid_static_and_dynamic_routes_escape_labels(self):
        graph = StateGraph()
        graph.add_node('a"<b>', lambda s: {}).add_node("dynamic", lambda s: {})
        graph.add_edge(START, 'a"<b>')
        graph.add_conditional_edges('a"<b>', lambda s: "yes", {"yes|<": "dynamic", "done": END})
        graph.add_conditional_edges("dynamic", lambda s: END)
        diagram = graph.compile().to_mermaid()
        self.assertIn('n1["a&quot;&lt;b&gt;"]', diagram)
        self.assertIn('n1 -->|"yes&#124;&lt;"| n2', diagram)
        self.assertIn('n1 -->|"done"| n3', diagram)
        self.assertIn("n2 -.-> dynamic_n2", diagram)

    def test_invalid_route_map_fails_early(self):
        graph = StateGraph().add_node("a", lambda s: {})
        with self.assertRaises(TypeError):
            graph.add_conditional_edges("a", lambda s: "x", {1: END})
        with self.assertRaises(TypeError):
            graph.add_conditional_edges("a", lambda s: "x", {"x": None})


if __name__ == "__main__":
    unittest.main()
