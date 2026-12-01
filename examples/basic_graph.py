"""Run with python examples/basic_graph.py after installing the package."""
from smartlanggraph import END, START, StateGraph

graph = StateGraph()
graph.add_node("increment", lambda state: {"count": state["count"] + 1})
graph.add_conditional_edges("increment", lambda state: "again" if state["count"] < 3 else "done",
                            {"again": "increment", "done": END})
graph.add_edge(START, "increment")
app = graph.compile()

if __name__ == "__main__":
    for event in app.stream({"count": 0}):
        print(event)
