"""Run two independent offline branches and join their results in a graph."""
import operator

from smartlanggraph import END, START, Parallel, StateGraph

parallel = Parallel({
    "keywords": lambda state: {"notes": ["关键词：" + state["question"]]},
    "overview": lambda state: {"notes": ["摘要：这是离线演示"]},
}, reducers={"notes": operator.add}, max_concurrency=2)
graph = StateGraph(reducers={"notes": operator.add})
graph.add_node("gather", parallel)
graph.add_node("compose", lambda state: {"answer": "\n".join(state["notes"])})
graph.add_edge(START, "gather").add_edge("gather", "compose").add_edge("compose", END)

if __name__ == "__main__":
    print(graph.compile().invoke({"question": "什么是状态图？", "notes": []})["answer"])
