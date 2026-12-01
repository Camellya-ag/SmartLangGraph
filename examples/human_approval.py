"""Pause a workflow before a decision, then resume with a human update."""
from smartlanggraph import END, START, MemorySaver, StateGraph

graph = StateGraph()
graph.add_node("draft", lambda state: {"draft": "建议：" + state["request"]})
graph.add_node("publish", lambda state: {"result": state["draft"] if state["approved"] else "未批准"})
graph.add_edge(START, "draft").add_edge("draft", "publish").add_edge("publish", END)
app = graph.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    print("待审阅：", app.invoke({"request": "介绍状态图", "approved": False},
                                 thread_id="demo", interrupt_before=("publish",)))
    print("审批后：", app.resume("demo", updates={"approved": True}, interrupt_before=("publish",)))
