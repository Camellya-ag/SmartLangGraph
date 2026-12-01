"""Offline graph-based tool loop using smartLangChain components and human approval."""
import json
import operator

from smartlangchain import AssistantTurn, Tool, ToolCall, ToolCallingModel, ToolRegistry
from smartlanggraph import END, START, MemorySaver, StateGraph


def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class DemoModel(ToolCallingModel):
    """A deterministic model used to show the protocol without network access."""
    def complete(self, messages, tools):
        if messages[-1]["role"] == "tool":
            return AssistantTurn("计算结果：" + messages[-1]["content"])
        return AssistantTurn(None, (ToolCall("call-1", "add", '{"a": 12, "b": 30}'),))


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def build_graph(model, registry, *, max_rounds=3, checkpointer=None):
    """Build a small single-call-per-turn example, not a general-purpose agent."""
    if isinstance(max_rounds, bool) or not isinstance(max_rounds, int) or max_rounds < 1:
        raise ValueError("max_rounds must be positive")

    def ask_model(state):
        if state["rounds"] >= max_rounds:
            raise RuntimeError("model round limit reached")
        turn = model.complete(state["messages"], registry.schemas())
        if not isinstance(turn, AssistantTurn):
            raise TypeError("model must return AssistantTurn")
        rounds = state["rounds"] + 1
        if not turn.tool_calls:
            return {"answer": turn.content, "rounds": rounds, "pending": None}
        if len(turn.tool_calls) != 1:
            raise ValueError("this example supports one tool call per model turn")
        call = turn.tool_calls[0]
        if call.id in state["seen_ids"]:
            raise ValueError("duplicate tool call ID")
        arguments = json.loads(call.arguments, object_pairs_hook=_unique_object,
                               parse_constant=_invalid_constant)
        prepared = registry.prepare({"name": call.name, "arguments": arguments})
        registry.ensure_synchronous([prepared])
        assistant = {"role": "assistant", "content": turn.content, "tool_calls": [
            {"id": call.id, "type": "function",
             "function": {"name": call.name, "arguments": call.arguments}}]}
        return {"messages": [assistant], "pending": {"id": call.id, **prepared},
                "seen_ids": [call.id], "rounds": rounds, "approved": False}

    def run_tool(state):
        if state.get("approved") is not True:
            raise PermissionError("tool call requires approval")
        call = state["pending"]
        result = registry.invoke({"name": call["name"], "arguments": call["arguments"]})
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, allow_nan=False)
        message = {"role": "tool", "tool_call_id": call["id"], "content": content}
        return {"messages": [message], "pending": None, "approved": False}

    graph = StateGraph(reducers={"messages": operator.add, "seen_ids": operator.add})
    graph.add_node("model", ask_model).add_node("tool", run_tool)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda state: "tool" if state["pending"] else END)
    graph.add_edge("tool", "model")
    return graph.compile(checkpointer=checkpointer)


def initial_state(question):
    return {"messages": [{"role": "user", "content": question}], "rounds": 0,
            "seen_ids": [], "pending": None, "approved": False}


if __name__ == "__main__":
    app = build_graph(DemoModel(), ToolRegistry([Tool(add)]), checkpointer=MemorySaver())
    state = app.invoke(initial_state("12 加 30 等于多少？"), thread_id="demo", interrupt_before=("tool",))
    print("待审批工具：", state["pending"])
    result = app.resume("demo", updates={"approved": True}, interrupt_before=("tool",))
    print(result["answer"])
