# 状态图入门

状态图把一个任务拆成多个节点。每个节点读取当前状态，返回需要改变的字段；边决定下一个节点。和 smartLangChain 的线性组合相比，图能够通过条件边返回之前的节点，或在不同节点间选择路线。

## 1. 创建第一个图

```python
from smartlanggraph import START, END, StateGraph

def prepare(state):
    return {"message": "你好，" + state["name"]}

def finish(state):
    return {"message": state["message"] + "！"}

builder = StateGraph()
builder.add_node("prepare", prepare).add_node("finish", finish)
builder.add_edge(START, "prepare").add_edge("prepare", "finish").add_edge("finish", END)
app = builder.compile()
print(app.invoke({"name": "小明"}))
# {'name': '小明', 'message': '你好，小明！'}
```

`START` 和 `END` 是保留标记；`compile()` 检查节点名称、边的目标以及每个节点是否有出口，并固定一份图定义。调用时，状态字段通过节点返回的字典合并：返回相同字段会覆盖原值，未返回的字段保留。节点收到的是当前状态的深拷贝；请通过返回字典表达需要保存的变化。

调用 `print(app.to_mermaid())` 可获取流程图的 Mermaid 源码。图中会标出普通边和有映射的条件边，动态路由的具体目标由运行时决定。

## 2. 条件路由与循环

```python
from smartlanggraph import START, END, StateGraph

graph = StateGraph().add_node("count", lambda s: {"count": s["count"] + 1})
graph.add_edge(START, "count")
graph.add_conditional_edges("count", lambda s: "again" if s["count"] < 3 else "done",
                            {"again": "count", "done": END})
app = graph.compile()
for event in app.stream({"count": 0}, max_steps=10):
    print(event)
```

`stream` 输出依次包含 1、2、3 的状态快照。路由读取更新后的状态；路由返回的标签由 `path_map` 映射到节点。省略映射时路由直接返回节点名或 `END`。`max_steps` 限制每次调用中执行的节点数；异常、超限及其他执行限制见 [README](README.md)。

如果某个字段需要累积而不是覆盖，可在创建图时指定 reducer。例如 `StateGraph(reducers={"messages": operator.add})` 会把节点返回的消息列表追加到已有列表；使用前需 `import operator`。其他未指定 reducer 的字段仍采用覆盖规则。

## 3. 在审批前暂停

将 `MemorySaver` 传给 `compile(checkpointer=...)`，启动时提供唯一 `thread_id` 和 `interrupt_before`，即可在指定节点执行之前查看状态。使用 `resume(thread_id, updates=...)` 保存审批信息并从暂停位置继续。可将内存存储替换为 `SQLiteSaver`，以便在重新启动进程后恢复。完整可执行示例为 `examples/human_approval.py`，具体的持久化、重复执行和并发限制见 README。

## 4. 与 smartLangChain 组合

图节点可以调用 smartLangChain 的检索器、提示模板或链。`examples/smartlangchain_rag.py` 用检索节点获取上下文，再用回答节点执行提示模板与离线模型；显式配置并传入 `--real-model` 可改用兼容的聊天服务。安装两个项目后运行该示例，跟踪从问题到文档、再到回答的状态变化。图负责流程，smartLangChain 组件负责各节点内部的处理。

`examples/tool_graph.py` 展示模型和工具之间的图式循环：模型提出调用、执行前暂停审批、工具返回结果、模型再给出回答。此示例使用固定的离线模型和安全的加法工具，并限制每轮工具数及模型调用轮数；生产系统还需要根据实际工具实现授权、资源限制和恢复策略。
