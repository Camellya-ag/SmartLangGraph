# smartLangGraph

一个面向学习的轻量 Python 状态图框架，延续 smartLangChain 独立实现的思路，运行时只依赖 Python 标准库。本项目不是 LangGraph 官方项目，也不承诺 API 兼容。

当前实现提供状态节点、字段合并规则、顺序边、条件路由、循环步数上限、逐节点状态快照、异步调用、受限并行节点，以及基于内存或 SQLite 的检查点和节点前中断。每个节点接收状态字典，返回部分更新；默认同名字段覆盖，状态和快照会深拷贝。图的普通边仍按顺序执行，可在单个 `Parallel` 节点内并行处理多个分支。

## 快速开始

需要 Python 3.10 或更高版本：

```bash
git clone https://github.com/Camellya-ag/SmartLangGraph.git
cd SmartLangGraph
python -m pip install -e .
python examples/basic_graph.py
python -m unittest discover -s tests -v
python scripts/run_examples.py
```

```python
from smartlanggraph import START, END, StateGraph

graph = StateGraph()
graph.add_node("double", lambda state: {"value": state["value"] * 2})
graph.add_edge(START, "double").add_edge("double", END)
app = graph.compile()
print(app.invoke({"value": 2}))  # {'value': 4}
```

`add_conditional_edges(source, router, path_map=None)` 使用路由函数返回的字符串选择下一个节点或 `END`；提供 `path_map` 时先将字符串映射为节点。每个节点有一条普通边或条件边。`invoke(state, max_steps=100)` 返回最终状态；`stream` 在每个节点结束后依次返回 `{节点名: 状态快照}`。超出步数抛出 `GraphRecursionError`，可防止无限循环。

编译后的 `app.to_mermaid()` 返回 Mermaid 流程图文本，可粘贴到支持 Mermaid 的 Markdown 中查看。它只描述图的静态定义，不执行节点或路由；未提供 `path_map` 的动态路由，其目标只能在运行时确定，因此图中仅显示动态路由标记。

与 smartLangChain 集成时，在本项目根目录执行以下命令；如果已经在相邻目录克隆过 smartLangChain，可跳过第一行：

```bash
git clone https://github.com/Camellya-ag/SmartLangChain.git ../SmartLangChain
python -m pip install -e ../SmartLangChain
python examples/smartlangchain_rag.py
python examples/tool_graph.py
```

RAG 示例默认使用返回固定文本的离线假模型，即使已配置环境变量也不会联网；来源 `builtin:graph-demo` 是内置示例文档的标识。`scripts/run_examples.py` 在独立子进程中运行所有离线示例，未安装 smartLangChain 时会提示并跳过两个集成示例；子进程不会继承 `SMARTLANGCHAIN_` 服务配置。

要接入兼容 Chat Completions 的服务，可设置 `SMARTLANGCHAIN_API_KEY`、`SMARTLANGCHAIN_BASE_URL`（服务的 API 根地址）和 `SMARTLANGCHAIN_MODEL`，再显式运行：

```powershell
$env:SMARTLANGCHAIN_API_KEY = "你的密钥"
$env:SMARTLANGCHAIN_BASE_URL = "https://你的服务地址/v1"
$env:SMARTLANGCHAIN_MODEL = "你的模型名称"
python examples/smartlangchain_rag.py --real-model --question "图如何组织工作流？"
```

真实模型模式会将问题和检索到的示例资料发送给配置的服务，可能产生费用。示例使用本地词项检索；它不需要嵌入模型。测试通过模拟 HTTP 响应验证请求，不代表已验证某个真实服务或模型。

`python examples/tool_graph.py` 演示通过图节点将 smartLangChain 的模型接口和工具注册表组成工具调用循环，并在执行工具前暂停审批。它使用离线脚本模型，每轮最多一个工具调用，不能直接当作生产 Agent；模型输出、工具参数和权限均需由应用验证，外部工具的副作用与恢复重复执行风险仍由应用负责。安装 smartLangChain 后运行测试可额外执行这组集成测试；未安装时这些测试会跳过。

CI 的集成任务固定使用 smartLangChain 提交 `1a29a9e3e30c1328edcec956bafa8ec377d774d4`，以便稳定验证示例和接口；框架运行本身不要求安装 smartLangChain。

从零学习节点、条件边和审批流程，可阅读 [状态图入门](FIRST_GRAPH.md)；执行顺序及恢复边界见 [架构说明](ARCHITECTURE.md)。

## 字段合并规则

`StateGraph(reducers={"messages": operator.add})` 可为指定字段设置同步合并函数：节点返回该字段时，如果状态已有该字段，就调用 `reducer(旧值, 更新值)`；字段不存在时直接采用更新值。其他字段仍覆盖。每个 reducer 的输入和输出都会深拷贝，异常直接向调用方传播。reducer 应为无副作用的同步函数；`resume(updates=...)` 的人工更新始终按字段覆盖，不经过 reducer。上述工具循环通过 reducer 追加消息和已见工具调用 ID。

## 并行分支

`Parallel` 将独立分支包装为一个图节点；每个分支收到同一输入状态的独立深拷贝，并返回部分更新。默认最多同时执行 4 个分支，可通过 `max_concurrency` 调整。同步分支使用工作线程；异步和同步混合分支可通过 `parallel.ainvoke` 接入异步图：

```python
import operator
from smartlanggraph import START, END, Parallel, StateGraph

parallel = Parallel({
    "first": lambda s: {"notes": ["第一份资料"]},
    "second": lambda s: {"notes": ["第二份资料"]},
}, reducers={"notes": operator.add}, max_concurrency=2)
graph = StateGraph(reducers={"notes": operator.add})
graph.add_node("gather", parallel).add_edge(START, "gather").add_edge("gather", END)
print(graph.compile().invoke({"notes": ["已有资料"]})["notes"])
```

分支结果按照声明顺序合并，与完成先后无关。多个分支更新同一字段时，必须在 `Parallel` 上配置 reducer，否则报错；合并结果写回已有图状态时，再由 `StateGraph` 的 reducer 处理，两者需分别配置。所有分支结束且合并成功后才返回；发生异常时不产生部分状态更新，但分支的外部副作用不会回滚。并行组是一个节点、一个步数和一个检查点边界；失败恢复会重新运行全部分支。取消异步调用不能强行停止已运行的线程。该实现不提供多条图边的并行调度或分支级检查点。可运行 `examples/parallel_graph.py` 查看完整示例。

## 检查点与人工审批

`MemorySaver` 保存进程内快照，`SQLiteSaver("checkpoints.db")` 保存到本地 SQLite 文件。编译时指定 checkpointer，并在启动时提供非空 `thread_id`；每个 ID 表示一次运行，重复启动相同 ID 会报 `CheckpointConflictError`。检查点包含 `state`、`next_node`、`version`；状态在节点成功、路由成功并写入检查点后才会作为事件输出。

```python
from smartlanggraph import START, END, StateGraph, SQLiteSaver

graph = StateGraph()
graph.add_node("draft", lambda s: {"draft": "请审核"})
graph.add_node("publish", lambda s: {"result": s["draft"] if s["approved"] else "驳回"})
graph.add_edge(START, "draft").add_edge("draft", "publish").add_edge("publish", END)
app = graph.compile(checkpointer=SQLiteSaver("checkpoints.db"))
app.invoke({"approved": False}, thread_id="request-1", interrupt_before=("publish",))
print(app.get_state("request-1").state)  # 待审批快照
result = app.resume("request-1", updates={"approved": True}, interrupt_before=("publish",))
print(result["result"])
```

`interrupt_before` 接受节点名称的有限可迭代对象，在指定节点执行前暂停。`resume` 默认跳过恢复后第一个节点的中断，**不会判断上一次是否真的因中断而暂停**；循环再次到达该节点时仍会暂停。若从失败或步数耗尽的检查点恢复，并希望新增的中断在第一个节点前生效，应设置 `skip_interrupt_once=False`；审批后再用默认选项恢复。同步和异步的恢复、流式恢复接口都支持该选项。

`resume_stream` 以与 `stream` 相同的格式返回事件。异常或步数耗尽时，可用 `get_state` 查看最近一次成功保存的检查点，再调用 `resume`；每次调用的 `max_steps` 单独计数。重新打开数据库后，需要以同样的节点和路由重建图，并用相同 ID 恢复；框架不能检查图的业务语义是否发生变化。

`app.get_state_history("request-1", limit=20)` 按版本从新到旧返回检查点列表（`limit` 为 1–1000）；使用最后一条记录的 `version` 作为 `before_version` 可查询更早一页。异步接口为 `await app.aget_state_history(...)`。初始状态、成功节点和每次恢复时提交的人工更新都会产生版本；历史查询只读，`resume` 始终从当前版本恢复。自定义 checkpointer 若没有 `history` 方法，查询会抛出 `NotImplementedError`，不影响普通执行。

内置存储不自动清理历史。调用 `app.prune_state_history("request-1", keep=5)` 可显式删除该会话较旧的历史记录，返回删除条数；`keep` 为 1–1,000,000，当前检查点始终保留，异步接口为 `await app.aprune_state_history(...)`。清理不可撤销，且不会影响其他会话。自定义 checkpointer 若没有 `prune_history` 方法，清理接口会抛出 `NotImplementedError`。

`app.delete_state("request-1")` 删除该会话的当前状态和全部历史，存在时返回 `True`，不存在时返回 `False`；异步接口为 `await app.adelete_state(...)`。删除不可撤销；自定义 checkpointer 需要实现 `delete_thread` 才能使用。内置存储会保留该会话 ID 和最后的版本号，以便重用 ID 时拒绝旧版本写入；删除后会话 ID 本身不会被抹除。删除之前仍需由应用停止该会话的所有执行，版本检查不阻止已发生的外部副作用，也不能代替执行互斥。

历史中可能包含已经从当前状态删除的数据。SQLite 清理是逻辑删除，不保证文件立即缩小或彻底擦除旧数据，备份和日志也可能保留副本；请按应用需要管理数据库和数据保留时间。旧版 SQLite 文件升级时只能从已有最新版本开始记录，之前没有保存的版本无法恢复。

SQLite 状态必须可无损编码为 JSON；`MemorySaver` 的状态须支持深拷贝。SQLite 文件由调用方管理和保护。版本检查能检测部分并发更新冲突，但不提供同一 ID 的执行互斥，调用方必须保证同一 ID 同时只有一个执行者。失败可能发生在外部副作用之后、检查点提交之前，恢复时节点会再次执行；请使用幂等操作或由业务层去重，不要将其当作恰好一次执行保证。完整示例见 `examples/human_approval.py`。

## 异步执行

节点和路由可使用普通函数或 `async def`，图仍按顺序执行。`ainvoke`、`astream`、`aresume`、`aresume_stream`、`aget_state`、`aget_state_history`、`aprune_state_history` 和 `adelete_state` 对应同步方法，参数与返回内容保持一致。异步节点在调用方事件循环执行，普通节点、路由和同步检查点存储在工作线程执行；普通函数不能依赖运行在事件循环线程的局部状态。同步调用遇到异步节点或路由会报错。

```python
import asyncio
from smartlanggraph import START, END, StateGraph

async def increment(state):
    await asyncio.sleep(0)
    return {"n": state["n"] + 1}

graph = StateGraph().add_node("increment", increment)
graph.add_edge(START, "increment").add_edge("increment", END)
print(asyncio.run(graph.compile().ainvoke({"n": 0})))
```

取消异步调用时，正在等待的异步节点会收到取消信号；已经开始执行的同步节点及其他工作线程无法被强制停止，外部副作用也不会撤销。取消发生时已经开始的检查点写入仍可能完成。重新执行前应由应用确保上一次工作已停止，避免同一会话并发执行。`examples/async_graph.py` 演示异步路由和逐节点事件。

## 开发

代码位于 `src/smartlanggraph`，测试位于 `tests`。节点的状态应能被 `copy.deepcopy` 复制，节点和路由函数的异常直接向调用方传播。图定义完成后编译，之后对构建器的修改不影响已编译图。处理模型、工具或外部数据时，调用者需自行实施输入验证和权限控制。

本项目使用 MIT 许可证。开发进度和待办见 [PROGRESS.md](PROGRESS.md)。
