# 开发进度

目标：基于 smartLangChain 的教学定位，独立实现可开源的 Python 状态图项目。旧项目位于 `D:\document\rag\smartLangChain`，保持独立，不修改旧仓库。

当前：完成状态图、字段 reducer、条件路由、循环上限、状态快照、Mermaid 图结构导出、内存和 SQLite 检查点及分页历史、节点前中断与恢复；支持异步节点和路由，以及在一个节点中受限并行执行和合并分支。提供 smartLangChain 的图式 RAG 和工具审批示例，真实模型须显式启用。2026-12-01 增加离线示例批量运行入口，分别在未安装和已安装 smartLangChain 的环境中验证通过；此前从源码分发包在全新 Python 3.10 环境验证 51 项测试及 6 个离线示例通过。真实模型的 HTTP 测试使用模拟响应，未调用真实服务。CI 配置覆盖 3.10–3.13，另有固定上游提交的集成任务。本机 `python` 指向 WindowsApps 别名且无法正常执行。

后续：公开仓库为 https://github.com/Camellya-ag/SmartLangGraph。提交 `dcb8c377a1129aaa6c22d4456df716b776b68277` 的 GitHub Actions 已通过：Python 3.10–3.13 和 smartLangChain 集成任务全部成功。继续开发时优先处理实际问题，同步测试与文档，并核对后续提交的 CI。

继续工作：在当前 Codex 对话中查看 `/goal` 状态；额度恢复后如未自动继续，发送 `/goal resume` 或“继续当前目标”。本文件记录工程状态，不保证自动恢复服务或绕过额度限制。
