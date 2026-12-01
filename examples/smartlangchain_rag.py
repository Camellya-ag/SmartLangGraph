"""A graph RAG workflow using smartLangChain, offline unless explicitly requested."""
import argparse
import os

from smartlangchain import (Document, FakeChatModel, InMemoryRetriever, OpenAICompatibleChatModel,
                            PromptTemplate, StringOutputParser)
from smartlanggraph import END, START, StateGraph


def build_graph(model):
    documents = [Document(text="图通过节点和边组织工作流。", metadata={"source": "builtin:graph-demo"})]
    retriever = InMemoryRetriever(documents)
    chain = (PromptTemplate("根据资料回答问题，资料不足时请说明。\n资料：{context}\n问题：{question}")
             | model | StringOutputParser())

    def retrieve(state):
        found = retriever.invoke(state["question"])
        return {"context": "\n".join(document.text for document in found),
                "sources": [document.metadata["source"] for document in found]}

    graph = StateGraph()
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", lambda state: {"answer": chain.invoke(state)})
    graph.add_edge(START, "retrieve").add_edge("retrieve", "answer").add_edge("answer", END)
    return graph.compile()


def main(argv=None):
    parser = argparse.ArgumentParser(description="图式检索问答，默认使用离线模型。")
    parser.add_argument("--question", default="图如何组织工作流？", help="要查询的问题")
    parser.add_argument("--real-model", action="store_true", help="使用配置的兼容聊天模型服务")
    args = parser.parse_args(argv)
    if not args.question.strip():
        parser.error("问题不能为空")
    if args.real_model:
        names = ("SMARTLANGCHAIN_API_KEY", "SMARTLANGCHAIN_BASE_URL", "SMARTLANGCHAIN_MODEL")
        missing = [name for name in names if not os.environ.get(name, "").strip()]
        if missing:
            parser.error("使用 --real-model 前请设置：" + ", ".join(missing))
        model = OpenAICompatibleChatModel(model=os.environ["SMARTLANGCHAIN_MODEL"],
                                          api_key=os.environ["SMARTLANGCHAIN_API_KEY"],
                                          base_url=os.environ["SMARTLANGCHAIN_BASE_URL"])
    else:
        model = FakeChatModel("图通过节点和边组织工作流。")

    result = build_graph(model).invoke({"question": args.question})
    print(result["answer"])
    for source in result["sources"]:
        print("参考来源：", source)


if __name__ == "__main__":
    main()
