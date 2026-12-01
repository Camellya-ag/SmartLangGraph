"""Offline integration with smartLangChain, installed separately."""
from smartlangchain import Document, FakeChatModel, PromptTemplate, StringOutputParser
from smartlangchain import InMemoryRetriever
from smartlanggraph import END, START, StateGraph

documents = [Document(text="图通过节点和边组织工作流。")]
retriever = InMemoryRetriever(documents)
chain = (PromptTemplate("根据资料回答：{context}\n问题：{question}")
         | FakeChatModel("图通过节点和边组织工作流。") | StringOutputParser())

graph = StateGraph()
graph.add_node("retrieve", lambda s: {"context": "\n".join(d.text for d in retriever.invoke(s["question"]))})
graph.add_node("answer", lambda s: {"answer": chain.invoke(s)})
graph.add_edge(START, "retrieve").add_edge("retrieve", "answer").add_edge("answer", END)

if __name__ == "__main__":
    print(graph.compile().invoke({"question": "图如何组织工作流？"})["answer"])
