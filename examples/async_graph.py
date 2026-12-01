"""Combine an async node, async routing and a synchronous node."""
import asyncio

from smartlanggraph import END, START, StateGraph


async def fetch(state):
    await asyncio.sleep(0)
    return {"n": state["n"] + 1}


async def route(state):
    return "repeat" if state["n"] < 2 else "finish"


graph = StateGraph().add_node("fetch", fetch).add_node("result", lambda state: {"done": True})
graph.add_edge(START, "fetch")
graph.add_conditional_edges("fetch", route, {"repeat": "fetch", "finish": "result"})
graph.add_edge("result", END)


async def main():
    async for event in graph.compile().astream({"n": 0}):
        print(event)


if __name__ == "__main__":
    asyncio.run(main())
