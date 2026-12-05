import uuid

from langchain_core.messages import HumanMessage

from . import tracing
from .graph import build_graph
from .tools import MCPTools


def main() -> None:
    tracing.init()
    graph = build_graph(MCPTools())
    session_id = uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": session_id}}
    print("CRM support agent. Type 'quit' to exit.")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        out = graph.invoke(
            {"messages": [HumanMessage(content=text)], "session_id": session_id}, config
        )
        print("agent>", out["messages"][-1].content)


if __name__ == "__main__":
    main()
