"""
Part 2 — Core Building Blocks: a basic stateful chatbot.

Run:
    cp .env.example .env   # fill in your API key
    python part2_basic_chatbot.py
"""

import os

from dotenv import load_dotenv
load_dotenv()  # reads .env into os.environ (no-op if the file is absent)
from typing import Annotated

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI


def get_llm(model_env_var: str = "OPENROUTER_MODEL", default_model: str = "stealth/ox-alpha", **kwargs) -> ChatOpenAI:
    """Build an LLM client that talks to any model on OpenRouter through one unified API."""
    return ChatOpenAI(
        model=os.environ.get(model_env_var, default_model),
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://example.com",
            "X-Title": "LangGraph Series Examples",
        },
        **kwargs,
    )


# 1. Shared state: `add_messages` makes this field APPEND new messages instead of overwriting the list.
class State(TypedDict):
    messages: Annotated[list, add_messages]


# 2. A node is just a function: (state) -> partial state update.
llm = get_llm()


def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


# 3. Build the graph shape.
graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# 4. In-memory checkpointer — fine for local dev, NOT for production (see Part 4 for Postgres).
memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)


def main() -> None:
    config = {"configurable": {"thread_id": "demo-user-1"}}

    print("--- Turn 1 ---")
    result1 = graph.invoke({"messages": [("user", "Hi, I'm Sam.")]}, config)
    print(result1["messages"][-1].content)

    print("\n--- Turn 2 (same thread_id, should remember the name) ---")
    result2 = graph.invoke({"messages": [("user", "What's my name?")]}, config)
    print(result2["messages"][-1].content)

    print("\n--- Turn 3 (different thread_id, should NOT know the name) ---")
    other_config = {"configurable": {"thread_id": "demo-user-2"}}
    result3 = graph.invoke({"messages": [("user", "What's my name?")]}, other_config)
    print(result3["messages"][-1].content)


if __name__ == "__main__":
    main()
