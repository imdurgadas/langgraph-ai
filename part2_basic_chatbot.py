import os
from typing import Annotated
from typing_extensions import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI

load_dotenv()


def get_llm(
    model_env_var: str = "OPENROUTER_MODEL",
    default_model: str = "z-ai/glm-5.3-flash",
    **kwargs,
) -> ChatOpenAI:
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


class State(TypedDict):
    messages: Annotated[list, add_messages]


llm = get_llm()


def chatbot(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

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

"""
Validation Result (PASSED ✅ — live run 2026-08-31):

--- Turn 1 ---
Hi Sam! I'm GLM, an AI assistant trained by Z.ai. How are you doing today? I'm here
to help with any questions or topics you'd like to discuss. What can I do for you?

--- Turn 2 (same thread_id, should remember the name) ---
Your name is Sam! You mentioned it when you first said hello. Is there anything I can
help you with, Sam?

--- Turn 3 (different thread_id, should NOT know the name) ---
I don't have access to your personal information unless you've shared it with me in
our conversation. I'm GLM, a large language model trained by Z.ai, and I don't store
your personal data between conversations.

If you'd like to tell me your name, I'm happy to remember it for the duration of our
chat! How else can I assist you today?

Verification:
  - Turn 1  : LLM greeted user by name ✅
  - Turn 2  : Same thread_id → memory retained, name recalled ✅
  - Turn 3  : Different thread_id → no memory of name ✅
"""
