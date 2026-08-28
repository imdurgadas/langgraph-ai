"""
Part 3 — Tool-Using Agents: the ReAct loop, with a hard iteration cap and
graceful tool-error handling.

Run:
    cp .env.example .env   # fill in your API key
    python part3_tool_agent.py
"""

import os

from dotenv import load_dotenv
load_dotenv()  # reads .env into os.environ (no-op if the file is absent)
from typing import Annotated

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


def get_llm(model_env_var: str = "OPENROUTER_MODEL", default_model: str = "stealth/ox-alpha", **kwargs) -> ChatOpenAI:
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


# --- Fake "backend" the tools talk to, standing in for a real order database ---
_FAKE_ORDER_DB = {
    "A123": {"status": "out for delivery", "amount": 49.99},
    "B456": {"status": "delivered", "amount": 19.50},
}


@tool
def get_order_status(order_id: str) -> str:
    """Look up the status of a customer order by its order ID."""
    order = _FAKE_ORDER_DB.get(order_id)
    if order is None:
        # Returned as a string, not raised — the LLM can reason about this and ask the user to double check.
        return f"Error: no order found with ID '{order_id}'. Ask the user to double check the ID."
    return f"Order {order_id} status: {order['status']}."


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """Issue a refund for a given order ID and dollar amount."""
    order = _FAKE_ORDER_DB.get(order_id)
    if order is None:
        return f"Error: cannot refund unknown order '{order_id}'."
    if amount > order["amount"]:
        # A real tool-level guardrail — never trust the prompt alone to enforce this (see Part 7: Security).
        return f"Error: refund amount ${amount} exceeds the original order amount ${order['amount']}."
    return f"Refunded ${amount} for order {order_id}."


tools = [get_order_status, issue_refund]
llm = get_llm()
llm_with_tools = llm.bind_tools(tools)

MAX_TOOL_CALLS = 6  # hard cap so a confused agent can't loop forever — see Part 3's "why" discussion


class State(TypedDict):
    messages: Annotated[list, add_messages]
    tool_call_count: int


def agent_node(state: State) -> dict:
    tool_call_count = state.get("tool_call_count", 0)

    if tool_call_count >= MAX_TOOL_CALLS:
        # Force a final answer instead of allowing another tool call.
        forced = llm.invoke(
            state["messages"]
            + [("system", "You have used the maximum number of tool calls. Answer now without calling any more tools.")]
        )
        return {"messages": [forced]}

    response = llm_with_tools.invoke(state["messages"])
    increment = 1 if getattr(response, "tool_calls", None) else 0
    return {"messages": [response], "tool_call_count": tool_call_count + increment}


graph_builder = StateGraph(State)
graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges("agent", tools_condition)  # routes to "tools" or END based on tool_calls
graph_builder.add_edge("tools", "agent")  # loop back so the agent can see the tool result

graph = graph_builder.compile(checkpointer=MemorySaver())


def main() -> None:
    config = {"configurable": {"thread_id": "demo-tool-agent"}}

    print("--- Order status lookup ---")
    result = graph.invoke(
        {"messages": [("user", "What's the status of order A123?")], "tool_call_count": 0}, config
    )
    print(result["messages"][-1].content)

    print("\n--- Multi-step: lookup then refund ---")
    config2 = {"configurable": {"thread_id": "demo-tool-agent-2"}}
    result2 = graph.invoke(
        {
            "messages": [("user", "Check order B456's status, and if it's delivered, refund $19.50 for it.")],
            "tool_call_count": 0,
        },
        config2,
    )
    print(result2["messages"][-1].content)

    print("\n--- Tool-level guardrail: refund amount exceeding order total ---")
    config3 = {"configurable": {"thread_id": "demo-tool-agent-3"}}
    result3 = graph.invoke(
        {"messages": [("user", "Refund $500 for order A123.")], "tool_call_count": 0}, config3
    )
    print(result3["messages"][-1].content)


if __name__ == "__main__":
    main()
