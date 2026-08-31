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
from langgraph.prebuilt import ToolNode, tools_condition  # prebuilt ReAct helpers
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


def get_llm(
    model_env_var: str = "OPENROUTER_MODEL",
    default_model: str = "stealth/ox-alpha",
    **kwargs,
) -> ChatOpenAI:
    """
    Build a LangChain ChatOpenAI client pointed at OpenRouter's unified API.

    Parameters
    ----------
    model_env_var : str
        Name of the environment variable that holds the model slug.
    default_model : str
        Fallback model slug used when the env variable is absent.
    **kwargs
        Forwarded verbatim to ChatOpenAI (e.g. temperature=0).

    Returns
    -------
    ChatOpenAI
        Configured LLM client ready to call OpenRouter.
        Raises KeyError if OPENROUTER_API_KEY is missing from the environment.
    """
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


# ---------------------------------------------------------------------------
# Fake backend — stands in for a real order / billing database
# ---------------------------------------------------------------------------

# In a real system this would be a database query or microservice call.
# The keys are order IDs; each value holds the order status and total amount.
_FAKE_ORDER_DB = {
    "A123": {"status": "out for delivery", "amount": 49.99},
    "B456": {"status": "delivered", "amount": 19.50},
}


# ---------------------------------------------------------------------------
# Tools — the actions the agent is allowed to take
# ---------------------------------------------------------------------------

@tool
def get_order_status(order_id: str) -> str:
    """
    Look up the status of a customer order by its order ID.

    Parameters
    ----------
    order_id : str
        The order identifier provided by the user (e.g. "A123").

    Returns
    -------
    str
        Human-readable status string on success, e.g.:
            "Order A123 status: out for delivery."
        Or a soft-error string if the order is not found, e.g.:
            "Error: no order found with ID 'XYZ'. Ask the user to double check the ID."

    Note: errors are returned as strings (not raised as exceptions) so the LLM
    can reason about the failure and ask the user to retry, rather than
    crashing the agent loop.
    """
    order = _FAKE_ORDER_DB.get(order_id)
    if order is None:
        return f"Error: no order found with ID '{order_id}'. Ask the user to double check the ID."
    return f"Order {order_id} status: {order['status']}."


@tool
def issue_refund(order_id: str, amount: float) -> str:
    """
    Issue a refund for a given order ID and dollar amount.

    Parameters
    ----------
    order_id : str
        The order to refund.
    amount : float
        Dollar amount to refund.  Must not exceed the original order amount.

    Returns
    -------
    str
        Confirmation string on success, e.g.:
            "Refunded $19.50 for order B456."
        Or a soft-error string for unknown orders or over-refunds, e.g.:
            "Error: refund amount $500 exceeds the original order amount $49.99."

    Tool-level guardrail
    --------------------
    The amount cap is enforced here in Python, not in a prompt.  This is
    intentional: never rely on the LLM alone to enforce financial constraints —
    always validate them in code (see Part 7: Security for more).
    """
    order = _FAKE_ORDER_DB.get(order_id)
    if order is None:
        return f"Error: cannot refund unknown order '{order_id}'."
    if amount > order["amount"]:
        return f"Error: refund amount ${amount} exceeds the original order amount ${order['amount']}."
    return f"Refunded ${amount} for order {order_id}."


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

# How many tool calls the agent may make in one session before being forced
# to produce a final answer.  Without a cap a confused agent can loop forever,
# burning API tokens and never returning to the user.
MAX_TOOL_CALLS = 6

tools = [get_order_status, issue_refund]

# Build one shared LLM client.
llm = get_llm()

# bind_tools() teaches the LLM which tools exist and what arguments they accept.
# The model may now emit tool_calls in its response instead of (or in addition to) text.
llm_with_tools = llm.bind_tools(tools)


class State(TypedDict):
    """
    Shared state that flows through every node in this graph.

    Fields
    ------
    messages : list[BaseMessage]
        Full conversation history, grown by `add_messages` on each node return.
        Includes HumanMessages, AIMessages (possibly with tool_calls), and
        ToolMessages (tool results fed back to the LLM).
    tool_call_count : int
        Running total of how many tool calls the agent has made this session.
        Compared against MAX_TOOL_CALLS to prevent infinite loops.
    """
    messages: Annotated[list, add_messages]
    tool_call_count: int


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def agent_node(state: State) -> dict:
    """
    The ReAct agent node: decides whether to call a tool or produce a final answer.

    Flow
    ----
    1. If tool_call_count has reached MAX_TOOL_CALLS, bypass tool selection and
       force the LLM to answer directly (no further tool calls allowed).
    2. Otherwise, invoke the tool-bound LLM.  It will either:
         a. Return an AIMessage with .tool_calls — the graph then routes to ToolNode.
         b. Return a plain AIMessage (no tool calls) — the graph routes to END.

    Parameters
    ----------
    state : State
        Current graph state.

    Returns
    -------
    dict
        {
          "messages": [AIMessage],        # LLM reply (may contain tool_calls)
          "tool_call_count": int          # incremented if the reply has tool_calls
        }
    """
    tool_call_count = state.get("tool_call_count", 0)

    if tool_call_count >= MAX_TOOL_CALLS:
        # Force a final answer instead of allowing another tool call.
        # A plain llm (without tools bound) is used so it cannot emit tool_calls.
        forced = llm.invoke(
            state["messages"]
            + [("system", "You have used the maximum number of tool calls. Answer now without calling any more tools.")]
        )
        # tool_call_count is NOT incremented here — this is the terminal reply.
        return {"messages": [forced]}

    response = llm_with_tools.invoke(state["messages"])
    # Only count as a tool call round if the model actually requested a tool.
    increment = 1 if getattr(response, "tool_calls", None) else 0
    return {"messages": [response], "tool_call_count": tool_call_count + increment}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

graph_builder = StateGraph(State)
graph_builder.add_node("agent", agent_node)

# ToolNode is a prebuilt node that:
#   1. Inspects the last AIMessage for .tool_calls.
#   2. Calls each listed function with the provided arguments.
#   3. Wraps each result in a ToolMessage and appends it to state["messages"].
# Returns: {"messages": [ToolMessage, ...]}
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "agent")

# tools_condition is a prebuilt router:
#   - If the last AIMessage has .tool_calls → routes to "tools".
#   - If it has no tool_calls (plain answer) → routes to END.
# This is the core of the ReAct (Reasoning + Acting) loop.
graph_builder.add_conditional_edges("agent", tools_condition)

# After ToolNode runs, route back to "agent" so it can see the tool results
# and either call more tools or produce a final answer.
graph_builder.add_edge("tools", "agent")

# MemorySaver keeps state in RAM — sufficient for this demo.
# See Part 4 for SQLite / Postgres alternatives.
graph = graph_builder.compile(checkpointer=MemorySaver())


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Demonstrates three ReAct scenarios:
      1. Simple tool lookup (one round trip).
      2. Multi-step: lookup then conditional refund (two tool calls).
      3. Tool-level guardrail: refund amount exceeds order total.

    Each graph.invoke() call:
      - Replays the stored checkpoint for the given thread_id.
      - Runs the agent → tools → agent loop until the agent stops calling tools.
      - Saves the updated state to the checkpointer.
      - Returns the full state dict; result["messages"][-1] is the final answer.
    """
    config = {"configurable": {"thread_id": "demo-tool-agent"}}

    print("--- Order status lookup ---")
    # Expected flow: agent calls get_order_status("A123") → ToolNode → agent answers.
    # Returns: {"messages": [HumanMessage, AIMessage(tool_calls=[...]), ToolMessage, AIMessage(answer)], ...}
    result = graph.invoke(
        {"messages": [("user", "What's the status of order A123?")], "tool_call_count": 0}, config
    )
    print(result["messages"][-1].content)

    print("\n--- Multi-step: lookup then refund ---")
    config2 = {"configurable": {"thread_id": "demo-tool-agent-2"}}
    # Expected flow: agent calls get_order_status("B456") → ToolNode → agent sees
    #   "delivered" → calls issue_refund("B456", 19.50) → ToolNode → agent answers.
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
    # Expected flow: agent calls issue_refund("A123", 500) → ToolNode returns
    #   soft-error string → agent relays the error to the user (no exception raised).
    result3 = graph.invoke(
        {"messages": [("user", "Refund $500 for order A123.")], "tool_call_count": 0}, config3
    )
    print(result3["messages"][-1].content)


if __name__ == "__main__":
    main()


"""
Validation Result (PASSED ✅ — live run 2026-08-31):

--- Order status lookup ---
Order A123 is currently **out for delivery**. It should arrive soon — is there
anything else I can help you with?

--- Multi-step: lookup then refund ---
Done! Here's a summary:

- **Order B456 status:** Delivered ✅
- **Refund issued:** $19.50

The refund has been processed successfully. Is there anything else you'd like me
to help with?

--- Tool-level guardrail: refund amount exceeding order total ---
I wasn't able to process that refund. Here's what happened:

- **Order A123** exists and is currently **out for delivery**.
- However, the original order total was only **$49.99**, so a $500 refund isn't
  possible — refunds can't exceed the amount paid.

Would you like me to instead refund the full **$49.99** for order A123? Or if you
had a different order in mind (perhaps a typo in the ID), let me know and I can
look it up.

Verification:
  - Scenario 1 : agent called get_order_status("A123"), returned correct status ✅
  - Scenario 2 : agent called get_order_status("B456") then issue_refund("B456", 19.50) ✅
  - Scenario 3 : tool-level guardrail blocked $500 refund (max $49.99); soft-error
                 returned to user, no exception raised ✅
  - Iteration cap (MAX_TOOL_CALLS=6) : not triggered in any scenario ✅
"""
