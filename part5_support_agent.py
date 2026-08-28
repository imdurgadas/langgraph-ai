"""
Part 5 — Real-World Implementation: a customer support triage agent.

Classifies intent (refund / order_status / general), drafts a response,
and routes refunds through a human-approval gate before anything is sent.

This uses SQLite for persistence so it's runnable with zero extra
infrastructure. Swap SqliteSaver for PostgresSaver in production (see
Part 4/5's "why Postgres" discussion) — no other code changes needed.

Run:
    export OPENROUTER_API_KEY="sk-or-v1-..."
    export OPENROUTER_MODEL="stealth/ox-alpha"        # main drafting model — swap if unavailable, see README.md
    export OPENROUTER_FAST_MODEL="stealth/ox-alpha"   # classification model — use a cheaper slug in production
    python part5_support_agent.py
"""

import os
import sqlite3
from typing import Annotated, Literal

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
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


# Two client handles pointed at (potentially) two different OpenRouter models —
# in Part 6's cost discussion, classification is a cheap/bounded task and
# doesn't need the same model as open-ended drafting. Both default to the
# same stealth model here for simplicity; in production, point
# OPENROUTER_FAST_MODEL at a smaller/cheaper slug.
llm = get_llm("OPENROUTER_MODEL", "stealth/ox-alpha")
fast_llm = get_llm("OPENROUTER_FAST_MODEL", "stealth/ox-alpha")


class SupportState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str
    requires_approval: bool
    draft_response: str
    classification_reasoning: str


def classify_intent(state: SupportState) -> dict:
    user_msg = state["messages"][-1].content
    intent_llm = fast_llm.with_structured_output(
        {
            "type": "object",
            "properties": {
                "intent": {"enum": ["refund", "order_status", "general"]},
                "reasoning": {"type": "string"},
            },
            "required": ["intent", "reasoning"],
        }
    )
    result = intent_llm.invoke(f"Classify this support request and briefly explain why: {user_msg}")
    return {
        "intent": result["intent"],
        "requires_approval": result["intent"] == "refund",
        "classification_reasoning": result["reasoning"],
    }


def draft_response(state: SupportState) -> dict:
    response = llm.invoke(state["messages"])
    return {"draft_response": response.content}


def human_review(state: SupportState) -> dict:
    decision = interrupt(
        {
            "draft": state["draft_response"],
            "intent": state["intent"],
            "reasoning": state["classification_reasoning"],
        }
    )
    if decision["approved"]:
        return {"messages": [("assistant", state["draft_response"])]}
    return {"messages": [("assistant", decision.get("edited_response", "A team member will follow up shortly."))]}


def route_after_draft(state: SupportState) -> Literal["human_review", "__end__"]:
    return "human_review" if state["requires_approval"] else END


builder = StateGraph(SupportState)
builder.add_node("classify_intent", classify_intent)
builder.add_node("draft_response", draft_response)
builder.add_node("human_review", human_review)

builder.add_edge(START, "classify_intent")
builder.add_edge("classify_intent", "draft_response")
builder.add_conditional_edges("draft_response", route_after_draft)
builder.add_edge("human_review", END)

# --- Persistence ---
# Local/dev: SQLite, as below (single file, zero setup).
# Production: swap this block for PostgresSaver.from_conn_string(...) — see Part 4/5.
_conn = sqlite3.connect("langgraph_part5_demo.db", check_same_thread=False)
checkpointer = SqliteSaver(_conn)
graph = builder.compile(checkpointer=checkpointer)


def run_case(thread_id: str, user_message: str) -> None:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [("user", user_message)]}, config)

    state = graph.get_state(config)
    if state.next:  # graph is paused at human_review, awaiting a decision
        pending = state.tasks[0].interrupts[0].value
        print(f"  [PAUSED] intent={pending['intent']!r} reasoning={pending['reasoning']!r}")
        print(f"  [PAUSED] draft awaiting approval: {pending['draft']}")

        # Simulate a supervisor approving it — in production this comes from
        # a review dashboard, possibly hours later.
        result = graph.invoke(Command(resume={"approved": True}), config)
        print(f"  [RESUMED] final: {result['messages'][-1].content}")
    else:
        print(f"  final: {result['messages'][-1].content}")


def main() -> None:
    print("--- Case 1: order status (no approval needed) ---")
    run_case("case-1", "Where is my order A123?")

    print("\n--- Case 2: refund request (requires human approval) ---")
    run_case("case-2", "I'd like a refund for order A123, it arrived damaged.")

    print("\n--- Case 3: general question (no approval needed) ---")
    run_case("case-3", "What's your return policy?")


if __name__ == "__main__":
    main()
