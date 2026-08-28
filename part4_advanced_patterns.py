"""
Part 4 — Advanced Patterns: a supervisor routing to two specialist agents,
a human-in-the-loop approval gate, and durable persistence.

This uses SQLite for persistence so it's runnable with zero extra
infrastructure. In production, swap SqliteSaver for PostgresSaver
(see Part 4's "why Postgres" discussion) — the rest of the graph code
does not change.

Run:
    cp .env.example .env   # fill in your API key
    python part4_advanced_patterns.py
"""

import os
import sqlite3

from dotenv import load_dotenv
load_dotenv()  # reads .env into os.environ (no-op if the file is absent)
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


llm = get_llm()


class State(TypedDict):
    messages: Annotated[list, add_messages]
    next_agent: str
    draft_response: str


# --- Supervisor: decides which specialist should handle the request ---
def supervisor(state: State) -> dict:
    user_msg = state["messages"][-1].content
    classification_llm = llm.with_structured_output(
        {
            "type": "object",
            "properties": {"next_agent": {"enum": ["research_agent", "billing_agent"]}},
            "required": ["next_agent"],
        }
    )
    result = classification_llm.invoke(
        f"Decide which specialist should handle this request: '{user_msg}'. "
        "Use 'billing_agent' for anything about payments, refunds, or charges. "
        "Use 'research_agent' for factual or informational questions."
    )
    return {"next_agent": result["next_agent"]}


def route_to_specialist(state: State) -> Literal["research_agent", "billing_agent"]:
    return state["next_agent"]


# --- Specialist agents (kept simple here; in a real system these could be subgraphs) ---
def research_agent(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"draft_response": response.content}


def billing_agent(state: State) -> dict:
    response = llm.invoke(
        state["messages"]
        + [("system", "You are a billing specialist. Draft a response, but do not take any action yet.")]
    )
    return {"draft_response": response.content}


# --- Human-in-the-loop gate: only billing drafts require approval before being sent ---
def human_review(state: State) -> dict:
    decision = interrupt(
        {
            "question": "Approve this billing response before it's sent to the customer?",
            "draft": state["draft_response"],
        }
    )
    if decision["approved"]:
        return {"messages": [("assistant", state["draft_response"])]}
    return {"messages": [("assistant", "This request needs a human follow-up before we can respond.")]}


def finalize_research(state: State) -> dict:
    return {"messages": [("assistant", state["draft_response"])]}


graph_builder = StateGraph(State)
graph_builder.add_node("supervisor", supervisor)
graph_builder.add_node("research_agent", research_agent)
graph_builder.add_node("billing_agent", billing_agent)
graph_builder.add_node("human_review", human_review)
graph_builder.add_node("finalize_research", finalize_research)

graph_builder.add_edge(START, "supervisor")
graph_builder.add_conditional_edges("supervisor", route_to_specialist)
graph_builder.add_edge("research_agent", "finalize_research")  # no approval needed
graph_builder.add_edge("billing_agent", "human_review")        # approval required — money-related
graph_builder.add_edge("finalize_research", END)
graph_builder.add_edge("human_review", END)

# Durable, file-backed persistence — survives process restarts (unlike MemorySaver from Parts 2-3).
_conn = sqlite3.connect("langgraph_part4_demo.db", check_same_thread=False)
checkpointer = SqliteSaver(_conn)
graph = graph_builder.compile(checkpointer=checkpointer)


def main() -> None:
    print("--- Path 1: research question, no approval needed ---")
    config1 = {"configurable": {"thread_id": "demo-research-1"}}
    result1 = graph.invoke({"messages": [("user", "What's the difference between REST and GraphQL?")]}, config1)
    print(result1["messages"][-1].content)

    print("\n--- Path 2: billing question, pauses for human approval ---")
    config2 = {"configurable": {"thread_id": "demo-billing-1"}}
    result2 = graph.invoke({"messages": [("user", "Can I get a refund for my last charge?")]}, config2)

    # The graph is now paused at interrupt(). Inspect the pending interrupt payload:
    state = graph.get_state(config2)
    if state.next:  # non-empty means the graph is paused, waiting to resume
        pending = state.tasks[0].interrupts[0].value
        print(f"[PAUSED — awaiting human decision] Draft to review: {pending['draft']}")

        # Simulate a human approving it. In a real app this comes from your
        # review dashboard, hours or days later — the SQLite file keeps this
        # conversation's state alive in the meantime.
        result2 = graph.invoke(Command(resume={"approved": True}), config2)
        print(f"[RESUMED] Final response: {result2['messages'][-1].content}")


if __name__ == "__main__":
    main()
