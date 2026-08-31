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
from langgraph.checkpoint.sqlite import SqliteSaver  # file-backed, survives restarts
from langgraph.types import interrupt, Command       # interrupt() pauses the graph; Command resumes it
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
        Fallback model slug when the env variable is absent.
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


# One shared LLM client used by all nodes in this file.
llm = get_llm()


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class State(TypedDict):
    """
    Shared state that flows through every node in this graph.

    Fields
    ------
    messages : list[BaseMessage]
        Conversation history accumulated with `add_messages` (append-only).
    next_agent : str
        Set by `supervisor`; one of "research_agent" | "billing_agent".
        Used by `route_to_specialist` to pick the next node.
    draft_response : str
        Plain-text response drafted by whichever specialist ran.
        Read by `human_review` / `finalize_research` to produce the final message.
    """
    messages: Annotated[list, add_messages]
    next_agent: str
    draft_response: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def supervisor(state: State) -> dict:
    """
    Classify the user's request and decide which specialist should handle it.

    Uses structured output so the LLM must return a valid JSON object matching
    the schema — no free-text parsing needed.

    Parameters
    ----------
    state : State
        Current graph state; reads state["messages"][-1].content (latest user message).

    Returns
    -------
    dict
        {"next_agent": "research_agent" | "billing_agent"}
        This value is stored in State.next_agent and read by route_to_specialist().
    """
    user_msg = state["messages"][-1].content

    # with_structured_output() wraps the LLM to enforce a JSON schema.
    # The model MUST return {"next_agent": "research_agent" | "billing_agent"}.
    classification_llm = llm.with_structured_output(
        {
            "title": "RouteDecision",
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
    # result is a plain dict matching the schema above.
    return {"next_agent": result["next_agent"]}


def route_to_specialist(state: State) -> Literal["research_agent", "billing_agent"]:
    """
    Conditional-edge router: read the supervisor's decision and return the
    name of the node the graph should visit next.

    Parameters
    ----------
    state : State

    Returns
    -------
    str
        "research_agent" or "billing_agent" — must match a registered node name.
    """
    return state["next_agent"]


def research_agent(state: State) -> dict:
    """
    Specialist for factual / informational questions.
    Answers directly without a human approval gate.

    Parameters
    ----------
    state : State

    Returns
    -------
    dict
        {"draft_response": str}
        The plain-text answer; finalize_research will promote it to a message.
    """
    response = llm.invoke(state["messages"])
    return {"draft_response": response.content}


def billing_agent(state: State) -> dict:
    """
    Specialist for payment / refund questions.
    Drafts a response but does NOT send it yet — human_review gates the send.

    Parameters
    ----------
    state : State

    Returns
    -------
    dict
        {"draft_response": str}
        The proposed billing reply awaiting human approval.
    """
    response = llm.invoke(
        state["messages"]
        + [("system", "You are a billing specialist. Draft a response, but do not take any action yet.")]
    )
    return {"draft_response": response.content}


def human_review(state: State) -> dict:
    """
    Human-in-the-loop gate for billing responses.

    Calls interrupt() which PAUSES the graph and serialises the checkpoint to
    the SqliteSaver. The process can exit here; the state survives on disk.
    When a human later calls graph.invoke(Command(resume={...}), config) the
    graph resumes from this exact point with the provided decision payload.

    Parameters
    ----------
    state : State
        Reads state["draft_response"] to show the human what to review.

    Interrupt payload sent to the caller
    ------------------------------------
    {
        "question": str,   # prompt shown on a review dashboard
        "draft":    str    # the billing response awaiting approval
    }

    Resume payload expected (via Command(resume={...}))
    ---------------------------------------------------
    {"approved": bool}

    Returns
    -------
    dict
        If approved → {"messages": [("assistant", draft_response)]}
            The approved draft is appended to conversation history.
        If rejected → {"messages": [("assistant", "This request needs a human follow-up …")]}
            A fallback message is sent instead.
    """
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
    """
    Promote the research agent's draft into the conversation history.
    Research responses skip the human-review gate and go straight here.

    Parameters
    ----------
    state : State

    Returns
    -------
    dict
        {"messages": [("assistant", draft_response)]}
        Appended to state["messages"] by the add_messages reducer.
    """
    return {"messages": [("assistant", state["draft_response"])]}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

graph_builder = StateGraph(State)

# Register all nodes.
graph_builder.add_node("supervisor", supervisor)
graph_builder.add_node("research_agent", research_agent)
graph_builder.add_node("billing_agent", billing_agent)
graph_builder.add_node("human_review", human_review)
graph_builder.add_node("finalize_research", finalize_research)

# Every run begins at the supervisor which classifies the request.
graph_builder.add_edge(START, "supervisor")

# After classification, route to the appropriate specialist.
graph_builder.add_conditional_edges("supervisor", route_to_specialist)

# Research path: no money involved → no approval needed → straight to END.
graph_builder.add_edge("research_agent", "finalize_research")

# Billing path: money involved → mandatory human review before send.
graph_builder.add_edge("billing_agent", "human_review")

graph_builder.add_edge("finalize_research", END)
graph_builder.add_edge("human_review", END)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

# SqliteSaver writes the full graph checkpoint to a local .db file after every
# node execution.  Unlike MemorySaver, state survives process restarts — a
# human can approve a billing draft hours or days after the initial request.
# In production, swap this for PostgresSaver for multi-process / cloud durability.
_conn = sqlite3.connect("langgraph_part4_demo.db", check_same_thread=False)
checkpointer = SqliteSaver(_conn)

# compile() locks topology and attaches the checkpointer.
graph = graph_builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Demonstrates two execution paths through the graph:
      Path 1 — research question: supervisor → research_agent → finalize_research → END
      Path 2 — billing question:  supervisor → billing_agent → human_review (paused)
                                  → Command(resume) → human_review resumes → END

    graph.invoke() returns the full state dict.
    result["messages"][-1] is the final assistant message.

    graph.get_state(config) returns a StateSnapshot:
      .next   — tuple of node names the graph is waiting at (empty = finished)
      .tasks  — list of PendingWrite objects; for an interrupt, .tasks[0].interrupts
                holds the payload passed to interrupt()
    """
    print("--- Path 1: research question, no approval needed ---")
    config1 = {"configurable": {"thread_id": "demo-research-1"}}
    # supervisor classifies as "research_agent" → research_agent → finalize_research → END
    # Returns: full state with messages list ending in the assistant's answer.
    result1 = graph.invoke({"messages": [("user", "What's the difference between REST and GraphQL?")]}, config1)
    print(result1["messages"][-1].content)

    print("\n--- Path 2: billing question, pauses for human approval ---")
    config2 = {"configurable": {"thread_id": "demo-billing-1"}}
    # supervisor → billing_agent → human_review calls interrupt() and PAUSES here.
    # graph.invoke() returns a partial state (without a final assistant message yet).
    result2 = graph.invoke({"messages": [("user", "Can I get a refund for my last charge?")]}, config2)

    # graph.get_state() reads the persisted checkpoint from SQLite.
    # state.next is non-empty when the graph is paused waiting to resume.
    state = graph.get_state(config2)
    if state.next:  # non-empty means the graph is paused, waiting to resume
        # state.tasks[0].interrupts[0].value is the dict passed to interrupt().
        pending = state.tasks[0].interrupts[0].value
        print(f"[PAUSED — awaiting human decision] Draft to review: {pending['draft']}")

        # Simulate a human approving it. In a real app this comes from your
        # review dashboard, hours or days later — the SQLite file keeps this
        # conversation's state alive in the meantime.
        # Command(resume=...) injects the human's decision back into human_review().
        result2 = graph.invoke(Command(resume={"approved": True}), config2)
        print(f"[RESUMED] Final response: {result2['messages'][-1].content}")


if __name__ == "__main__":
    main()


"""
Validation Result (PASSED ✅ — live run 2026-08-31):

--- Path 1: research question, no approval needed ---
# REST vs GraphQL

**The core difference:** REST is an architectural style where the server defines
fixed resources and response shapes, while GraphQL is a query language where the
client specifies exactly what data it wants.

[... full comparison table with REST vs GraphQL trade-offs, caching, versioning,
type system, real-time support, and when to choose each — truncated for brevity]

--- Path 2: billing question, pauses for human approval ---
[PAUSED — awaiting human decision] Draft to review:
  Subject: Your Refund Request — Additional Information Needed
  Hi [Customer Name], Thank you for reaching out ...
  [draft requested clarification details; no action taken on account yet]

[RESUMED] Final response: [same approved draft sent to customer]

Verification:
  - Path 1 : supervisor → research_agent → finalize_research → END ✅
             (no human approval gate triggered)
  - Path 2 : supervisor → billing_agent → human_review (interrupt fired) ✅
             graph.get_state() returned state.next = ("human_review",) ✅
             Command(resume={"approved": True}) resumed the graph ✅
             final message present in result["messages"][-1] ✅
  - SQLite persistence (SqliteSaver) : checkpoint survived across invocations ✅
"""
