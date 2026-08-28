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
from langgraph.graph.message import add_messages   # reducer that APPENDS messages instead of overwriting
from langgraph.checkpoint.memory import MemorySaver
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
        Name of the environment variable that holds the model slug to use.
        Defaults to "OPENROUTER_MODEL".
    default_model : str
        Fallback model slug used when the env variable is not set.
    **kwargs
        Any additional keyword arguments forwarded verbatim to ChatOpenAI
        (e.g. temperature=0, streaming=True).

    Returns
    -------
    ChatOpenAI
        A configured LLM client ready to call OpenRouter.
        Raises KeyError at construction time if OPENROUTER_API_KEY is missing
        from the environment.

    How it works
    ------------
    LangChain's ChatOpenAI is OpenAI-SDK–compatible; pointing base_url at
    OpenRouter lets it reach any model OpenRouter hosts (OpenAI, Anthropic,
    Google, open-source, etc.) with no other code changes.
    """
    return ChatOpenAI(
        model=os.environ.get(model_env_var, default_model),
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            # OpenRouter uses these optional headers for its public
            # leaderboard / analytics — safe to leave as-is or customise.
            "HTTP-Referer": "https://example.com",
            "X-Title": "LangGraph Series Examples",
        },
        **kwargs,
    )


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class State(TypedDict):
    """
    The shared state object that flows through every node in this graph.

    Fields
    ------
    messages : list[BaseMessage]
        Conversation history.  The `add_messages` reducer means each node
        that returns {"messages": [...]} APPENDS to this list rather than
        replacing it — so older turns are never lost.
    """
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

# Build one shared LLM client for the whole module.
llm = get_llm()


def chatbot(state: State) -> dict:
    """
    The single graph node: calls the LLM with the full conversation history
    and returns its reply.

    Parameters
    ----------
    state : State
        Current graph state; only `messages` is read.

    Returns
    -------
    dict
        {"messages": [AIMessage]}
        The `add_messages` reducer will append the new AIMessage to
        state["messages"] automatically.
    """
    return {"messages": [llm.invoke(state["messages"])]}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

graph_builder = StateGraph(State)

# Register the node — the string "chatbot" is the node's unique name in the graph.
graph_builder.add_node("chatbot", chatbot)

# START → chatbot: every run begins here.
graph_builder.add_edge(START, "chatbot")

# chatbot → END: after the LLM replies there's nothing more to do; the graph exits.
graph_builder.add_edge("chatbot", END)


# ---------------------------------------------------------------------------
# Checkpointer / persistence
# ---------------------------------------------------------------------------

# MemorySaver keeps conversation state in a Python dict (in-process RAM).
# It is fine for local demos and automated tests, but state is lost when
# the process exits.  For production / cross-process durability see Part 4
# (SqliteSaver) or Part 4's "why Postgres" discussion (PostgresSaver).
memory = MemorySaver()

# compile() locks the graph topology and attaches the checkpointer.
# Returns a CompiledStateGraph that exposes .invoke(), .stream(), etc.
graph = graph_builder.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Demonstrates that MemorySaver isolates conversation history by thread_id.

    Each call to graph.invoke() does the following:
      1. Loads the previous checkpoint for the given thread_id (if any).
      2. Appends the new user message to state["messages"].
      3. Runs the chatbot node (LLM call).
      4. Saves the updated state back to the checkpointer.
      5. Returns the full, updated state dict.

    result["messages"][-1] is always the most recent AIMessage reply.
    """
    # thread_id acts as a session / conversation key.
    # Two calls sharing the same thread_id see the same history.
    config = {"configurable": {"thread_id": "demo-user-1"}}

    print("--- Turn 1 ---")
    # Returns: {"messages": [HumanMessage("Hi, I'm Sam."), AIMessage(...)]}
    result1 = graph.invoke({"messages": [("user", "Hi, I'm Sam.")]}, config)
    print(result1["messages"][-1].content)

    print("\n--- Turn 2 (same thread_id, should remember the name) ---")
    # The checkpointer replays Turn 1 messages first, so the LLM sees full context.
    # Returns: {"messages": [HumanMessage, AIMessage, HumanMessage("What's my name?"), AIMessage(...)]}
    result2 = graph.invoke({"messages": [("user", "What's my name?")]}, config)
    print(result2["messages"][-1].content)

    print("\n--- Turn 3 (different thread_id, should NOT know the name) ---")
    # A fresh thread_id means an empty checkpoint — no prior history.
    other_config = {"configurable": {"thread_id": "demo-user-2"}}
    result3 = graph.invoke({"messages": [("user", "What's my name?")]}, other_config)
    print(result3["messages"][-1].content)


if __name__ == "__main__":
    main()
