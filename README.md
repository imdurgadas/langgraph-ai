# Running the code from this series

All code samples in Parts 2–5 use **OpenRouter** as the model provider (instead of calling a provider's API directly), via LangChain's OpenAI-compatible client pointed at OpenRouter's endpoint. This means the same code can run against almost any model available on OpenRouter just by changing one string.

## 1. Install dependencies

```bash
pip install langgraph langchain-openai langchain-core
```

## 2. Set your OpenRouter API key

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

Get a key at https://openrouter.ai/keys.

## 3. Model configuration

Every script reads the model name from an environment variable, defaulting to `stealth/ox-alpha`:

```bash
export OPENROUTER_MODEL="stealth/ox-alpha"
```

**About `stealth/ox-alpha`:** this is one of OpenRouter's **stealth models** — a reasoning model built for coding and sustained agentic work, with a 1M-token context window, hosted anonymously by a third-party provider that hasn't been publicly disclosed. Two practical things follow from that:

- Prompts and completions are retained by the underlying (anonymous) provider under OpenRouter's [Stealth Model Terms](https://openrouter.ai/terms/stealth) — not used for training, but not identical to a named provider's standard data policy either. Don't route real customer PII through a stealth model in production without checking those terms against your own data-handling requirements.
- Stealth/preview slugs are made available at OpenRouter's discretion and can be rotated, rate-limited, or removed without much notice. Check **https://openrouter.ai/stealth/ox-alpha** before relying on it for anything long-lived, and if it's unavailable, just point `OPENROUTER_MODEL` at any current model slug instead — nothing else in the code changes:

```bash
export OPENROUTER_MODEL="openai/gpt-4o-mini"
# or
export OPENROUTER_MODEL="anthropic/claude-sonnet-4.5"
# or
export OPENROUTER_MODEL="google/gemini-2.5-flash"
```

Nothing else in the code needs to change — that's the point of routing through OpenRouter's unified API instead of a single provider's SDK.

## 4. Shared model client

Every script builds its LLM client the same way, via `langchain_openai.ChatOpenAI` pointed at OpenRouter's base URL:

```python
import os
from langchain_openai import ChatOpenAI

def get_llm(model_env_var: str = "OPENROUTER_MODEL", default_model: str = "stealth/ox-alpha", **kwargs) -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ.get(model_env_var, default_model),
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            # OpenRouter uses these optional headers for its public leaderboard/analytics — safe to leave as-is
            "HTTP-Referer": "https://example.com",
            "X-Title": "LangGraph Series Examples",
        },
        **kwargs,
    )
```

This `get_llm()` helper is duplicated at the top of each script below so every file in this series is copy-paste runnable on its own, without needing a shared package.

## Files in this folder

| File | Corresponds to |
|---|---|
| `part2_basic_chatbot.py` | Part 2 — Core Building Blocks |
| `part3_tool_agent.py` | Part 3 — Tool-Using Agents |
| `part4_advanced_patterns.py` | Part 4 — Advanced Patterns (multi-agent, human-in-the-loop, persistence) |
| `part5_support_agent.py` | Part 5 — Real-World Case Study |

Each file has a `if __name__ == "__main__":` block at the bottom, so you can run it directly, e.g.:

```bash
python part2_basic_chatbot.py
```
