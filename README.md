# Running the code from this series

All code samples in Parts 2–5 use **OpenRouter** as the model provider (instead of calling a provider's API directly), via LangChain's OpenAI-compatible client pointed at OpenRouter's endpoint. This means the same code can run against almost any model available on OpenRouter just by changing one string.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Configure your environment

Copy the example env file and fill in your values:

```bash
cp .env.example .env
```

Then edit `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-...        # required — get a key at https://openrouter.ai/keys
OPENROUTER_MODEL=stealth/ox-alpha      # main model (Parts 2–5)
OPENROUTER_FAST_MODEL=stealth/ox-alpha # classification model (Part 5 only — use a cheaper slug in production)
```

`.env` is listed in `.gitignore` so your key is never committed.

## 3. Run a script

Each file is self-contained and has a `if __name__ == "__main__":` block, so you can run it directly:

```bash
python part2_basic_chatbot.py
```

## 4. Model configuration

Every script reads the model name from `.env` (via `python-dotenv`), defaulting to `stealth/ox-alpha` if the variable is absent.

**About `stealth/ox-alpha`:** this is one of OpenRouter's **stealth models** — a reasoning model built for coding and sustained agentic work, with a 1M-token context window, hosted anonymously by a third-party provider that hasn't been publicly disclosed. Two practical things follow from that:

- Prompts and completions are retained by the underlying (anonymous) provider under OpenRouter's [Stealth Model Terms](https://openrouter.ai/terms/stealth) — not used for training, but not identical to a named provider's standard data policy either. Don't route real customer PII through a stealth model in production without checking those terms against your own data-handling requirements.
- Stealth/preview slugs are made available at OpenRouter's discretion and can be rotated, rate-limited, or removed without much notice. Check **https://openrouter.ai/stealth/ox-alpha** before relying on it for anything long-lived, and if it's unavailable, just point `OPENROUTER_MODEL` at any current model slug instead — nothing else in the code changes:

```env
OPENROUTER_MODEL=openai/gpt-4o-mini
# or
OPENROUTER_MODEL=anthropic/claude-sonnet-4.5
# or
OPENROUTER_MODEL=google/gemini-2.5-flash
```

Nothing else in the code needs to change — that's the point of routing through OpenRouter's unified API instead of a single provider's SDK.

## 5. Shared model client

Every script builds its LLM client the same way, via `langchain_openai.ChatOpenAI` pointed at OpenRouter's base URL:

```python
import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()  # reads .env into os.environ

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
```

This `get_llm()` helper is duplicated at the top of each script so every file is copy-paste runnable on its own, without needing a shared package.

## Files in this repo

| File | Corresponds to |
|---|---|
| `part2_basic_chatbot.py` | Part 2 — Core Building Blocks |
| `part3_tool_agent.py` | Part 3 — Tool-Using Agents |
| `part4_advanced_patterns.py` | Part 4 — Advanced Patterns (multi-agent, human-in-the-loop, persistence) |
| `part5_support_agent.py` | Part 5 — Real-World Case Study |
