# Applied AI

Hands-on Python demos for the Applied AI course. Each module is a folder of
short, runnable scripts that show one concept at a time using real API calls.

## Modules

### Module 1: LLM Fundamentals

| Script | What it shows |
| --- | --- |
| `tokens.py` | How text is split into tokens with `tiktoken`, why English and Hindi cost different amounts, and how token counts turn into price. |
| `embeddings.py` | Turning text into vectors with `text-embedding-3-small` and comparing meaning with cosine similarity. |
| `context_window.py` | What a context window is, how input and output share it, and what happens when you go over the limit. |
| `promp_cache.py` | How OpenAI prompt caching makes repeated long prompts cheaper and faster. |

### Module 2: Building with LLMs

| Script | What it shows |
| --- | --- |
| `prompt_engineering.py` | Building a prompt one layer at a time (context, constraints, output format, examples), and why asking for JSON is not the same as getting it. |
| `structured_output.py` | Going from asking for JSON to enforcing it: retries, JSON mode, strict JSON schemas, and Pydantic, plus the cases where even strict mode breaks. |
| `why_rag.py` | Why RAG exists: pasting every document vs. retrieving one with keyword search, what each costs, and grounding the model so it says "I don't know". |
| `chunking.py` | Cutting documents into chunks (fixed-size, overlapping, by heading, with the title carried in) and how a bad cut breaks the answer. |
| `vector_search.py` | Retrieval by meaning: embedding chunks, brute-force cosine search, top-k, when you actually need a vector database, and where keyword search still wins. |

### Module 3: Evaluating and Improving Retrieval

Continues the Nimbus chatbot from Module 2, with the same docs.

| Script | What it shows |
| --- | --- |
| `eval_retrieval.py` | Measuring retrieval instead of eyeballing it: an eval set, recall@k and rank, and one table comparing keyword vs. embeddings, chunking strategies and k. |
| `hybrid_search.py` | Combining keyword and vector search (union, score averaging, Reciprocal Rank Fusion) and reranking with gpt-4o-mini and with Cohere's reranker, each measured with lesson 12's eval set. Uses `retriever.py`, the shared retrieval code from earlier lessons. |
| `eval_answers.py` | Evaluating generated answers: free string checks first (including over-refusal), then a claim-level groundedness judge, calibrated against hand labels, with its biases measured. Uses `answers.json`, the saved answers being judged. |
| `tracing.py` | Tracing one run step by step: a hand-built tracer that records each step's inputs, output, time and token cost, used to find a real over-refusal, then many traces read together, then the same in Langfuse. Writes `traces.jsonl`. |
| `grounding.py` | Hallucination and grounding: what the model invents without docs, how it handles questions the docs only half answer, a stale doc that makes a grounded answer wrong (and filtering by doc status), and answers with exact quotes checked in code. |
| `ask.py` | The finished RAG chatbot: hybrid retrieval, reranking and a grounded prompt in about 30 lines, built on `retriever.py`. Type a question about the Nimbus docs. |

### Module 4: Agents

Gives the Nimbus chatbot tools: functions it can ask our code to run.

| Script | What it shows |
| --- | --- |
| `tool_use.py` | Tool use (function calling): describing a function to the model, reading its tool call, running it and sending the result back, parallel calls and `tool_choice`, and what happens when a call fails, including strict schemas with Pydantic. |
| `agent_loop.py` | Controlling the agent loop: running tools until the model answers, a step limit for a runaway (a buggy paginated API), wrapping up with what it found when the limit is hit, catching tool failures (retry in code, then report the error), and an approval gate before a tool that moves money. |
| `agent_memory.py` | Agent memory and context: what each call sees across a multi-turn conversation. Full history, trimming, structured state, summarising, and keeping tool results, compared by context size in tokens and by whether a refund status that changed mid-conversation gets looked up again or answered stale from memory. |

More modules will be added as the course progresses.

## Setup

Requires Python 3.10+.

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies (shared by all modules)
pip install -r requirements.txt

# 3. Add your OpenAI API key
cp .env.example .env             # then edit .env and paste your key
```

Module 3's `hybrid_search.py` also needs a `COHERE_API_KEY` in `.env`. A free
trial key from https://dashboard.cohere.com/api-keys is enough. `tracing.py`
can also send traces to Langfuse if you add its keys (optional; see
`.env.example`).

`.env` is listed in `.gitignore`, so your key is never committed. Only
`.env.example`, which holds a placeholder value, is tracked.

## Running a demo

```bash
cd "Module 1"
python tokens.py
```

The demos call the OpenAI API, so running them uses a small amount of credit
on your account.

## Project structure

```
applied_ai/
├── Module 1/          # one folder per module
├── requirements.txt   # shared dependencies
├── .env               # your API key (not committed)
└── README.md
```

When adding a module, create a new `Module N/` folder. Add any new packages to
the root `requirements.txt`.
