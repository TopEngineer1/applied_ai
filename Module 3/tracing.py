"""
Lesson 15 — Tracing and observability.

Lesson 14 gave us numbers for the whole eval set. But when one user says
"the bot got my question wrong", a number can't tell you WHICH step broke:
retrieval, reranking, the prompt, or the model.

A trace is a record of one run, step by step: what went in, what came out,
how long it took and what it cost. We build a tracer by hand first (about
30 lines), use it to find a real bug, then do the same thing in Langfuse to
see what a real tracing tool adds.

Setup:
    pip install -r requirements.txt     # from the repo root (includes langfuse)
    # .env in the repo root (see README):  OPENAI_API_KEY=sk-...
    # Optional, for v5: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL

Run:
    python tracing.py
"""

import json
import os
import time
from pathlib import Path

from retriever import (EVAL_SET, client, embed_all, heading, keyword_ranking, load_chunks, rerank,
                       rrf, vector_ranking)

MODEL = "gpt-4o-mini"
REFUSAL = "I can't find that in the Nimbus documentation."

# Lesson 14's prompt: the exact refusal line lets a string check spot refusals.
SYSTEM = f"""You are a support engineer for Nimbus, a payments platform.
Answer ONLY using the documentation provided in the user's message.
If the answer is not in the documentation, reply exactly:
"{REFUSAL}\""""

# USD per 1M tokens (input, output). Check current pricing.
PRICES = {"gpt-4o-mini": (0.15, 0.60), "text-embedding-3-small": (0.02, 0)}

TRACES_FILE = Path(__file__).parent / "traces.jsonl"  # one trace per line
TRACES_FILE.write_text("")  # start empty each run (production appends and rotates)

chunks = load_chunks()
chunk_vectors = embed_all([chunk["text"] for chunk in chunks])  # index build: once, untraced


def source_name(chunk):
    return f"{chunk['source']} · {heading(chunk)}"


# ----------------------------------------------------------------------
# v0 · The bug report: all we can see is the question and the answer
# ----------------------------------------------------------------------

print("\n===== v0 — a user's bug report =====\n")

BUG_QUESTION = "Can I turn off the settlement fence?"


def run_pipeline(question):
    """Lesson 14's pipeline, untraced: RRF top 20 -> rerank -> top 3 -> answer."""
    fused = rrf([keyword_ranking(chunks, question),
                 vector_ranking(chunks, chunk_vectors, embed_all([question])[0])])
    top = [chunk for score, chunk in rerank(question, fused[:20])[:3]]
    context = "\n\n---\n\n".join(chunk["text"] for chunk in top)
    response = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Documentation:\n\n{context}\n\nQuestion: {question}"}])
    return response.choices[0].message.content


print(f"Question: {BUG_QUESTION}")
print(f"Answer:   {run_pipeline(BUG_QUESTION)}")
print("\nThe docs DO answer this (ghost-charges.md, '## Disabling the fence'),")
print("and lesson 14 measured 0 over-refusals on the eval set. So which step")
print("failed? Did retrieval miss the chunk, did the reranker drop it, or did")
print("the model ignore it? From the outside, all three look the same.")


# ----------------------------------------------------------------------
# v1 · A tracer: record every step of one run
# ----------------------------------------------------------------------

llm_calls = []  # every OpenAI call since the last step was recorded


# Our rerank() lives in retriever.py and doesn't return its token usage. But
# it calls the same `client`, so we swap the client's methods for our own
# versions: each calls the original, writes down the tokens, and returns the
# response unchanged. Tracing libraries do exactly this for you (see v5).
original_create = client.chat.completions.create
original_parse = client.chat.completions.parse
original_embed = client.embeddings.create


def note_tokens(model, response):
    llm_calls.append({
        "model": model,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": getattr(response.usage, "completion_tokens", 0),  # 0 for embeddings
    })


def create_and_note(**kwargs):
    response = original_create(**kwargs)
    note_tokens(kwargs["model"], response)
    return response


def parse_and_note(**kwargs):
    response = original_parse(**kwargs)
    note_tokens(kwargs["model"], response)
    return response


def embed_and_note(**kwargs):
    response = original_embed(**kwargs)
    note_tokens(kwargs["model"], response)
    return response


client.chat.completions.create = create_and_note
client.chat.completions.parse = parse_and_note
client.embeddings.create = embed_and_note


def record(trace, name, started, input, output):
    """Add one finished step to the trace, with the model calls it made.

    Keep input and output small enough to read: chunk names, not whole chunks.
    The exception is the final prompt, which we keep in full.
    """
    trace["steps"].append({
        "step": name,
        "ms": round((time.perf_counter() - started) * 1000),
        "input": input,
        "output": output,
        "llm_calls": llm_calls.copy(),
    })
    llm_calls.clear()  # the next step starts with an empty list


def cost(llm_call):
    input_price, output_price = PRICES.get(llm_call["model"], (0, 0))  # unknown model: shown as $0
    return (llm_call["input_tokens"] * input_price + llm_call["output_tokens"] * output_price) / 1e6


def top_names(ranking):
    return [source_name(chunk) for score, chunk in ranking[:5]]


def answer(question):
    """The same pipeline as v0. After each step, record() what it did."""
    trace = {"question": question, "steps": []}
    llm_calls.clear()

    started = time.perf_counter()
    question_vector = embed_all([question])[0]
    record(trace, "embed question", started, input=question,
           output=f"a vector of {len(question_vector)} numbers")

    started = time.perf_counter()
    by_keyword = keyword_ranking(chunks, question)
    record(trace, "keyword search", started, input=question, output=top_names(by_keyword))

    started = time.perf_counter()
    by_vector = vector_ranking(chunks, chunk_vectors, question_vector)
    record(trace, "vector search", started, input="the question's vector",
           output=top_names(by_vector))

    started = time.perf_counter()
    fused = rrf([by_keyword, by_vector])
    record(trace, "rrf", started,
           input={"keyword": top_names(by_keyword), "vector": top_names(by_vector)},
           output=top_names(fused))

    started = time.perf_counter()
    reranked = rerank(question, fused[:20])
    record(trace, "rerank", started, input=[source_name(chunk) for score, chunk in fused[:20]],
           output=[f"{score:>2}  {source_name(chunk)}" for score, chunk in reranked[:5]])

    top = [chunk for score, chunk in reranked[:3]]
    context = "\n\n---\n\n".join(chunk["text"] for chunk in top)
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Documentation:\n\n{context}\n\nQuestion: {question}"}]
    started = time.perf_counter()
    response = client.chat.completions.create(model=MODEL, temperature=0, messages=messages)
    text = response.choices[0].message.content
    record(trace, "generate", started, input=messages, output=text)  # the exact prompt: evidence

    trace["answer"] = text
    with TRACES_FILE.open("a") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")
    return trace


print("\n===== v1 — the same question, recorded =====\n")

trace = answer(BUG_QUESTION)

print("Steps recorded: " + ", ".join(s["step"] for s in trace["steps"]))
print("\nOne step, exactly as saved in traces.jsonl:")
print(json.dumps(trace["steps"][0], indent=2, ensure_ascii=False))
print(f"\nAnswer: {trace['answer']}")
print("\nEvery step has the same five fields. Tracing records the run; it doesn't")
print("change it. But a pile of JSON is hard to read, so next we turn it into a table.")


# ----------------------------------------------------------------------
# v2 · Read the trace: which step failed?
# ----------------------------------------------------------------------

print("\n===== v2 — reading the trace =====\n")

print(f"{'step':<16}{'ms':>6}{'tokens':>8}{'cost':>11}   output (first item)")
for s in trace["steps"]:
    tokens = sum(c["input_tokens"] + c["output_tokens"] for c in s["llm_calls"])
    dollars = sum(cost(c) for c in s["llm_calls"])
    first = s["output"][0] if isinstance(s["output"], list) else s["output"] or ""
    print(f"{s['step']:<16}{s['ms']:>6}{tokens or '':>8}{f'${dollars:.6f}' if tokens else '':>11}   {first[:50]}")

steps = {s["step"]: s for s in trace["steps"]}
print("\nRerank, top 3 (these go to the model):")
for line in steps["rerank"]["output"][:3]:
    print(f"  {line}")

RIGHT_CHUNK = "ghost-charges.md · ## Disabling the fence"
right_text = next(c["text"] for c in chunks if source_name(c) == RIGHT_CHUNK)
prompt = steps["generate"]["input"][1]["content"]  # [0] is the system message
in_prompt = right_text in prompt
print(f"\nWas the whole '{RIGHT_CHUNK}' chunk in the prompt we sent? {in_prompt}")
if in_prompt:
    print("\nRetrieval and reranking did their job: the chunk with the answer was in")
    print("the prompt. The model had it and still refused. So the bug is in the")
    print("generation step, and the trace shows it.")
else:
    print("\nThis run, the chunk with the answer never reached the model, so this")
    print("time the bug is in retrieval or reranking. Check the rows above.")
print(f"(Trace saved to {TRACES_FILE.name}: open it, every input and output is there.)")


# ----------------------------------------------------------------------
# v3 · Replay the failing step from the saved trace
#
# The trace holds the exact messages, so we can re-send just that step:
# no retrieval, no reranking, and every attempt sees the same prompt.
# ----------------------------------------------------------------------

print("\n===== v3 — replay the generate step =====\n")

saved = json.loads(TRACES_FILE.read_text().splitlines()[-1])
saved_messages = next(s for s in saved["steps"] if s["step"] == "generate")["input"]

for attempt in range(1, 4):
    response = client.chat.completions.create(model=MODEL, temperature=0, messages=saved_messages)
    print(f"Replay {attempt}: {response.choices[0].message.content[:90]}")

# ask.py's prompt: same rules, but no exact refusal line to fall back on.
ASK_PY_SYSTEM = """You are a support engineer for Nimbus, a payments platform.
Answer ONLY using the documentation provided in the user's message.
If the answer is not in the documentation, say so."""

response = client.chat.completions.create(
    model=MODEL, temperature=0,
    messages=[{"role": "system", "content": ASK_PY_SYSTEM}, saved_messages[1]])
print(f"\nSame prompt, ask.py's system message:\n  {response.choices[0].message.content}")

print("\nWhat we showed: it refuses every time, so it isn't bad luck, and changing")
print("only the system message stops the refusal. The exact refusal line is")
print("implicated. WHY it triggers here is a guess we haven't tested: maybe the")
print("honest answer ('there's a flag, but don't use it in production') reads")
print("as not quite an answer, and the exact line is an easy way out.")
print("\nAnd stopping the refusal doesn't make the new answer right. Read it,")
print("and judge it the way lesson 14 did. Re-run lesson 14's checks before")
print("shipping, too: the exact line is what let a string check spot refusals.")


# ----------------------------------------------------------------------
# v4 · Observability: many traces, read together
#
# One trace answers "what happened here?". Many traces answer "where do
# time and money go?" and "is something going wrong right now?".
# ----------------------------------------------------------------------

print("\n===== v4 — 20 eval questions plus the bug report, traced =====\n")

print("Look at what our bug did NOT do: no exception, HTTP 200, normal latency,")
print("a well-formed sentence. Error rates, status codes and p99 latency would")
print("all say everything is fine. In an LLM app the failures that matter don't")
print("throw, so you have to record what each step saw and said.\n")

traces = [answer(case["question"]) for case in EVAL_SET] + [trace]

print(f"{'step':<16}{'avg ms':>8}{'max ms':>8}{'% of time':>11}{'cost':>11}")
total_ms = sum(s["ms"] for t in traces for s in t["steps"])
for name in [s["step"] for s in trace["steps"]]:
    rows = [s for t in traces for s in t["steps"] if s["step"] == name]
    ms = [s["ms"] for s in rows]
    dollars = sum(cost(c) for s in rows for c in s["llm_calls"])
    print(f"{name:<16}{sum(ms) / len(ms):>8.0f}{max(ms):>8}{sum(ms) / total_ms:>11.0%}{f'${dollars:.5f}':>11}")

slowest = max(traces, key=lambda t: sum(s["ms"] for s in t["steps"]))
refusals = [t["question"] for t in traces if REFUSAL in t["answer"]]  # as in lesson 14
print(f"\nSlowest run: {sum(s['ms'] for s in slowest['steps'])} ms, \"{slowest['question']}\"")
print(f"Refusals: {len(refusals)} of {len(traces)}")
for question in refusals:
    print(f"  {question}")

api_ms = sum(s["ms"] for t in traces for s in t["steps"] if s["llm_calls"])
print(f"\nSteps that call an API take {api_ms / total_ms:.1%} of the time; searching our")
print("46 chunks takes a few milliseconds. To make this faster or cheaper, look")
print("at the API calls first, starting with the biggest row. (The cost column")
print("is answering 21 questions. Embedding all 46 chunks happened once at")
print("startup, before tracing was on, so it isn't here: size both for production.)")
print("\nIn production you'd watch numbers like the refusal rate over time.")
no_answer = [case["question"] for case in EVAL_SET if case["evidence"] is None]
expected = sum(question in no_answer for question in refusals)
print(f"{expected} of these {len(refusals)} refusals are the no-answer questions, which should")
print("refuse. If the rate jumps, open a few of those traces and look inside.")
print("\nYou can't read, or judge, every trace. Lesson 14's judge is another model")
print("call per answer, so in production you sample: a small share of all")
print("traffic, plus every trace a cheap check flags (a refusal, a thumbs-down).")


# ----------------------------------------------------------------------
# v5 · The same, with a real tracing tool (Langfuse)
#
# Langfuse records the same kind of trace, but stores it, shows it as a
# timeline in a web UI, and lets you search and filter across thousands of
# runs. It's open source; the cloud version has a free tier. Others do the
# same job: LangSmith, Arize Phoenix, Braintrust, or OpenTelemetry directly.
# ----------------------------------------------------------------------

print("\n===== v5 — Langfuse =====\n")

if not os.getenv("LANGFUSE_PUBLIC_KEY"):
    print("Skipped: no LANGFUSE_PUBLIC_KEY in .env. To try it:")
    print("  1. Sign up at https://cloud.langfuse.com and create a project")
    print("  2. Copy its keys into .env (see .env.example)")
    print("  3. Run this script again")
else:
    # Remove our swapped-in methods so the client's own come back; Langfuse
    # then adds its own recording to them.
    del client.chat.completions.create
    del client.chat.completions.parse
    del client.embeddings.create

    import langfuse.openai  # noqa: F401  wraps the OpenAI SDK: every call is recorded
    from langfuse import get_client, observe

    # @observe turns a function into a step: inputs, output and timing are
    # recorded, and calls made inside it are nested under it.
    @observe(as_type="retriever")
    def retrieve(question):
        fused = rrf([keyword_ranking(chunks, question),
                     vector_ranking(chunks, chunk_vectors, embed_all([question])[0])])
        return fused[:20]  # Langfuse saves these 20 chunks as the step's output

    observed_rerank = observe(name="rerank")(rerank)  # same as @observe, for an imported function

    @observe()
    def answer_with_langfuse(question):
        candidates = retrieve(question)
        top = [chunk for score, chunk in observed_rerank(question, candidates)[:3]]
        context = "\n\n---\n\n".join(chunk["text"] for chunk in top)
        response = client.chat.completions.create(
            model=MODEL, temperature=0,
            messages=[{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": f"Documentation:\n\n{context}\n\nQuestion: {question}"}])
        return response.choices[0].message.content

    langfuse_client = get_client()
    langfuse_client.auth_check()  # stops with a clear error if the keys or host are wrong
    print(f"Answer: {answer_with_langfuse(BUG_QUESTION)}")
    langfuse_client.flush()  # traces are sent in the background; send them now
    print("\nOpen Langfuse > Tracing. The trace shows retrieve, rerank and the final")
    print("answer, and inside them every OpenAI call with its full prompt, tokens and")
    print("cost. The model call inside rerank() is recorded without changing rerank().")


# ----------------------------------------------------------------------
# The loop this lesson is really about
# ----------------------------------------------------------------------

print("\n===== The takeaway =====\n")
print("Lesson 14's eval set scored 0 over-refusals. A trace from one bug report")
print("found one anyway. That's the loop: production traces surface failures,")
print("each failure becomes a new eval case, and the eval set catches it from")
print("then on. Next step for us: add \"Can I turn off the settlement fence?\"")
print("to the eval set, then change the prompt and measure.")


# ----------------------------------------------------------------------
# Not in this lesson (on purpose)
#
# - Traces hold users' questions and your docs. In production, decide what
#   you're allowed to store, redact personal data, and sample.
# - Stale or wrong sources: a grounded answer from an outdated
#   doc is still wrong (docs/deprecated/).                    Lesson 16.
# ----------------------------------------------------------------------
