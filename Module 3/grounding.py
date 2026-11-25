"""
Lesson 16 — Hallucination and grounding.

A hallucination is a confident answer that isn't backed by anything. Our
chatbot is "grounded": it may only answer from the chunks we retrieve. This
lesson tests how far that protects us:

  - questions the docs don't answer at all,
  - questions where the chunks look relevant but lack the detail, and
  - chunks that are themselves wrong, because a stale doc got into the index.

Then we make the model show its evidence: exact quotes we can check in code.

Setup:
    pip install -r requirements.txt     # from the repo root
    # .env in the repo root (see README):  OPENAI_API_KEY=sk-...

Run:
    python grounding.py
"""

import re

from pydantic import BaseModel

from retriever import (DOCS_FOLDER, EVAL_SET, client, embed_all, heading, judge, load_chunks,
                       section_chunks_with_title, top_chunks)

MODEL = "gpt-4o-mini"
REFUSAL = "I can't find that in the Nimbus documentation."

# Lesson 14's prompt: strict, with an exact refusal line.
SYSTEM = f"""You are a support engineer for Nimbus, a payments platform.
Answer ONLY using the documentation provided in the user's message.
If the answer is not in the documentation, reply exactly:
"{REFUSAL}\""""

# ask.py's prompt: same rule, but the model words its own "not in the docs".
ASK_PY_SYSTEM = """You are a support engineer for Nimbus, a payments platform.
Answer ONLY using the documentation provided in the user's message.
If the answer is not in the documentation, say so."""

chunks = load_chunks()
chunk_vectors = embed_all([chunk["text"] for chunk in chunks])


def ask(question, top, system=SYSTEM):
    context = "\n\n---\n\n".join(chunk["text"] for chunk in top)
    response = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": f"Documentation:\n\n{context}\n\nQuestion: {question}"}])
    return response.choices[0].message.content


def bare_answer(question):
    """The model on its own: no retrieval, no docs."""
    return client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": "You are a support engineer for Nimbus, a payments platform."},
                  {"role": "user", "content": question}]).choices[0].message.content


def print_claims(claims):
    for claim in claims:
        print(f"   {'✓' if claim.supported else '✗'}  {claim.text}")


# ----------------------------------------------------------------------
# v0 · Without grounding, the model makes things up
# ----------------------------------------------------------------------

print("\n===== v0 — the same questions, without and with our docs =====")

# Three questions our docs can't answer, and one they can (NBS-409).
for question in ["Does Nimbus support Apple Pay?", "What is Nimbus's uptime SLA?",
                 "What does error NBS-404 mean?", "What does error NBS-409 mean?"]:
    bare = bare_answer(question)
    grounded = ask(question, top_chunks(question, chunks, chunk_vectors))
    print(f"\n{question}")
    print(f"  no docs:   {' '.join(bare.split())[:150]}...")
    print(f"  grounded:  {grounded[:150]}")

print("\nNimbus is made up, so nothing the model says about it without our docs")
print("can be true. Read the 'no docs' answers anyway: specific, confident and")
print("helpful in tone. That's what a hallucination looks like. It isn't")
print("random noise; it's the most plausible-sounding answer.")
print("\nWith the docs and a strict prompt, it refuses what the docs don't")
print("cover and gets NBS-409 right. Grounding is the main defence. Now let's")
print("see where it leaks.")


# ----------------------------------------------------------------------
# v1 · The danger zone: the docs cover the topic, not the detail
#
# Here retrieval brings back chunks that look relevant, so the model is
# most tempted to fill in the rest itself.
# ----------------------------------------------------------------------

print("\n===== v1 — questions the docs only half answer =====")


GAP_QUESTIONS = [
    "What HTTP status code does NBS-409 return?",      # docs never give one
    "How do I verify a webhook signature in Python?",  # docs name HMAC-SHA256, show no code
    "How long does a refund take for a debit card?",   # docs never mention card types
]
ANSWERED_QUESTION = "What's the maximum refund amount?"  # docs DO say: up to the original amount

for question in GAP_QUESTIONS + [ANSWERED_QUESTION]:
    top = top_chunks(question, chunks, chunk_vectors)
    strict = ask(question, top)
    print(f"\n{question}")
    print(f"  no docs:          {' '.join(bare_answer(question).split())[:110]}...")
    print(f"  strict prompt:    {' '.join(strict.split())[:110]}")
    print(f"  ask.py's prompt:  {' '.join(ask(question, top, ASK_PY_SYSTEM).split())[:110]}")

print("\nThe first three are gaps. Without docs, the model guesses, and some")
print("guesses are sensible (409 for NBS-409?) but they're still guesses. With")
print("the docs, both prompts mostly say the docs don't cover it. In our tests,")
print("grounded gpt-4o-mini rarely filled a gap with these docs. Once in a while")
print("ask.py's prompt adds a small leap, like 'regardless of card type'. Rare")
print("isn't never: that's what lesson 14's judge, run on samples, is for.")
if REFUSAL in strict:
    print("\nThe last question IS answered by the docs, and the strict prompt")
    print("refused it. That's the trade-off: strictness cuts gap-filling and adds")
    print("over-refusals (lesson 15). Neither prompt is free, so measure both.")
else:
    print("\nThe last question IS answered by the docs. The strict prompt answered")
    print("it this run, but in our tests it often refuses: strictness cuts")
    print("gap-filling and adds over-refusals (lesson 15). Measure both.")


# ----------------------------------------------------------------------
# v2 · Grounded but wrong: a stale doc in the index
#
# docs/deprecated/ holds v3 of the retry ladder, replaced in April 2026.
# Its title says "deprecated", which is unusually helpful. Most stale pages
# look exactly like current ones, so we index a copy with a plain title.
# Its **Status:** line still says DEPRECATED, in the header at the top.
# ----------------------------------------------------------------------

print("\n===== v2 — a stale doc gets into the index =====\n")

docs = {path.name: path.read_text() for path in sorted(DOCS_FOLDER.glob("*.md"))}
old_text = (DOCS_FOLDER / "deprecated" / "retry-ladder-v3.md").read_text()
docs["retry-ladder-v3.md"] = old_text.replace("# The Decay Ladder (v3, deprecated)", "# The Decay Ladder")


def build_index(docs):
    """Chunk every doc by heading (lesson 12) and embed the chunks."""
    index_chunks = []
    for source, text in docs.items():
        index_chunks += section_chunks_with_title(source, text)
    return index_chunks, embed_all([chunk["text"] for chunk in index_chunks])


stale_chunks, stale_vectors = build_index(docs)

STALE_QUESTION = "Does promotion reset the attempt counter?"  # v3: yes. Current v4: no.
stale_top = top_chunks(STALE_QUESTION, stale_chunks, stale_vectors)
stale_answer = ask(STALE_QUESTION, stale_top)
stale_claims = judge(stale_answer, [c["text"] for c in stale_top])

print(f"Question: {STALE_QUESTION}")
print(f"Chunks:   {', '.join(c['source'] + ' ' + heading(c) for c in stale_top)}")
print(f"Answer:   {stale_answer}")
print("Lesson 14's judge:")
print_claims(stale_claims)

if stale_answer.lower().startswith("yes"):
    print("\nWrong: the current doc says promotion carries the counter forward.")
    print("But nothing invented anything. The model quoted a real doc, and the")
    print("judge is right that the answer is supported by the chunks. Grounded")
    print("means 'backed by the chunks', not 'true'. If the chunks are stale, a")
    print("perfectly grounded answer is still wrong.")
else:
    print("\nThis run the model went with the current doc, but both versions")
    print("reached the prompt, so it was a coin toss. Run it again, or look at")
    print("the chunks above: the stale one is in there.")

# The fix belongs at indexing time: the header says what's current.
# Chunking cuts the **Status:** line away from the sections below it, so
# read it per doc, before chunking.


def doc_status(text):
    match = re.search(r"\*\*Status:\*\* (.+)", text)
    return match.group(1) if match else "unknown"


print("\nStatus line of each doc:")
for source, text in docs.items():
    print(f"  {source:<22} {doc_status(text)}")

current_docs = {source: text for source, text in docs.items() if doc_status(text) == "Current"}
current_chunks, current_vectors = build_index(current_docs)
fixed_answer = ask(STALE_QUESTION, top_chunks(STALE_QUESTION, current_chunks, current_vectors))
print(f"\nIndex only the 'Current' docs ({len(current_docs)} of {len(docs)}), and ask again:")
print(f"  {fixed_answer}")

print("\nIf you must keep old docs searchable (for audits, say), put the status")
print("into every chunk's text instead, the way lesson 12 added the title. Our")
print("real v3 doc does that by accident: its title says 'deprecated', and with")
print("that title the model notices and says which version is current.")


# ----------------------------------------------------------------------
# v3 · Make the model show its evidence
#
# Ask for exact quotes first, then an answer built only from them. A quote
# is easy to check in code: it's in the chunks or it isn't. No judge call.
# ----------------------------------------------------------------------

print("\n===== v3 — answers with quotes we can check =====\n")


class QuotedAnswer(BaseModel):
    quotes: list[str]  # copied word for word from the documentation
    answer: str


QUOTE_SYSTEM = f"""You are a support engineer for Nimbus, a payments platform.
First copy, word for word, the sentences from the documentation that answer the question.
Then answer using ONLY what those quotes say.
If no sentence answers it, return no quotes and answer exactly:
"{REFUSAL}\""""


def ask_with_quotes(question, top):
    context = "\n\n---\n\n".join(chunk["text"] for chunk in top)
    response = client.chat.completions.parse(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": QUOTE_SYSTEM},
                  {"role": "user", "content": f"Documentation:\n\n{context}\n\nQuestion: {question}"}],
        response_format=QuotedAnswer)
    return response.choices[0].message.parsed


def words(text):
    """Compare words, not formatting: drop markdown, line breaks and end punctuation."""
    return " ".join(text.replace("**", "").replace("`", "").split()).rstrip(".:,;")


def quote_is_real(quote, top):
    return words(quote) in words("\n".join(chunk["text"] for chunk in top))


FENCE_QUESTION = "Can I turn off the settlement fence?"  # lesson 15's over-refusal
real = total = refused_right = over_refused = 0
for case in EVAL_SET + [{"question": FENCE_QUESTION, "evidence": "fence_override"}]:
    top = top_chunks(case["question"], chunks, chunk_vectors)
    result = ask_with_quotes(case["question"], top)
    real += sum(quote_is_real(quote, top) for quote in result.quotes)
    total += len(result.quotes)
    refused = REFUSAL in result.answer
    if case["evidence"] is None:
        refused_right += refused
    else:
        over_refused += refused
    if case["question"] == FENCE_QUESTION:
        fence_answer = result.answer

no_answer = sum(case["evidence"] is None for case in EVAL_SET)
answerable = len(EVAL_SET) + 1 - no_answer  # + 1: the fence question
print(f"Quotes found word for word in the chunks: {real}/{total}")
print(f"Correct refusals: {refused_right}/{no_answer}   Over-refusals: {over_refused}/{answerable}")
print(f"\nLesson 15's fence question: {fence_answer}")

# What the check catches: support that doesn't exist.
nbs409_top = top_chunks("What does error NBS-409 mean?", chunks, chunk_vectors)
invented = "Nimbus automatically retries the attempt after 30 seconds."
print(f"\nAn invented quote: \"{invented}\"\n  real? {quote_is_real(invented, nbs409_top)}")

# What it can't catch: a real quote from a stale doc.
stale_result = ask_with_quotes(STALE_QUESTION, stale_top)
print(f"\nv2's stale index, with quotes: {stale_result.answer}")
for quote in stale_result.quotes:
    print(f"  real? {quote_is_real(quote, stale_top)}  \"{quote[:80]}\"")

print("\nQuotes prove the words exist in the chunks. They don't prove the chunk")
print("is current, or that the answer follows from the quote. And quoting")
print("tends to make answers shorter and more literal, which can drop useful")
print("detail: read a few, and re-run lesson 14's checks before switching.")


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------

print("\n===== Four ways to get a confident wrong answer, and what catches each =====\n")
print(f"{'problem':<34}{'defence':<40}")
print(f"{'no docs: invents an answer':<34}{'retrieval + a grounding prompt (v0)':<40}")
print(f"{'fills a gap in the docs':<34}{'grounding prompt, judge on samples (v1)':<40}")
print(f"{'stale doc in the index':<34}{'check doc status when indexing (v2)':<40}")
print(f"{'cites support that is not there':<34}{'exact quotes, checked in code (v3)':<40}")


# ----------------------------------------------------------------------
# Not in this lesson (on purpose)
#
# - Docs that disagree with each other (not just old vs new): e.g. one doc
#   says fence_override needs platform-team approval, another says it must
#   never be enabled in production. Asking the model to "point out
#   conflicts" didn't reliably work in our tests: it merged them.
# - Fine-tuning or larger models to reduce hallucination.
# ----------------------------------------------------------------------
