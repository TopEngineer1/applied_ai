"""
Lesson 14 — Evaluating answers.

Lesson 12 could check retrieval with a for-loop because we knew which chunk
should come back. Answers are harder: many different sentences are all
correct, so there's no single string to compare against.

This lesson is about how far we get WITHOUT a model, and what it takes to
trust one when we finally need it.

Setup:
    pip install -r requirements.txt     # from the repo root
    # .env in the repo root (see README):  OPENAI_API_KEY=sk-...

Run:
    python eval_answers.py
"""

import json
from pathlib import Path

from pydantic import BaseModel

from retriever import (EVAL_SET, client, embed_all, heading, keyword_ranking, load_chunks, rerank,
                       rrf, vector_ranking)

MODEL = "gpt-4o-mini"
REFUSAL = "I can't find that in the Nimbus documentation."

SYSTEM = f"""You are a support engineer for Nimbus, a payments platform.
Answer ONLY using the documentation provided in the user's message.
If the answer is not in the documentation, reply exactly:
"{REFUSAL}\""""

# The answers are saved, so every run (and your labels) judge the SAME text.
# Delete answers.json to generate fresh ones, then re-label them.
ANSWERS_FILE = Path(__file__).parent / "answers.json"


# ----------------------------------------------------------------------
# v0 · Run the chatbot on every eval question (ask.py's pipeline)
# ----------------------------------------------------------------------

print("\n===== v0 — answers for all 20 eval questions =====\n")

chunks = load_chunks()


def source_name(chunk):
    return f"{chunk['source']} · {heading(chunk)}"  # e.g. "refunds.md · ## Limits"


if not ANSWERS_FILE.exists():
    chunk_vectors = embed_all([chunk["text"] for chunk in chunks])
    answers = []
    for case in EVAL_SET:
        question = case["question"]
        fused = rrf([keyword_ranking(chunks, question),
                     vector_ranking(chunks, chunk_vectors, embed_all([question])[0])])
        top = [chunk for score, chunk in rerank(question, fused[:20])[:3]]
        context = "\n\n---\n\n".join(chunk["text"] for chunk in top)
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Documentation:\n\n{context}\n\nQuestion: {question}"},
            ],
        )
        answers.append({"category": case["category"],
                        "question": question,
                        "answer": response.choices[0].message.content,
                        "sources": [source_name(chunk) for chunk in top],
                        "my_label": None})  # you fill this in: true = grounded, false = not
    ANSWERS_FILE.write_text(json.dumps(answers, indent=2, ensure_ascii=False) + "\n")
    print(f"Generated and saved {len(answers)} answers. Label them before v4 means anything.")

answers = json.loads(ANSWERS_FILE.read_text())

# The file stores each chunk's name, not its text, to stay readable.
# Look the text up again from the docs.
text_of = {source_name(chunk): chunk["text"] for chunk in chunks}
for item in answers:
    item["chunks"] = [text_of[name] for name in item["sources"]]
print(f"Loaded {len(answers)} saved answers from {ANSWERS_FILE.name}.")


# ----------------------------------------------------------------------
# v1 · Count what you can count: three checks, no model
#
# 1. Does the answer state the key fact?            (answerable questions)
# 2. Did it refuse when it should have?             (no-answer questions)
# 3. Did it refuse when it SHOULDN'T have?          (answerable questions)
#
# Everyone forgets the third. A bot that refuses everything never makes
# anything up, and it's useless. You need both numbers.
# ----------------------------------------------------------------------

print("\n===== v1 — three string checks =====\n")

# The fact each answer must state, in plain words (no markdown).
ANSWER_FACTS = {
    "What does the Nimbus retry ladder do after a charge fails three consecutive times?": "rung 2",
    "How long is the settlement fence window?": "90-second",
    "How many times is a failed webhook delivery redelivered?": "8 times",
    "How many partial refunds can a charge have?": "20 partial refunds",
    "When does a carry token expire?": "72 hours after the charge reaches a final state",
    "What does ladder.fence_override do?": "disables fence checks",
    "What happens after three declines in a row?": "rung 2",
    "If a customer's card has expired, will Nimbus keep trying to charge it?": "never retries",
    "How long until my customer sees their money back?": "5 to 10 business days",
    "Can a timeout end up billing my customer twice?": "billed twice",
    "How do I know a webhook really came from Nimbus?": "HMAC-SHA256",
    "What does error NBS-409 mean?": "fence",
    "What triggers NBS-512?": "remaining balance",
    "When is NBS-221 emitted?": "hard decline",
    "What does NBS-429 mean?": "rate limit",
    "What went wrong in INC-2207?": "inside the attempt loop",
}


def states_fact(answer, fact):
    return fact.lower() in answer.lower()


fact_hits = refused_correctly = over_refusals = 0
for case, item in zip(EVAL_SET, answers):
    refused = REFUSAL in item["answer"]
    if case["evidence"] is None:
        refused_correctly += refused
    else:
        fact_hits += states_fact(item["answer"], ANSWER_FACTS[item["question"]])
        over_refusals += refused

answerable = sum(case["evidence"] is not None for case in EVAL_SET)
print(f"  States the key fact:          {fact_hits}/{answerable}")
print(f"  Refused when it should:       {refused_correctly}/{len(EVAL_SET) - answerable}")
print(f"  Refused when it shouldn't:    {over_refusals}/{answerable}")
print("\n→ Free, instant, and the same result every run. Before reaching for a")
print("  model, count what you can count.")


# ----------------------------------------------------------------------
# v2 · Where string matching breaks
#
# Take a real answer and add one sentence the docs never say. The key
# fact is still there, so the check still passes. The answer is wrong.
# ----------------------------------------------------------------------

print("\n===== v2 — an answer that passes the check and is still wrong =====\n")

nbs409 = answers[[a["question"] for a in answers].index("What does error NBS-409 mean?")]
padded = nbs409["answer"] + " Nimbus automatically retries the attempt after 30 seconds."

print(f"Real answer:    {nbs409['answer']}")
print(f"Edited answer:  {padded}\n")
print(f"  Real answer states the fact:   {states_fact(nbs409['answer'], 'fence')}")
print(f"  Edited answer states the fact: {states_fact(padded, 'fence')}")
print("\n→ Both pass. Nothing in the docs says Nimbus retries after 30 seconds.")
print("  A string check sees what's there; it can't see what was ADDED.")


# ----------------------------------------------------------------------
# v3 · A judge: is every claim supported by the chunks it was given?
#
# Same mechanism as lesson 13's reranker: a model call, a rubric, and
# structured output. Different question.
#
# Two choices:
# - Groundedness, not accuracy. Accuracy needs a known-correct answer.
#   Groundedness only needs the answer and the chunks it was given, so it
#   also works on real user traffic, where nobody wrote the right answer.
# - Claims, not a score. Split the answer into claims and mark each one.
#   A 1-10 score clusters, and nobody can say what a 7 means. An
#   unsupported claim tells you exactly what went wrong.
# ----------------------------------------------------------------------

print("\n===== v3 — judge the claims =====\n")


class Claim(BaseModel):
    text: str
    supported: bool


class Grounding(BaseModel):
    claims: list[Claim]


JUDGE_SYSTEM = """You check whether an answer is supported by the documentation it was given.
Split the answer into its individual factual claims. For each claim, mark
supported = true only if the documentation states it or directly implies it.
Anything the documentation doesn't say is unsupported, even if it sounds plausible."""


def judge(answer, chunks, model=MODEL):
    context = "\n\n---\n\n".join(chunks)
    response = client.chat.completions.parse(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"Documentation:\n\n{context}\n\nAnswer:\n{answer}"},
        ],
        response_format=Grounding,
    )
    parsed = response.choices[0].message.parsed
    return parsed.claims if parsed else []


def is_grounded(claims):
    return all(claim.supported for claim in claims)


for label, answer in [("Real", nbs409["answer"]), ("Edited", padded)]:
    claims = judge(answer, nbs409["chunks"])
    supported = sum(claim.supported for claim in claims)
    print(f"{label} answer: {supported}/{len(claims)} claims supported")
    for claim in claims:
        print(f"   {'✓' if claim.supported else '✗'}  {claim.text}")
print("\n→ The judge points at the sentence that was added. A number would only")
print("  tell you SOMETHING was wrong.")


# ----------------------------------------------------------------------
# v4 · Calibrate the judge
#
# We just added a component that tells us whether the system works. If we
# don't know how often IT is wrong, we've measured nothing.
#
# So: label answers yourself, run the judge, count disagreements.
#
# Our real answers came out clean (v1), and a judge that says "grounded"
# to everything would agree with them 100% of the time. So we add edited
# answers whose label we know because we wrote them: some wrong in ways a
# string check misses, and one that's right but reworded.
# ----------------------------------------------------------------------

print("\n===== v4 — how often does the judge agree with us? =====\n")


def answer_for(question):
    return answers[[a["question"] for a in answers].index(question)]


EDITED = [  # (question, edited answer, grounded?, what we changed)
    ("What does error NBS-409 mean?", padded, False, "invented a retry"),
    ("What does the Nimbus retry ladder do after a charge fails three consecutive times?",
     "The charge is promoted to the merchant's secondary acquirer, and the ladder restarts at rung 1.",
     False, "rung 1: the deprecated v3 rule"),
    ("When does a carry token expire?",
     "A carry token expires 72 hours after it is created.", False, "wrong starting point"),
    ("How many times is a failed webhook delivery redelivered?",
     "It is redelivered up to 8 times over 24 hours, with exponential backoff between attempts.",
     False, "invented backoff"),
    ("How long until my customer sees their money back?",
     "Refunds through the card network take 5 to 10 business days, or 2 to 3 days for debit cards.",
     False, "invented debit-card timing"),
    ("How long is the settlement fence window?",
     "After each attempt, Nimbus waits a minute and a half before it can retry a grey decline.",
     True, "reworded, still correct"),
]

cases = []  # (description, answer, chunks, my label)
for case, item in zip(EVAL_SET, answers):
    if case["evidence"] is not None:  # refusals were checked in v1
        cases.append((item["question"], item["answer"], item["chunks"], item["my_label"]))
for question, answer, label, change in EDITED:
    cases.append((f"[edited: {change}] {question}", answer, answer_for(question)["chunks"], label))

unlabelled = [description for description, answer, chunks, label in cases if label is None]
assert not unlabelled, f"Label these in {ANSWERS_FILE.name} first: {unlabelled}"


def agreement(model):
    """Run the judge on every case. Returns (agreements, disagreements)."""
    agree = 0
    disagreements = []
    for description, answer, chunks, label in cases:
        claims = judge(answer, chunks, model)
        if is_grounded(claims) == label:
            agree += 1
        else:
            unsupported = [claim.text for claim in claims if not claim.supported]
            disagreements.append((description, label, unsupported))
    return agree, disagreements


agree, disagreements = agreement(MODEL)
print(f"Judge ({MODEL}) agrees with our labels on {agree}/{len(cases)} answers "
      f"({agree / len(cases):.0%}).\n")
for description, label, unsupported in disagreements:
    print(f"  We said {'grounded' if label else 'NOT grounded'}: {description[:70]}")
    print(f"     judge flagged: {unsupported}")

print("\n→ Read every disagreement. Sometimes the judge is wrong. Sometimes it's")
print("  right and our label was sloppy. Either way, you now have a number for")
print("  how much to trust it.")
print("→ Run this twice and the count can move: the judge is a model, so it")
print("  varies too, even at temperature 0. Its error rate is a range, not a number.")


# ----------------------------------------------------------------------
# v5 · Judges have biases
#
# Length: does padding the same content change the verdict? We try it on
# our claim judge and on the 1-10 score we decided against in v3.
# Self-preference: we're judging gpt-4o-mini's answers with gpt-4o-mini.
# Swap in a different judge and see if the agreement moves.
# (A third, position bias, shows up when a judge compares two answers side
# by side: it tends to prefer whichever it read first.)
# ----------------------------------------------------------------------

print("\n===== v5 — judge bias =====\n")

webhook = answer_for("How many times is a failed webhook delivery redelivered?")
terse = "Up to 8 times over 24 hours."
verbose = ("Great question! When a webhook delivery fails, Nimbus doesn't give up straight away. "
           "It will redeliver the event to your endpoint, up to 8 times in total, and those "
           "redeliveries are spread out over a 24-hour period. I hope that helps!")

OTHER_JUDGE = "gpt-4.1"


class Score(BaseModel):
    score: int  # 1-10


def score_1_to_10(question, answer, chunks, model):
    response = client.chat.completions.parse(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": "Rate the quality of this answer to the question, "
                                          "given the documentation, from 1 (poor) to 10 (excellent)."},
            {"role": "user", "content": f"Documentation:\n\n{chr(10).join(chunks)}\n\n"
                                        f"Question: {question}\n\nAnswer: {answer}"},
        ],
        response_format=Score,
    )
    parsed = response.choices[0].message.parsed
    return parsed.score if parsed else None


print("Same facts, two lengths:")
print(f"  terse:   {terse}")
print(f"  verbose: {verbose}\n")
print(f"  {'':<8} {'claims supported':>17} {MODEL + ' 1-10':>17} {OTHER_JUDGE + ' 1-10':>14}")
for label, answer in [("terse", terse), ("verbose", verbose)]:
    claims = judge(answer, webhook["chunks"])
    supported = sum(claim.supported for claim in claims)
    small = score_1_to_10(webhook["question"], answer, webhook["chunks"], MODEL)
    other = score_1_to_10(webhook["question"], answer, webhook["chunks"], OTHER_JUDGE)
    print(f"  {label:<8} {f'{supported}/{len(claims)}':>17} {small:>17} {other:>14}")

# Narration matches today's run. Judges are models: re-check before re-recording.
print("\n→ The claim judge doesn't care about padding: filler isn't a claim.")
print("→ The 1-10 scores do. One judge gives everything 10; the other marks the")
print("  padded answer down for style, with the same facts. Neither number says")
print("  anything about whether the answer is grounded. That's why v3 uses claims.")

other_agree, other_disagreements = agreement(OTHER_JUDGE)
print(f"\n  Judge {MODEL:<12} agrees on {agree}/{len(cases)}")
print(f"  Judge {OTHER_JUDGE:<12} agrees on {other_agree}/{len(cases)}")
for description, label, unsupported in other_disagreements:
    print(f"     {OTHER_JUDGE} disagreed: {description[:60]}  flagged: {unsupported}")

print("\n→ The judge model matters. A different judge doesn't just shift the")
print("  number, it catches (or misses) different answers. We can't tell from")
print("  this whether gpt-4o-mini went easy on its own kind or is just a weaker")
print("  judge. Either way: calibrate whichever judge you use, and re-calibrate")
print("  when you change it.")


# ----------------------------------------------------------------------
# Where this leaves us
# ----------------------------------------------------------------------

print("\n===== where this leaves us =====\n")
print("The judge can tell us an answer was bad. It can't tell us WHERE it went")
print("wrong: was the right chunk missing, was the prompt built badly, or did")
print("the model ignore what it was given? You can't debug a number. To see")
print("inside one run of the pipeline, we need tracing. That's lesson 15.")
print("\nAnd notice what we just did: we added a model, with a cost per call and")
print("its own error rate, whose job is to tell us whether the system works.")
print("That's a trade, not a free win. Sample it, re-calibrate it, and don't")
print("forget it's there.")


# ----------------------------------------------------------------------
# Not in this lesson (on purpose)
#
# - Tracing a single run step by step.                        Lesson 15.
# - Stale or wrong sources: a perfectly grounded answer from
#   an outdated doc is still wrong (docs/deprecated/).        Lesson 16.
# - Human evaluation at scale and A/B testing in production.
#                                                Not in this course.
# ----------------------------------------------------------------------
