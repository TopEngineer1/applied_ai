"""
Lesson 19 — Agent memory and context.

The model remembers nothing between calls. Every call starts from the
messages we send, so "memory" is a choice our code makes each turn:

  - memory is everything the app has kept from the conversation,
  - context is the part of it this one call gets to see.

Sending everything works until it's too long or too expensive. This
lesson compares the ways to send less: trimming old turns, keeping a
small piece of structured state, and summarising, plus whether tool
results should stay in the history at all. Each version prints its
context size in tokens, because that's what we're trading against.

Halfway through, the refund's status changes. Watch which versions
notice: what memory keeps can go stale.

Setup:
    pip install -r requirements.txt     # from the repo root
    # .env in the repo root (see README):  OPENAI_API_KEY=sk-...

Run:
    python agent_memory.py
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # searches upward, so the repo-root .env is found
client = OpenAI()

MODEL = "gpt-4o-mini"
MAX_STEPS = 6

# Simpler than lesson 18 on purpose: one refund per charge and one tool,
# so this lesson stays about memory, not tools.
REFUNDS = {
    "ch_1042": {"refund_id": "re_301", "amount": 1500, "status": "succeeded"},
    "ch_1043": {"refund_id": "re_302", "amount": 12000, "status": "pending"},
}
TOOLS = [{"type": "function", "function": {
    "name": "get_refund_for_charge",
    "description": "Look up the current refund on a charge: refund id, amount in cents and status.",
    "parameters": {"type": "object", "required": ["charge_id"], "properties": {
        # A made-up example, so the model can't mistake it for a real charge.
        "charge_id": {"type": "string", "description": "The charge id, in the form ch_XXXX."}}}}}]


def get_refund_for_charge(charge_id):
    return REFUNDS.get(charge_id, {"error": f"No refund found for {charge_id!r}."})


SYSTEM = """You are a support engineer for Nimbus, a payments platform.
Answer from the documentation and tool results. Use the conversation so far
to work out what a follow-up question refers to. If you can't tell which
charge the user means, ask for the charge id. Keep answers brief."""
REFUNDS_DOC = (Path(__file__).parent / "docs" / "refunds.md").read_text()


def ask(question, memory=(), note=""):
    """One turn of lesson 18's agent loop.

    memory: the earlier messages we choose to send. The docs go with the
    current question only, so they never pile up in memory.
    Returns the answer, the context size of the first call, and this
    turn's tool messages (so v5 can decide whether to keep them).
    """
    current = f"Documentation:\n\n{REFUNDS_DOC}\n\n{note}Question: {question}"
    messages = [{"role": "system", "content": SYSTEM}, *memory, {"role": "user", "content": current}]
    context_tokens, tool_messages = None, []
    for step in range(1, MAX_STEPS + 1):
        response = client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                                  tools=TOOLS)
        context_tokens = context_tokens or response.usage.prompt_tokens
        reply = response.choices[0].message
        if not reply.tool_calls:
            return reply.content, context_tokens, tool_messages
        turn = [{"role": "assistant", "tool_calls": [c.model_dump() for c in reply.tool_calls]}]
        for call in reply.tool_calls:
            output = get_refund_for_charge(**json.loads(call.function.arguments))
            print(f"    tool: {call.function.name}({call.function.arguments}) -> {output}")
            turn.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})
        messages += turn
        tool_messages += turn
    return f"Sorry, I couldn't finish (stopped after {MAX_STEPS} steps).", context_tokens, tool_messages


results = []  # one row per version, for the closing table


def show(version, label, question, answer, tokens, tool_messages):
    looked_up = bool(tool_messages)
    print(f"\nUser:   {question}\nNimbus: {answer}")
    print(f"  context: {tokens} tokens   looked the refund up: {looked_up}")
    results.append((version, label, tokens, looked_up, answer))
    return looked_up


FOLLOW_UP = "Has the refund on that charge gone through yet?"


# ----------------------------------------------------------------------
# v0 · No memory: every call starts from nothing
# ----------------------------------------------------------------------

print("\n===== v0 — no memory =====")
show("v0", "no history", FOLLOW_UP, *ask(FOLLOW_UP))
print("\n'That charge' means nothing to a call that never saw the conversation.")


# ----------------------------------------------------------------------
# v1 · Full history: send every earlier turn again
# ----------------------------------------------------------------------

print("\n===== v1 — full history =====")

TURN_1 = "What's the status of the refund on ch_1043?"
TURN_2 = "What does a pending refund mean in general? Explain without mentioning any specific charge."

memory = []  # what our app keeps: just the questions and answers
turn_1_tools = []
for question in [TURN_1, TURN_2]:
    answer, tokens, tool_messages = ask(question, memory)
    print(f"\nUser:   {question}\nNimbus: {answer}")
    turn_1_tools = turn_1_tools or tool_messages
    memory += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]

# v2 only works if turn 2 never names the charge. Check, don't hope.
assert "ch_1043" not in memory[-1]["content"], "turn 2 named the charge; v2 won't show the loss"

# Meanwhile, the refund goes through. Only a fresh lookup will know.
REFUNDS["ch_1043"]["status"] = "succeeded"

looked_up = show("v1", "full history (2 turns)", FOLLOW_UP, *ask(FOLLOW_UP, memory))
print("\nThe charge id is in turn 1, so 'that charge' resolves.")
if not looked_up:
    print("But it didn't look the refund up: turn 1's answer already said 'pending',")
    print("and it trusted that. The refund has gone through since, so the answer is")
    print("out of date. Memory keeps facts, including ones that have changed.")
print("And every turn we keep is sent again on every later call.")


# ----------------------------------------------------------------------
# v2 · Trimming: keep only the most recent turns
# ----------------------------------------------------------------------

print("\n===== v2 — keep only the last turn =====")
show("v2", "last turn only", FOLLOW_UP, *ask(FOLLOW_UP, memory[-2:]))
print("\nCheaper, and the charge id went with turn 1. Trimming forgets cleanly:")
print("whatever falls off the end is gone, important or not.")


# ----------------------------------------------------------------------
# v3 · Structured state: keep the one fact that matters
# ----------------------------------------------------------------------

print("\n===== v3 — last turn + structured state =====")

# In an app this comes from the UI (the charge the user picked) or from
# our code noting each charge id the user mentions.
state = {"charge_id": "ch_1043"}
looked_up = show("v3", "last turn + state", FOLLOW_UP,
                 *ask(FOLLOW_UP, memory[-2:], note=f"Conversation state: {json.dumps(state)}\n\n"))
print("\nA few tokens of state bring back what trimming dropped. It remembers")
print("exactly what we decided to keep, and nothing we didn't think of.")
if looked_up:
    print("The state holds which charge, not its status, so the model had to look")
    print("the status up, and got today's answer.")


# ----------------------------------------------------------------------
# v4 · Summarising: compress old turns, keep recent ones word for word
# ----------------------------------------------------------------------

print("\n===== v4 — summary of older turns + last turn =====")


def summarise(messages):
    """One extra call that squeezes old turns into a couple of sentences."""
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    response = client.chat.completions.create(model=MODEL, temperature=0, messages=[
        {"role": "system", "content": "Summarise this support conversation in one or two "
                                      "sentences. Keep ids and amounts exactly."},
        {"role": "user", "content": transcript}])
    return response.choices[0].message.content, response.usage.total_tokens


summary, summary_cost = summarise(memory[:-2])
print(f"\nSummary of turn 1 ({summary_cost} tokens to make): {summary}")
looked_up = show("v4", "summary + last turn", FOLLOW_UP,
                 *ask(FOLLOW_UP, memory[-2:], note=f"Earlier in this conversation: {summary}\n\n"))
print("\nThe summary kept the charge id because we told it to keep ids. It keeps")
print("the gist and the specifics we asked for; anything else the user brings")
print("back later is gone. And making it costs an extra call.")
if not looked_up:
    print("It also kept 'pending', and the model answered from that: stale, like v1.")


# ----------------------------------------------------------------------
# v5 · Should tool results stay in memory?
# ----------------------------------------------------------------------

print("\n===== v5 — keeping tool results in memory =====")

# So far memory held only questions and answers. Here turn 1's lookup
# (the tool call and its result) goes back in too.
with_tools = [memory[0], *turn_1_tools, *memory[1:]]
looked_up = show("v5", "full history + turn 1's tool result", FOLLOW_UP, *ask(FOLLOW_UP, with_tools))
print("\nThe biggest context so far, and every later turn would carry it too.")
if not looked_up:
    print("With the raw result in front of it, the model had even less reason to")
    print("check again: it answered from turn 1's 'pending'.")
print("Keeping tool results saves lookups for facts that don't change. For")
print("status that does, it's a snapshot that goes stale.")


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------

print("\n===== Same follow-up, different memory =====\n")
print(f"{'':<4}{'what the call saw':<38}{'context':>8}  {'lookup':<7} answer")
for version, label, tokens, looked_up, answer in results:
    print(f"{version:<4}{label:<38}{tokens:>8}  {'yes' if looked_up else 'no':<7} "
          f"{' '.join(answer.split())[:50]}")
print("\nThe refund went through after turn 1. Only a lookup could know that.")
print("Memory that kept the charge id let the model look it up; memory that kept")
print("the old status let it skip the lookup. Remember what identifies things;")
print("look up anything that can change.")
print("\nThe history lives in this Python process. Restart the script and it's")
print("gone: keeping memory between sessions means saving it somewhere.")
