"""
Lesson 18 — Controlling the loop.

Lesson 17 ended with a question one round of tool calls couldn't answer.
An agent is the fix: keep calling the model, running the tools it asks
for, until it answers. The model decides when it's done. Our code decides
whether to let it keep going, and what it's allowed to run:

  - a step limit, so a stuck agent can't loop forever,
  - a wrap-up when it hits the limit, so the user still gets an answer,
  - catching tool failures, so one broken call doesn't end the run,
  - an approval gate before any tool that changes something.

Setup:
    pip install -r requirements.txt     # from the repo root
    # .env in the repo root (see README):  OPENAI_API_KEY=sk-...

Run:
    python agent_loop.py
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # searches upward, so the repo-root .env is found
client = OpenAI()

MODEL = "gpt-4o-mini"

# The pretend Nimbus account from lesson 17, plus a refund that's still pending.
CHARGES = {
    "ch_1042": {"amount": 4999, "currency": "usd", "status": "settled", "settled_on": "2026-11-18"},
    "ch_1043": {"amount": 12000, "currency": "usd", "status": "settled", "settled_on": "2026-11-24"},
}
REFUNDS = {
    "ch_1042": [{"id": "re_301", "amount": 1500, "status": "succeeded"}],
    "ch_1043": [{"id": "re_302", "amount": 12000, "status": "pending"}],
}
REFUND_DETAILS = {
    "re_301": {"refund_id": "re_301", "method": "card_network", "status": "succeeded", "arrived_on": "2026-11-27"},
    "re_302": {"refund_id": "re_302", "method": "card_network", "status": "pending",
               "note": "Still processing. Check again shortly."},
}


def get_charge(charge_id):
    if charge_id not in CHARGES:
        return {"error": f"No charge with id {charge_id!r} on this account."}
    return {"charge_id": charge_id, **CHARGES[charge_id]}


def list_refunds(charge_id, cursor=None):
    """Real APIs return long lists a page at a time. All of ours fit on one."""
    if charge_id not in CHARGES:
        return {"error": f"No charge with id {charge_id!r} on this account."}
    return {"charge_id": charge_id, "refunds": REFUNDS[charge_id], "has_more": False}


def get_refund(refund_id):
    if refund_id not in REFUND_DETAILS:
        return {"error": f"No refund with id {refund_id!r}."}
    return REFUND_DETAILS[refund_id]


def tool(name, description, arg, arg_description):
    """Lesson 17's tool schema, for a function with one string argument."""
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "required": [arg], "properties": {
                arg: {"type": "string", "description": arg_description}}}}}


TOOLS = [
    tool("get_charge", "Look up one charge: amount in cents, currency, status and settlement date.",
         "charge_id", "The charge id, like ch_1042."),
    {"type": "function", "function": {
        "name": "list_refunds",
        "description": "List the refunds on one charge, a page at a time: refund id, amount in cents "
                       "and status. If has_more is true, call again with next_cursor for the next page.",
        "parameters": {"type": "object", "required": ["charge_id"], "properties": {
            "charge_id": {"type": "string", "description": "The charge id, like ch_1042."},
            "cursor": {"type": "string", "description": "next_cursor from the previous page."}}}}},
    tool("get_refund", "Look up one refund by its refund id: method, status and the date it arrived on the card.",
         "refund_id", "The refund id, like re_123."),
]
TOOL_FUNCTIONS = {"get_charge": get_charge, "list_refunds": list_refunds, "get_refund": get_refund}

SYSTEM = """You are a support engineer for Nimbus, a payments platform.
Answer only from the documentation in the user's message and from tool results."""
REFUNDS_DOC = (Path(__file__).parent / "docs" / "refunds.md").read_text()


def start(question):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Documentation:\n\n{REFUNDS_DOC}\n\nQuestion: {question}"}]


def run(call):
    return TOOL_FUNCTIONS[call.function.name](**json.loads(call.function.arguments))


# ----------------------------------------------------------------------
# v0 · The loop: keep going until the model stops asking for tools
# ----------------------------------------------------------------------

print("\n===== v0 — the agent loop =====")


def naive_agent(question):
    messages = start(question)
    while True:  # only the model can end this loop
        reply = client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                               tools=TOOLS).choices[0].message
        if not reply.tool_calls:
            return reply.content
        messages.append({"role": "assistant", "tool_calls": [c.model_dump() for c in reply.tool_calls]})
        for call in reply.tool_calls:
            output = run(call)
            print(f"  {call.function.name}({call.function.arguments}) -> {output}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})


question = "When did the refund on ch_1042 arrive?"  # lesson 17 stopped after one round
print(f"\n{question}")
print(f"  Answer: {naive_agent(question)}")
print("\nSame tools, same model as lesson 17. The only change is the while loop.")
print("But look at 'while True': nothing in our code ever stops it.")


# ----------------------------------------------------------------------
# v1 · A loop that won't end, and the step limit
# ----------------------------------------------------------------------

print("\n===== v1 — a step limit =====")


# A buggy API: has_more is always true, with a new cursor every page. The
# model is doing what the tool description says. That's the trap.
def endless_pages(charge_id, cursor=None):
    page = int(cursor[1:]) if cursor else 0
    return {"charge_id": charge_id, "refunds": [] if page else REFUNDS[charge_id],
            "has_more": True, "next_cursor": f"p{page + 1}"}


MAX_STEPS = 6
NEEDS_APPROVAL = {"create_refund"}  # v4


def agent(question, tools=TOOLS, max_steps=MAX_STEPS, wrap_up=False, run_tool=run, approve=None):
    messages = start(question)
    for step in range(1, max_steps + 1):
        reply = client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                               tools=tools).choices[0].message
        if not reply.tool_calls:
            return reply.content
        messages.append({"role": "assistant", "tool_calls": [c.model_dump() for c in reply.tool_calls]})
        for call in reply.tool_calls:
            if call.function.name in NEEDS_APPROVAL and not (approve and approve(call)):  # v4
                output = {"error": "The user declined this action. Nothing was changed."}
            else:
                output = run_tool(call)  # v3 swaps in run_safely
            print(f"  step {step}: {call.function.name}({call.function.arguments}) -> {str(output)[:70]}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})
    if wrap_up:  # v2: one last call with tools switched off (lesson 17's tool_choice)
        messages.append({"role": "user", "content": "You're out of steps. Answer with what "
                         "you've found so far, and say what you couldn't check."})
        return client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                              tools=tools, tool_choice="none").choices[0].message.content
    # Out of steps: say so plainly, instead of crashing or returning nothing.
    return f"Sorry, I couldn't finish looking this up (stopped after {max_steps} steps)."


TOOL_FUNCTIONS["list_refunds"] = endless_pages
question = "How much has been refunded in total on ch_1042?"
print(f"\n{question}")
print(f"  Answer: {agent(question)}")
print("\nnaive_agent would still be paging, and paying for every step. A step")
print("limit is the one rule that stops every kind of runaway. Pick it from")
print("your longest real task, with some room to spare.")


# ----------------------------------------------------------------------
# v2 · Out of steps: wrap up instead of giving up
# ----------------------------------------------------------------------

print("\n===== v2 — wrapping up at the limit =====")

# Same bug, same limit. This time the last call has tools switched off.
print(f"\n{question}")
print(f"  Answer: {agent(question, wrap_up=True)}")
TOOL_FUNCTIONS["list_refunds"] = list_refunds  # the API is fixed again

print("\nThe agent did find a refund on page one. v1 threw that away; the")
print("wrap-up turns it into an answer that says what's missing. Stopping is")
print("our decision, but the model is still the best one to explain what")
print("it found.")


# ----------------------------------------------------------------------
# v3 · A tool that fails
# ----------------------------------------------------------------------

print("\n===== v3 — tool failures =====")

# get_refund times out a few times before it works, like a slow network.
failures_left = 0


def flaky_get_refund(refund_id):
    global failures_left
    if failures_left > 0:
        failures_left -= 1
        raise TimeoutError("the card network didn't respond")
    return get_refund(refund_id)


def run_safely(call, retries=1):
    """Run a tool without letting an exception escape the loop."""
    for attempt in range(1, retries + 2):
        try:
            return run(call)
        except TimeoutError as error:  # temporary: worth trying again, in code
            print(f"    attempt {attempt} of {call.function.name} failed: {error}")
        except Exception as error:     # a bug or bad arguments: retrying won't help
            return {"error": f"{type(error).__name__}: {error}"}
    return {"error": f"{call.function.name} timed out {retries + 1} times. Try again later."}


TOOL_FUNCTIONS["get_refund"] = flaky_get_refund
question = "When did the refund on ch_1042 arrive?"

failures_left = 1
print(f"\nNo guard, one timeout: {question}")
try:
    print(f"  Answer: {agent(question)}")
except TimeoutError as error:
    print(f"  CRASHED: TimeoutError: {error}. The user gets nothing, and the steps so far are lost.")

failures_left = 1
print(f"\nrun_safely, one timeout: {question}")
print(f"  Answer: {agent(question, run_tool=run_safely)}")

failures_left = 5
print(f"\nrun_safely, still down after the retry: {question}")
print(f"  Answer: {agent(question, run_tool=run_safely)}")
TOOL_FUNCTIONS["get_refund"] = get_refund

print("\nA temporary failure is retried in our code, and the model never sees it.")
print("Don't leave retrying to the model: told 'try again', it often just")
print("reports the error. When retries run out, the error goes back as a tool")
print("result, so the model can tell the user what happened.")


# ----------------------------------------------------------------------
# v4 · Tools that change things need approval
# ----------------------------------------------------------------------

print("\n===== v4 — an approval gate =====")


def create_refund(charge_id, amount):
    if charge_id not in CHARGES:
        return {"error": f"No charge with id {charge_id!r} on this account."}
    left = CHARGES[charge_id]["amount"] - sum(r["amount"] for r in REFUNDS[charge_id])
    if amount <= 0:
        return {"error": "amount must be more than 0."}
    if amount > left:
        return {"error": f"NBS-512: only {left} cents left to refund on {charge_id}."}
    refund = {"id": f"re_{301 + len(REFUND_DETAILS)}", "amount": amount, "status": "pending"}
    REFUNDS[charge_id].append(refund)
    return refund


TOOL_FUNCTIONS["create_refund"] = create_refund
REFUND_TOOLS = TOOLS + [{"type": "function", "function": {
    "name": "create_refund",
    "description": "Refund money on a charge. This moves real money.",
    "parameters": {"type": "object", "required": ["charge_id", "amount"], "properties": {
        "charge_id": {"type": "string", "description": "The charge id, like ch_1042."},
        "amount": {"type": "integer", "description": "Amount to refund, in cents. Must be more than 0."}}}}}]


# In a real app this is a confirm button or a message to a human. Here it
# prints the request and approves it, so the script runs on its own.
def human_approves(call):
    print(f"  APPROVAL NEEDED: {call.function.name}({call.function.arguments}) -> approved")
    return True


question = "Refund $20 on charge ch_1042."
for approve in [None, human_approves]:
    print(f"\napprove={approve and approve.__name__}: {question}")
    print(f"  Answer: {agent(question, tools=REFUND_TOOLS, approve=approve)}")

print("\nThe model decided to refund; our code decided whether it happened. With")
print("no approver, the gate says no, and the model hears that as a tool result")
print("it can explain. Reading tools can run freely; tools that change things")
print("go through the gate, whatever the model thinks.")
