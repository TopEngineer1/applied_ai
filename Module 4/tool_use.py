"""
Lesson 17 — Tool use.

Our Nimbus bot can answer from the docs, but many support questions are
about one customer's account: "Was my charge refunded?" No doc holds that.
Tool use (also called function calling) lets the model ask our code to
look it up:

  1. We describe our functions to the model: name, purpose, arguments.
  2. The model replies with a request to call one, instead of text.
  3. Our code runs the function and sends the result back.
  4. The model writes the answer from that result.

The model never runs anything itself. It only asks.

Setup:
    pip install -r requirements.txt     # from the repo root
    # .env in the repo root (see README):  OPENAI_API_KEY=sk-...

Run:
    python tool_use.py
"""

import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, pydantic_function_tool
from pydantic import BaseModel

load_dotenv()  # searches upward, so the repo-root .env is found
client = OpenAI()

MODEL = "gpt-4o-mini"

# A pretend Nimbus account. In production these would be API or database calls.
CHARGES = {
    "ch_1042": {"amount": 4999, "currency": "usd", "status": "settled", "settled_on": "2026-11-18"},
    "ch_1043": {"amount": 12000, "currency": "usd", "status": "settled", "settled_on": "2026-11-24"},
}
REFUNDS = {
    "ch_1042": [{"id": "re_301", "amount": 1500, "status": "succeeded"}],
    "ch_1043": [],
}
REFUND_DETAILS = {
    "re_301": {"refund_id": "re_301", "method": "card_network", "status": "succeeded", "arrived_on": "2026-11-27"},
}


NOT_FOUND = "No charge with id {!r}."  # v4 rewrites this message


def get_charge(charge_id):
    if charge_id not in CHARGES:
        return {"error": NOT_FOUND.format(charge_id)}
    return {"charge_id": charge_id, **CHARGES[charge_id]}


def list_refunds(charge_id):
    if charge_id not in CHARGES:
        return {"error": NOT_FOUND.format(charge_id)}
    return {"charge_id": charge_id, "refunds": REFUNDS[charge_id]}


def get_refund(refund_id):
    if refund_id not in REFUND_DETAILS:
        return {"error": f"No refund with id {refund_id!r}."}
    return REFUND_DETAILS[refund_id]


SYSTEM = """You are a support engineer for Nimbus, a payments platform.
Answer only from the documentation in the user's message and from tool results."""

# The whole refunds doc from Module 3: the one our RAG bot retrieves for
# refund questions. Every request in this lesson includes it.
REFUNDS_DOC = (Path(__file__).parent / "docs" / "refunds.md").read_text()

QUESTION = "Has charge ch_1042 been refunded?"


def start(question):
    """Same message shape as Module 3: rules in the system prompt, docs with the question."""
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Documentation:\n\n{REFUNDS_DOC}\n\nQuestion: {question}"}]


# ----------------------------------------------------------------------
# v0 · Docs can't answer questions about one account
# ----------------------------------------------------------------------

print("\n===== v0 — no tools =====\n")
plain = client.chat.completions.create(model=MODEL, temperature=0, messages=start(QUESTION))
print(f"{QUESTION}\n  {plain.choices[0].message.content}")
print("\nThe model had the whole refunds doc. It says how refunds work, not")
print("what happened to ch_1042. That's account data, and no doc holds it.")


# ----------------------------------------------------------------------
# v1 · Describe one tool. The model asks for it, it doesn't run it.
# ----------------------------------------------------------------------

print("\n===== v1 — the model asks for a tool call =====\n")

# A JSON schema, like Module 2's structured output. The descriptions are
# what the model reads to decide when to call the tool and with what.
LIST_REFUNDS_TOOL = {"type": "function", "function": {
    "name": "list_refunds",
    "description": "List the refunds on one charge: refund id, amount in cents and status.",
    "parameters": {"type": "object", "required": ["charge_id"], "properties": {
        "charge_id": {"type": "string", "description": "The charge id, like ch_1042."}}},
}}

messages = start(QUESTION)
first = client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                       tools=[LIST_REFUNDS_TOOL])
request = first.choices[0].message
print(f"finish_reason: {first.choices[0].finish_reason}")  # 'tool_calls', not 'stop'
print(f"content:       {request.content}")                 # no text this time
if not request.tool_calls:
    raise SystemExit("The model answered without calling the tool this time. Run it again.")
for call in request.tool_calls:
    print(f"tool call:     {call.function.name}({call.function.arguments})   id={call.id}")
print("\nThe arguments arrive as a JSON string, which we must parse.")
print(f"The tool description added {first.usage.prompt_tokens - plain.usage.prompt_tokens} prompt tokens,")
print("and it's sent with every request, whether the tool gets used or not.")


# ----------------------------------------------------------------------
# v2 · Run the tool and send the result back
# ----------------------------------------------------------------------

print("\n===== v2 — sending the result back =====\n")

TOOL_FUNCTIONS = {"get_charge": get_charge, "list_refunds": list_refunds, "get_refund": get_refund}


def run_tool_calls(request):
    """Run every call the model asked for. Return one 'tool' message per call."""
    results = []
    print(f"  {len(request.tool_calls)} tool call(s) in this turn:")
    for call in request.tool_calls:
        args = json.loads(call.function.arguments)
        output = TOOL_FUNCTIONS[call.function.name](**args)
        print(f"    ran {call.function.name}({args}) -> {output}")
        # tool_call_id ties each result to the request it answers.
        results.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})
    return results


# The model's request must stay in the history, followed by our results.
messages.append({"role": "assistant", "tool_calls": [call.model_dump() for call in request.tool_calls]})
messages += run_tool_calls(request)
second = client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                        tools=[LIST_REFUNDS_TOOL])
print(f"\nAnswer: {second.choices[0].message.content}")

print("\nThe message history the model saw on the second call:")
for message in messages:
    shown = " ".join(str(message.get("content") or message.get("tool_calls")).split())
    print(f"  {message['role']:<10} {shown[:90]}")
print(f"\nOne answer, two API calls: {first.usage.total_tokens} + {second.usage.total_tokens} tokens.")
print("In a conversation, every tool call and result stays in the history and")
print("is sent again with each later request, so tool use gets more expensive")
print("the longer a conversation runs.")


# ----------------------------------------------------------------------
# v3 · The model decides when, and how many
# ----------------------------------------------------------------------

print("\n===== v3 — the model chooses =====")

GET_CHARGE_TOOL = {"type": "function", "function": {
    "name": "get_charge",
    "description": "Look up one charge: amount in cents, currency, status and settlement date.",
    "parameters": {"type": "object", "required": ["charge_id"], "properties": {
        "charge_id": {"type": "string", "description": "The charge id, like ch_1042."}}},
}}
GET_REFUND_TOOL = {"type": "function", "function": {
    "name": "get_refund",
    "description": "Look up one refund by its refund id: method, status and the date it arrived on the card.",
    "parameters": {"type": "object", "required": ["refund_id"], "properties": {
        "refund_id": {"type": "string", "description": "The refund id, like re_123."}}},
}}
TOOLS = [GET_CHARGE_TOOL, LIST_REFUNDS_TOOL, GET_REFUND_TOOL]


def ask_with_tools(question, tools=TOOLS):
    """One round of tool use: ask, run any calls, ask again for the answer."""
    messages = start(question)
    request = client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                             tools=tools).choices[0].message
    if not request.tool_calls:
        return request.content  # it chose to answer directly
    messages.append({"role": "assistant", "tool_calls": [c.model_dump() for c in request.tool_calls]})
    messages += run_tool_calls(request)
    reply = client.chat.completions.create(model=MODEL, temperature=0, messages=messages,
                                           tools=tools).choices[0].message
    if reply.tool_calls:  # it wants more data, and we only do one round
        return f"(no answer: it asked for {[c.function.name for c in reply.tool_calls]} next)"
    return reply.content or "(empty response)"


for question in ["How long does a refund take to appear?",          # the docs cover it
                 "Compare the refunds on ch_1042 and ch_1043."]:    # two lookups
    print(f"\n{question}")
    print(f"  Answer: {ask_with_tools(question)}")

print("\nDid the docs question use a tool? How many calls came in one turn for")
print("the comparison? When lookups don't depend on each other, the model can")
print("ask for several at once, which is why run_tool_calls loops over")
print("request.tool_calls instead of taking the first.")

# The refund id only exists in list_refunds' result, so the model can't
# ask for get_refund until it has seen that result.
question = "When did the refund on ch_1042 arrive?"
print(f"\n{question}")
arrived = ask_with_tools(question)
print(f"  Answer: {arrived}")
if arrived.startswith("(no answer"):
    print("\nget_refund needs a refund id, and the model only learns it from")
    print("list_refunds. So one round can't be enough. Letting the model keep")
    print("calling tools until it's done is the agent loop: next lecture.")

# tool_choice overrides the model's judgement: 'auto' (the default),
# 'required' (must call a tool) or 'none' (text only).
question = "How long does a refund take to appear?"
reply = client.chat.completions.create(model=MODEL, temperature=0, messages=start(question),
                                       tools=TOOLS, tool_choice="required").choices[0].message
calls = [f"{c.function.name}({c.function.arguments})" for c in reply.tool_calls or []]
print(f"\ntool_choice='required': {question}\n  {calls or reply.content}")
print("\nThe docs answer this, but 'required' forces a call anyway. Look at the")
print("arguments: no charge was mentioned, so the model had to make them up.")


# ----------------------------------------------------------------------
# v4 · When the call goes wrong
# ----------------------------------------------------------------------

print("\n===== v4 — errors and strict schemas =====")

# A charge that doesn't exist. Our functions return the error as data
# instead of raising, so the model gets to read it.
question = "Has charge ch_9999 been refunded?"
print(f"\n{question}")
bare = ask_with_tools(question)
print(f"  Answer: {bare}")

# The model reads the error like any other text, so say what to do next.
NOT_FOUND = "No charge with id {!r} on this account. Ask the customer to check the charge id."
print("\nSame question, with a more helpful error message:")
print(f"  Answer: {ask_with_tools(question)}")
if bare.startswith("(no answer"):
    print("\nWith a bare 'not found', the model went looking with another tool.")
    print("Told what the error means and what to do, it answers.")
print("\nCompare the two answers. The model reads a tool's error like any other")
print("text, and the second error says what to do next. Error messages are prompts too.")


# Module 2's Pydantic models work for tools too. pydantic_function_tool sets
# "strict": true on the function and "additionalProperties": false on its
# parameters, so the arguments always parse and match the schema.
class ListRefunds(BaseModel):
    """List the refunds on one charge: refund id, amount in cents and status."""
    charge_id: str


strict_tool = pydantic_function_tool(ListRefunds, name="list_refunds")
function = strict_tool["function"]
print(f"\nstrict: {function['strict']}   "
      f"additionalProperties: {function['parameters']['additionalProperties']}")

parsed = client.chat.completions.parse(model=MODEL, temperature=0, messages=start(question),
                                       tools=[strict_tool])
args = parsed.choices[0].message.tool_calls[0].function.parsed_arguments
print(f"parsed_arguments: {args!r}")
print("\nStrict mode guarantees the shape of the arguments, not that they're")
print("true: ch_9999 is a valid string and still doesn't exist. Your function")
print("has to check its inputs either way.")
