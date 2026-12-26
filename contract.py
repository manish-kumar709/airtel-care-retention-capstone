"""E1 Task 1: ONE contract definition, used both to write the prompt and to check the reply."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract (serialised from CONTRACT), optional feedback, and last: MESSAGE: <text>."""
    parts = ["Write only valid JSON following this contract", json.dumps(CONTRACT)]
    if feedback:
        parts.append(feedback)
    parts.append("MESSAGE: " + text)  # must stay the last line of the prompt
    return "\n".join(parts)


def parse(raw):
    """Strict json.loads. Anything that is not a JSON object raises ValueError. No repairing:
    a reply wrapped in a code fence is a parse failure."""
    obj = json.loads(raw)  # json.JSONDecodeError is a ValueError
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)  # a boolean is not a number
    return False


def check(result):
    """Return the list of problems: missing keys, wrong types, values outside the allowed lists."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None and rule.get("nullable"):
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s%s" % (key, rule["type"], " or null" if rule.get("nullable") else ""))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems
