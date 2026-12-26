"""E1 Tasks 2 and 3: extraction with retry-with-feedback, and the max_attempts trade-off measurement.
Run: python part_e_extract.py"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Returns a dict: status, attempts, failure_reason, result, prompt_chars. Nothing is ever repaired."""
    feedback, reason, chars = "", "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)  # feedback goes BEFORE the MESSAGE: line
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as e:
            reason, feedback = "parse", "Your previous response was invalid: it could not be parsed as a JSON object (%s)." % e
            continue
        problems = check(result)
        if problems:
            reason, feedback = "validation", "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": chars}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": chars}


def run(sample, max_attempts):
    return [(row.ticket_id, extract(row.ticket_id, row.prompt_text, max_attempts)) for row in sample.itertuples()]


def main():
    os.makedirs("outputs", exist_ok=True)
    tk = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).copy()
    tk["prompt_text"] = tk["text"].map(clean_for_prompt)

    before, after = int(tk["text"].str.len().sum()), int(tk["prompt_text"].str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    rows, results_2 = [], None
    for m in (1, 2, 3):
        res = run(tk, m)
        accepted = sum(r["status"] == "accepted" for _, r in res)
        calls = sum(r["attempts"] for _, r in res)
        rows.append((m, accepted, len(res) - accepted, round(calls / len(res), 4), sum(r["prompt_chars"] for _, r in res)))
        if m == 2:
            results_2 = res
    pd.DataFrame(rows, columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"]).to_csv(
        "outputs/extraction_tradeoff.csv", index=False)

    out = []
    for tid, r in results_2:
        res = r["result"]
        out.append((tid, r["status"], r["attempts"], r["failure_reason"],
                    res["issue_type"] if res else "", res["urgency"] if res else ""))
    pd.DataFrame(out, columns=["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]).to_csv(
        "outputs/extraction_results.csv", index=False)

    cat = dict(zip(tk["ticket_id"], tk["category"].map(CATEGORY_TO_ISSUE)))
    acc = [(tid, r["result"]["issue_type"]) for tid, r in results_2 if r["status"] == "accepted"]
    agree = sum(cat[t] == it for t, it in acc) / len(acc)
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": len(acc), "issue_type_agreement": round(agree, 4)}, f, indent=2)
    print(open("outputs/extraction_tradeoff.csv").read())


if __name__ == "__main__":
    main()
