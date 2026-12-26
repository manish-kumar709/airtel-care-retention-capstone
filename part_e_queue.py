"""E5: urgency-only vs risk-aware priority queues. Run: python part_e_queue.py"""
import json
import os
import subprocess
import sys

import pandas as pd

URGENCY = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv", keep_default_na=False)
    ext = ext[ext["status"] == "accepted"]
    tk = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    sc = pd.read_csv("outputs/churn_scores.csv")
    feats = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]
    df = ext.merge(tk, on="ticket_id").merge(sc, on="subscriber_id").merge(feats, on="subscriber_id")

    # sort on the whole key tuple so no tie remains (ticket_id is unique)
    df["u"], df["b"] = df["urgency"].map(URGENCY), df["risk_band"].map(BAND)
    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    def rate(q):
        subs = q.drop_duplicates("subscriber_id")
        return len(subs), float(subs["churned"].mean())

    base = float(feats["churned"].mean())
    n_u, r_u = rate(urgency_only)
    n_r, r_r = rate(risk_aware)
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump({"base_churn_rate": round(base, 4), "urgency_only_distinct_subscribers": n_u,
                   "urgency_only_churn_rate": round(r_u, 4), "risk_aware_distinct_subscribers": n_r,
                   "risk_aware_churn_rate": round(r_r, 4), "risk_aware_lift": round(r_r / base, 2),
                   "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}, f, indent=2)

    # save the app test output as UTF-8 text
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_app.py"], capture_output=True, text=True)
    with open("outputs/pytest_app.txt", "w", encoding="utf-8") as f:
        f.write(res.stdout + res.stderr)
    print(open("outputs/queue_evaluation.json").read())
    print("pytest exit code:", res.returncode)


if __name__ == "__main__":
    main()
