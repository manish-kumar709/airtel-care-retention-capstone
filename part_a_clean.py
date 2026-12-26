"""Part A, Tasks 3, 5, 6: audit, clean and measure the cost of imputation.
Run order: python part_a_ingest.py, then python part_a_clean.py, then python schema_check.py"""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from part_a_ingest import run_ingest

RAW = "data/raw_subscribers.csv"
MISSING = ["", "NA", "null", "None"]
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
            "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
            "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
            "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- Task 3: audit
def audit(raw, plans):
    t = raw.apply(lambda c: c.str.strip())
    miss = lambda col: int(t[col].isin(MISSING).sum())
    exact = int(raw.duplicated().sum())
    nodup = raw.drop_duplicates()
    ten = pd.to_numeric(t["tenure_months"], errors="coerce")
    chg = pd.to_numeric(t["monthly_charges_inr"], errors="coerce")
    tot = pd.to_numeric(t["total_billed_inr"], errors="coerce")
    ok = ten.between(1, 72) & (chg > 0)
    plan_ids = t["plan_id"]
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact),
        ("key_duplicate_rows_after_exact", int(nodup["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", miss("tenure_months")),
        ("missing_monthly_charges_inr", miss("monthly_charges_inr")),
        ("missing_support_calls_30d", miss("support_calls_30d")),
        ("missing_plan_id", miss("plan_id")),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((ten.notna() & ~ten.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((chg <= 0).sum())),
        ("billing_total_mismatch", int((ok & (tot != ten * chg)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(t["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~plan_ids.isin(MISSING) & ~plan_ids.isin(plans["plan_id"])).sum())),
    ]
    pd.DataFrame(checks, columns=["check", "value"]).to_csv("outputs/audit_report.csv", index=False)


# ---------------------------------------------------------------- Task 5: cleaning rules
def r1_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def r2_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].where(~df[c].isin(MISSING), np.nan)
    return df


def r3_normalise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def r4_dedupe(df):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates(keep="first")
    exact = n0 - len(df)
    n1 = len(df)
    df = df.sort_values("last_updated", kind="stable").drop_duplicates("subscriber_id", keep="last")
    return df, exact, n1 - len(df)


def r5_reject(df, plans):
    bad_missing = df["plan_id"].isna()
    bad_unknown = ~bad_missing & ~df["plan_id"].isin(plans["plan_id"])
    rejected = ([(s, "missing_plan_id") for s in df.loc[bad_missing, "subscriber_id"]] +
                [(s, "unknown_plan_id") for s in df.loc[bad_unknown, "subscriber_id"]])
    return df[~(bad_missing | bad_unknown)].copy(), rejected


def r6_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def r7_impute(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_med = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_med)
    return df


def r8_signup(df):
    df = df.copy()
    d = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    return df


def r9_billing(df):
    df = df.copy()
    evaluated = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = evaluated & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def r10_finish(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    return df[OUT_COLS]


def clean_subscribers(plans):
    """One full, repeatable run of the ten rules. Returns (clean_df, counts, rejected_list)."""
    df = r1_trim(read_raw())
    df = r2_missing(df)
    df = r3_normalise(df)
    df, exact, stale = r4_dedupe(df)
    df, rejected = r5_reject(df, plans)
    df = r6_numeric(df)
    df = r7_impute(df)
    df = r8_signup(df)
    df = r9_billing(df)
    df = r10_finish(df)
    counts = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
    }
    return df, counts, rejected


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ---------------------------------------------------------------- Task 6: imputation experiment
def imputation_experiment(clean):
    base = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(base)
    hidden = random.Random(7).sample(range(n), 200)
    mask = base.index.isin(hidden)
    test, rest = base[mask], base[~mask]
    actual = test["monthly_charges_inr"].to_numpy()
    plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
    preds = {
        "global_mean": np.full(len(test), rest["monthly_charges_inr"].mean()),
        "global_median": np.full(len(test), rest["monthly_charges_inr"].median()),
        "plan_median": test["plan_id"].map(plan_med).to_numpy(),
    }
    rows = [(k, round(float(np.abs(actual - v).mean()), 2)) for k, v in preds.items()]
    pd.DataFrame(rows, columns=["strategy", "mae_inr"]).to_csv("outputs/imputation_experiment.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    plans = pd.read_csv("data/plans.csv")
    audit(read_raw(), plans)

    hashes = []
    for _ in range(2):  # two separate full runs; the files must be byte-identical
        clean, counts, rejected = clean_subscribers(plans)
        clean.to_csv("data/clean/subscribers.csv", index=False)
        hashes.append(sha256_of("data/clean/subscribers.csv"))

    ids = set(clean["subscriber_id"])
    rej = [("subscriber", sid, reason) for sid, reason in rejected]

    tickets, _ = run_ingest()
    tk = pd.DataFrame(tickets)
    orphan_t = ~tk["subscriber_id"].isin(ids)
    rej += [("ticket", t, "orphan_subscriber") for t in tk.loc[orphan_t, "ticket_id"]]
    tk = tk[~orphan_t].copy()
    tk["created_at"] = pd.to_datetime(tk["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tk = tk.sort_values("ticket_id").reset_index(drop=True)
    tk.to_csv("data/clean/tickets.csv", index=False)

    us = pd.read_csv("data/monthly_usage.csv")
    orphan_u = ~us["subscriber_id"].isin(ids)
    rej += [("monthly_usage", "%s|%s" % (s, m), "orphan_subscriber")
            for s, m in zip(us.loc[orphan_u, "subscriber_id"], us.loc[orphan_u, "month"])]
    us[~orphan_u].to_csv("data/clean/monthly_usage.csv", index=False)

    pd.DataFrame(rej, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)

    log = dict(counts)
    log.update({"subscribers_out": len(clean), "tickets_out": len(tk), "usage_rows_out": int((~orphan_u).sum()),
                "rejected_tickets": int(orphan_t.sum()), "rejected_usage_rows": int(orphan_u.sum()),
                "sha256_run1": hashes[0], "sha256_run2": hashes[1]})
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    imputation_experiment(clean)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
