"""Part B, Task 4: recompute q02, q03, q05, q07, q08 in pandas and q07 in DuckDB, compare with SQLite.

Why the comparison uses a tolerance of 0.01 + 1e-9: SQLite's ROUND rounds a half away from zero,
while pandas' round() rounds a half to the even digit, so the two engines can differ by 0.01 on an
exact half (for example S1861 in q08: SQLite -15.63 against pandas -15.62). A literal
abs(a - b) <= 0.01 even fails on a difference of exactly 0.01 because of floating-point error
(abs(-15.63 - -15.62) is 0.010000000000001563), so the 1e-9 is added.
Run order: python build_db.py ; python run_queries.py ; python part_b_reconcile.py
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def same(a, b):
    """True when two DataFrames agree: same shape, text equal, numbers within TOL."""
    if a.shape != b.shape:
        return False
    for col in a.columns:
        x, y = a[col].reset_index(drop=True), b[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.isclose(x.astype(float), y.astype(float), atol=TOL, rtol=0, equal_nan=True).all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


# ------------------------------------------------------------------ pandas versions
def pd_q02(subs, plans):
    m = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    g = m.groupby("plan_id")
    return pd.DataFrame({"plan_id": g.size().index, "subscribers": g.size().values,
                         "avg_charges_inr": g["monthly_charges_inr"].mean().values,
                         "churn_rate_pct": (100.0 * g["churned"].sum() / g.size()).values})


def pd_q03(subs, plans):
    n = subs.groupby("plan_id")["subscriber_id"].count()
    out = plans[["plan_id", "plan_name"]].copy()
    out["subscribers"] = out["plan_id"].map(n).fillna(0).astype(int)
    return out.sort_values("plan_id")


def pd_q05(tickets):
    bill = set(tickets.loc[tickets.category == "billing", "subscriber_id"])
    rout = set(tickets.loc[tickets.category == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(bill) + len(rout), "n_union": len(bill | rout),
                          "n_intersect": len(bill & rout), "n_billing_only": len(bill - rout)}])


def pd_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).copy()
    g = d.groupby("city")
    d["row_num"] = g.cumcount() + 1
    d["rnk"] = g["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = g["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = g["monthly_charges_inr"].transform("mean").round(2)
    return d[d.row_num <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)


def pd_q08(usage):
    d = usage.sort_values(["subscriber_id", "month"]).copy()
    g = d.groupby("subscriber_id")["data_gb"]
    d["usage_sep_gb"] = g.shift(1)
    d["usage_3m_avg_gb"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).round(2)
    d["usage_change_pct"] = (100.0 * (d["data_gb"] - d["usage_sep_gb"]) / d["usage_sep_gb"]).round(2)
    o = d[d.month == "2026-10"].rename(columns={"data_gb": "usage_oct_gb"})
    return o[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct",
              "usage_3m_avg_gb"]].sort_values("subscriber_id").reset_index(drop=True)


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    con = connect()
    Q = load_queries()
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)
    sql = lambda name: pd.read_sql_query(Q[name], con)

    rec = []
    for name, other in [("q02_plan_summary", pd_q02(subs, plans)), ("q03_plan_leftjoin", pd_q03(subs, plans)),
                        ("q05_set_operations", pd_q05(tickets)), ("q07_top_per_city", pd_q07(subs)),
                        ("q08_usage_trend", pd_q08(usage))]:
        s = sql(name)
        rec.append((name[:3], "pandas", len(s), len(other), same(s, other)))

    duck = duckdb.connect()
    duck.register("subscribers", subs)
    duck.register("monthly_usage", usage)
    s7, d7 = sql("q07_top_per_city"), duck.sql(Q["q07_top_per_city"]).df()
    rec.append(("q07", "duckdb", len(s7), len(d7), same(s7, d7)))
    pd.DataFrame(rec, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    # q01 filter without LIMIT / OFFSET
    unpaged = pd.read_sql_query(
        "SELECT subscriber_id FROM subscribers WHERE city IN ('Delhi', 'Pune') "
        "AND monthly_charges_inr BETWEEN 600 AND 900 AND name LIKE 'A%'", con)
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write("%d\n" % len(unpaged))

    # timings (informational only)
    timing = []
    for q in ["q07_top_per_city", "q08_usage_trend"]:
        timing.append(("sqlite", q[:3], timed(lambda: sql(q))[1]))
        timing.append(("pandas", q[:3], timed(lambda: pd_q07(subs) if q[:3] == "q07" else pd_q08(usage))[1]))
        timing.append(("duckdb", q[:3], timed(lambda: duck.sql(Q[q]).df())[1]))
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).round(5).to_csv(
        "outputs/engine_comparison.csv", index=False)

    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    print(pd.read_csv("outputs/sql_pandas_reconciliation.csv").to_string())
    print(open("outputs/q01_unpaged_rows.txt").read())


if __name__ == "__main__":
    main()
