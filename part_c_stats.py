"""Part C: statistical evidence on Part A's clean tickets and the agents file.
Run: python part_c_stats.py   (needs data/clean/tickets.csv, data/agents.csv, outputs/subscriber_features.csv)"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    df = pd.read_csv("data/clean/tickets.csv")
    return df[df["resolution_hours"].notna()].copy()


def task1(df):
    x = df["resolution_hours"]
    desc = [("n", len(x)), ("mean", x.mean()), ("median", x.median()), ("std_sample", x.std(ddof=1)),
            ("std_population", x.std(ddof=0)), ("skew", x.skew()), ("q1", x.quantile(0.25)),
            ("q3", x.quantile(0.75))]
    rows = [(m, int(v) if m == "n" else round(float(v), 4)) for m, v in desc]
    pd.DataFrame(rows, columns=["metric", "value"], dtype=object).to_csv("outputs/descriptives.csv", index=False)
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)


def tvd(sample, pop):
    p = pop["city"].value_counts(normalize=True)
    q = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0)
    return 0.5 * float((p - q).abs().sum())


def task2(df):
    pop_mean = df["resolution_hours"].mean()
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = [(m, len(s), abs(s["resolution_hours"].mean() - pop_mean), tvd(s, df)) for m, s in samples.items()]
    pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]).round(4).to_csv(
        "outputs/sampling.csv", index=False)

    values = df["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    se = values.std(ddof=0) / np.sqrt(50)
    emp = means.std(ddof=1)
    out = {"empirical_sd_of_means": round(float(emp), 4), "theoretical_se": round(float(se), 4),
           "ratio": round(float(emp / se), 4), "skew_of_means": round(float(pd.Series(means).skew()), 4),
           "skew_of_population": round(float(pd.Series(values).skew()), 4)}
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


def task3(df):
    x = df["resolution_hours"].to_numpy()
    n = len(x)
    rows = []
    decision = lambda p: "reject_H0" if p < 0.05 else "fail_to_reject_H0"

    # T1 one-sample t, H0 mean = 24, two-sided
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    rows.append(("T1", "one-sample t: mean resolution hours = 24", t1, n - 1, p1, decision(p1)))

    # T2 two-sample: Welch standard error, df = n1 + n2 - 2 (deliberate simplification)
    day = pd.to_datetime(df["created_at"]).dt.dayofweek
    wd, we = x[(day < 5).to_numpy()], x[(day >= 5).to_numpy()]
    t2 = (wd.mean() - we.mean()) / np.sqrt(wd.var(ddof=1) / len(wd) + we.var(ddof=1) / len(we))
    df2 = len(wd) + len(we) - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    rows.append(("T2", "two-sample t: weekday vs weekend resolution hours", t2, df2, p2, decision(p2)))

    # T3 paired t on the 30 agents
    ag = pd.read_csv("data/agents.csv")
    d = (ag["hours_before"] - ag["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
    rows.append(("T3", "paired t: hours_before - hours_after for 30 agents = 0", t3, len(d) - 1, p3, decision(p3)))

    # T4 one-way ANOVA over the four metro cities
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
    f, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: equal mean resolution hours in four metro cities", f, len(METROS) - 1,
                 p4, decision(p4)))

    # T5 chi-square test of independence, city x channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square: channel mix independent of city (four metros)", chi2, dof, p5, decision(p5)))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    out.to_csv("outputs/hypothesis_tests.csv", index=False)


def task4(df):
    rows = []
    for c in METROS:
        v = df.loc[df["city"] == c, "resolution_hours"]
        n, m, s = len(v), v.mean(), v.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((c, n, m, m - half, m + half))
    pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).round(4).to_csv(
        "outputs/confidence_intervals.csv", index=False)

    values = df["resolution_hours"].to_numpy()
    out = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)  # fresh generator for each scenario
        crit = stats.t.ppf(0.975, size - 1)
        rejected = 0
        for _ in range(2000):
            s = rng.choice(pop, size=size, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
            rejected += abs(t) > crit
        out.append((true_mean, size, rejected / 2000))
    pd.DataFrame(out, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        "outputs/error_rates.csv", index=False)


def save_pytest_output():
    """Task 5: run the chart tests and save the output as UTF-8 text (no image is ever saved)."""
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_charts.py"],
                         capture_output=True, text=True)
    with open("outputs/pytest_charts.txt", "w", encoding="utf-8") as f:
        f.write(res.stdout + res.stderr)
    return res.returncode


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    task1(df)
    task2(df)
    task3(df)
    task4(df)
    code = save_pytest_output()
    print("closed tickets:", len(df), "| pytest exit code:", code)


if __name__ == "__main__":
    main()
