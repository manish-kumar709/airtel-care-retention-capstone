"""Part A, Task 4: validate records against a schema. The validator NEVER normalises."""
import os

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def is_missing(value):
    if value is None:
        return True
    return str(value).strip() in MISSING


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """Return a list of (field, rule) pairs. Order of checks: required, type, min, max, allowed."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if rules.get("required") and is_missing(value):
            problems.append((field, "required"))
            continue  # a missing value stops further checks on that field
        if is_missing(value):
            continue
        if rules["type"] == "int":
            parsed = safe_int(value)
        elif rules["type"] == "float":
            parsed = safe_float(value)
        else:
            parsed = value
        if parsed is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and parsed < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and parsed not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def validate_frame(df, stage):
    counts, bad_rows = {}, 0
    for record in df.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        if problems:
            bad_rows += 1
        for pair in problems:
            counts[pair] = counts.get(pair, 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


def main():
    read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)
    rows = validate_frame(read("data/raw_subscribers.csv"), "raw")
    rows += validate_frame(read("data/clean/subscribers.csv"), "clean")
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)
    print("wrote outputs/validation_report.csv")


if __name__ == "__main__":
    main()
