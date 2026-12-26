"""Part B, Tasks 1 and 2: build data/care.db from the clean files and prove the constraints work.
Run: python build_db.py"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")  # must run on EVERY connection
    return con


def nullable(value):
    """Turn NaN / empty string into None (SQL NULL) for the nullable columns."""
    if pd.isna(value) or value == "":
        return None
    return value


def load_all(con):
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    con.executemany("INSERT INTO plans VALUES (?,?,?,?,?)", plans.itertuples(index=False, name=None))
    con.executemany("INSERT INTO agents VALUES (?,?,?,?,?)", agents.itertuples(index=False, name=None))

    sub_rows = []
    for r in subs.itertuples(index=False):
        sub_rows.append((r.subscriber_id, r.name, r.phone, r.city, r.plan_id, r.contract,
                         int(r.tenure_months), float(r.monthly_charges_inr), int(r.support_calls_30d),
                         1 if r.autopay == "Yes" else 0, nullable(r.signup_date),
                         nullable(r.cancellation_reason), int(r.retention_offer_declined), int(r.churned)))
    con.executemany(
        "INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
        "monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, "
        "retention_offer_declined, churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", sub_rows)

    tk_rows = [tuple(None if pd.isna(v) else v for v in row) for row in
               tickets[["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
                        "city", "agent_id", "resolution_hours", "text"]].itertuples(index=False, name=None)]
    con.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?)", tk_rows)
    con.executemany("INSERT INTO monthly_usage VALUES (?,?,?)", usage.itertuples(index=False, name=None))
    con.commit()


def write_counts(con):
    rows = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES]
    pd.DataFrame(rows, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)


SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
            "monthly_charges_inr", "autopay", "signup_date", "cancellation_reason",
            "retention_offer_declined", "churned"]


def sub_row(**over):
    row = {"subscriber_id": "S9001", "name": "Test User", "phone": "9000000001", "city": "Delhi",
           "plan_id": "P01", "contract": "month-to-month", "tenure_months": 5,
           "monthly_charges_inr": 299.0, "autopay": 1, "signup_date": "2026-05-01",
           "cancellation_reason": None, "retention_offer_declined": 0, "churned": 0}
    row.update(over)
    return row


def insert_sub(con, row, cols=SUB_COLS):
    con.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                [row[c] for c in cols])


def run_constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    tests = [
        ("fk_unknown_plan", lambda: insert_sub(con, sub_row(plan_id="P99"))),
        ("pk_duplicate", lambda: insert_sub(con, sub_row(subscriber_id="S0001"))),
        ("unique_phone", lambda: insert_sub(con, sub_row(phone=existing_phone))),
        ("not_null_name", lambda: insert_sub(con, sub_row(name=None))),
        ("fk_unknown_subscriber", lambda: con.execute(
            "INSERT INTO tickets VALUES ('T9999','S9999','2026-10-01T10:00:00','billing','app','Low',"
            "'Delhi','A01',1.0,'test')")),
    ]
    results = []
    for name, action in tests:
        try:
            action()
            results.append((name, False, ""))
        except sqlite3.IntegrityError as e:
            results.append((name, True, str(e)))
        finally:
            con.rollback()  # every test insert is rolled back

    # defaults: leave out country and support_calls_30d, read them back
    cols = [c for c in SUB_COLS]
    insert_sub(con, sub_row(subscriber_id="S9002", phone="9000000002"), cols)
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9002'").fetchone()
    con.rollback()
    results.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    pd.DataFrame(results, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)  # always rebuild from scratch
    con = connect()
    assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")
    load_all(con)
    write_counts(con)
    run_constraint_tests(con)
    write_counts(con)  # counts must be unchanged after the rolled-back tests
    con.close()
    print("built", DB)


if __name__ == "__main__":
    main()
