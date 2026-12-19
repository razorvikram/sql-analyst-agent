"""Graph, guardrail and scoring tests. The LLM is replaced by scripted fakes, so these run
offline in CI with no API key."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import Database, UnsafeSQL, ask, build_graph, check_sql  # noqa: E402
from data.make_db import build  # noqa: E402
from eval.compare import is_ordered, results_match  # noqa: E402


@pytest.fixture(scope="session")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "shop.db"
    build(path, n_customers=200, n_orders=600)
    return Database(path)


class FakeLLM:
    """Scripted responses keyed by which prompt is being answered."""

    def __init__(self, sqls, answerable=True, tables=("orders",)):
        self.sqls = list(sqls)
        self.answerable = answerable
        self.tables = list(tables)
        self.calls = []

    def chat_json(self, messages):
        system = messages[0]["content"]
        self.calls.append(system[:30])
        if system.startswith("You are the gatekeeper"):
            return {"answerable": self.answerable, "reason": "test",
                    "tables": self.tables + ["not_a_table"]}
        if system.startswith("Pick the tables"):
            return {"tables": self.tables + ["not_a_table"]}
        return {"sql": self.sqls.pop(0)}

    def chat(self, messages):
        return "There are N rows."


def run(db, fake, q="How many orders?", **kw):
    g = build_graph(db, chat_json=fake.chat_json, chat=fake.chat, **kw)
    return ask(g, q)


# ---------- guardrails ----------
@pytest.mark.parametrize("sql", [
    "DELETE FROM orders", "drop table customers", "SELECT 1; DROP TABLE orders",
    "UPDATE products SET list_price = 1", "PRAGMA table_info(orders)",
    "ATTACH DATABASE 'x.db' AS x", "WITH x AS (SELECT 1) DELETE FROM orders", "",
])
def test_check_sql_rejects_unsafe(sql):
    with pytest.raises(UnsafeSQL):
        check_sql(sql)


def test_check_sql_accepts_select_and_keywords_inside_strings(db):
    assert check_sql("```sql\nSELECT COUNT(*) FROM orders;\n```") == "SELECT COUNT(*) FROM orders"
    res = db.run("SELECT 'please delete; drop' AS note")
    assert res.rows == [("please delete; drop",)]


def test_connection_is_read_only_even_without_static_check(db):
    con = db.connect()
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("DELETE FROM orders")


def test_row_cap(db):
    res = Database(db.path, max_rows=10).run("SELECT * FROM order_items")
    assert len(res.rows) == 10 and res.truncated


# ---------- graph flow ----------
def test_happy_path(db):
    fake = FakeLLM(["SELECT COUNT(*) AS n FROM orders"])
    st = run(db, fake)
    assert st["status"] == "answered" and st["attempts"] == 1
    assert st["rows"] == [[600]]
    assert st["tables"] == ["orders"]  # hallucinated table name was dropped
    assert [t["node"] for t in st["trace"]] == ["guard", "select_tables", "generate_sql", "execute", "answer"]


def test_repair_loop_fixes_bad_sql(db):
    fake = FakeLLM(["SELECT COUNT(*) FROM orderz", "SELECT COUNT(*) FROM orders"])
    st = run(db, fake)
    assert st["status"] == "answered" and st["attempts"] == 2
    assert "no such table" in st["failed_sql"][0]["error"]


def test_unsafe_sql_from_model_is_blocked_and_repaired(db):
    fake = FakeLLM(["DELETE FROM orders", "SELECT COUNT(*) FROM orders"])
    st = run(db, fake)
    assert st["status"] == "answered" and "UnsafeSQL" in st["failed_sql"][0]["error"]
    assert db.run("SELECT COUNT(*) FROM orders").rows == [(600,)]  # nothing deleted


def test_zero_result_is_retried_once_then_accepted(db):
    fake = FakeLLM(["SELECT COUNT(*) FROM payments WHERE method = 'upi'",
                    "SELECT COUNT(*) FROM payments WHERE method = 'UPI'"])
    st = run(db, fake)
    assert st["attempts"] == 2 and st["rows"][0][0] > 0
    assert "SuspiciousResult" in st["failed_sql"][0]["error"]
    # a genuinely empty answer is accepted on the second try
    fake = FakeLLM(["SELECT COUNT(*) FROM orders WHERE 1=0"] * 2)
    st = run(db, fake)
    assert st["status"] == "answered" and st["attempts"] == 2 and st["rows"] == [[0]]


def test_gives_up_after_max_attempts(db):
    fake = FakeLLM(["SELECT nope FROM orders"] * 3)
    st = run(db, fake, max_attempts=3)
    assert st["status"] == "failed" and st["attempts"] == 3


def test_off_topic_is_refused_without_sql(db):
    fake = FakeLLM([], answerable=False)
    st = run(db, fake, q="Write a poem")
    assert st["status"] == "refused" and "sql" not in st


def test_guard_proposes_tables_in_one_call_and_eval_mode_skips_summary(db):
    fake = FakeLLM(["SELECT COUNT(*) FROM orders"])
    st = run(db, fake, summarize=False)
    assert st["status"] == "answered" and st["answer"] == ""
    assert not any(c.startswith("Pick the tables") for c in fake.calls)
    assert len(fake.calls) == 2  # guard+tables, SQL


def test_table_selection_runs_itself_when_guard_is_off(db):
    fake = FakeLLM(["SELECT 1"])
    st = run(db, fake, use_guard=False)
    assert st["tables"] == ["orders"]
    assert any(c.startswith("Pick the tables") for c in fake.calls)


def test_ablation_flags(db):
    fake = FakeLLM(["SELECT 1"])
    st = run(db, fake, use_schema_selection=False, use_guard=False)
    assert set(st["tables"]) == set(db.tables())
    assert not any(c.startswith("You are the gatekeeper") for c in fake.calls)


# ---------- scoring ----------
def test_results_match_rules():
    gold = [("Chennai",)]
    assert results_match(gold, [("Chennai", 210)], ordered=True)  # extra column allowed
    assert not results_match(gold, [("Bengaluru", 199)], ordered=True)
    assert results_match([("a", 1.0), ("b", 2.0)], [("b", 2.04), ("a", 0.96)], ordered=False)
    assert not results_match([("a",), ("b",)], [("b",), ("a",)], ordered=True)
    assert is_ordered("select x from t ORDER  BY x") and not is_ordered("select 1")
    # invented group labels don't matter when the numbers match; wrong numbers still fail
    assert results_match([("Oct-Nov", 7.2), ("Other", 2.48)], [("Oct/Nov", 7.2), ("Other months", 2.48)], False)
    assert not results_match([("Oct-Nov", 7.2)], [("Oct-Nov", 6.1)], False)
