"""LangGraph workflow: question -> guard -> schema selection -> SQL -> execute -> (repair loop) -> answer.

    guard ──(off-topic)──────────────────────────────────────────► refuse ─► END
      │
      ▼
    select_tables ─► generate_sql ─► execute ──(ok)──► answer ─► END
                          ▲             │
                          └──(error, attempts < max)── repair
                                        │
                                        └──(error, attempts = max)──► fail ─► END

Every node appends to `trace`, so each answer can show how it was produced.
"""
from __future__ import annotations

import sqlite3
import time
from typing import Annotated, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm as llm_mod
from .db import Database, UnsafeSQL
from .prompts import ANSWER, GENERATE, GUARD, REPAIR_NOTE, SELECT_TABLES


def _append(left: list, right: list) -> list:
    return (left or []) + (right or [])


class AgentState(TypedDict, total=False):
    question: str
    on_topic: bool
    tables: list[str]
    sql: str
    columns: list[str]
    rows: list[Any]
    truncated: bool
    error: str | None
    failed_sql: list[dict]
    attempts: int
    answer: str
    status: str  # answered | refused | failed
    trace: Annotated[list[dict], _append]


ChatJSON = Callable[[list[dict]], dict]
Chat = Callable[[list[dict]], str]


def build_graph(db: Database, chat_json: ChatJSON | None = None, chat: Chat | None = None,
                max_attempts: int = 3, use_schema_selection: bool = True, use_guard: bool = True,
                summarize: bool = True):
    """chat / chat_json are injectable so tests and the eval can swap the LLM.

    The guard also proposes tables, so a normal question costs 3 LLM calls (guard+tables, SQL,
    answer); with summarize=False (the eval, which scores rows not prose) it costs 2."""
    chat_json = chat_json or llm_mod.chat_json
    chat = chat or (lambda m: llm_mod.chat(m))
    all_tables = db.tables()
    summaries = db.table_summaries()

    def step(name: str, **info) -> list[dict]:
        return [{"node": name, "t": round(time.time(), 3), **info}]

    def guard(state: AgentState) -> dict:
        if not use_guard:
            return {"on_topic": True, "trace": step("guard", skipped=True)}
        out = chat_json([{"role": "system", "content": GUARD.format(tables=summaries)},
                         {"role": "user", "content": state["question"]}])
        ok = bool(out.get("answerable", True))
        proposed = [t for t in out.get("tables", []) if t in all_tables]
        return {"on_topic": ok, "tables": proposed,
                "trace": step("guard", answerable=ok, reason=out.get("reason", ""))}

    def refuse(state: AgentState) -> dict:
        return {"status": "refused", "answer": "I can only answer questions about the shop "
                "database (customers, products, orders, payments, returns, marketing spend).",
                "trace": step("refuse")}

    def select_tables(state: AgentState) -> dict:
        if not use_schema_selection:
            return {"tables": all_tables, "trace": step("select_tables", tables=all_tables)}
        if state.get("tables"):  # already proposed by the guard in the same LLM call
            return {"tables": state["tables"], "trace": step("select_tables", tables=state["tables"],
                                                             source="guard")}
        out = chat_json([{"role": "system", "content": SELECT_TABLES.format(tables=summaries)},
                         {"role": "user", "content": state["question"]}])
        picked = [t for t in out.get("tables", []) if t in all_tables] or all_tables
        return {"tables": picked, "trace": step("select_tables", tables=picked)}

    def generate_sql(state: AgentState) -> dict:
        repair = ""
        for f in state.get("failed_sql") or []:
            repair += REPAIR_NOTE.format(sql=f["sql"], error=f["error"])
        out = chat_json([{"role": "system", "content": GENERATE.format(schema=db.schema(state["tables"]))},
                         {"role": "user", "content": state["question"] + repair}])
        sql = str(out.get("sql", "")).strip()
        return {"sql": sql, "attempts": state.get("attempts", 0) + 1,
                "trace": step("generate_sql", sql=sql, attempt=state.get("attempts", 0) + 1)}

    def execute(state: AgentState) -> dict:
        try:
            res = db.run(state["sql"])
        except (UnsafeSQL, sqlite3.Error) as e:
            err = f"{type(e).__name__}: {e}"
            return {"error": err,
                    "failed_sql": (state.get("failed_sql") or []) + [{"sql": state["sql"], "error": err}],
                    "trace": step("execute", ok=False, error=err)}
        # Silent-failure check: an empty or all-zero result on the first try usually means a filter
        # value that does not exist (e.g. 'upi' vs 'UPI'). Send it back once with a hint.
        values = [v for r in res.rows for v in r]
        suspicious = not res.rows or all(v in (0, 0.0, None) for v in values)
        if suspicious and state.get("attempts", 0) == 1:
            err = ("SuspiciousResult: the query returned no rows or only zeros/NULLs. Check that "
                   "filter values match the sample rows exactly (string comparison is case-sensitive). "
                   "If the result is genuinely empty, return the same query.")
            return {"error": err,
                    "failed_sql": (state.get("failed_sql") or []) + [{"sql": state["sql"], "error": err}],
                    "trace": step("execute", ok=False, error="suspicious empty/zero result")}
        return {"error": None, "columns": res.columns, "rows": [list(r) for r in res.rows],
                "truncated": res.truncated,
                "trace": step("execute", ok=True, rows=len(res.rows), ms=res.elapsed_ms)}

    def answer(state: AgentState) -> dict:
        from .db import QueryResult
        if not summarize:
            return {"answer": "", "status": "answered", "trace": step("answer", skipped=True)}
        preview = QueryResult(state["columns"], [tuple(r) for r in state["rows"]],
                              state.get("truncated", False)).preview(30)
        text = chat([{"role": "system", "content": ANSWER},
                     {"role": "user", "content": f"Question: {state['question']}\n\nSQL:\n{state['sql']}"
                                                 f"\n\nResult:\n{preview}"}])
        return {"answer": text.strip(), "status": "answered", "trace": step("answer")}

    def fail(state: AgentState) -> dict:
        return {"status": "failed", "answer": f"I could not build a working query after "
                f"{state['attempts']} attempts. Last error: {state.get('error')}",
                "trace": step("fail")}

    def after_guard(state: AgentState) -> str:
        return "select_tables" if state["on_topic"] else "refuse"

    def after_execute(state: AgentState) -> str:
        if not state.get("error"):
            return "answer"
        return "generate_sql" if state["attempts"] < max_attempts else "fail"

    g = StateGraph(AgentState)
    for name, fn in [("guard", guard), ("refuse", refuse), ("select_tables", select_tables),
                     ("generate_sql", generate_sql), ("execute", execute), ("answer", answer),
                     ("fail", fail)]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, ["select_tables", "refuse"])
    g.add_edge("select_tables", "generate_sql")
    g.add_edge("generate_sql", "execute")
    g.add_conditional_edges("execute", after_execute, ["answer", "generate_sql", "fail"])
    g.add_edge("answer", END)
    g.add_edge("refuse", END)
    g.add_edge("fail", END)
    return g.compile()


def ask(graph, question: str) -> AgentState:
    return graph.invoke({"question": question, "attempts": 0, "failed_sql": [], "trace": []})
