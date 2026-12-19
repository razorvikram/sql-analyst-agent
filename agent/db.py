"""Read-only SQLite access with three layers of protection.

1. The file is opened with mode=ro, so the engine itself refuses writes.
2. An authorizer callback denies every action except reads and functions.
3. A static check rejects anything that is not a single SELECT / WITH statement.
Execution also has a row cap and a wall-clock time limit (progress handler).
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|"
                        r"vacuum|reindex|begin|commit|rollback|savepoint)\b", re.I)


class UnsafeSQL(ValueError):
    pass


def strip_sql(sql: str) -> str:
    """Remove ``` fences and a trailing semicolon from model output."""
    sql = sql.strip()
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.I).strip()
    return sql.rstrip(";").strip()


def check_sql(sql: str) -> str:
    sql = strip_sql(sql)
    if not sql:
        raise UnsafeSQL("empty query")
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", sql)  # ignore keywords inside string literals
    if ";" in no_strings:
        raise UnsafeSQL("only one statement is allowed")
    if not re.match(r"^\s*(select|with)\b", no_strings, re.I):
        raise UnsafeSQL("only SELECT / WITH queries are allowed")
    bad = _FORBIDDEN.search(no_strings)
    if bad:
        raise UnsafeSQL(f"forbidden keyword: {bad.group(0).upper()}")
    return sql


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False
    elapsed_ms: float = 0.0

    def preview(self, n: int = 20) -> str:
        head = " | ".join(self.columns)
        lines = [" | ".join(_fmt(v) for v in r) for r in self.rows[:n]]
        more = f"\n(result truncated at {len(self.rows)} rows)" if self.truncated else ""
        extra = f"\n... {len(self.rows) - n} more rows" if len(self.rows) > n else ""
        return "\n".join([head, *lines]) + extra + more


def _fmt(v) -> str:
    return f"{v:.2f}" if isinstance(v, float) else str(v)


@dataclass
class Database:
    path: str | Path
    max_rows: int = 200
    timeout_s: float = 5.0
    _schema_cache: str | None = field(default=None, repr=False)

    def connect(self) -> sqlite3.Connection:
        uri = f"file:{Path(self.path).as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        con.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS
                           else sqlite3.SQLITE_DENY)
        return con

    def tables(self) -> list[str]:
        with self.connect() as con:
            return [r[0] for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]

    def table_info(self, table: str) -> str:
        """DDL + row count + 3 sample rows: what the model needs to write correct joins."""
        with self.connect() as con:
            ddl = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?",
                              (table,)).fetchone()[0]
            count = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            cur = con.execute(f'SELECT * FROM "{table}" LIMIT 3')
            cols = [d[0] for d in cur.description]
            sample = "\n".join(" | ".join(_fmt(v) for v in r) for r in cur.fetchall())
        return f"{ddl.strip()}\n-- {count} rows. Sample:\n-- {' | '.join(cols)}\n" + \
            "\n".join(f"-- {line}" for line in sample.splitlines())

    def schema(self, tables: list[str] | None = None) -> str:
        names = tables or self.tables()
        return "\n\n".join(self.table_info(t) for t in names)

    def table_summaries(self) -> str:
        """One line per table (name + columns), used for schema selection."""
        out = []
        with self.connect() as con:
            for t in self.tables():
                # PRAGMA is blocked by the authorizer, so read column names from an empty SELECT.
                cols = [d[0] for d in con.execute(f'SELECT * FROM "{t}" LIMIT 0').description]
                out.append(f"{t}({', '.join(cols)})")
        return "\n".join(out)

    def run(self, sql: str) -> QueryResult:
        sql = check_sql(sql)
        con = self.connect()
        deadline = time.monotonic() + self.timeout_s
        con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
        t0 = time.perf_counter()
        try:
            cur = con.execute(sql)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(self.max_rows + 1)
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e):
                raise sqlite3.OperationalError(f"query exceeded {self.timeout_s}s time limit") from None
            raise
        finally:
            con.close()
        return QueryResult(cols, rows[: self.max_rows], len(rows) > self.max_rows,
                           round((time.perf_counter() - t0) * 1000, 1))
