"""MCP server: exposes the SQL analyst agent as tools any MCP client can call
(Claude Desktop, Claude Code, Cursor, ...).

    python mcp_server.py            # stdio transport

Claude Desktop config (claude_desktop_config.json):
    "mcpServers": {"shop-analyst": {"command": "python", "args": ["<path>/mcp_server.py"],
                   "env": {"GROQ_API_KEY": "..."}}}
"""
from __future__ import annotations

import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from agent import Database, UnsafeSQL, ask, build_graph

DB_PATH = os.environ.get("SHOP_DB", str(Path(__file__).with_name("data") / "shop.db"))
db = Database(DB_PATH)
mcp = FastMCP("shop-analyst")
_graph = None


def graph():
    global _graph
    if _graph is None:
        _graph = build_graph(db)
    return _graph


@mcp.tool()
def ask_shop_data(question: str) -> dict:
    """Answer a business question about the shop database in plain English.
    Returns the answer, the SQL that produced it and the result rows."""
    st = ask(graph(), question)
    return {"answer": st.get("answer"), "status": st.get("status"), "sql": st.get("sql"),
            "columns": st.get("columns"), "rows": (st.get("rows") or [])[:50],
            "attempts": st.get("attempts")}


@mcp.tool()
def describe_schema() -> str:
    """Tables, columns, row counts and sample rows of the shop database."""
    return db.schema()


@mcp.tool()
def run_readonly_sql(sql: str) -> dict:
    """Run one read-only SELECT query (max 200 rows). Writes are rejected."""
    try:
        res = db.run(sql)
    except UnsafeSQL as e:
        return {"error": f"rejected: {e}"}
    except Exception as e:  # noqa: BLE001 - report SQL errors to the client
        return {"error": str(e)}
    return {"columns": res.columns, "rows": [list(r) for r in res.rows], "truncated": res.truncated}


if __name__ == "__main__":
    mcp.run()
