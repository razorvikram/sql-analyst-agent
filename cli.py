"""Ask the agent from the terminal.

    python cli.py "Which month of 2025 had the highest revenue?"
    python cli.py --trace "Top 3 products by return rate"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent import Database, ask, build_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--db", default=str(Path(__file__).with_name("data") / "shop.db"))
    ap.add_argument("--trace", action="store_true", help="print every graph step")
    args = ap.parse_args()

    st = ask(build_graph(Database(args.db)), args.question)
    print(st.get("answer"))
    if st.get("sql"):
        print(f"\nSQL ({st.get('attempts')} attempt(s)):\n{st['sql']}")
    if args.trace:
        print("\nTrace:")
        for t in st.get("trace", []):
            print(" ", json.dumps({k: v for k, v in t.items() if k != "t"}))


if __name__ == "__main__":
    main()
