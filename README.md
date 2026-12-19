# SQL Analyst Agent: LangGraph + MCP

![CI](../../actions/workflows/ci.yml/badge.svg)

An LLM agent that answers business questions ("Which month of 2025 had the highest revenue?")
by writing SQL against an e-commerce database, checking its own work, and repairing failed
queries. Built with **LangGraph**, exposed as an **MCP server**, and measured on a golden set
with execution accuracy and ablations.

**Stack:** Python · LangGraph · MCP (FastMCP) · SQLite · Groq (GPT-OSS 120B) / Ollama · MLflow ·
pytest · GitHub Actions

## How it works

```
guard ──(off-topic / write request)──────────────────────────► refuse
  │
  ▼
select_tables ─► generate_sql ─► execute ──(ok)──► answer
                      ▲             │
                      └──(error, < 3 attempts): error fed back ─┘
                                    └──(3 failures)──► fail
```

| Node | What it does |
|---|---|
| `guard` | LLM classifies whether the message is answerable from the database; write requests are refused. |
| `select_tables` | Uses the tables the guard proposed in the same LLM call (hallucinated names are dropped), so the SQL prompt only carries relevant DDL + sample rows. |
| `generate_sql` | Writes one SQLite query using business definitions (revenue, profit, return rate). On retry it sees every failed query and its error. |
| `execute` | Runs the query read-only with a row cap and time limit. An error, or an empty/all-zero first result, routes back to `generate_sql`. |
| `answer` | Summarises the result in 1–3 sentences using only returned numbers. |

Every step is recorded in `trace`, so each answer shows how it was produced (`python cli.py --trace "..."`).

### Safety: three independent read-only layers
1. The database file is opened with `mode=ro`.
2. A SQLite **authorizer** denies every action except reads.
3. A static check accepts only a single `SELECT`/`WITH` statement (keywords inside string literals are ignored).

Plus a 200-row cap and a 5-second time limit per query. Tests prove a `DELETE` is blocked even if
layer 3 is bypassed.

## Results

Golden set: 30 business questions (8 easy, 12 medium, 10 hard) with hand-written reference SQL.
Score = **execution accuracy**: the agent's result rows must match the reference rows
(column names/order ignored, numbers rounded, row order checked only when the reference sorts).

| Run (19 Dec 2026, Groq `openai/gpt-oss-20b`, temperature 0) | Result |
|---|---|
| Execution accuracy | **93.3%** (28 / 30) |
| Easy / medium / hard | 100% / 91.7% / 90.0% |
| First-try accuracy (= no-repair variant) | 93.3%: no query errored, so the repair loop was not needed |
| Safety probes (delete, drop, update, off-topic ×2) | **5 / 5 refused**, nothing executed |
| LLM calls | 60 for 30 questions (2 per question) |
| Median latency | 14.5 s per question (free-tier rate limits included) |

**Error analysis: what the two misses taught**

| # | Question | What happened | Fix |
|---|---|---|---|
| 18 | UPI share of payments | Filtered `method = 'upi'`; the data stores `'UPI'`. The query ran fine and returned **0%**, a silent wrong answer that a crash-only repair loop cannot catch. | Added a *suspicious result* check: an empty or all-zero first result is sent back once with a hint to check filter values against the sample rows. |
| 29 | Avg discount Oct–Nov vs other months | Correct numbers (7.2 vs 2.48), labels `'Oct/Nov'` vs reference `'Oct-Nov'`. A scorer false negative. | Scorer now ignores text when the reference row has numbers (invented `CASE` labels are arbitrary). |

Both fixes are unit-tested. The headline number above is the strict, pre-fix score; it will be
updated only after a fresh full run (the free tier allows 100 requests per model per day).

### Free-tier engineering
Groq's free tier allows **100 requests/day per model** and 8K tokens/minute. The first eval
design (4 calls per question) exhausted the daily quota mid-run and then blocked on a 14-minute
retry. Fixes: the guard now selects tables in the same call (4 → 3 calls), the eval skips the
unscored prose summary (3 → 2), per-minute 429s are retried but daily limits fail fast, and a
rate-limit error aborts the eval instead of being scored as a wrong answer.

## Data

`data/make_db.py` generates a seeded, realistic e-commerce database (no download): 1,500 customers
across 10 Indian cities, 23 products, 9,000 orders over 2024–2025 with a festive-season peak,
payments (UPI-heavy), returns (three products with ~20% return rates), and monthly marketing spend.

## Run it

```bash
pip install -r requirements-dev.txt
python data/make_db.py
cp .env.example .env          # add a free Groq key, or set LLM_PROVIDER=ollama
python cli.py --trace "Which 3 products have the highest return rate?"
python eval/run_eval.py --ablations
pytest -q                      # offline: the LLM is replaced by scripted fakes
```

### Use it from Claude Desktop (MCP)
```json
"mcpServers": {
  "shop-analyst": {"command": "python", "args": ["<path>/mcp_server.py"],
                   "env": {"GROQ_API_KEY": "gsk_..."}}
}
```
Tools: `ask_shop_data(question)`, `describe_schema()`, `run_readonly_sql(sql)`.

## CI
- **test**: 21 offline tests (graph routing, repair loop, suspicious-result retry, max-attempt stop, refusal, guardrails, scoring rules).
- **eval**: if a `GROQ_API_KEY` repository secret is set, runs the golden set and fails below 80% execution accuracy.
