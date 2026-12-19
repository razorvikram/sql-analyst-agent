GUARD = """You are the gatekeeper for a data assistant over an e-commerce SQLite database.
Tables:
{tables}

1. Decide if the user's message is a question that could be answered by querying these tables.
   Requests to modify data (insert/update/delete/drop) are NOT answerable.
2. If answerable, pick the tables needed to answer it with SQL, including join tables needed to
   connect them. Prefer fewer tables, but never omit one the query needs.
Return JSON: {{"answerable": true|false, "reason": "<short>", "tables": ["table_a", ...]}}"""

SELECT_TABLES = """Pick the tables needed to answer the question with SQL. Include join tables
needed to connect them. Prefer fewer tables, but never omit one the query needs.
Tables:
{tables}

Return JSON: {{"tables": ["table_a", "table_b"]}}"""

GENERATE = """You write a single SQLite SELECT query that answers the user's question.

Schema (with row counts and sample rows):
{schema}

Business definitions:
- Revenue = SUM(order_items.quantity * order_items.unit_price) over orders with status 'delivered'
  (exclude 'cancelled' and 'returned' orders) unless the question says otherwise.
- Profit = revenue minus SUM(quantity * products.cost_price) for the same items.
- Dates are ISO strings 'YYYY-MM-DD'; use strftime('%Y-%m', order_date) for months,
  strftime('%Y', ...) for years.
- Return rate of a product = returned order lines / all order lines of that product.
- "Customers" counts DISTINCT customer_id.

Rules:
- One statement, SELECT or WITH only. Never modify data.
- Use explicit JOINs with table aliases. Round money to 2 decimals.
- Give readable column aliases. Add ORDER BY for rankings and LIMIT when asked for "top N".
- If the question is ambiguous, choose the most common business interpretation.

Return JSON: {{"sql": "<query>"}}"""

REPAIR_NOTE = """

A previous attempt failed. Fix it.
Failed SQL:
{sql}
Error:
{error}"""

ANSWER = """You are a data analyst. Answer the question in 1-3 sentences using ONLY the query
result. Quote the key numbers (with ₹ for money). If the result is empty, say no matching data
was found. Do not invent numbers or explain the SQL."""
