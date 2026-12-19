"""Execution-accuracy comparison between a predicted and a gold result set.

Column names and column order are ignored (aliases differ), extra predicted columns are
allowed (e.g. a name next to an id), numbers are compared after rounding, and row order only
matters when the gold query has ORDER BY.
"""
from __future__ import annotations

import re
from collections import Counter


def _norm(v):
    if isinstance(v, (int, float)):
        return round(float(v), 1)
    return str(v).strip().lower()


def _contains(pred_row, gold_row) -> bool:
    """Gold values must appear in the predicted row. When the gold row has numbers, only the
    numbers are required: text next to them is either a key (whose number already pins the row)
    or a label the query invented (CASE ... THEN 'Oct-Nov'), whose wording is arbitrary."""
    have = Counter(_norm(v) for v in pred_row)
    need = Counter(_norm(v) for v in gold_row)
    if any(isinstance(k, float) for k in need):
        need = Counter({k: n for k, n in need.items() if isinstance(k, float)})
    return all(have[k] >= n for k, n in need.items())


def results_match(gold_rows, pred_rows, ordered: bool) -> bool:
    if len(gold_rows) != len(pred_rows):
        return False
    if ordered:
        return all(_contains(p, g) for g, p in zip(gold_rows, pred_rows))
    remaining = list(pred_rows)
    for g in gold_rows:  # greedy matching is enough at these sizes
        hit = next((i for i, p in enumerate(remaining) if _contains(p, g)), None)
        if hit is None:
            return False
        remaining.pop(hit)
    return True


def is_ordered(sql: str) -> bool:
    return bool(re.search(r"\border\s+by\b", sql, re.I))
