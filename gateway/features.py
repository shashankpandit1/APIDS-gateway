from __future__ import annotations

import html
import math
import re
import unicodedata
from collections import Counter
from urllib.parse import unquote_plus

import numpy as np

METHOD_CODES = {"GET": 0, "POST": 1, "PUT": 2, "DELETE": 3, "HEAD": 4, "OPTIONS": 5, "PATCH": 6}

FEATURE_NAMES = [
    "method_code",
    "path_len",
    "path_depth",
    "query_len",
    "n_query_params",
    "body_len",
    "n_body_params",
    "max_param_len",
    "payload_len",
    "entropy",
    "special_ratio",
    "digit_ratio",
    "upper_ratio",
    "pct_encoded",
    "n_quotes",
    "n_angle",
    "n_shell_meta",
    "n_traversal",
    "n_sql_kw",
    "n_sql_comment",
    "n_xss_tokens",
]
N_FEATURES = len(FEATURE_NAMES)

_PCT = re.compile(r"%[0-9a-fA-F]{2}")
_TRAVERSAL = re.compile(r"\.\.[/\\]")

# Removed strict \b boundaries on multi-character SQL keywords so space-stripped
# payloads like "UNIONSELECT" or "1'OR'1'='1" are still detected.
_SQL_KW = re.compile(
    r"union\s*(?:all\s*)?select|select.{1,80}?from|insert\s*into|drop\s*(?:table|database)|delete\s*from|"
    r"update\s+\w+\s+set|(?:sleep|benchmark|pg_sleep|extractvalue|updatexml|load_file)\s*\(|waitfor\s*delay|"
    r"information_schema|into\s*outfile|\b(?:or|and)\b\s*['\"\d()]"
)
_XSS = re.compile(
    r"<\s*script|javascript:|on(?:error|load|click|mouseover)\s*=|alert\s*\(|<\s*(?:img|iframe|svg)"
)
_SAFE_PUNCT = set("._-/=&:,@+")


def decode_payload(text: str, rounds: int = 3) -> str:
    """Recursively URL-decode (up to 3x), HTML-unescape, and normalize Unicode."""
    for _ in range(rounds):
        try:
            new = unquote_plus(text, encoding="utf-8", errors="strict")
        except UnicodeDecodeError:
            new = unquote_plus(text, encoding="latin-1")
        new = html.unescape(new)
        if new == text:
            break
        text = new
    return unicodedata.normalize("NFKC", text)


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in Counter(text).values())


def _param_values(raw: str) -> list[str]:
    values = []
    for piece in raw.split("&"):
        if not piece:
            continue
        values.append(piece.split("=", 1)[1] if "=" in piece else piece)
    return values


def extract_features(method: str, path: str, query: str, body: str) -> list[float]:
    """Convert one HTTP request into a 21-element numeric vector."""
    method = (method or "GET").upper()
    path, query, body = path or "", query or "", body or ""

    raw_payload = path + "?" + query + body
    text = decode_payload(path + " " + query + " " + body)
    lower = text.lower()
    n = max(len(text), 1)

    query_values = _param_values(query)
    body_values = _param_values(body)
    max_param_len = max((len(decode_payload(v)) for v in query_values + body_values), default=0)
    special = sum(1 for c in text if not (c.isalnum() or c.isspace() or c in _SAFE_PUNCT))

    return [
        float(METHOD_CODES.get(method, 7)),
        float(len(path)),
        float(path.count("/")),
        float(len(query)),
        float(len(query_values)),
        float(len(body)),
        float(len(body_values)),
        float(max_param_len),
        float(len(text)),
        shannon_entropy(text),
        special / n,
        sum(c.isdigit() for c in text) / n,
        sum(c.isupper() for c in text) / n,
        float(len(_PCT.findall(raw_payload))),
        float(text.count('"') + text.count("'")),
        float(text.count("<") + text.count(">")),
        float(text.count(";") + text.count("|") + text.count("`") + text.count("$(")),
        float(len(_TRAVERSAL.findall(text))),
        float(len(_SQL_KW.findall(lower))),
        float(text.count("--") + text.count("/*")),
        float(len(_XSS.findall(lower))),
    ]


def features_from_df(df) -> np.ndarray:
    """Batch-convert a DataFrame (method, path, query, body) into a float32 NumPy matrix.

    pandas is NOT imported at module load: the gateway imports this module in every worker
    and must not pay pandas' start-up time / RAM just for this offline helper.
    """
    rows = [
        extract_features(m, p, q, b)
        for m, p, q, b in zip(df["method"], df["path"], df["query"], df["body"])
    ]
    return np.asarray(rows, dtype=np.float32).reshape(-1, N_FEATURES)
