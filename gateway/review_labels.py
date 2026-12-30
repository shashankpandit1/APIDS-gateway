"""Human review of individual audit-log entries.

An operator can mark any logged request as

* ``normal`` - a verified, legitimate request (e.g. a real customer that got blocked or
  flagged), or
* ``attack`` - a malicious request the gateway let through.

Reviews are stored in ``gateway/logs/review_labels.json`` (next to ``audit.jsonl``) and are
applied by ``daily_trainer.load_training_data`` on the next retraining run. A review always wins
over the automatic labelling rules, and applies to every identical request (same method, path,
query and body) in the lookback window.

Note: retraining changes only the ML model. A legitimate request blocked by an APIDS *rule*
(``layer == "APIDS_RULE"``) is still blocked by that rule after retraining.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_LABELS = {"normal", "attack"}
_LOCK = threading.Lock()


def default_path(audit_log_path: Path) -> Path:
    return Path(audit_log_path).with_name("review_labels.json")


def entry_id(rec: dict[str, Any]) -> str:
    """The entry's own ``id`` (written since review support was added), or a stable hash of
    the fields that identify an older entry."""
    rid = rec.get("id")
    if isinstance(rid, str) and rid:
        return rid
    key = "|".join(
        str(rec.get(k, "")) for k in ("timestamp", "client_ip", "method", "path", "query", "correlation_id")
    )
    return "h" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:15]


def request_key(rec: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(rec.get("method", "GET")).upper(),
        str(rec.get("path", "")),
        str(rec.get("query", "")),
        str(rec.get("body", "")),
    )


def load(path: Path) -> dict[str, dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict) and v.get("label") in VALID_LABELS}


def _atomic_write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def set_label(path: Path, rec: dict[str, Any], label: str | None, note: str = "") -> dict[str, Any] | None:
    """Set (``normal``/``attack``) or clear (``None``) the review label of one audit entry."""
    if label is not None and label not in VALID_LABELS:
        raise ValueError(f"label must be one of {sorted(VALID_LABELS)} or null")
    rid = entry_id(rec)
    with _LOCK:
        data = load(path)
        if label is None:
            data.pop(rid, None)
            _atomic_write(Path(path), data)
            return None
        item = {
            "label": label,
            "note": note[:500],
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            # enough context to understand the review without the audit log
            "method": rec.get("method"),
            "path": rec.get("path"),
            "query": rec.get("query"),
            "decision": rec.get("decision"),
            "layer": rec.get("layer"),
            "rule_or_score": rec.get("rule_or_score"),
        }
        data[rid] = item
        _atomic_write(Path(path), data)
        return item
