"""Reproduce the banking-backend results quoted in results/RESULTS.md and docs/.

    python results/run_banking_eval.py offline            # gold-set metrics, no servers needed
    python results/run_banking_eval.py harness            # needs `python run.py` running (default rate limit)
    python results/run_banking_eval.py latency [--n 300]  # needs run.py started with RATE_LIMIT_MAX_REQ=100000

Outputs (results/):
  banking_model_comparison.csv  - each model, ML-only and rules OR ML, on datasets/gold_eval.jsonl
  banking_layer_ablation.csv    - rules_only / ml_only / rules_or_ml for the active model
  legacy_shop_comparison.csv    - same models on the frozen e-commerce gold set (forgetting check)
  attack_harness.csv            - the 29 attacker checks, direct vs through the gateway
  latency_banking.csv           - sequential request latency, direct vs gateway
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from gateway.security_layers import APIDSRuleEngine  # noqa: E402

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
GOLD = ROOT / "datasets" / "gold_eval.jsonl"
LEGACY_GOLD = ROOT / "datasets" / "legacy_shop" / "gold_eval.jsonl"
CATEGORIES = ["sqli", "xss", "cmdi", "traversal", "code_injection", "ldap", "ssrf"]


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _models() -> list[tuple[str, Path, float]]:
    """model_v3 (shipped baseline) plus every retrained model still in models/."""
    out = []
    for meta_path in sorted(MODELS.glob("model_*_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rf = meta["random_forest"]
        out.append((meta["version"], MODELS / rf["file"], float(rf["threshold"])))
    out.sort(key=lambda m: (m[0] != "model_v3", m[0]))
    return out


def _metrics(pred: np.ndarray, rows: list[dict]) -> dict[str, str]:
    y = np.array([r["label"] for r in rows])
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {
        "Precision": f"{prec:.4f}",
        "Recall": f"{rec:.4f}",
        "F1_Score": f"{f1:.4f}",
        "False_Positive_Rate": f"{fp / max(int((y == 0).sum()), 1):.4f}",
    }
    for cat in CATEGORIES:
        mask = np.array([r["label"] == 1 and r.get("category") == cat for r in rows])
        out[f"{cat}_Recall"] = f"{pred[mask].mean():.4f}" if mask.any() else ""
    enc = np.array([r["label"] == 1 and bool(r.get("is_encoded")) for r in rows])
    out["Encoded_Bypass_Catch_Rate"] = f"{pred[enc].mean():.4f}" if enc.any() else ""
    return out


def _scores(onnx_path: Path, rows: list[dict]) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    X = np.array([r["features"] for r in rows], dtype=np.float32)
    return sess.run(None, {"input": X})[1][:, 1]


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(ROOT)}")
    for r in rows:
        print("   ", {k: v for k, v in r.items() if k in ("Model", "Layer", "Mode", "Precision", "Recall", "False_Positive_Rate")})


def offline() -> None:
    engine = APIDSRuleEngine()
    active = json.loads((MODELS / "active_model.json").read_text(encoding="utf-8"))["version"]
    for gold_path, out_name in ((GOLD, "banking_model_comparison.csv"), (LEGACY_GOLD, "legacy_shop_comparison.csv")):
        rows = _rows(gold_path)
        rule_hits = np.array([engine.inspect(r["path"], r["query"], r["body"]) is not None for r in rows])
        table = [{"Model": "rules_only", "Mode": "rules", "Threshold": "", **_metrics(rule_hits, rows)}]
        for version, onnx_path, thr in _models():
            ml = _scores(onnx_path, rows) >= thr
            name = version + (" (active)" if version == active else "")
            table.append({"Model": name, "Mode": "ml_only", "Threshold": f"{thr:.4f}", **_metrics(ml, rows)})
            table.append({"Model": name, "Mode": "rules_or_ml", "Threshold": f"{thr:.4f}", **_metrics(ml | rule_hits, rows)})
        _write(RESULTS / out_name, table)

    rows = _rows(GOLD)
    meta = json.loads((MODELS / f"{active}_meta.json").read_text(encoding="utf-8"))
    ml = _scores(MODELS / meta["random_forest"]["file"], rows) >= float(meta["random_forest"]["threshold"])
    rules = np.array([engine.inspect(r["path"], r["query"], r["body"]) is not None for r in rows])
    _write(
        RESULTS / "banking_layer_ablation.csv",
        [
            {"Layer": "rules_only", **_metrics(rules, rows)},
            {"Layer": "ml_only", **_metrics(ml, rows)},
            {"Layer": "rules_or_ml", **_metrics(ml | rules, rows)},
        ],
    )
    evasive = [r for r, hit in zip(rows, rules) if r["label"] == 1 and not hit]
    print(f"gold attacks that evade the rules: {len(evasive)} -> {[r['query'] or r['body'] for r in evasive]}")


def harness() -> None:
    from attacker.runner import run_harness

    table = []
    results = {t: run_harness(t) for t in ("direct", "gateway")}
    for i, f_direct in enumerate(results["direct"]):
        f_gw = results["gateway"][i]
        table.append(
            {
                "Suite": f_direct.suite,
                "Attack": f_direct.attack_type,
                "Severity": f_direct.severity,
                "Direct_HTTP": f_direct.status_code,
                "Direct_Outcome": f_direct.outcome,
                "Gateway_HTTP": f_gw.status_code,
                "Gateway_Outcome": f_gw.outcome,
            }
        )
    _write(RESULTS / "attack_harness.csv", table)
    for t in ("direct", "gateway"):
        counts: dict[str, int] = {}
        for f in results[t]:
            counts[f.outcome] = counts.get(f.outcome, 0) + 1
        print(f"{t}: {counts}")


def latency(n: int) -> None:
    import httpx

    from attacker.config import BACKEND_URL, GATEWAY_URL

    def _measure(base: str) -> list[float]:
        out = []
        with httpx.Client(trust_env=False, timeout=5.0) as c:
            for _ in range(20):  # warm-up
                c.get(f"{base}/api/accounts?limit=5")
            for i in range(n):
                t0 = time.perf_counter()
                r = c.get(f"{base}/api/accounts?limit=5&offset={i % 50}")
                out.append((time.perf_counter() - t0) * 1000.0)
                if r.status_code != 200:
                    raise SystemExit(f"{base} answered {r.status_code}; start run.py with RATE_LIMIT_MAX_REQ=100000")
        return out

    def _row(name: str, xs: list[float]) -> dict[str, str]:
        q = np.percentile(xs, [50, 95, 99])
        return {"Target": name, "n": str(len(xs)), "min_ms": f"{min(xs):.3f}", "p50_ms": f"{q[0]:.3f}",
                "p95_ms": f"{q[1]:.3f}", "p99_ms": f"{q[2]:.3f}", "mean_ms": f"{statistics.mean(xs):.3f}"}

    direct = _measure(BACKEND_URL)
    gw = _measure(GATEWAY_URL)
    rd, rg = _row("Direct Backend (8001)", direct), _row("Full 4-Layer AI Gateway (8000)", gw)
    overhead = {"Target": "Added Gateway Overhead", "n": "",
                **{k: f"{float(rg[k]) - float(rd[k]):.3f}" for k in ("min_ms", "p50_ms", "p95_ms", "p99_ms", "mean_ms")}}
    _write(RESULTS / "latency_banking.csv", [rd, rg, overhead])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["offline", "harness", "latency"])
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    {"offline": offline, "harness": harness, "latency": lambda: latency(a.n)}[a.mode]()


if __name__ == "__main__":
    main()
