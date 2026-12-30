from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import onnxruntime as ort
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType

from gateway.features import FEATURE_NAMES, N_FEATURES, extract_features
from gateway import review_labels
from gateway.security_layers import APIDSRuleEngine

GATEWAY_DIR = Path(__file__).resolve().parent
BASE_DIR = GATEWAY_DIR.parent
# Same env overrides as the gateway, so the trainer reads the log (and review labels) it writes.
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", str(GATEWAY_DIR / "logs" / "audit.jsonl")))
ATTACK_SEEDS_PATH = BASE_DIR / "datasets" / "attack_seeds.jsonl"
GOLD_EVAL_PATH = BASE_DIR / "datasets" / "gold_eval.jsonl"
REPLAY_SAMPLE_PATH = BASE_DIR / "datasets" / "replay_sample.npz"
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR / "models")))
TRAINER_RUNS_CSV = BASE_DIR / "results" / "trainer_runs.csv"

MIN_NORMAL_ROWS = 200
MIN_ATTACK_ROWS = 100
MIN_IFOREST_NORMAL = 1000
KEEP_LAST_MODELS = 5
# Regression gate (see evaluate_pipeline_on_gold)
GATE_FPR_TOLERANCE = 0.01      # pipeline FPR may not rise by more than this
GATE_RECALL_TOLERANCE = 0.02   # pipeline recall may not fall by more than this
GATE_MIN_ML_RECALL = 0.85      # ML-only recall floor, so a model cannot hide behind the rules
VERSIONED_META_RE = re.compile(r"^model_\d{8}_\d{4}(?:_\d{2})?_meta\.json$")
OPSET = {"": 17, "ai.onnx.ml": 3}


def _parse_iso_ts(ts_str: str) -> datetime | None:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _stored_features(rec: dict[str, Any]) -> list[float] | None:
    feats = rec.get("features")
    if isinstance(feats, list) and len(feats) == N_FEATURES:
        try:
            vec = [float(x) for x in feats]
        except (TypeError, ValueError):
            return None
        return vec if np.isfinite(vec).all() else None
    return None


def _row_features(rec: dict[str, Any]) -> list[float]:
    feats = _stored_features(rec)
    if feats is not None:
        return feats
    return extract_features(
        str(rec.get("method", "GET")).upper(),
        str(rec.get("path", "")),
        str(rec.get("query", "")),
        str(rec.get("body", "")),
    )


def load_training_data(
    *,
    audit_log_path: Path = AUDIT_LOG_PATH,
    attack_seeds_path: Path = ATTACK_SEEDS_PATH,
    since_hours: float = 24.0,
    include_ml_blocks: bool = False,
    include_ml_flagged: bool = False,
    review_labels_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build the training set from the audit log + attack seeds.

    Automatic labels: clean ALLOW -> normal (0); APIDS_RULE block -> attack (1); everything
    else (floods, admin calls, ML-flagged ALLOWs unless ``include_ml_flagged``) is excluded.

    Human reviews (``review_labels.json``, see gateway/review_labels.py) override the automatic
    labels: an entry reviewed as ``normal`` is trained as normal even if it was blocked or
    flagged, and one reviewed as ``attack`` is trained as an attack even if it was allowed.
    A review applies to every identical request (method, path, query, body) in the window.
    """
    rows: list[list[float]] = []
    labels: list[int] = []
    seen_audit: set[tuple[str, str, str, str, int]] = set()
    seen_seeds: set[tuple[str, str, str, str]] = set()
    counts = {
        "audit_allow": 0,
        "audit_block": 0,
        "seed_attack": 0,
        "skipped_unreliable": 0,
        "reviewed_normal": 0,
        "reviewed_attack": 0,
    }
    cutoff = (
        datetime.now(timezone.utc) - timedelta(hours=since_hours)
        if since_hours > 0
        else None
    )
    reviews = review_labels.load(
        review_labels_path if review_labels_path is not None else review_labels.default_path(audit_log_path)
    )

    records: list[dict[str, Any]] = []
    if audit_log_path.exists():
        with audit_log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(rec.get("path", "")).startswith("/gateway/"):
                    continue
                if cutoff is not None:
                    ts = _parse_iso_ts(str(rec.get("timestamp", "")))
                    if ts is not None and ts < cutoff:
                        continue
                records.append(rec)

    # A review of one entry labels every identical request in the window.
    reviewed_by_request: dict[tuple[str, str, str, str], int] = {}
    for rec in records:
        review = reviews.get(review_labels.entry_id(rec))
        if review:
            reviewed_by_request[review_labels.request_key(rec)] = 0 if review["label"] == "normal" else 1

    for rec in records:
        decision = str(rec.get("decision", ""))
        layer = str(rec.get("layer", ""))

        # Audit rows store REDACTED (+512-char truncated) bodies. Without the stored
        # feature vector, recomputing from them would silently skew training
        # (e.g. "[REDACTED]" has a different length than the real password).
        if _stored_features(rec) is None and (
            "[REDACTED]" in str(rec.get("body", ""))
            or "[REDACTED]" in str(rec.get("query", ""))
            or len(str(rec.get("body", ""))) >= 512
        ):
            counts["skipped_unreliable"] += 1
            continue

        req_key = review_labels.request_key(rec)
        if req_key in reviewed_by_request:
            label = reviewed_by_request[req_key]
            audit_key = (*req_key, label)
            if audit_key in seen_audit:
                continue
            seen_audit.add(audit_key)
            rows.append(_row_features(rec))
            labels.append(label)
            counts["reviewed_normal" if label == 0 else "reviewed_attack"] += 1
            continue

        if decision == "ALLOW" and layer in {"PASS", "ML_MONITOR"}:
            # In ML_MODE=monitor a request the model flagged is still ALLOWed. Treating
            # it as "normal" would teach the next model to accept exactly what the
            # current one found suspicious (self-reinforcing evasion).
            if not include_ml_flagged and str(rec.get("ml_source", "none")) not in {"none", ""}:
                counts["skipped_unreliable"] += 1
                continue
            audit_key = (*req_key, 0)
            if audit_key in seen_audit:
                continue
            seen_audit.add(audit_key)
            rows.append(_row_features(rec))
            labels.append(0)
            counts["audit_allow"] += 1
        elif decision == "BLOCK" and (
            layer == "APIDS_RULE"
            or (include_ml_blocks and layer == "ML_ENFORCE")
        ):
            audit_key = (*req_key, 1)
            if audit_key in seen_audit:
                continue
            seen_audit.add(audit_key)
            rows.append(_row_features(rec))
            labels.append(1)
            counts["audit_block"] += 1

    if attack_seeds_path.exists():
        with attack_seeds_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                method = str(rec.get("method", "GET")).upper()
                path = str(rec.get("path", "/"))
                query = str(rec.get("query", ""))
                body = str(rec.get("body", ""))
                key = (method, path, query, body)
                if key not in seen_seeds:
                    seen_seeds.add(key)
                    rows.append(_row_features(rec))
                    labels.append(1)
                    counts["seed_attack"] += 1

    X = np.asarray(rows, dtype=np.float32).reshape(-1, N_FEATURES)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, counts


def atomic_write_json(path: Path, payload: Any) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def load_gold_set(gold_eval_path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows: list[list[float]] = []
    labels: list[int] = []
    with gold_eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows.append(_row_features(rec))
            labels.append(int(rec["label"]))
    return (
        np.asarray(rows, dtype=np.float32).reshape(-1, N_FEATURES),
        np.asarray(labels, dtype=np.int64),
    )


def evaluate_onnx_on_gold(
    onnx_path: Path, threshold: float, X_gold: np.ndarray, y_gold: np.ndarray
) -> tuple[float, float]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probs = sess.run(None, {"input": X_gold.astype(np.float32)})[1][:, 1]
    preds = probs >= threshold
    normal_mask = y_gold == 0
    attack_mask = y_gold == 1
    fpr = float(preds[normal_mask].mean()) if normal_mask.any() else 0.0
    recall = float(preds[attack_mask].mean()) if attack_mask.any() else 0.0
    return fpr, recall


def load_gold_rule_hits(gold_eval_path: Path) -> np.ndarray:
    """Which gold rows the deterministic APIDS rules already block (same order as load_gold_set)."""
    engine = APIDSRuleEngine()
    hits: list[bool] = []
    with gold_eval_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            hits.append(
                engine.inspect(str(rec.get("path", "")), str(rec.get("query", "")), str(rec.get("body", ""))) is not None
            )
    return np.asarray(hits, dtype=bool)


def evaluate_pipeline_on_gold(
    onnx_path: Path, threshold: float, X_gold: np.ndarray, y_gold: np.ndarray, rule_hits: np.ndarray
) -> dict[str, float]:
    """Score a model as deployed: a request is blocked if the rules OR the model flag it.

    Returns pipeline fpr/recall, ML-only fpr/recall, and how many rule-evading gold attacks
    the model catches (that is the part of the detection only the ML layer provides).
    """
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ml = sess.run(None, {"input": X_gold.astype(np.float32)})[1][:, 1] >= threshold
    blocked = ml | rule_hits
    normal = y_gold == 0
    attack = y_gold == 1
    evasive = attack & ~rule_hits

    def _rate(pred: np.ndarray, mask: np.ndarray) -> float:
        return float(pred[mask].mean()) if mask.any() else 0.0

    return {
        "fpr": _rate(blocked, normal),
        "recall": _rate(blocked, attack),
        "ml_fpr": _rate(ml, normal),
        "ml_recall": _rate(ml, attack),
        "evasive_hits": float(ml[evasive].sum()),
        "evasive_total": float(evasive.sum()),
    }


def get_active_meta_info(models_dir: Path) -> tuple[str, dict[str, Any]] | None:
    active_path = models_dir / "active_model.json"
    meta_filename = "baseline_v2_meta.json"
    if active_path.exists():
        with active_path.open("r", encoding="utf-8") as f:
            meta_filename = json.load(f).get("meta_file", meta_filename)
    meta_path = models_dir / meta_filename
    if not meta_path.exists():
        return None
    with meta_path.open("r", encoding="utf-8") as f:
        return meta_filename, json.load(f)


def append_trainer_run(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "candidate_version",
        "active_version",
        "decision",
        "reason",
        "cand_fpr",
        "active_fpr",
        "cand_recall",
        "active_recall",
        "n_normal",
        "n_attack",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def prune_old_models(models_dir: Path, keep: int = KEEP_LAST_MODELS, active_meta_file: str = "") -> None:
    metas = sorted(
        [p for p in models_dir.iterdir() if VERSIONED_META_RE.match(p.name)],
        key=lambda p: p.name,
    )
    if len(metas) <= keep:
        return
    to_remove = metas[: len(metas) - keep]
    for meta_path in to_remove:
        if meta_path.name == active_meta_file:
            continue
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta_obj = json.load(f)
            for key in ("random_forest", "iforest"):
                model_file = meta_obj.get(key, {}).get("file")
                if model_file and model_file.startswith("model_"):
                    m_path = models_dir / model_file
                    if m_path.exists():
                        m_path.unlink()
            meta_path.unlink()
        except OSError:
            pass


def train_iforest(
    X_normal: np.ndarray,
    *,
    model_version: str,
    models_dir: Path,
    X_gold: np.ndarray | None = None,
    y_gold: np.ndarray | None = None,
    min_iforest_normal: int = MIN_IFOREST_NORMAL,
) -> dict[str, Any]:
    # Deduplicate by feature vector while preserving chronological (append) order
    if len(X_normal) > 0:
        _, unique_idx = np.unique(X_normal, axis=0, return_index=True)
        unique_idx.sort()
        X_unique = X_normal[unique_idx]
    else:
        X_unique = X_normal

    if len(X_unique) < min_iforest_normal:
        note = f"skipped: {len(X_unique)} unique normal rows < {min_iforest_normal} minimum"
        print(f"[IFOREST] {note}")
        return {
            "file": "baseline_v2_iforest.onnx",
            "threshold": 0.15381385385990143,
            "enabled": False,
            "note": note,
            "rule": "block when -onnx['scores'] > threshold",
            "parity_max_diff": None,
            "val_fpr": None,
            "gold_recall": None,
        }

    # Time-ordered split: oldest 80% train, newest 20% validate
    split_idx = int(len(X_unique) * 0.80)
    X_iso_tr = X_unique[:split_idx]
    X_iso_val = X_unique[split_idx:]
    iso = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1)
    iso.fit(X_iso_tr)

    onx_iso = to_onnx(
        iso,
        initial_types=[("input", FloatTensorType([None, N_FEATURES]))],
        target_opset=OPSET,
    )
    tmp_iso_path = models_dir / f"{model_version}_iforest.onnx.tmp"
    final_iso_path = models_dir / f"{model_version}_iforest.onnx"
    with tmp_iso_path.open("wb") as f:
        f.write(onx_iso.SerializeToString())

    iso_sess = ort.InferenceSession(str(tmp_iso_path), providers=["CPUExecutionProvider"])
    onnx_val_scores = -iso_sess.run(None, {"input": X_iso_val.astype(np.float32)})[1].ravel()
    sk_val_scores = -iso.decision_function(X_iso_val)
    iso_max_diff = float(np.max(np.abs(onnx_val_scores - sk_val_scores)))
    assert iso_max_diff < 1e-4, f"IsolationForest ONNX parity check failed: max_diff={iso_max_diff}"
    print(f"IsolationForest ONNX parity OK: max_diff={iso_max_diff:.2e}")

    iso_thr = float(np.percentile(onnx_val_scores, 99.0, method="higher"))
    iso_val_fpr = float((onnx_val_scores > iso_thr).mean())

    gold_recall = 0.0
    if X_gold is not None and y_gold is not None and (y_gold == 1).any():
        X_gold_atk = X_gold[y_gold == 1].astype(np.float32)
        gold_atk_scores = -iso_sess.run(None, {"input": X_gold_atk})[1].ravel()
        gold_recall = float((gold_atk_scores > iso_thr).mean())

    enabled = bool(gold_recall >= 0.20 and iso_val_fpr <= 0.01)
    if enabled:
        note = (
            f"enabled: gold_recall={gold_recall:.4f} (>= 0.20) at "
            f"val_fpr={iso_val_fpr:.4f} (<= 0.01)"
        )
    else:
        note = (
            f"disabled: gold_recall={gold_recall:.4f}, val_fpr={iso_val_fpr:.4f} "
            f"(requires gold_recall >= 0.20 and val_fpr <= 0.01)"
        )
    print(f"[IFOREST] {note}")

    os.replace(tmp_iso_path, final_iso_path)
    return {
        "file": final_iso_path.name,
        "threshold": iso_thr,
        "enabled": enabled,
        "note": note,
        "rule": "block when -onnx['scores'] > threshold",
        "parity_max_diff": iso_max_diff,
        "val_fpr": iso_val_fpr,
        "gold_recall": gold_recall,
    }


def _record_model_history(
    models_dir: Path,
    version: str,
    meta_file: str,
    prev_info: tuple[str, dict[str, Any]] | None = None,
) -> None:
    history_path = models_dir / "model_history.json"
    history: list[dict[str, Any]] = []
    if history_path.exists():
        try:
            loaded = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                history = loaded
        except (OSError, ValueError):
            history = []
    if not history and prev_info is not None:
        prev_meta_file, prev_meta = prev_info
        history.append(
            {
                "version": str(prev_meta.get("version", "")),
                "meta_file": prev_meta_file,
                "promoted_at": str(prev_meta.get("trained_at", "")),
            }
        )
    history.append(
        {
            "version": version,
            "meta_file": meta_file,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    atomic_write_json(history_path, history)


def rollback_model(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    active_info = get_active_meta_info(models_dir)
    current_meta_file = active_info[0] if active_info else ""
    candidates: list[Path] = []
    history_path = models_dir / "model_history.json"
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(history, list):
                seen_cands: set[str] = set()
                for entry in reversed(history):
                    mf = str(entry.get("meta_file", ""))
                    if not mf or mf == current_meta_file or mf in seen_cands:
                        continue
                    p = models_dir / mf
                    if p.exists():
                        candidates.append(p)
                        seen_cands.add(mf)
        except (OSError, ValueError):
            candidates = []
    if not candidates:
        candidates = sorted(
            [
                p
                for p in models_dir.iterdir()
                if p.name.endswith("_meta.json") and p.name != current_meta_file
            ],
            key=lambda p: (bool(VERSIONED_META_RE.match(p.name)), p.name),
            reverse=True,
        )
    if not candidates:
        raise RuntimeError(f"No previous model metadata found in {models_dir} to roll back to.")
    target_meta_path = None
    target_meta: dict[str, Any] = {}
    for cand in candidates:  # newest first; skip metas whose ONNX file is gone (pruned/untracked)
        with cand.open("r", encoding="utf-8") as f:
            meta_obj = json.load(f)
        rf_file = meta_obj.get("random_forest", {}).get("file")
        if not isinstance(rf_file, str) or Path(rf_file).name != rf_file or not (models_dir / rf_file).is_file():
            continue
        try:
            if meta_obj.get("feature_names") != FEATURE_NAMES:
                continue
            sess = ort.InferenceSession(str(models_dir / rf_file), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            if inp.name != "input" or inp.type != "tensor(float)" or inp.shape[-1] != N_FEATURES:
                continue
            output = sess.run(None, {"input": np.zeros((1, N_FEATURES), dtype=np.float32)})
            if len(output) < 2 or not isinstance(output[1], np.ndarray) or output[1].shape != (1, 2):
                continue
        except Exception:
            continue
        target_meta_path, target_meta = cand, meta_obj
        break
    if target_meta_path is None:
        raise RuntimeError("No previous model with an existing ONNX file to roll back to.")
    target_version = target_meta["version"]
    atomic_write_json(
        models_dir / "active_model.json",
        {"version": target_version, "meta_file": target_meta_path.name},
    )
    print(f"Rolled back active model from {current_meta_file} to {target_version} ({target_meta_path.name})")
    return {"status": "rolled_back", "version": target_version, "meta_file": target_meta_path.name}


def next_model_version(models_dir: Path) -> str:
    base = datetime.now(timezone.utc).strftime("model_%Y%m%d_%H%M")
    if not (models_dir / f"{base}_meta.json").exists():
        return base
    sec = datetime.now(timezone.utc).strftime("%S")
    return f"{base}_{sec}"


def train_and_export(
    *,
    audit_log_path: Path = AUDIT_LOG_PATH,
    attack_seeds_path: Path = ATTACK_SEEDS_PATH,
    gold_eval_path: Path = GOLD_EVAL_PATH,
    models_dir: Path = MODELS_DIR,
    trainer_runs_csv: Path = TRAINER_RUNS_CSV,
    since_hours: float = 24.0,
    include_ml_blocks: bool = False,
    include_ml_flagged: bool = False,
    min_normal: int = MIN_NORMAL_ROWS,
    min_attack: int = MIN_ATTACK_ROWS,
    min_iforest_normal: int = MIN_IFOREST_NORMAL,
    replay_path: Path = REPLAY_SAMPLE_PATH,
) -> dict[str, Any]:
    models_dir.mkdir(parents=True, exist_ok=True)
    if not gold_eval_path.is_file():
        reason = "Gold evaluation set missing; model promotion is disabled"
        print(f"[ABORT] {reason}")
        return {"status": "rejected", "reason": reason}
    X_check, y_check = load_gold_set(gold_eval_path)
    if set(y_check.tolist()) != {0, 1} or not np.isfinite(X_check).all():
        return {"status": "rejected", "reason": "Gold evaluation requires finite features and both binary classes"}
    X, y, counts = load_training_data(
        audit_log_path=audit_log_path,
        attack_seeds_path=attack_seeds_path,
        since_hours=since_hours,
        include_ml_blocks=include_ml_blocks,
        include_ml_flagged=include_ml_flagged,
    )

    n_normal = int((y == 0).sum())
    n_attack = int((y == 1).sum())
    active_info = get_active_meta_info(models_dir)
    active_version = active_info[1]["version"] if active_info else "none"

    if n_normal < min_normal or n_attack < min_attack:
        reason = (
            f"Insufficient data (normal={n_normal} < {min_normal} or "
            f"attack={n_attack} < {min_attack}); keeping active model {active_version}"
        )
        print(f"[ABORT] {reason}")
        append_trainer_run(
            trainer_runs_csv,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "candidate_version": "none",
                "active_version": active_version,
                "decision": "ABORTED",
                "reason": reason,
                "cand_fpr": "",
                "active_fpr": "",
                "cand_recall": "",
                "active_recall": "",
                "n_normal": n_normal,
                "n_attack": n_attack,
            },
        )
        return {"status": "aborted", "reason": reason, "n_normal": n_normal, "n_attack": n_attack}

    X_org_normal = X[y == 0]

    if replay_path.exists():
        with np.load(replay_path) as rep:
            X_rep = rep["X"].astype(np.float32).reshape(-1, N_FEATURES)
            y_rep = rep["y"].astype(np.int64)
        X = np.vstack([X, X_rep])
        y = np.concatenate([y, y_rep])
        counts["replay_rows"] = int(len(y_rep))

    model_version = next_model_version(models_dir)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    rf = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)

    # Export to temporary ONNX file
    onx_rf = to_onnx(
        rf,
        initial_types=[("input", FloatTensorType([None, N_FEATURES]))],
        options={id(rf): {"zipmap": False}},
        target_opset=OPSET,
    )
    tmp_onnx_path = models_dir / f"{model_version}_rf.onnx.tmp"
    final_onnx_path = models_dir / f"{model_version}_rf.onnx"
    with tmp_onnx_path.open("wb") as f:
        f.write(onx_rf.SerializeToString())

    # Verify ONNX Runtime parity against scikit-learn
    sess = ort.InferenceSession(str(tmp_onnx_path), providers=["CPUExecutionProvider"])
    onnx_probs = sess.run(None, {"input": X_val.astype(np.float32)})[1][:, 1]
    sk_probs = rf.predict_proba(X_val)[:, 1]
    max_diff = float(np.max(np.abs(onnx_probs - sk_probs)))
    assert max_diff < 1e-4, f"ONNX parity check failed: max_diff={max_diff}"

    # Calibrate threshold on validation normal traffic targeting < 1% FPR
    val_normal_probs = onnx_probs[y_val == 0]
    val_attack_probs = onnx_probs[y_val == 1]
    p99_normal = float(np.percentile(val_normal_probs, 99.0))
    threshold = max(p99_normal + 0.05, 0.50)
    threshold = min(threshold, 0.85)

    val_fpr = float((val_normal_probs >= threshold).mean())
    val_recall = float((val_attack_probs >= threshold).mean())
    val_auc = float(roc_auc_score(y_val, onnx_probs))

    # Regression gate on gold_eval.jsonl before swapping. The gateway runs rules OR ML, so the
    # gate compares the full pipeline (see evaluate_pipeline_on_gold), plus two ML-specific
    # guards so a model cannot hide behind the rules.
    cand_fpr = cand_recall = active_fpr = active_recall = 0.0
    cand: dict[str, float] = {}
    X_gold: np.ndarray | None = None
    y_gold: np.ndarray | None = None
    if gold_eval_path.exists():
        X_gold, y_gold = load_gold_set(gold_eval_path)
        rule_hits = load_gold_rule_hits(gold_eval_path)
        cand = evaluate_pipeline_on_gold(tmp_onnx_path, threshold, X_gold, y_gold, rule_hits)
        cand_fpr, cand_recall = cand["fpr"], cand["recall"]
        print(
            f"Gold gate candidate: pipeline fpr={cand_fpr:.4f} recall={cand_recall:.4f} | "
            f"ML-only fpr={cand['ml_fpr']:.4f} recall={cand['ml_recall']:.4f} | "
            f"rule-evading attacks caught {int(cand['evasive_hits'])}/{int(cand['evasive_total'])}"
        )
        failures: list[str] = []
        if cand["ml_recall"] < GATE_MIN_ML_RECALL:
            failures.append(f"ML-only recall {cand['ml_recall']:.4f} < floor {GATE_MIN_ML_RECALL:.2f}")
        active: dict[str, float] = {}
        if active_info is not None:
            active_rf = active_info[1]["random_forest"]
            active_onnx_path = models_dir / active_rf["file"]
            active_thr = float(active_rf["threshold"])
            if active_onnx_path.exists():
                active = evaluate_pipeline_on_gold(active_onnx_path, active_thr, X_gold, y_gold, rule_hits)
                active_fpr, active_recall = active["fpr"], active["recall"]
                print(
                    f"Gold gate active   : pipeline fpr={active_fpr:.4f} recall={active_recall:.4f} | "
                    f"ML-only fpr={active['ml_fpr']:.4f} recall={active['ml_recall']:.4f} | "
                    f"rule-evading attacks caught {int(active['evasive_hits'])}/{int(active['evasive_total'])}"
                )
                if cand_fpr - active_fpr > GATE_FPR_TOLERANCE:
                    failures.append(f"pipeline FPR worse ({cand_fpr:.4f} vs {active_fpr:.4f})")
                if active_recall - cand_recall > GATE_RECALL_TOLERANCE:
                    failures.append(f"pipeline recall worse ({cand_recall:.4f} vs {active_recall:.4f})")
                if cand["evasive_hits"] < active["evasive_hits"]:
                    failures.append(
                        f"catches fewer rule-evading attacks ({int(cand['evasive_hits'])} vs {int(active['evasive_hits'])})"
                    )
        if failures:
            tmp_onnx_path.unlink(missing_ok=True)
            reason = (
                f"Regression gate failed: {'; '.join(failures)} | cand_fpr={cand_fpr:.4f} "
                f"(active={active_fpr:.4f}), cand_recall={cand_recall:.4f} (active={active_recall:.4f}), "
                f"cand_ml_recall={cand['ml_recall']:.4f}"
                + (f" (active={active['ml_recall']:.4f})" if active else "")
            )
            print(f"[REJECTED] {reason}")
            append_trainer_run(
                trainer_runs_csv,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "candidate_version": model_version,
                    "active_version": active_version,
                    "decision": "REJECTED",
                    "reason": reason,
                    "cand_fpr": f"{cand_fpr:.4f}",
                    "active_fpr": f"{active_fpr:.4f}",
                    "cand_recall": f"{cand_recall:.4f}",
                    "active_recall": f"{active_recall:.4f}",
                    "n_normal": n_normal,
                    "n_attack": n_attack,
                },
            )
            return {
                "status": "rejected",
                "reason": reason,
                "cand_fpr": cand_fpr,
                "active_fpr": active_fpr,
                "cand_recall": cand_recall,
                "active_recall": active_recall,
            }

    # Atomic swap into final ONNX path
    os.replace(tmp_onnx_path, final_onnx_path)

    # Train per-organization IsolationForest on org normal ALLOW rows (excluding replay)
    iforest_info = train_iforest(
        X_org_normal,
        model_version=model_version,
        models_dir=models_dir,
        X_gold=X_gold,
        y_gold=y_gold,
        min_iforest_normal=min_iforest_normal,
    )

    meta_filename = f"{model_version}_meta.json"
    meta = {
        "version": model_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": FEATURE_NAMES,
        "iforest": {
            "file": iforest_info["file"],
            "threshold": iforest_info["threshold"],
            "enabled": iforest_info["enabled"],
            "note": iforest_info["note"],
            "rule": iforest_info["rule"],
        },
        "random_forest": {
            "file": final_onnx_path.name,
            "threshold": threshold,
            "enabled": True,
            "rule": "block when onnx['probabilities'][:, 1] >= threshold",
        },
        "metrics": {
            "counts": counts,
            "val_fpr": val_fpr,
            "val_recall": val_recall,
            "val_auc": val_auc,
            "onnx_max_diff": max_diff,
            "val_normal_p99": p99_normal,
            "gold_cand_fpr": cand_fpr,
            "gold_cand_recall": cand_recall,
            "gold_cand_ml_fpr": cand.get("ml_fpr"),
            "gold_cand_ml_recall": cand.get("ml_recall"),
            "gold_rule_evading_caught": cand.get("evasive_hits"),
            "gold_rule_evading_total": cand.get("evasive_total"),
            "iforest_parity_max_diff": iforest_info["parity_max_diff"],
            "iforest_val_fpr": iforest_info["val_fpr"],
            "iforest_gold_recall": iforest_info["gold_recall"],
        },
        "versions": {
            "scikit_learn": sklearn.__version__,
            "onnxruntime": ort.__version__,
        },
    }
    atomic_write_json(models_dir / meta_filename, meta)
    _record_model_history(models_dir, model_version, meta_filename, prev_info=active_info)
    atomic_write_json(
        models_dir / "active_model.json",
        {"version": model_version, "meta_file": meta_filename},
    )
    prune_old_models(models_dir, keep=KEEP_LAST_MODELS, active_meta_file=meta_filename)

    append_trainer_run(
        trainer_runs_csv,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "candidate_version": model_version,
            "active_version": active_version,
            "decision": "PROMOTED",
            "reason": "Passed gold regression gate",
            "cand_fpr": f"{cand_fpr:.4f}",
            "active_fpr": f"{active_fpr:.4f}",
            "cand_recall": f"{cand_recall:.4f}",
            "active_recall": f"{active_recall:.4f}",
            "n_normal": n_normal,
            "n_attack": n_attack,
        },
    )

    print(
        f"Promoted {model_version}: counts={counts}, thr={threshold:.4f}, "
        f"gold_fpr={cand_fpr:.4f} (active={active_fpr:.4f}), "
        f"gold_recall={cand_recall:.4f} (active={active_recall:.4f}), "
        f"onnx_max_diff={max_diff:.2e}"
    )
    return {"status": "promoted", "meta": meta}


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe self-learning daily trainer.")
    parser.add_argument("--since-hours", type=float, default=24.0, help="Lookback window in hours (default: 24)")
    parser.add_argument("--include-ml-blocks", action="store_true", help="Include ML_ENFORCE blocks as attack labels")
    parser.add_argument(
        "--include-ml-flagged",
        action="store_true",
        help="Also train on ALLOWed rows that the active model flagged (monitor mode); off by default",
    )
    parser.add_argument("--rollback", action="store_true", help="Roll back active_model.json to previous model")
    parser.add_argument("--min-normal", type=int, default=MIN_NORMAL_ROWS, help="Minimum normal rows required")
    parser.add_argument("--min-attack", type=int, default=MIN_ATTACK_ROWS, help="Minimum attack rows required")
    args = parser.parse_args()

    if args.rollback:
        rollback_model(MODELS_DIR)
        return

    res = train_and_export(
        since_hours=args.since_hours,
        include_ml_blocks=args.include_ml_blocks,
        include_ml_flagged=args.include_ml_flagged,
        min_normal=args.min_normal,
        min_attack=args.min_attack,
    )
    if res["status"] == "aborted":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
