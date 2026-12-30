from __future__ import annotations

import asyncio
import csv
import ipaddress
import json
import logging
import math
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

import anyio
import httpx
import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import StreamingResponse

from gateway import review_labels
from gateway.features import FEATURE_NAMES, N_FEATURES, extract_features
from gateway.security_layers import APIDSRuleEngine, AuditLogger, NIDSRateLimiter, RedisRateLimiter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("api_security_gateway")

GATEWAY_DIR = Path(__file__).resolve().parent
BASE_DIR = GATEWAY_DIR.parent


def _load_dotenv() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

GATEWAY_HOST = os.getenv("GATEWAY_HOST", "127.0.0.1")
GATEWAY_PORT = os.getenv("GATEWAY_PORT", "8000")
BACKEND_HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
BACKEND_PORT = os.getenv("BACKEND_PORT", "8001")

MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR / "models")))
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", str(GATEWAY_DIR / "logs" / "audit.jsonl")))
BACKEND_URL = os.getenv("BACKEND_URL", f"http://{BACKEND_HOST}:{BACKEND_PORT}")

HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}

RESP_HOP_BY_HOP_HEADERS = {
    b"connection",
    b"keep-alive",
    b"proxy-authenticate",
    b"proxy-authorization",
    b"te",
    b"trailers",
    b"trailer",
    b"transfer-encoding",
    b"upgrade",
}


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def get_ml_mode() -> str:
    mode = os.getenv("ML_MODE", "monitor").strip().lower()
    return mode if mode in {"enforce", "monitor"} else "monitor"


# ---------------------------------------------------------------------------
# Model loading (single immutable bundle -> atomic swap, train/serve contract checks)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelBundle:
    meta: dict[str, Any]
    rf_session: ort.InferenceSession
    iforest_session: ort.InferenceSession | None
    rf_threshold: float
    rf_enabled: bool
    iforest_threshold: float
    iforest_enabled: bool

    @property
    def version(self) -> str:
        return str(self.meta["version"])


class GatewayState:
    model: ModelBundle
    http_client: httpx.AsyncClient
    rate_limiter: NIDSRateLimiter | RedisRateLimiter
    rate_limit_backend: str
    rule_engine: APIDSRuleEngine
    audit_logger: AuditLogger
    trust_forwarded: bool
    trusted_proxies: list[ipaddress.IPv4Network | ipaddress.IPv6Network]
    backend_base: httpx.URL
    model_signature: tuple[Any, ...] = ()

    @property
    def meta(self) -> dict[str, Any]:  # backwards-compatible accessor
        return self.model.meta


state = GatewayState()
_reload_lock = asyncio.Lock()


def _session_options() -> ort.SessionOptions:
    # The RF/IsolationForest models are tiny. Several worker processes x several request
    # threads x default intra-op pools = heavy CPU oversubscription, so default to 1 thread.
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.getenv("ORT_INTRA_OP_THREADS", "1"))
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return so


def _check_feature_contract(name: str, meta: dict[str, Any], session: ort.InferenceSession) -> None:
    """Fail loudly (and keep the old model) if train/serve feature layouts disagree."""
    inp = session.get_inputs()[0]
    if inp.name != "input":
        raise RuntimeError(f"{name}: ONNX input is {inp.name!r}, gateway feeds 'input'")
    width = inp.shape[-1] if inp.shape else None
    if isinstance(width, int) and width != N_FEATURES:
        raise RuntimeError(f"{name}: model expects {width} features, features.py produces {N_FEATURES}")
    if inp.type != "tensor(float)":
        raise RuntimeError(f"{name}: ONNX input type {inp.type}, expected tensor(float)")
    names = meta.get("feature_names")
    if names is not None and list(names) != FEATURE_NAMES:
        raise RuntimeError(
            "meta feature_names differ from features.FEATURE_NAMES - retrain the model "
            "after changing features.py"
        )


def _model_path(filename: str) -> Path:
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise RuntimeError("Model configuration must use a filename inside MODELS_DIR")
    path = MODELS_DIR / filename
    if path.resolve().parent != MODELS_DIR.resolve():
        raise RuntimeError("Model path escapes MODELS_DIR")
    return path


def _active_paths() -> tuple[Path, Path]:
    active_path = MODELS_DIR / "active_model.json"
    meta_filename = "baseline_v2_meta.json"
    if active_path.exists():
        with active_path.open("r", encoding="utf-8") as f:
            meta_filename = json.load(f).get("meta_file", meta_filename)
    return active_path, _model_path(meta_filename)


def _signature() -> tuple[Any, ...]:
    # Keep watching even when the active pointer or metadata is corrupt, and
    # include ONNX files so a repaired/replaced model triggers a fresh attempt.
    paths = [MODELS_DIR / "active_model.json"]
    try:
        _, meta_path = _active_paths()
        paths.append(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in ("random_forest", "iforest"):
            filename = meta.get(key, {}).get("file")
            if filename:
                paths.append(_model_path(filename))
    except (OSError, ValueError, RuntimeError, TypeError, AttributeError):
        pass
    sig = []
    for path in paths:
        try:
            stat = path.stat()
            sig.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            sig.append((str(path), None, None))
    return tuple(sig)

def load_active_model() -> dict[str, Any]:
    """Load + validate the active model, then swap it in with a single assignment."""
    signature = _signature()
    _, meta_path = _active_paths()
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    opts = _session_options()
    rf_session = ort.InferenceSession(
        str(_model_path(meta["random_forest"]["file"])),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    _check_feature_contract("random_forest", meta, rf_session)

    iforest_session: ort.InferenceSession | None = None
    if_cfg = meta.get("iforest", {})
    iforest_file = if_cfg.get("file")
    want_iforest = bool(if_cfg.get("enabled", False)) or _env_flag("DEBUG_HEADERS")
    if want_iforest and iforest_file:
        iforest_path = _model_path(iforest_file)
        if iforest_path.exists():
            iforest_session = ort.InferenceSession(
                str(iforest_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            _check_feature_contract("iforest", meta, iforest_session)

    if if_cfg.get("enabled") and iforest_session is None:
        raise RuntimeError("Enabled IsolationForest model is missing")
    rf_cfg = meta["random_forest"]
    rf_threshold = float(rf_cfg["threshold"])
    if not math.isfinite(rf_threshold) or not 0 <= rf_threshold <= 1:
        raise RuntimeError("Invalid RF threshold")
    if not math.isfinite(float(if_cfg.get("threshold", 0.0))):
        raise RuntimeError("Invalid IsolationForest threshold")
    # The gateway consumes class probabilities at output 1; verify the actual shape before swapping.
    rf_result = rf_session.run(None, {"input": np.zeros((1, N_FEATURES), dtype=np.float32)})
    if len(rf_result) < 2 or not isinstance(rf_result[1], np.ndarray) or rf_result[1].shape != (1, 2):
        raise RuntimeError("RF output must contain two class probabilities")
    state.model = ModelBundle(
        meta=meta,
        rf_session=rf_session,
        iforest_session=iforest_session,
        rf_threshold=rf_threshold,
        rf_enabled=bool(rf_cfg.get("enabled", False)),
        iforest_threshold=float(if_cfg.get("threshold", 0.0)),
        iforest_enabled=bool(if_cfg.get("enabled", False)) and iforest_session is not None,
    )
    state.model_signature = signature

    logger.info(
        "Loaded model version=%s (rf_enabled=%s, rf_thr=%.4f, iforest_enabled=%s, mode=%s, pid=%d)",
        meta["version"],
        state.model.rf_enabled,
        state.model.rf_threshold,
        state.model.iforest_enabled,
        get_ml_mode(),
        os.getpid(),
    )
    return meta


async def _model_watcher(interval: float) -> None:
    """Every worker polls active_model.json, so a promotion/rollback reaches ALL workers.

    (POST /gateway/reload-model only ever reaches the one worker that happens to serve it.)
    """
    while True:
        await asyncio.sleep(interval)
        try:
            if _signature() == state.model_signature:
                continue
            async with _reload_lock:
                await run_in_threadpool(load_active_model)
        except Exception:  # noqa: BLE001 - keep serving with the previous model
            logger.exception("model hot-reload failed; keeping version=%s", state.model.version)
            state.model_signature = _signature()  # do not retry the same broken files each tick


# ---------------------------------------------------------------------------
# Client identity
# ---------------------------------------------------------------------------
def normalize_ip(raw: str) -> str:
    try:
        ip = ipaddress.ip_address(raw.strip())
    except ValueError:
        return raw.strip()
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return str(ip)


def _parse_trusted_proxies(raw: str) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            nets.append(ipaddress.ip_network(tok, strict=False))
        except ValueError:
            logger.warning("Ignoring invalid TRUSTED_PROXY_IPS entry %r", tok)
    return nets


def _is_trusted(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(addr in net for net in state.trusted_proxies)


def resolve_client_ip(peer: str, xff_header: str | None) -> str:
    """Rate-limit / audit identity.

    X-Forwarded-For is honoured ONLY when TRUST_FORWARDED=1 *and* the TCP peer is listed in
    TRUSTED_PROXY_IPS; the right-most untrusted hop is then used (anything further left is
    attacker-controlled). Otherwise the TCP peer address is used, so the header cannot be
    used to spoof or dodge rate-limit keys.
    """
    peer_n = normalize_ip(peer)
    if not (state.trust_forwarded and state.trusted_proxies and xff_header and _is_trusted(peer_n)):
        return peer_n
    hops = [normalize_ip(h) for h in xff_header.split(",") if h.strip()]
    for hop in reversed(hops):
        try:
            ipaddress.ip_address(hop)
        except ValueError:
            return peer_n  # malformed chain -> do not trust it
        if not _is_trusted(hop):
            return hop
    return hops[0] if hops else peer_n


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_active_model()
    state.backend_base = httpx.URL(BACKEND_URL)
    state.http_client = httpx.AsyncClient(
        base_url=state.backend_base,
        trust_env=False,
        timeout=httpx.Timeout(
            float(os.getenv("UPSTREAM_TIMEOUT_SEC", "30")),
            connect=float(os.getenv("UPSTREAM_CONNECT_TIMEOUT_SEC", "5")),
        ),
        limits=httpx.Limits(
            max_connections=int(os.getenv("UPSTREAM_MAX_CONNECTIONS", "200")),
            max_keepalive_connections=int(os.getenv("UPSTREAM_MAX_KEEPALIVE", "100")),
        ),
    )
    backend = os.getenv("RATE_LIMIT_BACKEND", "memory").strip().lower()
    if backend == "redis":
        state.rate_limit_backend = "redis"
        state.rate_limiter = RedisRateLimiter()
    else:
        state.rate_limit_backend = "memory"
        state.rate_limiter = NIDSRateLimiter()
    state.rule_engine = APIDSRuleEngine()
    state.audit_logger = AuditLogger(AUDIT_LOG_PATH)

    state.trust_forwarded = _env_flag("TRUST_FORWARDED")
    state.trusted_proxies = _parse_trusted_proxies(os.getenv("TRUSTED_PROXY_IPS", ""))
    if state.trust_forwarded and not state.trusted_proxies:
        logger.warning(
            "TRUST_FORWARDED=1 but TRUSTED_PROXY_IPS is empty: X-Forwarded-For is ignored for "
            "rate limiting. Behind a proxy/load balancer every client shares the proxy's IP!"
        )

    watcher: asyncio.Task[None] | None = None
    interval = float(os.getenv("MODEL_WATCH_INTERVAL_SEC", "5"))
    if interval > 0:
        watcher = asyncio.create_task(_model_watcher(interval))

    try:
        yield
    finally:
        if watcher is not None:
            watcher.cancel()
        await state.http_client.aclose()
        if isinstance(state.rate_limiter, RedisRateLimiter):
            await state.rate_limiter.aclose()


app = FastAPI(title="AI-Enhanced API Security Gateway", lifespan=lifespan)

# Optional CORS. Default is pass-through (the backend's own CORS headers are forwarded).
# Set CORS_ALLOW_ORIGINS="https://app.example.com,https://admin.example.com" (or "*") to let the
# gateway answer preflights and add CORS headers to its OWN 4xx/5xx block responses too -
# otherwise browsers report a blocked request as an opaque CORS failure.
_cors_origins = [o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=_env_flag("CORS_ALLOW_CREDENTIALS") and "*" not in _cors_origins,
        expose_headers=["X-Correlation-ID", "X-Demo-Gateway-Decision", "X-Demo-Gateway-Layer", "X-Demo-Victim-Received"],
    )


@app.get("/gateway/health")
async def gateway_health() -> dict[str, Any]:
    return {
        "status": "healthy",
        "model_version": state.model.version,
        "ml_mode": get_ml_mode(),
    }


@app.get("/gateway/status")
async def gateway_status() -> dict[str, Any]:
    rl_info: dict[str, Any] = {
        "backend": state.rate_limit_backend,
        "max_requests": state.rate_limiter.max_requests,
        "window_sec": state.rate_limiter.window_sec,
        "ban_duration_sec": state.rate_limiter.ban_duration_sec,
    }
    if isinstance(state.rate_limiter, RedisRateLimiter):
        redis_ok = await state.rate_limiter.ping()
        rl_info["status"] = "healthy" if redis_ok else "degraded"
        rl_info["fail_mode"] = state.rate_limiter.fail_mode
    else:
        rl_info["status"] = "healthy"

    return {
        "status": "healthy",
        "model_version": state.model.version,
        "ml_mode": get_ml_mode(),
        "rate_limit": rl_info,
        "thresholds": {
            "random_forest": state.model.rf_threshold,
            "iforest": state.model.iforest_threshold,
        },
        "pid": os.getpid(),
    }


@app.get("/gateway/logs")
async def gateway_logs(limit: int = Query(default=20, ge=1, le=500)) -> dict[str, Any]:
    entries = await run_in_threadpool(state.audit_logger.read_recent, limit)
    return {"count": len(entries), "logs": entries}


@app.post("/gateway/reset-limits")
async def gateway_reset_limits() -> dict[str, str]:
    try:
        await state.rate_limiter.reset()
    except RuntimeError as exc:
        raise HTTPException(503, "Rate limit reset failed") from exc
    await state.audit_logger.log(client_ip="admin", method="POST", path="/gateway/reset-limits",
        query="", body="", decision="CONTROL", layer="ADMIN", rule_or_score="RESET_LIMITS",
        latency_ms=0, status_code=200)
    return {"status": "reset", "message": "Rate limits and IP bans cleared"}


@app.post("/gateway/reload-model")
async def gateway_reload_model() -> Any:
    try:
        async with _reload_lock:
            meta = await run_in_threadpool(load_active_model)
    except Exception as exc:  # noqa: BLE001 - previous model stays active
        logger.exception("reload-model failed")
        return JSONResponse(
            status_code=500,
            content={
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "model_version": state.model.version,
            },
        )
    return {
        "status": "reloaded",
        "model_version": meta["version"],
        "threshold": meta["random_forest"]["threshold"],
        "pid": os.getpid(),
        "note": "Other workers pick the change up within MODEL_WATCH_INTERVAL_SEC.",
    }


# ---------------------------------------------------------------------------
# Admin Dashboard API (/gateway/admin/*)
# ---------------------------------------------------------------------------
_train_job_lock = asyncio.Lock()
_train_job: dict[str, Any] = {
    "status": "idle",
    "step": 0,
    "step_label": "Idle",
    "started_at": None,
    "finished_at": None,
    "active_metrics": None,
    "candidate_metrics": None,
    "reason": None,
    "output": [],
    "error": None,
}
_train_task: asyncio.Task[None] | None = None


def _is_ml_flagged(rec: dict[str, Any]) -> bool:
    """The gateway records which model flagged a request in ``ml_source`` (rf/iforest/both/none)."""
    if bool(rec.get("ml_flagged", False)):
        return True
    return str(rec.get("ml_source") or "none") not in {"none", ""}


def _classify_audit_training(rec: dict[str, Any], review_label: str | None = None) -> tuple[bool, str]:
    """Mirror of daily_trainer.load_training_data's labelling rules (for the dashboard).

    ``review_label`` is the human review that applies to this request (its own, or one given to
    an identical request); it overrides the automatic rules exactly as the trainer does.
    """
    path = str(rec.get("path", ""))
    decision = str(rec.get("decision", ""))
    layer = str(rec.get("layer", ""))
    if path.startswith("/gateway/"):
        return False, "Excluded (Admin)"
    if review_label == "normal":
        if decision == "BLOCK" and layer == "APIDS_RULE":
            return True, "Reviewed: verified normal (trains the ML; the APIDS rule still blocks it)"
        return True, "Reviewed: verified normal (used as normal in next training)"
    if review_label == "attack":
        return True, "Reviewed: attack (used as attack in next training)"
    if layer == "NIDS_RATE_LIMIT":
        return False, "Excluded (Flood)"
    if decision == "ALLOW":
        if _is_ml_flagged(rec):
            return False, "Excluded (ML flagged in monitor mode; opt-in when retraining)"
        return True, "Used for Training (Clean ALLOW)"
    if decision == "BLOCK" and layer == "APIDS_RULE":
        return True, "Used for Training (APIDS_RULE)"
    if decision == "BLOCK" and layer == "ML_ENFORCE":
        return False, "Excluded (ML_ENFORCE)"
    return False, f"Excluded ({layer or decision})"


def _read_all_audit_entries(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


@app.get("/gateway/admin/logs")
async def gateway_admin_logs(
    limit: int = Query(default=100, ge=1, le=500),
    filter: str | None = Query(default=None),
) -> dict[str, Any]:
    def _load() -> dict[str, Any]:
        entries = _read_all_audit_entries(state.audit_logger.log_path)
        reviews = review_labels.load(review_labels.default_path(state.audit_logger.log_path))
        reviewed_by_request: dict[tuple[str, str, str, str], str] = {}
        for rec in entries:
            r = reviews.get(review_labels.entry_id(rec))
            if r:
                reviewed_by_request[review_labels.request_key(rec)] = r["label"]
        summary = {
            "total": len(entries),
            "training_eligible_allow": 0,
            "rule_verified_attacks": 0,
            "excluded_monitor_or_flood": 0,
            "excluded_other": 0,
            "ml_flagged_allow": 0,
            "reviewed_normal": sum(1 for r in reviews.values() if r["label"] == "normal"),
            "reviewed_attack": sum(1 for r in reviews.values() if r["label"] == "attack"),
            "needs_review": 0,
        }
        enriched: list[dict[str, Any]] = []
        for rec in entries:
            rid = review_labels.entry_id(rec)
            own_review = reviews.get(rid)
            applied = reviewed_by_request.get(review_labels.request_key(rec))
            eligible, reason = _classify_audit_training(rec, applied)
            decision = str(rec.get("decision", ""))
            layer = str(rec.get("layer", ""))
            if eligible and decision == "ALLOW":
                summary["training_eligible_allow"] += 1
            elif eligible and layer == "APIDS_RULE":
                summary["rule_verified_attacks"] += 1
            elif layer == "NIDS_RATE_LIMIT" or _is_ml_flagged(rec):
                summary["excluded_monitor_or_flood"] += 1
            else:
                summary["excluded_other"] += 1

            item = dict(rec)
            item["ml_flagged"] = _is_ml_flagged(rec)
            if item["ml_flagged"] and decision == "ALLOW":
                summary["ml_flagged_allow"] += 1
            item["id"] = rid
            item["review"] = own_review
            # label inherited from a review of an identical request (shown greyed in the UI)
            item["review_applied"] = applied
            # Content decisions a reviewer can correct by retraining. Rate-limit bans are about
            # request volume, not content, so they are not queued (they can still be reviewed).
            item["needs_review"] = applied is None and not str(rec.get("path", "")).startswith("/gateway/") and (
                (decision == "BLOCK" and layer in {"APIDS_RULE", "ML_ENFORCE"}) or item["ml_flagged"]
            )
            if item["needs_review"]:
                summary["needs_review"] += 1
            item["training_eligible"] = eligible
            item["training_reason"] = reason
            enriched.append(item)

        flt = (filter or "").strip().upper()
        if flt and flt != "ALL":
            if flt in {"ALLOW", "BLOCK", "ERROR", "CONTROL"}:
                filtered = [e for e in enriched if str(e.get("decision", "")).upper() == flt]
            elif flt == "NEEDS_REVIEW":
                filtered = [e for e in enriched if e["needs_review"]]
            elif flt == "REVIEWED":
                filtered = [e for e in enriched if e["review_applied"]]
            else:
                filtered = [e for e in enriched if str(e.get("layer", "")).upper() == flt]
        else:
            filtered = enriched

        recent = list(reversed(filtered[-limit:]))
        return {"summary": summary, "count": len(recent), "logs": recent}

    return await run_in_threadpool(_load)


@app.post("/gateway/admin/logs/review")
async def gateway_admin_review_log(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Mark one audit entry as a verified ``normal`` request or an ``attack`` (or clear it with
    ``label: null``). Used by the next retraining run; see gateway/review_labels.py."""
    entry_id = str(payload.get("id") or "").strip()
    label = payload.get("label")
    if not entry_id:
        raise HTTPException(400, "id is required")
    if label is not None and label not in review_labels.VALID_LABELS:
        raise HTTPException(400, "label must be 'normal', 'attack' or null")
    note = str(payload.get("note") or "")

    def _apply() -> dict[str, Any]:
        log_path = state.audit_logger.log_path
        rec = next(
            (e for e in _read_all_audit_entries(log_path) if review_labels.entry_id(e) == entry_id),
            None,
        )
        if rec is None:
            raise HTTPException(404, f"No audit entry with id {entry_id}")
        item = review_labels.set_label(review_labels.default_path(log_path), rec, label, note)
        warning = None
        if label == "normal" and rec.get("layer") == "APIDS_RULE":
            warning = (
                "This request was blocked by an APIDS rule. Retraining teaches the ML model it is "
                "normal, but the rule itself will still block it."
            )
        return {"id": entry_id, "review": item, "warning": warning}

    result = await run_in_threadpool(_apply)
    await state.audit_logger.log(
        client_ip="admin", method="POST", path="/gateway/admin/logs/review", query="",
        body=json.dumps({"id": entry_id, "label": label}), decision="CONTROL", layer="ADMIN_REVIEW",
        rule_or_score=str(label), latency_ms=0.0,
    )
    return result


def _compute_metrics_from_meta(meta: dict[str, Any]) -> dict[str, Any]:
    m = meta.get("metrics") or {}
    fpr = m.get("gold_cand_fpr", m.get("val_fpr"))
    recall = m.get("gold_cand_recall", m.get("val_recall"))
    precision = m.get("precision")
    f1 = m.get("f1")
    if precision is None and recall is not None and fpr is not None:
        # Estimate balanced precision/F1 if only recall & FPR were stored
        tp = float(recall)
        fp = float(fpr)
        if tp + fp > 0:
            precision = round(tp / (tp + fp), 4)
    if f1 is None and precision is not None and recall is not None:
        p, r = float(precision), float(recall)
        if p + r > 0:
            f1 = round(2 * p * r / (p + r), 4)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "val_auc": m.get("val_auc"),
    }


def _read_model_comparison() -> dict[str, dict[str, float]]:
    comp_path = BASE_DIR / "results" / "model_comparison.csv"
    out: dict[str, dict[str, float]] = {}
    if not comp_path.exists():
        return out
    try:
        with comp_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = str(row.get("model", "")).strip()
                if not name:
                    continue
                parsed: dict[str, float] = {}
                for k in ("precision", "recall", "f1", "fpr"):
                    if row.get(k):
                        try:
                            parsed[k] = float(row[k])
                        except ValueError:
                            pass
                out[name] = parsed
    except Exception:
        pass
    return out


def _build_models_payload() -> dict[str, Any]:
    active_path = MODELS_DIR / "active_model.json"
    active_info: dict[str, Any] = {}
    if active_path.exists():
        try:
            active_info = json.loads(active_path.read_text(encoding="utf-8"))
        except Exception:
            active_info = {}
    active_version = str(active_info.get("version") or state.model.version)
    active_meta_file = str(active_info.get("meta_file") or "")

    history_path = MODELS_DIR / "model_history.json"
    previous_version: str | None = None
    if history_path.exists():
        try:
            hist = json.loads(history_path.read_text(encoding="utf-8"))
            if isinstance(hist, list) and len(hist) >= 2:
                previous_version = str(hist[-2].get("version") or "")
        except Exception:
            pass

    meta_by_onnx: dict[str, tuple[Path, dict[str, Any]]] = {}
    for mp in sorted(MODELS_DIR.glob("*_meta.json")):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        rf_file = str((m.get("random_forest") or {}).get("file") or "")
        if rf_file:
            meta_by_onnx[rf_file] = (mp, m)

    comp = _read_model_comparison()
    models_list: list[dict[str, Any]] = []
    for onnx_path in sorted(MODELS_DIR.glob("*.onnx")):
        fname = onnx_path.name
        stat = onnx_path.stat()
        pair = meta_by_onnx.get(fname)
        if pair is not None:
            mp, meta = pair
            version = str(meta.get("version") or onnx_path.stem)
            metrics = _compute_metrics_from_meta(meta)
            if version in comp:
                for k, v in comp[version].items():
                    metrics[k] = v
            trained_at = meta.get("trained_at")
            threshold = (meta.get("random_forest") or {}).get("threshold")
            meta_file = mp.name
            activatable = True
        else:
            version = onnx_path.stem
            metrics = comp.get(version, {})
            trained_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            threshold = None
            meta_file = None
            activatable = False

        models_list.append(
            {
                "version": version,
                "file": fname,
                "meta_file": meta_file,
                "is_active": version == active_version,
                "activatable": activatable,
                "size_bytes": stat.st_size,
                "trained_at": trained_at,
                "threshold": threshold,
                "metrics": metrics,
            }
        )

    runs_path = BASE_DIR / "results" / "trainer_runs.csv"
    trainer_runs: list[dict[str, Any]] = []
    if runs_path.exists():
        try:
            with runs_path.open("r", encoding="utf-8", newline="") as f:
                trainer_runs = list(reversed(list(csv.DictReader(f))))[:50]
        except Exception:
            trainer_runs = []

    return {
        "active_version": active_version,
        "active_meta_file": active_meta_file,
        "previous_version": previous_version,
        "models": models_list,
        "trainer_runs": trainer_runs,
    }


@app.get("/gateway/admin/models")
async def gateway_admin_models() -> dict[str, Any]:
    return await run_in_threadpool(_build_models_payload)


def _atomic_write_json_sync(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


@app.post("/gateway/admin/models/activate")
async def gateway_admin_activate_model(payload: dict[str, Any] = Body(...)) -> Any:
    rollback = bool(payload.get("rollback", False))
    requested_version = str(payload.get("version") or "").strip()

    def _select_target() -> tuple[str, str]:
        if rollback:
            hist_path = MODELS_DIR / "model_history.json"
            if not hist_path.exists():
                raise HTTPException(400, "No model_history.json available for rollback")
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            if not isinstance(hist, list) or len(hist) < 2:
                raise HTTPException(400, "No previous model in history to roll back to")
            hist.pop()
            prev = hist[-1]
            _atomic_write_json_sync(hist_path, hist)
            return str(prev["version"]), str(prev["meta_file"])

        if not requested_version:
            raise HTTPException(400, "Provide 'version' or 'rollback: true'")

        for mp in MODELS_DIR.glob("*_meta.json"):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(m.get("version", "")) == requested_version:
                hist_path = MODELS_DIR / "model_history.json"
                hist: list[dict[str, str]] = []
                if hist_path.exists():
                    try:
                        raw = json.loads(hist_path.read_text(encoding="utf-8"))
                        if isinstance(raw, list):
                            hist = raw
                    except Exception:
                        hist = []
                if not hist:
                    cur_active = MODELS_DIR / "active_model.json"
                    if cur_active.exists():
                        try:
                            cur = json.loads(cur_active.read_text(encoding="utf-8"))
                            if cur.get("version") and cur.get("meta_file"):
                                hist.append({"version": cur["version"], "meta_file": cur["meta_file"]})
                        except Exception:
                            pass
                if not hist or hist[-1].get("version") != requested_version:
                    hist.append({"version": requested_version, "meta_file": mp.name})
                    _atomic_write_json_sync(hist_path, hist[-10:])
                return requested_version, mp.name
        raise HTTPException(404, f"Activatable model version '{requested_version}' not found")

    target_version, target_meta_file = await run_in_threadpool(_select_target)
    await run_in_threadpool(
        _atomic_write_json_sync,
        MODELS_DIR / "active_model.json",
        {"version": target_version, "meta_file": target_meta_file},
    )
    async with _reload_lock:
        meta = await run_in_threadpool(load_active_model)
    return {
        "status": "activated",
        "model_version": meta["version"],
        "meta_file": target_meta_file,
        "threshold": meta["random_forest"]["threshold"],
        "pid": os.getpid(),
    }


async def _run_trainer_job(since_hours: float, include_ml_flagged: bool = False) -> None:
    global _train_job
    try:
        models_before = await run_in_threadpool(_build_models_payload)
        active_ver = models_before["active_version"]
        active_entry = next((m for m in models_before["models"] if m["version"] == active_ver), None)
        _train_job["active_metrics"] = active_entry

        _train_job["step"] = 1
        _train_job["step_label"] = "1. Reading & Cleaning Logs"
        await asyncio.sleep(0.15)
        _train_job["step"] = 2
        _train_job["step_label"] = "2. Merging Attack Seeds"
        await asyncio.sleep(0.15)
        _train_job["step"] = 3
        _train_job["step_label"] = "3. Extracting 21 Features"

        cmd = [
            sys.executable,
            "-m",
            "gateway.daily_trainer",
            "--since-hours",
            str(since_hours),
            "--min-normal",
            "0",
            "--min-attack",
            "0",
        ]
        if include_ml_flagged:
            cmd.append("--include-ml-flagged")
        env = os.environ.copy()
        env["AUDIT_LOG_PATH"] = str(state.audit_logger.log_path)
        env["MODELS_DIR"] = str(MODELS_DIR)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(BASE_DIR),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        _train_job["step"] = 4
        _train_job["step_label"] = "4. Training Candidate & 5. Gold-Set Regression Gate"

        out_lines: list[str] = []
        assert proc.stdout is not None
        while True:
            raw_line = await proc.stdout.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            if line:
                out_lines.append(line)
                _train_job["output"] = out_lines[-40:]
        rc = await proc.wait()

        models_after = await run_in_threadpool(_build_models_payload)
        latest_run = models_after["trainer_runs"][0] if models_after["trainer_runs"] else None

        _train_job["step"] = 5
        _train_job["finished_at"] = datetime.now(timezone.utc).isoformat()
        joined = "\n".join(out_lines)

        if rc != 0:
            _train_job["status"] = "error"
            _train_job["step_label"] = "Training Aborted"
            _train_job["error"] = joined or f"Trainer exited with code {rc}"
        elif "REJECTED" in joined or (latest_run and latest_run.get("decision") == "REJECTED" and "Promoted" not in joined):
            _train_job["status"] = "failed_gate"
            _train_job["step_label"] = "5. Gold-Set Regression Gate (Failed)"
            _train_job["reason"] = (latest_run or {}).get("reason") or "Regression gate rejected candidate"
            if latest_run:
                _train_job["candidate_metrics"] = {
                    "version": latest_run.get("candidate_version"),
                    "fpr": float(latest_run["cand_fpr"]) if latest_run.get("cand_fpr") else None,
                    "recall": float(latest_run["cand_recall"]) if latest_run.get("cand_recall") else None,
                    "precision": None,
                    "f1": None,
                    "size_bytes": None,
                }
        else:
            _train_job["status"] = "passed_gate"
            _train_job["step_label"] = "5. Gold-Set Regression Gate (Passed)"
            cand_ver = models_after["active_version"]
            cand_entry = next((m for m in models_after["models"] if m["version"] == cand_ver), None)
            _train_job["candidate_metrics"] = cand_entry
            async with _reload_lock:
                await run_in_threadpool(load_active_model)
    except Exception as exc:
        logger.exception("Admin train job failed")
        _train_job["status"] = "error"
        _train_job["finished_at"] = datetime.now(timezone.utc).isoformat()
        _train_job["error"] = f"{type(exc).__name__}: {exc}"


TRAINING_MODULES = ("sklearn", "skl2onnx", "onnx")


def _missing_training_modules() -> list[str]:
    import importlib.util

    return [m for m in TRAINING_MODULES if importlib.util.find_spec(m) is None]


@app.post("/gateway/admin/train")
async def gateway_admin_train(payload: dict[str, Any] = Body(default_factory=dict)) -> dict[str, Any]:
    global _train_task, _train_job
    missing = _missing_training_modules()
    if missing:
        # The trainer runs under this same interpreter (sys.executable): fail fast with a fix
        # instead of a ModuleNotFoundError traceback in the trainer output.
        raise HTTPException(
            503,
            f"Retraining needs {', '.join(missing)}, which this Python ({sys.executable}) does not have. "
            "Start the stack with .venv\\Scripts\\python.exe run.py (or Start-Windows.cmd), "
            "or install them: python -m pip install -r requirements-train.txt",
        )
    async with _train_job_lock:
        if _train_job["status"] == "running" and _train_task is not None and not _train_task.done():
            return _train_job
        since_hours = float(payload.get("since_hours", 24.0))
        include_ml_flagged = bool(payload.get("include_ml_flagged", False))
        _train_job = {
            "status": "running",
            "step": 1,
            "step_label": "1. Reading & Cleaning Logs",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "active_metrics": None,
            "candidate_metrics": None,
            "reason": None,
            "output": [],
            "error": None,
            "include_ml_flagged": include_ml_flagged,
        }
        _train_task = asyncio.create_task(_run_trainer_job(since_hours, include_ml_flagged))
        return dict(_train_job)


@app.get("/gateway/admin/train/status")
async def gateway_admin_train_status() -> dict[str, Any]:
    return dict(_train_job)


def score_request(
    model: ModelBundle, method: str, path: str, query: str, body: str
) -> tuple[list[float], float, float | None]:
    vec = extract_features(method, path, query, body)
    features_arr = np.asarray([vec], dtype=np.float32).reshape(1, N_FEATURES)

    rf_score = float(model.rf_session.run(None, {"input": features_arr})[1][0, 1])

    iforest_score: float | None = None
    if (model.iforest_enabled or _env_flag("DEBUG_HEADERS")) and model.iforest_session is not None:
        iforest_score = float(-model.iforest_session.run(None, {"input": features_arr})[1].ravel()[0])

    return vec, rf_score, iforest_score


async def drain_body_limited(request: Request, max_drain_bytes: int = 2 * 1024 * 1024, timeout_s: float = 1.0) -> None:
    """Discard up to `max_drain_bytes` of an oversized body so TCP close does not RST the client."""
    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > max_drain_bytes:
                return
        except ValueError:
            pass

    async def _drain() -> None:
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_drain_bytes:
                return

    try:
        await asyncio.wait_for(_drain(), timeout=timeout_s)
    except Exception:
        pass


async def read_body_limited(request: Request, limit: int) -> bytes | None:
    """Read the request body but give up (None) as soon as it exceeds `limit` bytes."""
    declared = request.headers.get("content-length")
    if declared:
        try:
            if int(declared) > limit:
                return None
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


async def _stream_upstream(upstream: httpx.Response) -> AsyncIterator[bytes]:
    try:
        async for chunk in upstream.aiter_raw():
            yield chunk
    finally:
        with anyio.CancelScope(shield=True):  # also runs when the client disconnects mid-stream
            await upstream.aclose()


_CORR_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _resolve_correlation_id(raw: str | None) -> str:
    if raw:
        val = raw.strip()
        if _CORR_ID_RE.match(val):
            return val
    return f"gw-{uuid.uuid4().hex[:12]}"


@dataclass
class _Ctx:
    client_ip: str
    method: str
    path: str
    query: str
    body_str: str
    start_t: float
    correlation_id: str = ""

    def latency_ms(self) -> float:
        return (time.perf_counter() - self.start_t) * 1000.0


async def _blocked(
    ctx: _Ctx,
    *,
    status_code: int,
    layer: str,
    rule_or_score: str | float,
    content: dict[str, Any],
    features: list[float] | None = None,
    ml_source: str | None = None,
    close: bool = False,
    decision: str = "BLOCK",
    ban_until: float | None = None,
) -> JSONResponse:
    await state.audit_logger.log(
        client_ip=ctx.client_ip,
        method=ctx.method,
        path=ctx.path,
        query=ctx.query,
        body=ctx.body_str,
        decision=decision,
        layer=layer,
        rule_or_score=rule_or_score,
        latency_ms=ctx.latency_ms(),
        ml_source=ml_source,
        features=features,
        correlation_id=ctx.correlation_id or None,
        status_code=status_code,
        ban_until=ban_until,
    )
    headers: dict[str, str] = {"X-Correlation-ID": ctx.correlation_id} if ctx.correlation_id else {}
    if _env_flag("LOCAL_DEMO"):
        headers.update({"X-Demo-Gateway-Decision": decision, "X-Demo-Gateway-Layer": layer})
    if close:
        headers["Connection"] = "close"
    return JSONResponse(status_code=status_code, content=content, headers=headers or None)


def _decision_response_args(decision: Any, with_rule: bool) -> dict[str, Any]:
    content: dict[str, Any] = {"blocked": True, "layer": decision.layer, "reason": decision.reason}
    if with_rule:
        content = {
            "blocked": True,
            "layer": decision.layer,
            "rule_name": decision.rule_name,
            "reason": decision.reason,
        }
    return {
        "status_code": decision.status_code,
        "layer": decision.layer,
        "rule_or_score": decision.rule_name or decision.reason,
        "content": content,
        "ban_until": decision.ban_until,
    }


_dashboard_dist = GATEWAY_DIR / "dashboard" / "dist"
if _dashboard_dist.is_dir():
    app.mount("/gateway/ui", StaticFiles(directory=str(_dashboard_dist), html=True), name="admin_dashboard")


@app.api_route(
    "/{full_path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"],
)
async def proxy_request(request: Request, full_path: str) -> Response:
    start_t = time.perf_counter()
    peer = request.client.host if request.client else "unknown"
    client_ip = resolve_client_ip(peer, request.headers.get("x-forwarded-for"))
    raw_path_bytes = request.scope.get("raw_path")
    if isinstance(raw_path_bytes, (bytes, bytearray)) and raw_path_bytes:
        path = raw_path_bytes.decode("ascii", errors="replace")
    else:
        path = request.url.path
    query = request.url.query
    method = request.method
    corr_id = _resolve_correlation_id(request.headers.get("x-correlation-id"))
    ctx = _Ctx(client_ip, method, path, query, "", start_t, correlation_id=corr_id)
    limiter = state.rate_limiter

    # Layer 1: NIDS - cheap checks FIRST, before any body is buffered.
    rate_decision = await limiter.check_rate_limit(client_ip)
    if rate_decision is not None:
        return await _blocked(ctx, **_decision_response_args(rate_decision, False), close=True)

    url_decision = await limiter.check_size(f"{path}?{query}" if query else path, 0)
    if url_decision is not None:
        return await _blocked(ctx, **_decision_response_args(url_decision, False), close=True)

    encoding = request.headers.get("content-encoding", "").strip().lower()
    if encoding and encoding != "identity":
        # A compressed body would be inspected as opaque bytes and bypass every layer.
        return await _blocked(
            ctx,
            status_code=415,
            layer="NIDS_PROTOCOL",
            rule_or_score="UNSUPPORTED_CONTENT_ENCODING",
            content={
                "blocked": True,
                "layer": "NIDS_PROTOCOL",
                "reason": "Content-Encoding on requests is not supported",
            },
            close=True,
        )

    body_bytes = await read_body_limited(request, limiter.max_body_bytes)
    if body_bytes is None:
        await drain_body_limited(request)
        size_decision = await limiter.check_size("", limiter.max_body_bytes + 1)
        assert size_decision is not None
        return await _blocked(ctx, **_decision_response_args(size_decision, False), close=True)
    body_str = body_bytes.decode("utf-8", errors="replace")
    ctx.body_str = body_str

    # Layer 2: APIDS deterministic rule engine (blocks even in ML_MODE=monitor).
    # Regex work on large inputs runs in a worker thread so it cannot stall the event loop.
    inspect_headers = {k: request.headers.get(k, "") for k in ("user-agent", "referer", "cookie")}
    if len(body_bytes) + len(query) + len(path) > 8192:
        rule_decision = await run_in_threadpool(
            state.rule_engine.inspect, path, query, body_str, inspect_headers
        )
    else:
        rule_decision = state.rule_engine.inspect(path, query, body_str, inspect_headers)
    if rule_decision is not None:
        return await _blocked(ctx, **_decision_response_args(rule_decision, True))

    # Layer 3: ML ONNX classifier (one immutable bundle read -> consistent session + thresholds)
    model = state.model
    try:
        features, rf_score, iforest_score = await run_in_threadpool(
            score_request, model, method, path, query, body_str
        )
        if not math.isfinite(rf_score) or (iforest_score is not None and not math.isfinite(iforest_score)):
            raise RuntimeError("Non-finite model score")
    except Exception:
        logger.exception("ML inference failed")
        return await _blocked(ctx, status_code=503, layer="ML_ERROR", rule_or_score="INFERENCE_FAILED",
                              content={"error": "Security inference unavailable", "layer": "ML_ERROR"},
                              decision="ERROR")
    rf_flagged = bool(model.rf_enabled and rf_score >= model.rf_threshold)
    iforest_flagged = bool(
        model.iforest_enabled
        and iforest_score is not None
        and iforest_score > model.iforest_threshold
    )
    flagged = rf_flagged or iforest_flagged
    if rf_flagged and iforest_flagged:
        ml_source = "both"
    elif rf_flagged:
        ml_source = "rf"
    elif iforest_flagged:
        ml_source = "iforest"
    else:
        ml_source = "none"
    mode = get_ml_mode()
    debug = _env_flag("DEBUG_HEADERS")

    if mode == "enforce" and flagged:
        logger.warning(
            "ML_MODE=enforce BLOCKED method=%s path=%s ml_source=%s attack_score=%.4f threshold=%.4f",
            method,
            path,
            ml_source,
            rf_score,
            model.rf_threshold,
        )
        content: dict[str, Any] = {"blocked": True, "layer": "ML_ENFORCE", "ml_source": ml_source}
        if debug:  # scores/thresholds let an attacker tune evasions; expose them only when debugging
            content.update(
                attack_score=round(rf_score, 6),
                threshold=model.rf_threshold,
                model_version=model.version,
            )
        return await _blocked(
            ctx,
            status_code=403,
            layer="ML_ENFORCE",
            rule_or_score=round(rf_score, 6),
            content=content,
            features=features,
            ml_source=ml_source,
        )

    # Layer 4: reverse proxy forward
    stripped_req_headers = set(HOP_BY_HOP_HEADERS) | {
        "x-forwarded-for",
        "x-forwarded-proto",
        "x-forwarded-host",
        "x-correlation-id",
        "x-demo-forward-token",
        "forwarded",
    }
    for tok in request.headers.get("connection", "").split(","):  # headers named by Connection
        if tok.strip():
            stripped_req_headers.add(tok.strip().lower())
    forward_headers: list[tuple[str, str]] = [
        (k, v) for k, v in request.headers.items() if k.lower() not in stripped_req_headers
    ]

    peer_n = normalize_ip(peer)
    existing_xff = request.headers.get("x-forwarded-for")
    if state.trust_forwarded and state.trusted_proxies and _is_trusted(peer_n):
        xff_val = f"{existing_xff}, {peer_n}" if existing_xff else peer_n
        xf_proto = request.headers.get("x-forwarded-proto") or request.url.scheme
        xf_host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
    else:  # untrusted peer: never relay client-supplied forwarding headers
        xff_val = peer_n
        xf_proto = request.url.scheme
        xf_host = request.headers.get("host", "")

    forward_headers.append(("X-Forwarded-For", xff_val))
    forward_headers.append(("X-Forwarded-Proto", xf_proto))
    if xf_host:
        forward_headers.append(("X-Forwarded-Host", xf_host))
    forward_headers.append(("X-Correlation-ID", ctx.correlation_id))
    if _env_flag("LOCAL_DEMO") and os.getenv("DEMO_FORWARD_TOKEN"):
        forward_headers.append(("X-Demo-Forward-Token", os.environ["DEMO_FORWARD_TOKEN"]))

    # Forward the *exact* raw path+query that was inspected (httpx's URL merging would
    # otherwise rewrite e.g. "//x/y" -> "/y", so backend and WAF could see different paths).
    raw_target = path if not query else f"{path}?{query}"
    prefix = state.backend_base.raw_path.rstrip(b"/")
    target_url = state.backend_base.copy_with(raw_path=prefix + raw_target.encode("ascii", "replace"))
    req = state.http_client.build_request(
        method=method,
        url=target_url,
        headers=forward_headers,
        content=body_bytes,
    )

    upstream_layer: str | None = None
    status_code = 0
    try:
        upstream = await state.http_client.send(req, stream=True)
    except httpx.TimeoutException as exc:
        upstream_layer, status_code, err = "UPSTREAM_ERROR", 504, ("Gateway Timeout", type(exc).__name__)
    except httpx.HTTPError as exc:
        upstream_layer, status_code, err = "UPSTREAM_ERROR", 502, ("Bad Gateway", type(exc).__name__)
    if upstream_layer is not None:
        return await _blocked(
            ctx,
            status_code=status_code,
            layer=upstream_layer,
            rule_or_score=err[1],
            content={"error": err[0], "layer": upstream_layer},
            features=features,
            decision="ERROR",
        )

    # From here on the upstream connection must be closed on ANY failure (it used to leak).
    try:
        audit_layer = "ML_MONITOR" if mode == "monitor" else "PASS"
        await state.audit_logger.log(
            client_ip=client_ip,
            method=method,
            path=path,
            query=query,
            body=body_str,
            decision="ALLOW",
            layer=audit_layer,
            rule_or_score=round(rf_score, 6),
            latency_ms=ctx.latency_ms(),
            ml_source=ml_source,
            features=features,
            correlation_id=ctx.correlation_id,
            status_code=upstream.status_code,
        )
        resp = StreamingResponse(
            _stream_upstream(upstream),
            status_code=upstream.status_code,
            background=BackgroundTask(upstream.aclose),
        )
        response_strip = RESP_HOP_BY_HOP_HEADERS | {b"x-correlation-id", b"x-demo-gateway-decision", b"x-demo-gateway-layer"}
        for token in upstream.headers.get("connection", "").split(","):
            if token.strip():
                response_strip.add(token.strip().lower().encode("ascii", "ignore"))
        raw_headers = [
            (k, v) for k, v in upstream.headers.raw
            if k.lower() not in response_strip and not (_cors_origins and k.lower().startswith(b"access-control-"))
        ]
        if _env_flag("LOCAL_DEMO"):
            raw_headers.extend([(b"x-demo-gateway-decision", b"ALLOW"), (b"x-demo-gateway-layer", audit_layer.encode("ascii"))])
        raw_headers.append((b"x-correlation-id", ctx.correlation_id.encode("ascii")))
        if debug:
            raw_headers.append((b"x-ml-score", f"{rf_score:.6f}".encode("ascii")))
            if iforest_score is not None:
                raw_headers.append((b"x-iforest-score", f"{iforest_score:.6f}".encode("ascii")))
        resp.raw_headers = raw_headers
        return resp
    except BaseException:
        await upstream.aclose()
        raise


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.getenv("GATEWAY_HOST", "127.0.0.1"),
        port=int(os.getenv("GATEWAY_PORT", "8000")),
        proxy_headers=False,
    )
