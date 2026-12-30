from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
import threading
import time
import unicodedata
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import unquote_plus

from gateway.features import extract_features

_log = logging.getLogger("api_security_gateway.security")


@dataclass(frozen=True)
class SecurityDecision:
    allowed: bool
    status_code: int
    layer: str
    reason: str
    rule_name: str | None = None
    ban_until: float | None = None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _human_bytes(n: int) -> str:
    return f"{n // 1_048_576} MB" if n >= 1_048_576 and n % 1_048_576 == 0 else f"{n} bytes"


# ---------------------------------------------------------------------------
# Layer 1a: in-memory sliding-window limiter + size guard
# ---------------------------------------------------------------------------
class NIDSRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter, IP banner, and size guard."""

    _PRUNE_EVERY = 1024
    _HARD_CAP_TRACKED_IPS = 200_000

    def __init__(
        self,
        max_requests: int | None = None,
        window_sec: int | None = None,
        ban_duration_sec: int | None = None,
        max_body_bytes: int | None = None,
        max_url_chars: int | None = None,
    ) -> None:
        self.max_requests = (
            max_requests if max_requests is not None else _env_int("RATE_LIMIT_MAX_REQ", 60)
        )
        self.window_sec = (
            window_sec if window_sec is not None else _env_int("RATE_LIMIT_WINDOW_SEC", 60)
        )
        self.ban_duration_sec = (
            ban_duration_sec if ban_duration_sec is not None else _env_int("BAN_DURATION_SEC", 30)
        )
        self.max_body_bytes = (
            max_body_bytes if max_body_bytes is not None else _env_int("MAX_BODY_BYTES", 262_144)
        )
        self.max_url_chars = (
            max_url_chars if max_url_chars is not None else _env_int("MAX_URL_CHARS", 4096)
        )
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = {}
        self._bans: dict[str, float] = {}
        self._calls = 0

    async def check_size(self, full_url: str, body_len: int) -> SecurityDecision | None:
        if body_len > self.max_body_bytes:
            return SecurityDecision(
                allowed=False,
                status_code=413,
                layer="NIDS_RATE_LIMIT",
                reason=f"Payload too large (body exceeds {_human_bytes(self.max_body_bytes)})",
                rule_name="SIZE_BODY_LIMIT",
            )
        if len(full_url) > self.max_url_chars:
            return SecurityDecision(
                allowed=False,
                status_code=414,
                layer="NIDS_RATE_LIMIT",
                reason=f"URI too long (url exceeds {self.max_url_chars} chars)",
                rule_name="SIZE_URL_LIMIT",
            )
        return None

    def _prune(self, now: float) -> None:
        """Drop idle IPs so memory stays bounded when many distinct IPs are seen. Lock held."""
        cutoff = now - self.window_sec
        for ip in [ip for ip, dq in self._requests.items() if not dq or dq[-1] <= cutoff]:
            del self._requests[ip]
        for ip in [ip for ip, until in self._bans.items() if until <= now]:
            del self._bans[ip]
        overflow = len(self._requests) - self._HARD_CAP_TRACKED_IPS
        if overflow > 0:  # extreme churn: evict the least recently active entries
            oldest = sorted(self._requests.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0)
            for ip, _ in oldest[:overflow]:
                del self._requests[ip]

    async def check_rate_limit(self, client_ip: str) -> SecurityDecision | None:
        now = time.monotonic()
        with self._lock:
            self._calls += 1
            if self._calls % self._PRUNE_EVERY == 0:
                self._prune(now)

            ban_until = self._bans.get(client_ip)
            if ban_until is not None:
                if now < ban_until:
                    return SecurityDecision(
                        allowed=False,
                        status_code=429,
                        layer="NIDS_RATE_LIMIT",
                        reason="Rate limit exceeded - IP temporarily banned",
                        rule_name="IP_TEMP_BAN",
                        ban_until=time.time() + (ban_until - now),
                    )
                del self._bans[client_ip]

            dq = self._requests.setdefault(client_ip, deque())
            cutoff = now - self.window_sec
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.max_requests:
                self._bans[client_ip] = now + self.ban_duration_sec
                dq.clear()
                return SecurityDecision(
                    allowed=False,
                    status_code=429,
                    layer="NIDS_RATE_LIMIT",
                    reason="Rate limit exceeded - IP temporarily banned",
                    rule_name="SLIDING_WINDOW_EXCEEDED",
                    ban_until=time.time() + self.ban_duration_sec,
                )

            dq.append(now)
            return None

    async def reset(self) -> None:
        with self._lock:
            self._requests.clear()
            self._bans.clear()


# ---------------------------------------------------------------------------
# Layer 1b: Redis-backed distributed limiter (with circuit breaker)
# ---------------------------------------------------------------------------
_REDIS_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local ban_key = KEYS[2]
local viol_key = KEYS[3]
local now = tonumber(ARGV[1])
local cutoff = tonumber(ARGV[2])
local max_req = tonumber(ARGV[3])
local window_sec = tonumber(ARGV[4])
local member = ARGV[5]
local ban_after = tonumber(ARGV[6])
local ban_sec = tonumber(ARGV[7])

local ttl = redis.call('PTTL', ban_key)
if ttl > 0 then
    return {2, ttl}
end
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)
local count = redis.call('ZCARD', key)
if count >= max_req then
    local violations = redis.call('INCR', viol_key)
    redis.call('EXPIRE', viol_key, 300)
    if violations >= ban_after then
        redis.call('SET', ban_key, '1', 'EX', ban_sec)
        redis.call('DEL', viol_key, key)
        return {2, ban_sec * 1000}
    end
    return {0, 0}
end
redis.call('ZADD', key, now, member)
redis.call('EXPIRE', key, window_sec)
return {1, 0}
"""

_redis_logger = logging.getLogger("api_security_gateway.redis_limiter")


class RedisRateLimiter:
    """Distributed Redis sliding-window rate limiter with violation-based IP ban.

    A small circuit breaker avoids paying the Redis socket timeout on *every* request
    while Redis is down: after one failure Redis is skipped for ``retry_sec`` seconds
    and the configured fail mode (open -> per-worker in-memory limiter, closed -> 503)
    is applied immediately.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        redis_client: Any = None,
        max_requests: int | None = None,
        window_sec: int | None = None,
        ban_duration_sec: int | None = None,
        ban_after_violations: int | None = None,
        fail_mode: str | None = None,
        max_body_bytes: int | None = None,
        max_url_chars: int | None = None,
        retry_sec: float | None = None,
    ) -> None:
        import redis.asyncio as aioredis

        self.redis_url = redis_url or os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
        self.max_requests = (
            max_requests if max_requests is not None else _env_int("RATE_LIMIT_MAX_REQ", 60)
        )
        self.window_sec = (
            window_sec if window_sec is not None else _env_int("RATE_LIMIT_WINDOW_SEC", 60)
        )
        self.ban_duration_sec = (
            ban_duration_sec if ban_duration_sec is not None else _env_int("BAN_DURATION_SEC", 30)
        )
        self.ban_after_violations = (
            ban_after_violations
            if ban_after_violations is not None
            else _env_int("BAN_AFTER_VIOLATIONS", 3)
        )
        mode = (fail_mode or os.getenv("FAIL_MODE", "open")).strip().lower()
        self.fail_mode = mode if mode in {"open", "closed"} else "open"
        self.max_body_bytes = (
            max_body_bytes if max_body_bytes is not None else _env_int("MAX_BODY_BYTES", 262_144)
        )
        self.max_url_chars = (
            max_url_chars if max_url_chars is not None else _env_int("MAX_URL_CHARS", 4096)
        )
        self.retry_sec = (
            retry_sec if retry_sec is not None else float(os.getenv("REDIS_RETRY_SEC", "5"))
        )
        timeout = float(os.getenv("REDIS_TIMEOUT_SEC", "1.0"))

        self._redis = (
            redis_client
            if redis_client is not None
            else aioredis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=timeout,
                socket_timeout=timeout,
            )
        )
        self._owns_client = redis_client is None
        self._lua_script = self._redis.register_script(_REDIS_SLIDING_WINDOW_LUA)
        self._fallback = NIDSRateLimiter(
            max_requests=self.max_requests,
            window_sec=self.window_sec,
            ban_duration_sec=self.ban_duration_sec,
            max_body_bytes=self.max_body_bytes,
            max_url_chars=self.max_url_chars,
        )
        self._down_until = 0.0
        self._was_down = False

    async def check_size(self, full_url: str, body_len: int) -> SecurityDecision | None:
        return await self._fallback.check_size(full_url, body_len)

    async def _degraded(self, client_ip: str) -> SecurityDecision | None:
        if self.fail_mode == "open":
            return await self._fallback.check_rate_limit(client_ip)
        return SecurityDecision(
            allowed=False,
            status_code=503,
            layer="NIDS_RATE_LIMIT",
            reason="Rate limiter unavailable (fail-closed)",
            rule_name="REDIS_UNAVAILABLE",
        )

    async def check_rate_limit(self, client_ip: str) -> SecurityDecision | None:
        if time.monotonic() < self._down_until:
            return await self._degraded(client_ip)

        ban_key = f"ban:{client_ip}"
        rl_key = f"rl:{client_ip}"
        viol_key = f"viol:{client_ip}"
        now = time.time()
        cutoff = now - self.window_sec
        member = f"{now}:{uuid.uuid4().hex}"

        try:
            res = await self._lua_script(
                keys=[rl_key, ban_key, viol_key],
                args=[now, cutoff, self.max_requests, self.window_sec, member,
                      self.ban_after_violations, self.ban_duration_sec],
            )
            self._mark_up()
            outcome = int(res[0])
            if outcome == 1:
                return None
            if outcome == 2:
                return SecurityDecision(False, 429, "NIDS_RATE_LIMIT",
                    "Rate limit exceeded - IP temporarily banned",
                    "IP_TEMP_BAN", time.time() + int(res[1]) / 1000.0)
            return SecurityDecision(False, 429, "NIDS_RATE_LIMIT",
                "Rate limit exceeded", "SLIDING_WINDOW_EXCEEDED")
        except Exception as exc:
            self._down_until = time.monotonic() + self.retry_sec
            if not self._was_down:  # log the transition once, not once per request
                _redis_logger.warning(
                    "Redis rate limiter unreachable (%s); fail_mode=%s; retrying in %.0fs",
                    exc,
                    self.fail_mode,
                    self.retry_sec,
                )
            self._was_down = True
            return await self._degraded(client_ip)

    def _mark_up(self) -> None:
        if self._was_down:
            _redis_logger.info("Redis rate limiter recovered")
        self._was_down = False

    async def ping(self) -> bool:
        try:
            return bool(await self._redis.ping())
        except Exception:
            return False

    async def reset(self) -> None:
        await self._fallback.reset()
        self._down_until = 0.0
        try:
            for pattern in ("rl:*", "viol:*", "ban:*"):
                keys = [k async for k in self._redis.scan_iter(match=pattern)]
                if keys:
                    await self._redis.delete(*keys)
        except Exception as exc:
            _redis_logger.warning("Redis reset failed (%s)", exc)
            raise RuntimeError("Redis limit reset failed") from exc

    async def aclose(self) -> None:
        if self._owns_client and hasattr(self._redis, "aclose"):
            await self._redis.aclose()


# ---------------------------------------------------------------------------
# Layer 2: APIDS deterministic signature engine
# ---------------------------------------------------------------------------
_PCT_U = re.compile(r"%u([0-9a-fA-F]{4})")
_OVERLONG_SLASH = re.compile(r"%c0%(?:af|2f)|%e0%80%af", re.IGNORECASE)
_OVERLONG_BSLASH = re.compile(r"%c1%(?:9c|1c)|%c0%5c", re.IGNORECASE)
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_VERSION_COMMENT_OPEN = re.compile(r"/\*!\d{0,6}")
_MAX_DECODE_ROUNDS = 8
_JOIN = "\ue000"  # private-use separator: not whitespace, not a control char


def _decode_once(text: str) -> str:
    text = _PCT_U.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = _OVERLONG_SLASH.sub("/", text)
    text = _OVERLONG_BSLASH.sub("\\\\", text)
    try:
        text = unquote_plus(text, encoding="utf-8", errors="strict")
    except UnicodeDecodeError:
        text = unquote_plus(text, encoding="latin-1")
    return html.unescape(text)


def deep_decode(text: str) -> tuple[str, bool]:
    """Iteratively decode (URL, %uXXXX, overlong UTF-8, HTML entities) until stable.

    Returns (normalized_text, exhausted). ``exhausted`` is True when the input was still
    changing after ``_MAX_DECODE_ROUNDS`` rounds, which only happens for deliberate
    multi-layer encoding evasion.

    NOTE: this is used by the rule engine ONLY. ``features.decode_payload`` (3 rounds) is
    deliberately left untouched because the ML models were trained on its output.
    """
    for _ in range(_MAX_DECODE_ROUNDS):
        new = _decode_once(text)
        if new == text:
            return unicodedata.normalize("NFKC", text), False
        text = new
    exhausted = _decode_once(text) != text
    return unicodedata.normalize("NFKC", text), exhausted


def _strip_block_comments(text: str) -> str:
    """Replace /* ... */ with a space (linear time; unterminated comments are left as-is)."""
    out: list[str] = []
    i = 0
    while True:
        start = text.find("/*", i)
        if start < 0:
            out.append(text[i:])
            break
        end = text.find("*/", start + 2)
        if end < 0:
            out.append(text[i:])
            break
        out.append(text[i:start])
        out.append(" ")
        i = end + 2
    return "".join(out)


def _json_text_view(body: str) -> str | None:
    """All string keys/values of a JSON body (so \\uXXXX escapes are decoded like a backend would)."""
    stripped = body.lstrip()[:1]
    if stripped not in ("{", "["):
        return None
    try:
        obj = json.loads(body)
    except (ValueError, RecursionError):
        return None
    strings: list[str] = []
    stack: list[Any] = [obj]
    visited = 0
    while stack and visited < 50_000:  # iterative: immune to deeply nested documents
        cur = stack.pop()
        visited += 1
        if isinstance(cur, str):
            strings.append(cur)
        elif isinstance(cur, dict):
            for k, v in cur.items():
                strings.append(str(k))
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
    return _JOIN.join(strings) if strings else None


_INSPECTED_HEADERS = ("user-agent", "referer")


def _header_view(headers: Mapping[str, str]) -> str | None:
    parts: list[str] = []
    for name in _INSPECTED_HEADERS:
        val = headers.get(name)
        if val:
            parts.append(val)
    cookie = headers.get("cookie")
    if cookie:  # inspect cookie VALUES only; ';' separates cookies and must not look like chaining
        for piece in cookie.split(";"):
            if "=" in piece:
                parts.append(piece.split("=", 1)[1])
    return _JOIN.join(parts) if parts else None


_ON_ATTR = re.compile(r"\bon[a-z]{3,25}\s*=", re.IGNORECASE)


def _xss_event_handler(text: str) -> bool:
    """`<tag ... onxxx=` using rfind (C speed) instead of a backtracking `<[^>]*` regex.

    The previous regex was quadratic: a 40 KB body of '<' characters took ~12 s.
    """
    for m in _ON_ATTR.finditer(text):
        pos = m.start()
        lt = text.rfind("<", max(0, pos - 512), pos)
        if lt != -1 and text.find(">", lt, pos) == -1:
            return True
    return False


def _rx(pattern: str) -> Callable[[str], bool]:
    compiled = re.compile(pattern, re.IGNORECASE)
    return lambda text: compiled.search(text) is not None


class APIDSRuleEngine:
    """High-confidence deterministic signature rules on decoded request data."""

    # Ordered; first match wins. All patterns use bounded quantifiers (linear-ish time).
    RULES: list[tuple[str, Callable[[str], bool]]] = [
        # SQL Injection
        ("SQLI_UNION_SELECT", _rx(r"\bunion(?:\s+(?:all|distinct))?\s*\(?\s*select\b")),
        ("SQLI_TAUTOLOGY", _rx(r"['\"]\s*(?:or|and)\s+['\"]?\w+['\"]?\s*=\s*['\"]?\w+")),
        (
            "SQLI_NUMERIC_TAUTOLOGY",
            _rx(r"\b(?:or|and)\s+(\d{1,10})\s*=\s*\1\b|\b(?:or|and)\s+(['\"])(\w{1,20})\2\s*=\s*\2\3\2"),
        ),
        ("SQLI_EMPTY_STRING_TAUTOLOGY", _rx(r"['\"]\s*(?:or|and)\s*(['\"])\1\s*=\s*['\"]")),
        ("SQLI_PAREN_TAUTOLOGY", _rx(r"\)\s*(?:or|and)\s*\(\s*(\d{1,10}|'\w{1,20}')\s*=\s*\1\b")),
        ("SQLI_TIME_FUNC", _rx(r"\b(?:sleep|benchmark|pg_sleep)\s*\(|\bwaitfor\s+delay\b")),
        ("SQLI_SCHEMA", _rx(r"\binformation_schema\b")),
        (
            "SQLI_FUNC_ABUSE",
            _rx(r"\b(?:extractvalue|updatexml|load_file|xp_cmdshell)\s*\(|\binto\s+(?:out|dump)file\b"),
        ),
        ("SQLI_STACKED", _rx(r";\s*(?:drop|truncate|alter|shutdown|exec(?:ute)?)\b")),
        ("SQLI_COMMENT_AFTER_QUOTE", _rx(r"['\"]\s*--")),
        # XSS
        ("XSS_SCRIPT_TAG", _rx(r"<\s*script\b")),
        ("XSS_EVENT_HANDLER", _xss_event_handler),
        (
            "XSS_ATTRIBUTE_BREAKOUT",
            _rx(r"['\"]\s+on[a-z]{2,20}\s*=\s*['\"]?\s*[a-zA-Z_$][\w.$]{0,40}\s*\("),
        ),
        (
            "XSS_JAVASCRIPT_URI",
            _rx(
                r"(?:href|src|action|data)\s*=\s*['\"]?\s*javascript\s*:(?!\s*(?:;|void\s*\())"
                r"|\b(?:java|vb)script\s*:\s*(?!void\s*\()[a-zA-Z_$][\w.$]*\s*\("
            ),
        ),
        ("XSS_DATA_URI", _rx(r"\bdata\s*:\s*text/html\b")),
        ("XSS_DANGEROUS_TAG", _rx(r"<\s*(?:iframe|object|embed|frameset)\b")),
        # Command Injection
        (
            "CMDI_CHAINED_CMD",
            _rx(
                r"(?:;|&&|\|\|)\s*(?:cat|ls|id|whoami|pwd|uname|curl|wget|nc|bash|sh|python|powershell|cmd)\b"
                r"(?!\s*=)(?=\s|$|;|&&|\|\||\||[\"'\ue000])"
            ),
        ),
        (
            "CMDI_PIPE_CMD",
            _rx(
                r"\|\s*(?:whoami|id|cat|ls|uname|sh|bash|nc|curl|wget)\b(?!\s*=)(?=\s|$|;|&&|\|\||\||[\"'\ue000])"
            ),
        ),
        (
            "CMDI_SUBSHELL",
            _rx(
                r"\$\([^)]{1,120}\)"
                r"|`[ \t]*(?:cat|ls|id|whoami|pwd|uname|curl|wget|nc|bash|sh|python|powershell|cmd|env|echo)\b(?:(?!\\n)[^`\n]){0,120}`"
            ),
        ),
        ("CMDI_IFS", _rx(r"\$\{IFS\}|\$IFS\b")),
        ("JNDI_LOOKUP", _rx(r"\$\{\s*jndi\s*:")),
        # Code Injection (Python / PHP / Node eval-style payloads)
        (
            "CODE_INJECTION",
            _rx(
                r"\b__import__\s*\(|\b(?:os|subprocess)\s*\.\s*(?:system|popen|exec\w{0,4}|run|call|check_output)\s*\("
                r"|\b(?:eval|exec|compile|passthru|shell_exec|proc_open)\s*\(\s*['\"(]"
                r"|\brequire\s*\(\s*['\"]child_process['\"]\s*\)"
            ),
        ),
        # LDAP filter injection: closes a filter and opens a wildcard one, e.g. "*)(uid=*))(|(uid=*"
        ("LDAP_FILTER_INJECTION", _rx(r"\*\s*\)\s*\(\s*\(?\s*[|&!]?\s*\(?\s*\w{1,30}\s*=\s*\*")),
        # SSRF probes against cloud instance-metadata services
        (
            "SSRF_METADATA",
            _rx(r"\b169\.254\.169\.254\b|\bmetadata\.google\.internal\b|\b100\.100\.100\.200\b|\[?fd00:ec2::254\]?"),
        ),
        # XXE: external entity declarations
        ("XXE_EXTERNAL_ENTITY", _rx(r"<!\s*(?:DOCTYPE|ENTITY)[^>]{0,200}\b(?:SYSTEM|PUBLIC)\b")),
        # Path Traversal
        ("PATH_TRAVERSAL_DOTDOT", _rx(r"\.\.(?:[/\\]|;/)")),
        (
            "PATH_TRAVERSAL_SENSITIVE_FILE",
            _rx(
                r"/etc/passwd|/etc/shadow|/etc/hosts|/proc/self/|\bid_rsa\b"
                r"|win\.ini|boot\.ini|c:[/\\]windows|\\windows\\system32"
            ),
        ),
    ]

    def inspect(
        self,
        path: str,
        query: str,
        body: str,
        headers: Mapping[str, str] | None = None,
    ) -> SecurityDecision | None:
        views: list[str] = []

        main_text, exhausted = deep_decode(f"{path} {query} {body}")
        if exhausted:
            return self._evasion_decision()
        views.append(main_text)

        json_view = _json_text_view(body) if body else None
        if json_view:
            text, exhausted = deep_decode(json_view)
            if exhausted:
                return self._evasion_decision()
            views.append(text)

        header_view = _header_view(headers) if headers else None
        if header_view:
            text, exhausted = deep_decode(header_view)
            if exhausted:
                return self._evasion_decision()
            views.append(text)

        candidates: list[str] = []
        for v in views:
            candidates.append(v)
            no_ctrl = _CTRL.sub("", v)  # "jav\tascript", "<scr\x00ipt>"
            if no_ctrl != v:
                candidates.append(no_ctrl)
            if "/*" in v:  # "UNION/**/SELECT", "/*!50000UNION*/"
                candidates.append(
                    _strip_block_comments(_VERSION_COMMENT_OPEN.sub(" ", v)).replace("*/", " ")
                )

        seen: set[str] = set()
        for text in candidates:
            if text in seen:
                continue
            seen.add(text)
            for rule_name, matcher in self.RULES:
                if matcher(text):
                    return SecurityDecision(
                        allowed=False,
                        status_code=403,
                        layer="APIDS_RULE",
                        reason=f"Blocked by deterministic signature: {rule_name}",
                        rule_name=rule_name,
                    )
        return None

    @staticmethod
    def _evasion_decision() -> SecurityDecision:
        return SecurityDecision(
            allowed=False,
            status_code=403,
            layer="APIDS_RULE",
            reason="Blocked by deterministic signature: EVASION_EXCESSIVE_ENCODING",
            rule_name="EVASION_EXCESSIVE_ENCODING",
        )


# ---------------------------------------------------------------------------
# Audit logging
# ---------------------------------------------------------------------------
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)pass(word|wd)?|pwd|secret|token|authorization|api[_-]?key|credential|cookie|jwt|bearer|private[_-]?key|\bcard\b|card[_-]?(?:num(?:ber)?|no|cvv|cvc)"
)
# Used only when a JSON-looking body cannot be parsed (e.g. too deeply nested).
_JSON_SECRET_PAIR_RE = re.compile(
    r'("(?:[^"\\]|\\.){0,64}?(?:pass|pwd|secret|token|authorization|api[_-]?key|credential|cookie|jwt|bearer|card)'
    r'(?:[^"\\]|\\.){0,32}?"\s*:\s*)"(?:[^"\\]|\\.){0,512}"',
    re.IGNORECASE,
)
_MAX_LOGGED_BODY = 512
_MAX_LOGGED_QUERY = 2048


def _redact_json_obj(obj: Any) -> Any:
    """Iterative redaction (no recursion -> no RecursionError on hostile nesting)."""
    root: Any = [obj]
    stack: list[tuple[Any, Any]] = [(root, 0)]
    while stack:
        container, key = stack.pop()
        val = container[key]
        if isinstance(val, dict):
            new: dict[Any, Any] = {}
            for k, v in val.items():
                new[k] = "[REDACTED]" if _SENSITIVE_KEY_RE.search(str(k)) else v
            container[key] = new
            for k, v in new.items():
                if isinstance(v, (dict, list)):
                    stack.append((new, k))
        elif isinstance(val, list):
            new_list = list(val)
            container[key] = new_list
            for i, v in enumerate(new_list):
                if isinstance(v, (dict, list)):
                    stack.append((new_list, i))
    return root[0]


def _redact_kv_string(raw: str) -> str:
    if not raw or "=" not in raw:
        return raw
    parts: list[str] = []
    for piece in raw.split("&"):
        if "=" in piece:
            k, _ = piece.split("=", 1)
            if _SENSITIVE_KEY_RE.search(unquote_plus(k)):
                parts.append(f"{k}=[REDACTED]")
                continue
        parts.append(piece)
    return "&".join(parts)


def _redact_body(body: str) -> str:
    if not body:
        return ""
    stripped = body.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)):
                redacted = json.dumps(_redact_json_obj(parsed), ensure_ascii=False)
                return redacted[:_MAX_LOGGED_BODY]
        except (ValueError, RecursionError):
            # Unparseable / hostile JSON: fall back to a bounded regex scrub, never raise.
            return _JSON_SECRET_PAIR_RE.sub(r'\1"[REDACTED]"', stripped[:4096])[:_MAX_LOGGED_BODY]
    return _redact_kv_string(body)[:_MAX_LOGGED_BODY]


def _tail_lines(path: Path, limit: int, block: int = 65536) -> list[bytes]:
    """Return the last `limit` non-empty lines of a file without reading all of it."""
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        data = b""
        while pos > 0 and data.count(b"\n") <= limit:
            step = min(block, pos)
            pos -= step
            f.seek(pos)
            data = f.read(step) + data
    lines = [ln for ln in data.splitlines() if ln.strip()]
    return lines[-limit:]


class AuditLogger:
    """Non-blocking JSONL audit logger for gateway security decisions.

    * every record is written with ONE ``os.write`` on an ``O_APPEND`` descriptor, so records
      from several gunicorn workers cannot interleave mid-line;
    * the file is written in binary mode, so lines always end in ``\\n`` (the old text-mode
      write produced ``\\r\\n`` on Windows);
    * logging never raises: a logging failure must not turn an allowed request into a 500
      (and must not leak the upstream connection).
    """

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _write_sync(self, entry: dict[str, Any]) -> None:
        data = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
        with self._lock:
            fd = os.open(self.log_path, flags, 0o640)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)

    def _build_and_write(
        self,
        *,
        client_ip: str,
        method: str,
        path: str,
        query: str,
        body: str,
        decision: str,
        layer: str,
        rule_or_score: str | float,
        latency_ms: float,
        ml_source: str | None,
        features: list[float] | None,
        correlation_id: str | None,
        status_code: int | None,
        ban_until: float | None,
    ) -> None:
        if features is None:
            features = extract_features(method, path, query, body)
        entry: dict[str, Any] = {
            "id": uuid.uuid4().hex[:16],  # stable handle for human review (review_labels.json)
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "client_ip": client_ip,
            "method": method,
            "path": path,
            "query": _redact_kv_string(query)[:_MAX_LOGGED_QUERY],
            "body": _redact_body(body),
            "decision": decision,
            "layer": layer,
            "rule_or_score": rule_or_score,
            "latency_ms": round(latency_ms, 3),
            "features": features,
        }
        if ml_source is not None:
            entry["ml_source"] = ml_source
        if correlation_id is not None:
            entry["correlation_id"] = correlation_id
        if status_code is not None:
            entry["status_code"] = status_code
        if ban_until is not None:
            entry["ban_until"] = ban_until
        self._write_sync(entry)

    async def log(
        self,
        *,
        client_ip: str,
        method: str,
        path: str,
        query: str,
        body: str,
        decision: str,
        layer: str,
        rule_or_score: str | float,
        latency_ms: float,
        ml_source: str | None = None,
        features: list[float] | None = None,
        correlation_id: str | None = None,
        status_code: int | None = None,
        ban_until: float | None = None,
    ) -> None:
        """`features` should be passed when already computed (avoids a second O(n) pass)."""
        try:
            await asyncio.to_thread(
                self._build_and_write,
                client_ip=client_ip,
                method=method,
                path=path,
                query=query,
                body=body,
                decision=decision,
                layer=layer,
                rule_or_score=rule_or_score,
                latency_ms=latency_ms,
                ml_source=ml_source,
                features=features,
                correlation_id=correlation_id,
                status_code=status_code,
                ban_until=ban_until,
            )
        except Exception:  # noqa: BLE001 - audit failure must never break request handling
            _log.exception("audit log write failed (decision=%s layer=%s)", decision, layer)

    def read_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        with self._lock:
            raw_lines = _tail_lines(self.log_path, max(1, limit))
        entries: list[dict[str, Any]] = []
        for raw in reversed(raw_lines):
            try:
                entries.append(json.loads(raw))
            except (ValueError, UnicodeDecodeError):
                continue
        return entries
