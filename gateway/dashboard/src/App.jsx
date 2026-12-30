import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowLeftRight,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FileCheck2,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  XCircle,
} from "lucide-react";

const LOG_FILTERS = ["ALL", "NEEDS_REVIEW", "REVIEWED", "ALLOW", "BLOCK", "ML_MONITOR", "APIDS_RULE", "NIDS_RATE_LIMIT"];

function fmtNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

function fmtSize(bytes) {
  if (!bytes && bytes !== 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString();
}

export default function App() {
  const [activeTab, setActiveTab] = useState("monitor");
  const [health, setHealth] = useState({ status: "checking", model_version: "—", ml_mode: "—" });
  const [healthLatencyMs, setHealthLatencyMs] = useState(null);

  const [logFilter, setLogFilter] = useState("ALL");
  const [logsData, setLogsData] = useState({
    summary: {
      total: 0,
      training_eligible_allow: 0,
      rule_verified_attacks: 0,
      excluded_monitor_or_flood: 0,
      excluded_other: 0,
    },
    count: 0,
    logs: [],
  });
  const [allRecentLogs, setAllRecentLogs] = useState([]);

  const [modelsData, setModelsData] = useState({
    active_version: "—",
    active_meta_file: "",
    previous_version: null,
    models: [],
    trainer_runs: [],
  });

  const [trainJob, setTrainJob] = useState({
    status: "idle",
    step: 0,
    step_label: "Idle",
    started_at: null,
    finished_at: null,
    active_metrics: null,
    candidate_metrics: null,
    reason: null,
    output: [],
    error: null,
  });

  const [sinceHours, setSinceHours] = useState(24);
  const [includeMlFlagged, setIncludeMlFlagged] = useState(false);
  const [actionBanner, setActionBanner] = useState(null);
  const [busyAction, setBusyAction] = useState(false);
  const apiFetch = useCallback(async (url, opts = {}) => {
    const res = await fetch(url, opts);
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || body.error || `HTTP ${res.status}`);
    }
    return res.json();
  }, []);

  const fetchHealth = useCallback(async () => {
    const t0 = performance.now();
    try {
      const res = await fetch("/gateway/health");
      setHealthLatencyMs(Math.round((performance.now() - t0) * 10) / 10);
      if (res.ok) setHealth(await res.json());
      else setHealth((prev) => ({ ...prev, status: "degraded" }));
    } catch {
      setHealth((prev) => ({ ...prev, status: "offline" }));
    }
  }, []);

  const fetchAdminData = useCallback(async () => {
    try {
      const [logsRes, allRes, modelsRes, trainRes] = await Promise.all([
        apiFetch(`/gateway/admin/logs?limit=150&filter=${encodeURIComponent(logFilter)}`),
        apiFetch("/gateway/admin/logs?limit=200&filter=ALL"),
        apiFetch("/gateway/admin/models"),
        apiFetch("/gateway/admin/train/status"),
      ]);
      setLogsData(logsRes);
      setAllRecentLogs(allRes.logs || []);
      setModelsData(modelsRes);
      setTrainJob(trainRes);
    } catch {
      // ignore transient polling errors
    }
  }, [apiFetch, logFilter]);

  useEffect(() => {
    fetchHealth();
    const t = setInterval(fetchHealth, 5000);
    return () => clearInterval(t);
  }, [fetchHealth]);

  useEffect(() => {
    fetchAdminData();
    const intervalMs = trainJob.status === "running" ? 1500 : 2500;
    const t = setInterval(fetchAdminData, intervalMs);
    return () => clearInterval(t);
  }, [fetchAdminData, trainJob.status]);

  const activeModelObj = useMemo(() => {
    return (
      modelsData.models.find((m) => m.is_active) ||
      modelsData.models.find((m) => m.version === health.model_version) ||
      null
    );
  }, [modelsData.models, health.model_version]);

  const layerCounts = useMemo(() => {
    let nids = 0;
    let apids = 0;
    let mlBlock = 0;
    let mlFlagged = 0;
    let allowed = 0;
    for (const row of allRecentLogs) {
      const layer = String(row.layer || "");
      if (layer.startsWith("NIDS_")) nids += 1;
      else if (layer === "APIDS_RULE") apids += 1;
      else if (layer === "ML_ENFORCE") mlBlock += 1;
      else if (row.decision === "ALLOW") {
        allowed += 1;
        if (row.ml_flagged) mlFlagged += 1;
      }
    }
    return { nids, apids, mlBlock, mlFlagged, allowed };
  }, [allRecentLogs]);

  const blockedLogs = useMemo(
    () => allRecentLogs.filter((r) => r.decision === "BLOCK" || r.ml_flagged).slice(0, 25),
    [allRecentLogs]
  );

  const handleReview = async (row, label) => {
    try {
      const res = await apiFetch("/gateway/admin/logs/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: row.id, label }),
      });
      const what = label === "normal" ? "verified legit" : label === "attack" ? "attack" : "unreviewed";
      setActionBanner({
        type: res.warning ? "info" : "success",
        text: `${row.method} ${row.path} marked ${what}; applies to identical requests in the next training run.${
          res.warning ? " " + res.warning : ""
        }`,
      });
      await fetchAdminData();
    } catch (err) {
      setActionBanner({ type: "error", text: err.message });
    }
  };

  const handleTrain = async () => {
    setBusyAction(true);
    setActionBanner(null);
    try {
      const job = await apiFetch("/gateway/admin/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ since_hours: Number(sinceHours) || 24, include_ml_flagged: includeMlFlagged }),
      });
      setTrainJob(job);
      setActionBanner({ type: "info", text: "In-gateway retraining started asynchronously." });
    } catch (err) {
      setActionBanner({ type: "error", text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const handleActivate = async (version) => {
    setBusyAction(true);
    setActionBanner(null);
    try {
      const res = await apiFetch("/gateway/admin/models/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ version }),
      });
      setActionBanner({
        type: "success",
        text: `Activated ${res.model_version} (threshold=${fmtNum(res.threshold, 3)}, pid=${res.pid}).`,
      });
      await Promise.all([fetchHealth(), fetchAdminData()]);
    } catch (err) {
      setActionBanner({ type: "error", text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const handleRollback = async () => {
    setBusyAction(true);
    setActionBanner(null);
    try {
      const res = await apiFetch("/gateway/admin/models/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rollback: true }),
      });
      setActionBanner({ type: "success", text: `Rolled back active model to ${res.model_version}.` });
      await Promise.all([fetchHealth(), fetchAdminData()]);
    } catch (err) {
      setActionBanner({ type: "error", text: err.message });
    } finally {
      setBusyAction(false);
    }
  };

  const activeMetrics = trainJob.active_metrics || activeModelObj;
  const candMetrics = trainJob.candidate_metrics;

  return (
    <div className="min-h-screen w-full bg-slate-950 text-slate-100 flex flex-col">
      {/* Header Bar */}
      <header className="w-full border-b border-slate-800/90 bg-slate-900/80 backdrop-blur px-6 py-3.5">
        <div className="w-full flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
              <ShieldCheck className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-50">
                APIDS — API Intrusion Detection &amp; Prevention Gateway
              </h1>
              <p className="text-xs text-slate-400">
                4-Layer Reverse Proxy Defense, Live Attack Prevention Feed &amp; Self-Learning Model Ops
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
                health.status === "healthy"
                  ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/30"
                  : "bg-rose-500/10 text-rose-300 border-rose-500/30"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health.status === "healthy" ? "bg-emerald-400 animate-pulse" : "bg-rose-400"
                }`}
              />
              Gateway: {health.status} ({health.ml_mode})
            </span>

            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-indigo-500/10 text-indigo-300 border border-indigo-500/30">
              <Cpu className="h-3.5 w-3.5" />
              {activeModelObj?.file || `${health.model_version}_rf.onnx`}
            </span>

            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-slate-800 text-slate-300 border border-slate-700">
              <Activity className="h-3.5 w-3.5 text-sky-400" />
              {healthLatencyMs !== null ? `${healthLatencyMs} ms` : "—"}
            </span>


            <button
              type="button"
              onClick={() => {
                fetchHealth();
                fetchAdminData();
              }}
              title="Refresh"
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 transition cursor-pointer"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      <main className="flex-1 w-full px-6 py-5 flex flex-col gap-5">
        {actionBanner && (
          <div
            className={`rounded-xl border px-4 py-3 text-sm flex items-center justify-between gap-2.5 ${
              actionBanner.type === "success"
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                : actionBanner.type === "error"
                ? "border-rose-500/30 bg-rose-500/10 text-rose-200"
                : "border-sky-500/30 bg-sky-500/10 text-sky-200"
            }`}
          >
            <span>{actionBanner.text}</span>
            <button onClick={() => setActionBanner(null)} className="text-xs opacity-75 hover:opacity-100 cursor-pointer">
              Dismiss
            </button>
          </div>
        )}

        {/* Top KPI Cards */}
        <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          <KpiCard
            title="Total Inspected Requests"
            value={logsData.summary.total}
            subtitle="Recorded in gateway/logs/audit.jsonl"
            icon={<Database className="h-4 w-4 text-sky-400" />}
          />
          <KpiCard
            title="Attacks Blocked (403 / 413 / 429)"
            value={logsData.summary.rule_verified_attacks + layerCounts.nids + layerCounts.mlBlock}
            subtitle="Stopped before reaching upstream backend"
            icon={<ShieldAlert className="h-4 w-4 text-rose-400" />}
          />
          <KpiCard
            title="Clean Allowed (Training-Eligible)"
            value={logsData.summary.training_eligible_allow}
            subtitle="Safe traffic forwarded to backend"
            icon={<FileCheck2 className="h-4 w-4 text-emerald-400" />}
          />
          <KpiCard
            title="Active Model & F1 / FPR"
            value={modelsData.active_version || health.model_version}
            subtitle={`F1 ${fmtNum(activeModelObj?.metrics?.f1, 4)} · FPR ${fmtNum(
              activeModelObj?.metrics?.fpr,
              4
            )}`}
            icon={<Layers className="h-4 w-4 text-indigo-400" />}
          />
        </section>

        {/* Tabs Navigation */}
        <div className="flex flex-wrap items-center gap-2 border-b border-slate-800 pb-3">
          <TabButton
            active={activeTab === "monitor"}
            onClick={() => setActiveTab("monitor")}
            icon={<ShieldCheck className="h-4 w-4" />}
            label="1. Live Intrusion Prevention Feed"
          />
          <TabButton
            active={activeTab === "logs"}
            onClick={() => setActiveTab("logs")}
            icon={<Activity className="h-4 w-4" />}
            label="2. Audit Logs & Training Readiness"
          />
          <TabButton
            active={activeTab === "train"}
            onClick={() => setActiveTab("train")}
            icon={<Play className="h-4 w-4" />}
            label="3. Retrain Model from Logs"
          />
          <TabButton
            active={activeTab === "models"}
            onClick={() => setActiveTab("models")}
            icon={<ArrowLeftRight className="h-4 w-4" />}
            label="4. Model Registry & Rollback"
          />
        </div>

        {/* TAB 1: Live Intrusion Prevention Feed */}
        {activeTab === "monitor" && (
          <section className="flex flex-col gap-5">
            {/* 4-Layer Defense Pipeline Map */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              <div className="mb-4">
                <h2 className="text-sm font-semibold text-slate-100">
                  4-Layer Intrusion Detection &amp; Prevention Pipeline
                </h2>
                <p className="text-xs text-slate-400">
                  Every incoming API request is inspected in sequence before reaching the upstream backend.
                </p>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-5 gap-2.5 items-center">
                <LayerCard
                  step="Incoming API Traffic"
                  desc="Client / External Requests"
                  stat={`${logsData.summary.total} total`}
                  tone="sky"
                />
                <LayerCard
                  step="Layer 1: NIDS"
                  desc="Rate limit, body & URL size"
                  stat={`${layerCounts.nids} blocked (413/429)`}
                  tone={layerCounts.nids > 0 ? "rose" : "emerald"}
                />
                <LayerCard
                  step="Layer 2: APIDS Rules"
                  desc="Deep decode + WAF regex"
                  stat={`${layerCounts.apids} blocked (403)`}
                  tone={layerCounts.apids > 0 ? "rose" : "emerald"}
                />
                <LayerCard
                  step="Layer 3: ML ONNX"
                  desc="21 features -> RF anomaly score"
                  stat={
                    health.ml_mode === "enforce"
                      ? `${layerCounts.mlBlock} blocked (403)`
                      : `${layerCounts.mlFlagged} flagged (monitor)`
                  }
                  tone={layerCounts.mlBlock > 0 ? "rose" : layerCounts.mlFlagged > 0 ? "amber" : "emerald"}
                />
                <LayerCard
                  step="Layer 4: Reverse Proxy"
                  desc="Header-stripped upstream forward"
                  stat={`${layerCounts.allowed} forwarded`}
                  tone="emerald"
                />
              </div>
            </div>

            {/* Live Blocked Attacks Table */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-x-auto">
              <div className="px-4 py-3 border-b border-slate-800 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">Recent Blocked &amp; Flagged Attacks</h3>
                  <p className="text-xs text-slate-400">
                    Auto-refreshes every 2.5s as incoming requests hit the gateway.
                  </p>
                </div>
                <span className="text-xs font-mono text-slate-400">{blockedLogs.length} recent detections</span>
              </div>
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-900 border-b border-slate-800 text-slate-400 uppercase tracking-wider">
                  <tr>
                    <th className="py-3 px-3.5">Timestamp</th>
                    <th className="py-3 px-3.5">Source IP</th>
                    <th className="py-3 px-3.5">Incoming Request</th>
                    <th className="py-3 px-3.5">Action</th>
                    <th className="py-3 px-3.5">Blocked By Layer</th>
                    <th className="py-3 px-3.5">Rule / ML Score</th>
                    <th className="py-3 px-3.5">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {blockedLogs.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="py-10 text-center text-slate-500">
                        No blocked or flagged requests recorded yet. Send traffic through the gateway to observe live prevention.
                      </td>
                    </tr>
                  ) : (
                    blockedLogs.map((row, idx) => (
                      <tr key={`${row.correlation_id || idx}-${row.timestamp}`} className="hover:bg-slate-800/40">
                        <td className="py-2.5 px-3.5 font-mono text-slate-300 whitespace-nowrap">
                          {fmtTime(row.timestamp)}
                        </td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-300">{row.client_ip}</td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-200 max-w-sm truncate">
                          <span className="text-slate-400 mr-1.5">{row.method}</span>
                          {row.path}
                          {row.query ? `?${row.query}` : ""}
                        </td>
                        <td className="py-2.5 px-3.5">
                          <span
                            className={`inline-flex px-2 py-0.5 rounded-md font-semibold ${
                              row.decision === "BLOCK"
                                ? "bg-rose-500/15 text-rose-300 border border-rose-500/30"
                                : "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                            }`}
                          >
                            {row.decision === "BLOCK" ? `BLOCK (${row.status_code})` : "FLAGGED"}
                          </span>
                        </td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-300">{row.layer}</td>
                        <td className="py-2.5 px-3.5 font-mono text-rose-300">
                          {typeof row.rule_or_score === "number"
                            ? row.rule_or_score.toFixed(4)
                            : row.rule_or_score || "—"}
                        </td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-400">
                          {row.latency_ms !== undefined ? `${Number(row.latency_ms).toFixed(2)} ms` : "—"}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* TAB 2: Audit Logs & Training Readiness */}
        {activeTab === "logs" && (
          <section className="flex flex-col gap-3 flex-1 min-h-0">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-1.5">
                {LOG_FILTERS.map((f) => (
                  <button
                    key={f}
                    onClick={() => setLogFilter(f)}
                    className={`px-3 py-1.5 rounded-lg text-xs font-medium border transition cursor-pointer ${
                      logFilter === f
                        ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"
                        : "bg-slate-900 text-slate-400 border-slate-800 hover:text-slate-200"
                    }`}
                  >
                    {f}
                  </button>
                ))}
              </div>
              <span className="text-xs text-slate-400">
                Showing {logsData.count} most recent records ·{" "}
                <span className="text-amber-300">{logsData.summary.needs_review ?? 0} rule/ML-blocked or flagged need review</span> ·{" "}
                <span className="text-sky-300">{logsData.summary.reviewed_normal ?? 0} verified legit</span> ·{" "}
                <span className="text-rose-300">{logsData.summary.reviewed_attack ?? 0} marked attack</span>
              </span>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-x-auto flex-1">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-900 border-b border-slate-800 text-slate-400 uppercase tracking-wider">
                  <tr>
                    <th className="py-3 px-3.5">Timestamp</th>
                    <th className="py-3 px-3.5">Client IP</th>
                    <th className="py-3 px-3.5">Endpoint</th>
                    <th className="py-3 px-3.5">Decision</th>
                    <th className="py-3 px-3.5">Layer</th>
                    <th className="py-3 px-3.5">Score / Rule</th>
                    <th className="py-3 px-3.5">Latency</th>
                    <th className="py-3 px-3.5">Training Readiness</th>
                    <th className="py-3 px-3.5">Review</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {logsData.logs.length === 0 ? (
                    <tr>
                      <td colSpan={9} className="py-10 text-center text-slate-500">
                        No audit log entries match the current filter.
                      </td>
                    </tr>
                  ) : (
                    logsData.logs.map((row, idx) => (
                      <tr
                        key={row.id || `${row.correlation_id || idx}-${row.timestamp}`}
                        className={`hover:bg-slate-800/40 ${row.needs_review ? "bg-amber-500/[0.04]" : ""}`}
                      >
                        <td className="py-2.5 px-3.5 font-mono text-slate-300 whitespace-nowrap">
                          {fmtTime(row.timestamp)}
                        </td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-300">{row.client_ip}</td>
                        <td
                          className="py-2.5 px-3.5 font-mono text-slate-200 max-w-xs truncate"
                          title={`${row.method} ${row.path}${row.query ? "?" + row.query : ""}${row.body ? "\n\nBody: " + row.body : ""}`}
                        >
                          <span className="text-slate-400 mr-1.5">{row.method}</span>
                          {row.path}
                          {row.query ? `?${row.query}` : ""}
                        </td>
                        <td className="py-2.5 px-3.5">
                          <span
                            className={`inline-flex px-2 py-0.5 rounded-md font-semibold ${
                              row.decision === "ALLOW"
                                ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                                : "bg-rose-500/15 text-rose-300 border border-rose-500/30"
                            }`}
                          >
                            {row.decision}
                          </span>
                        </td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-300">{row.layer}</td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-300">
                          {typeof row.rule_or_score === "number"
                            ? row.rule_or_score.toFixed(4)
                            : row.rule_or_score || "—"}
                        </td>
                        <td className="py-2.5 px-3.5 font-mono text-slate-400">
                          {row.latency_ms !== undefined ? `${Number(row.latency_ms).toFixed(2)} ms` : "—"}
                        </td>
                        <td className="py-2.5 px-3.5">
                          <span
                            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium border ${
                              row.training_eligible
                                ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/30"
                                : "bg-slate-800 text-slate-400 border-slate-700"
                            }`}
                          >
                            {row.training_eligible ? (
                              <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                            ) : (
                              <XCircle className="h-3 w-3 text-slate-500" />
                            )}
                            {row.training_reason}
                          </span>
                        </td>
                        <td className="py-2.5 px-3.5 whitespace-nowrap">
                          {String(row.path || "").startsWith("/gateway/") ? (
                            <span className="text-slate-600">—</span>
                          ) : row.review ? (
                            <span className="inline-flex items-center gap-1.5">
                              <span
                                className={`px-2 py-0.5 rounded-md text-[11px] font-semibold border ${
                                  row.review.label === "normal"
                                    ? "bg-sky-500/15 text-sky-300 border-sky-500/40"
                                    : "bg-rose-500/15 text-rose-300 border-rose-500/40"
                                }`}
                              >
                                {row.review.label === "normal" ? "Verified legit" : "Attack"}
                              </span>
                              <button
                                onClick={() => handleReview(row, null)}
                                className="text-[11px] text-slate-400 hover:text-slate-200 underline cursor-pointer"
                              >
                                Clear
                              </button>
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1.5">
                              {row.review_applied && (
                                <span className="text-[11px] text-slate-500" title="An identical request was reviewed">
                                  ({row.review_applied === "normal" ? "legit" : "attack"} via identical request)
                                </span>
                              )}
                              <button
                                onClick={() => handleReview(row, "normal")}
                                title="A real, verified user: train this request as normal next time"
                                className="px-2 py-0.5 rounded-md text-[11px] font-semibold border border-sky-500/40 text-sky-300 hover:bg-sky-500/15 cursor-pointer"
                              >
                                Legit
                              </button>
                              <button
                                onClick={() => handleReview(row, "attack")}
                                title="An attack: train this request as an attack next time"
                                className="px-2 py-0.5 rounded-md text-[11px] font-semibold border border-rose-500/40 text-rose-300 hover:bg-rose-500/15 cursor-pointer"
                              >
                                Attack
                              </button>
                            </span>
                          )}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </section>
        )}

        {/* TAB 3: Retrain Model from Logs */}
        {activeTab === "train" && (
          <section className="flex flex-col gap-5">
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">In-Gateway Self-Learning Retraining</h2>
                <p className="text-xs text-slate-400 mt-1">
                  Trains a candidate ONNX model from cleaned <code className="font-mono text-slate-300">audit.jsonl</code>{" "}
                  logs and gates promotion on <code className="font-mono text-slate-300">datasets/gold_eval.jsonl</code>.
                </p>
                <p className="text-xs text-sky-300 mt-1">
                  Your reviews from Tab 2 are applied: {logsData.summary.reviewed_normal ?? 0} verified legit,{" "}
                  {logsData.summary.reviewed_attack ?? 0} attack (each also covers identical requests).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <label
                  className="flex items-center gap-2 text-xs text-amber-200 max-w-xs"
                  title="In monitor mode the active model's flagged-but-allowed requests are excluded so an attacker cannot teach the model to accept them. Enable only after reviewing them in Tab 2 (e.g. after the protected API changed and the old model mis-flags legitimate traffic)."
                >
                  <input
                    type="checkbox"
                    checked={includeMlFlagged}
                    onChange={(e) => setIncludeMlFlagged(e.target.checked)}
                    className="accent-amber-500"
                  />
                  <span>
                    Treat {logsData.summary.ml_flagged_allow ?? 0} ML-flagged (monitor) requests as normal — reviewed
                  </span>
                </label>
                <label className="flex items-center gap-2 text-xs text-slate-300">
                  <span>Lookback (hours):</span>
                  <input
                    type="number"
                    min="0"
                    step="1"
                    value={sinceHours}
                    onChange={(e) => setSinceHours(e.target.value)}
                    className="w-20 px-2.5 py-1.5 rounded-lg bg-slate-950 border border-slate-700 text-slate-100 font-mono text-xs"
                  />
                </label>
                <button
                  onClick={handleTrain}
                  disabled={busyAction || trainJob.status === "running"}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white transition cursor-pointer"
                >
                  {trainJob.status === "running" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Play className="h-3.5 w-3.5" />
                  )}
                  {trainJob.status === "running" ? "Retraining..." : "Train Candidate Model from Logs"}
                </button>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
              {trainJob.status === "running" ? (
                <div className="flex items-center justify-center gap-3 py-6 text-sky-200">
                  <Loader2 className="h-6 w-6 animate-spin text-sky-400" />
                  <span className="text-sm font-medium">Retraining...</span>
                </div>
              ) : (
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    {trainJob.status === "idle" ? "Not retrained yet in this session" : "Last retraining"}
                  </span>
                  <GateStatusBadge status={trainJob.status} />
                </div>
              )}
              {trainJob.reason && <p className="mt-3 text-xs text-amber-300">Gate detail: {trainJob.reason}</p>}
              {trainJob.error && (
                <pre className="mt-3 p-3 rounded-lg bg-rose-950/40 border border-rose-500/30 text-xs text-rose-200 whitespace-pre-wrap">
                  {trainJob.error}
                </pre>
              )}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <ModelCompareCard title="Currently Active Model" badge="ACTIVE" badgeTone="indigo" model={activeMetrics} />
              <ModelCompareCard
                title="New Candidate Model"
                badge={
                  trainJob.status === "passed_gate"
                    ? "Passed Gate"
                    : trainJob.status === "failed_gate"
                    ? "Failed Gate"
                    : "Pending Run"
                }
                badgeTone={
                  trainJob.status === "passed_gate"
                    ? "emerald"
                    : trainJob.status === "failed_gate"
                    ? "rose"
                    : "slate"
                }
                model={candMetrics}
              />
            </div>

            {trainJob.output && trainJob.output.length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-slate-950 p-4">
                <div className="flex items-center gap-2 text-xs font-semibold text-slate-400 mb-2">
                  <Terminal className="h-3.5 w-3.5" />
                  <span>Trainer Output</span>
                </div>
                <pre className="text-xs font-mono text-slate-300 whitespace-pre-wrap max-h-48 overflow-y-auto">
                  {trainJob.output.join("\n")}
                </pre>
              </div>
            )}
          </section>
        )}

        {/* TAB 4: Model Registry & Rollback */}
        {activeTab === "models" && (
          <section className="flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">ONNX Model Registry (models/)</h2>
                <p className="text-xs text-slate-400">
                  Atomically swaps <code className="font-mono text-slate-300">models/active_model.json</code> for
                  zero-downtime hot-reload.
                </p>
              </div>
              <button
                onClick={handleRollback}
                disabled={busyAction || !modelsData.previous_version}
                className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold bg-amber-600/20 hover:bg-amber-600/30 border border-amber-500/40 text-amber-200 disabled:opacity-40 transition cursor-pointer"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Rollback to Previous{modelsData.previous_version ? ` (${modelsData.previous_version})` : ""}
              </button>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/60 overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead className="bg-slate-900 border-b border-slate-800 text-slate-400 uppercase tracking-wider">
                  <tr>
                    <th className="py-3 px-4">Version</th>
                    <th className="py-3 px-4">ONNX File</th>
                    <th className="py-3 px-4">Precision</th>
                    <th className="py-3 px-4">Recall</th>
                    <th className="py-3 px-4">F1</th>
                    <th className="py-3 px-4">FPR</th>
                    <th className="py-3 px-4">Size</th>
                    <th className="py-3 px-4">Trained</th>
                    <th className="py-3 px-4 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {modelsData.models.map((m) => (
                    <tr key={m.file} className="hover:bg-slate-800/40">
                      <td className="py-3 px-4 font-mono font-semibold text-slate-100">
                        <div className="flex items-center gap-2">
                          <span>{m.version}</span>
                          {m.is_active && (
                            <span className="px-2 py-0.5 rounded-full text-[10px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                              ACTIVE
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-300">{m.file}</td>
                      <td className="py-3 px-4 font-mono text-slate-300">{fmtNum(m.metrics?.precision)}</td>
                      <td className="py-3 px-4 font-mono text-slate-300">{fmtNum(m.metrics?.recall)}</td>
                      <td className="py-3 px-4 font-mono text-slate-300">{fmtNum(m.metrics?.f1)}</td>
                      <td className="py-3 px-4 font-mono text-slate-300">{fmtNum(m.metrics?.fpr)}</td>
                      <td className="py-3 px-4 font-mono text-slate-400">{fmtSize(m.size_bytes)}</td>
                      <td className="py-3 px-4 font-mono text-slate-400 whitespace-nowrap">{fmtTime(m.trained_at)}</td>
                      <td className="py-3 px-4 text-right">
                        {m.is_active ? (
                          <span className="text-emerald-400 font-medium">Serving Live</span>
                        ) : m.activatable ? (
                          <button
                            onClick={() => handleActivate(m.version)}
                            disabled={busyAction}
                            className="px-3 py-1.5 rounded-lg text-xs font-medium bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white transition cursor-pointer"
                          >
                            Activate / Switch Model
                          </button>
                        ) : (
                          <span className="text-slate-500">Auxiliary ONNX</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {modelsData.trainer_runs.length > 0 && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
                  Trainer Run History (results/trainer_runs.csv)
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead className="border-b border-slate-800 text-slate-400">
                      <tr>
                        <th className="py-2 px-3">Timestamp</th>
                        <th className="py-2 px-3">Candidate</th>
                        <th className="py-2 px-3">Active</th>
                        <th className="py-2 px-3">Decision</th>
                        <th className="py-2 px-3">Cand FPR / Recall</th>
                        <th className="py-2 px-3">Reason</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60">
                      {modelsData.trainer_runs.map((r, i) => (
                        <tr key={i}>
                          <td className="py-2 px-3 font-mono text-slate-300">{fmtTime(r.timestamp)}</td>
                          <td className="py-2 px-3 font-mono text-slate-200">{r.candidate_version}</td>
                          <td className="py-2 px-3 font-mono text-slate-400">{r.active_version}</td>
                          <td className="py-2 px-3">
                            <span
                              className={`px-2 py-0.5 rounded font-semibold ${
                                r.decision === "PROMOTED"
                                  ? "bg-emerald-500/15 text-emerald-300"
                                  : "bg-rose-500/15 text-rose-300"
                              }`}
                            >
                              {r.decision}
                            </span>
                          </td>
                          <td className="py-2 px-3 font-mono text-slate-300">
                            {r.cand_fpr} / {r.cand_recall}
                          </td>
                          <td className="py-2 px-3 text-slate-400">{r.reason}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}

function LayerCard({ step, desc, stat, tone }) {
  const cls =
    tone === "rose"
      ? "border-rose-500/60 bg-rose-500/10 text-rose-100"
      : tone === "amber"
      ? "border-amber-500/60 bg-amber-500/10 text-amber-100"
      : tone === "sky"
      ? "border-sky-500/50 bg-sky-500/10 text-sky-100"
      : "border-emerald-500/50 bg-emerald-500/10 text-emerald-100";
  return (
    <div className={`rounded-xl border p-3.5 flex flex-col justify-between gap-2 min-h-[96px] ${cls}`}>
      <div>
        <div className="text-xs font-bold">{step}</div>
        <div className="text-[11px] opacity-80 mt-0.5">{desc}</div>
      </div>
      <div className="text-[11px] font-mono font-semibold">{stat}</div>
    </div>
  );
}

function KpiCard({ title, value, subtitle, icon }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 flex flex-col justify-between gap-2">
      <div className="flex items-center justify-between text-xs text-slate-400 font-medium">
        <span>{title}</span>
        {icon}
      </div>
      <div className="text-2xl font-bold tracking-tight text-slate-50 font-mono truncate">{value}</div>
      <div className="text-xs text-slate-400 truncate">{subtitle}</div>
    </div>
  );
}

function TabButton({ active, onClick, icon, label }) {
  return (
    <button
      onClick={onClick}
      className={`inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-medium border transition cursor-pointer ${
        active
          ? "bg-slate-800 text-slate-50 border-slate-700 shadow-sm"
          : "bg-transparent text-slate-400 border-transparent hover:text-slate-200 hover:bg-slate-900"
      }`}
    >
      {icon}
      <span>{label}</span>
    </button>
  );
}

function GateStatusBadge({ status }) {
  if (status === "passed_gate") {
    return (
      <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
        Passed Gate
      </span>
    );
  }
  if (status === "failed_gate") {
    return (
      <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-rose-500/15 text-rose-300 border border-rose-500/30">
        Failed Gate
      </span>
    );
  }
  if (status === "running") {
    return (
      <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-sky-500/15 text-sky-300 border border-sky-500/30">
        Running
      </span>
    );
  }
  if (status === "error") {
    return (
      <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-rose-500/15 text-rose-300 border border-rose-500/30">
        Error
      </span>
    );
  }
  return (
    <span className="px-2.5 py-1 rounded-full text-xs font-medium bg-slate-800 text-slate-400 border border-slate-700">
      Idle
    </span>
  );
}

function ModelCompareCard({ title, badge, badgeTone, model }) {
  const m = model?.metrics || model || {};
  const toneCls =
    badgeTone === "emerald"
      ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
      : badgeTone === "rose"
      ? "bg-rose-500/15 text-rose-300 border-rose-500/30"
      : badgeTone === "indigo"
      ? "bg-indigo-500/15 text-indigo-300 border-indigo-500/30"
      : "bg-slate-800 text-slate-400 border-slate-700";

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
          <p className="text-xs font-mono text-slate-400">{model?.version || "—"}</p>
        </div>
        <span className={`px-2.5 py-1 rounded-full text-xs font-semibold border ${toneCls}`}>{badge}</span>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 pt-2 border-t border-slate-800/80 text-xs">
        <MetricCell label="Precision" value={fmtNum(m.precision)} />
        <MetricCell label="Recall" value={fmtNum(m.recall)} />
        <MetricCell label="F1-Score" value={fmtNum(m.f1)} />
        <MetricCell label="FPR" value={fmtNum(m.fpr)} />
        <MetricCell label="Model Size" value={fmtSize(model?.size_bytes)} />
      </div>
    </div>
  );
}

function MetricCell({ label, value }) {
  return (
    <div className="rounded-lg bg-slate-950/70 border border-slate-800/80 p-2.5">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className="text-sm font-mono font-semibold text-slate-100 mt-0.5">{value}</div>
    </div>
  );
}
