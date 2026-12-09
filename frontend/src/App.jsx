import React, { useEffect, useState } from "react";
import {
  BarChart,
  Bar,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
} from "recharts";
import { api } from "./api/client";
import AiAssistantPanel, { AiIconSvg } from "./components/AiAssistantPanel";
import HabitWheelSvg from "./components/HabitWheelSvg";
import LoginPage from "./components/LoginPage";

const DASHBOARD_PAGES = [
  { id: 1, label: "Main Dashboard" },
  { id: 2, label: "Activity Prediction" },
  { id: 3, label: "Predictability Score" },
  { id: 4, label: "Routine Drift Radar" },
  { id: 5, label: "What-If Time Machine" },
  { id: 6, label: "Influence Meter" },
  { id: 7, label: "Why Timeline" },
  { id: 8, label: "Habit Fingerprint Wheel" },
  { id: 9, label: "Dataset & Activity Lab" },
  { id: 10, label: "Forget-This-Period" },
  { id: 11, label: "Model Comparison" },
  { id: 12, label: "AI Assistant", isAi: true },
];

const SESSION_KEY = "chronoself_session_v1";

function readSavedSession() {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function formatHour(hrFloat) {
  const h = Math.floor(hrFloat);
  const m = Math.round((hrFloat - h) * 60) % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
}

function StatusPill({ status }) {
  const map = {
    normal: "ok",
    high: "ok",
    on_time: "ok",
    one_day_exception: "warn",
    medium: "warn",
    delayed: "warn",
    sustained_drift: "danger",
    sensor_degraded: "danger",
    low: "danger",
    skipped: "danger",
  };
  return <span className={`pill ${map[status] || "info"}`}>{String(status || "—").replace(/_/g, " ")}</span>;
}

export default function App() {
  const savedSession = readSavedSession();
  const [page, setPage] = useState(1);
  const [userId, setUserId] = useState(savedSession?.userId || "aruba_r1");
  const [roleLabel, setRoleLabel] = useState(savedSession?.roleLabel || "Researcher / Student");
  const [sessionActive, setSessionActive] = useState(Boolean(savedSession?.userId));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [statusMsg, setStatusMsg] = useState("");
  const [notifOpen, setNotifOpen] = useState(false);
  const [guardrailOpen, setGuardrailOpen] = useState(false);
  const [aiDrawerOpen, setAiDrawerOpen] = useState(false);
  const [dismissedNotifs, setDismissedNotifs] = useState([]);

  // Live backend state
  const [eventsSummary, setEventsSummary] = useState(null);
  const [predictionData, setPredictionData] = useState(null);
  const [predictability, setPredictability] = useState(null);
  const [driftData, setDriftData] = useState(null);
  const [whatIfData, setWhatIfData] = useState(null);
  const [influenceData, setInfluenceData] = useState(null);
  const [wheelData, setWheelData] = useState(null);
  const [benchmarks, setBenchmarks] = useState(null);
  const [fewShotData, setFewShotData] = useState(null);
  const [dashboardSummary, setDashboardSummary] = useState(null);
  const [reforecastData, setReforecastData] = useState(null);
  const [recoveryData, setRecoveryData] = useState(null);
  const [unknownData, setUnknownData] = useState(null);

  // Interactive form states
  const [datasetType, setDatasetType] = useState("casas");
  const [filePath, setFilePath] = useState("data/raw/casas/aruba.txt");
  const [newActLabel, setNewActLabel] = useState("Study");
  const [newActDuration, setNewActDuration] = useState(45);
  const [newActLocation, setNewActLocation] = useState("Desk");
  const [newActUnknown, setNewActUnknown] = useState(false);

  const [shiftMinutes, setShiftMinutes] = useState(120);
  const [replacementAct, setReplacementAct] = useState("");
  const [forgetStart, setForgetStart] = useState("2010-11-10T00:00:00Z");
  const [forgetEnd, setForgetEnd] = useState("2010-11-12T23:59:59Z");
  const [obsAct, setObsAct] = useState("Travel");
  const [disruptedAct, setDisruptedAct] = useState("Sleeping");
  const [actualHour, setActualHour] = useState(8.5);
  const [unknownLabelInputs, setUnknownLabelInputs] = useState({});

  const [infDisplayed, setInfDisplayed] = useState(true);
  const [infObserved, setInfObserved] = useState("Relax");

  async function runAction(fn) {
    setLoading(true);
    setError("");
    try {
      await fn();
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setLoading(false);
    }
  }

  async function refreshAllCore(targetUser = userId) {
    const ev = await api.getEvents(targetUser);
    setEventsSummary(ev);
    if (ev.event_count >= 2) {
      const [pr, dr, sum, wh, inf] = await Promise.all([
        api.predictNext(targetUser),
        api.getDrift(targetUser),
        api.getSummary(targetUser),
        api.getWheel(targetUser),
        api.getInfluence(targetUser),
      ]);
      setPredictionData(pr);
      setDriftData(dr);
      setDashboardSummary(sum);
      setWheelData(wh);
      setInfluenceData(inf);
    }
  }

  async function loadSavedBenchmarks() {
    try {
      const saved = await api.getLatestExperiments();
      setBenchmarks({
        comparison: saved.model_comparison,
        ablation: saved.three_clock_ablation,
        source: saved.data_source,
      });
      setFewShotData(saved.few_shot_curve);
    } catch {
      // Saved benchmark file optional
    }
  }

  async function handleLogin(nextUserId, consentAccepted, nextRole) {
    await runAction(async () => {
      const res = await api.createSession(nextUserId, consentAccepted);
      sessionStorage.setItem(
        SESSION_KEY,
        JSON.stringify({ userId: res.user_id, roleLabel: nextRole })
      );
      setUserId(res.user_id);
      setRoleLabel(nextRole);
      setSessionActive(true);
      setPage(1);
      setStatusMsg(`Signed in as ${res.user_id} (${nextRole}). ${res.ethics_notice}`);
    });
  }

  function handleLogout() {
    sessionStorage.removeItem(SESSION_KEY);
    setSessionActive(false);
    setEventsSummary(null);
    setPredictionData(null);
    setPredictability(null);
    setDriftData(null);
    setWhatIfData(null);
    setInfluenceData(null);
    setWheelData(null);
    setDashboardSummary(null);
    setReforecastData(null);
    setRecoveryData(null);
    setUnknownData(null);
    setAiDrawerOpen(false);
    setNotifOpen(false);
    setGuardrailOpen(false);
    setStatusMsg("");
    setError("");
  }

  // Auto-load live data when an active session opens or switches tabs
  useEffect(() => {
    if (!sessionActive) return;
    runAction(async () => {
      await refreshAllCore(userId);
      await loadSavedBenchmarks();
    });
  }, [sessionActive]);

  useEffect(() => {
    if (!sessionActive) return;
    if (page === 3 && !predictability && eventsSummary?.event_count >= 8) {
      runAction(async () => setPredictability(await api.getPredictability(userId)));
    }
    if (page === 8 && !wheelData && eventsSummary?.event_count >= 2) {
      runAction(async () => setWheelData(await api.getWheel(userId)));
    }
    if (page === 4 && !driftData && eventsSummary?.event_count >= 2) {
      runAction(async () => setDriftData(await api.getDrift(userId)));
    }
    if (page === 6 && !influenceData) {
      runAction(async () => setInfluenceData(await api.getInfluence(userId)));
    }
  }, [page, sessionActive]);

  if (!sessionActive) {
    return (
      <LoginPage
        initialUserId={userId}
        onLogin={handleLogin}
        loading={loading}
        error={error}
      />
    );
  }

  const currentTitle = DASHBOARD_PAGES.find((p) => p.id === page)?.label || "Main Dashboard";

  const rawNotifications = [];
  if (driftData) {
    const latest = driftData.timeline?.[driftData.timeline.length - 1];
    rawNotifications.push({
      id: `drift_${driftData.overall_status}_${driftData.latest_drift_score}`,
      title: `Routine Drift Radar: ${String(driftData.overall_status).replace(/_/g, " ")}`,
      detail: latest
        ? `${latest.day} • Score ${driftData.latest_drift_score}/100 • ${latest.dominant_shift_note}`
        : `Drift score ${driftData.latest_drift_score}/100`,
      severity: driftData.overall_status,
      targetPage: 4,
    });
  }
  if (predictionData?.prediction) {
    const p = predictionData.prediction;
    rawNotifications.push({
      id: `pred_${p.prediction_id}`,
      title: p.abstain
        ? 'Prediction Abstained ("I am not sure")'
        : `Next Activity Forecast: ${p.predicted_activity}`,
      detail: `Predictability ${p.predictability_score}/100 (${p.predictability_band}) • Start +${p.predicted_start_offset_minutes}m`,
      severity: p.abstain ? "warn" : p.predictability_band,
      targetPage: 2,
    });
  }
  if (eventsSummary?.trust_summary) {
    const t = eventsSummary.trust_summary;
    rawNotifications.push({
      id: `trust_${t.mean_trust}`,
      title: t.mean_trust < 0.75 ? "Sensor Quality Warning" : "Sensor Trust Verified",
      detail: `Mean Trust ${t.mean_trust} • Low-trust ratio ${(t.low_trust_fraction * 100).toFixed(1)}%`,
      severity: t.mean_trust < 0.75 ? "warn" : "normal",
      targetPage: 9,
    });
  }
  if (reforecastData?.expired) {
    rawNotifications.push({
      id: `reforecast_${reforecastData.revision_id || "latest"}`,
      title: "Prediction Expired & Reforecasted",
      detail: `${reforecastData.reason} (${reforecastData.update_latency_ms} ms)`,
      severity: "warn",
      targetPage: 2,
    });
  }
  if (unknownData?.flagged_count > 0) {
    rawNotifications.push({
      id: `unk_${unknownData.flagged_count}`,
      title: `${unknownData.flagged_count} Unknown Activity Episodes Flagged`,
      detail: "Open Dataset & Activity Lab to confirm and label new clusters.",
      severity: "info",
      targetPage: 9,
    });
  }
  const activeNotifications = rawNotifications.filter((n) => !dismissedNotifs.includes(n.id));

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand-row">
          <span className="brand-ai-emblem" title="ChronoSelf AI">
            <AiIconSvg size={18} />
          </span>
          <div className="brand" style={{ marginBottom: 0 }}>ChronoSelf</div>
        </div>
        <div className="subtitle">Self-Aware Temporal Behaviour AI</div>
        {DASHBOARD_PAGES.map((item) => (
          <button
            key={item.id}
            className={`nav-btn ${page === item.id ? "active" : ""} ${item.isAi ? "nav-ai-btn" : ""}`}
            onClick={() => {
              setPage(item.id);
              if (item.isAi) setAiDrawerOpen(false);
            }}
          >
            <span className="row" style={{ gap: 8, justifyContent: "space-between", width: "100%" }}>
              <span className="row" style={{ gap: 7 }}>
                {item.isAi && <AiIconSvg size={16} />}
                <span>{item.label}</span>
              </span>
              {item.isAi && <span className="pill info" style={{ fontSize: "0.68rem", padding: "1px 6px" }}>AI</span>}
            </span>
          </button>
        ))}
      </aside>

      <main className="main">
        <div className="topbar">
          <div>
            <strong>{currentTitle}</strong>
            <div className="subtitle" style={{ marginBottom: 0 }}>
              Active User: <span className="pill info">{userId}</span>{" "}
              <span className="pill info">{roleLabel}</span>{" "}
              {eventsSummary && <span className="pill ok">{eventsSummary.event_count} events stored</span>}{" "}
              {predictionData?.prediction?.model_version && (
                <span className="pill info">Model: {predictionData.prediction.model_version}</span>
              )}
            </div>
          </div>
          <div className="row">
            {loading && <span className="pill warn">Running AI Engine...</span>}
            <div className="notif-wrap">
              <button
                type="button"
                className={`notif-btn ai-topbar-btn ${aiDrawerOpen ? "active" : ""}`}
                aria-label="Open ChronoSelf AI Assistant"
                title="Open ChronoSelf AI Doubt-Clearing Assistant"
                onClick={() => {
                  setAiDrawerOpen((prev) => !prev);
                  setNotifOpen(false);
                  setGuardrailOpen(false);
                }}
              >
                <AiIconSvg size={18} />
                <span className="notif-badge">AI</span>
              </button>
            </div>
            <div className="notif-wrap">
              <button
                type="button"
                className="notif-btn"
                aria-label="Toggle Ethics and Uncertainty Guardrail"
                title="Ethics & Uncertainty Guardrail"
                onClick={() => {
                  setGuardrailOpen((prev) => !prev);
                  setNotifOpen(false);
                  setAiDrawerOpen(false);
                }}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                  <path d="M9 12l2 2 4-4" />
                </svg>
              </button>

              {guardrailOpen && (
                <div className="notif-dropdown" role="dialog" aria-label="Ethics and Uncertainty Guardrail">
                  <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
                    <strong>Ethics & Uncertainty Guardrail</strong>
                    <button
                      type="button"
                      className="btn secondary sm"
                      onClick={() => setGuardrailOpen(false)}
                    >
                      Close
                    </button>
                  </div>
                  <div className="banner" style={{ marginBottom: 8 }}>
                    ChronoSelf uses consented/anonymised data only, never infers medical or sensitive traits, and reports probabilistic uncertainty rather than guaranteed outcomes.
                  </div>
                  <div className="subtitle" style={{ marginBottom: 0 }}>
                    Use <strong>Forget-This-Period</strong> anytime to permanently delete a date range and retrain cleanly.
                  </div>
                </div>
              )}
            </div>

            <div className="notif-wrap">
              <button
                type="button"
                className="notif-btn"
                aria-label="Toggle notifications"
                title="Notifications"
                onClick={() => {
                  setNotifOpen((prev) => !prev);
                  setGuardrailOpen(false);
                  setAiDrawerOpen(false);
                }}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9" />
                  <path d="M13.73 21a2 2 0 0 1-3.46 0" />
                </svg>
                {activeNotifications.length > 0 && (
                  <span className="notif-badge">{activeNotifications.length}</span>
                )}
              </button>

              {notifOpen && (
                <div className="notif-dropdown" role="dialog" aria-label="ChronoSelf Notifications">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <strong>Notifications ({activeNotifications.length})</strong>
                    <div className="row" style={{ gap: 6 }}>
                      {activeNotifications.length > 0 && (
                        <button
                          type="button"
                          className="btn secondary sm"
                          onClick={() => setDismissedNotifs(rawNotifications.map((n) => n.id))}
                        >
                          Clear all
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn secondary sm"
                        onClick={() => setNotifOpen(false)}
                      >
                        Close
                      </button>
                    </div>
                  </div>
                  {activeNotifications.length === 0 ? (
                    <p className="subtitle" style={{ marginTop: 10, marginBottom: 4 }}>
                      No unread notifications. Click Sync Live State to refresh alerts.
                    </p>
                  ) : (
                    activeNotifications.map((n) => (
                      <div
                        key={n.id}
                        className="notif-item"
                        onClick={() => {
                          setPage(n.targetPage);
                          setNotifOpen(false);
                        }}
                      >
                        <div className="row" style={{ justifyContent: "space-between", marginBottom: 4 }}>
                          <strong style={{ fontSize: "0.84rem" }}>{n.title}</strong>
                          <StatusPill status={n.severity} />
                        </div>
                        <div className="subtitle" style={{ marginBottom: 0 }}>{n.detail}</div>
                      </div>
                    ))
                  )}
                </div>
              )}
            </div>
            <button
              className="btn secondary sm"
              onClick={() => {
                setDismissedNotifs([]);
                runAction(() => refreshAllCore(userId));
              }}
              disabled={loading}
            >
              Sync Live State
            </button>
            <button
              className="btn danger sm"
              onClick={handleLogout}
              disabled={loading}
            >
              Sign Out
            </button>
          </div>
        </div>

        {error && <div className="error-box"><strong>Notice:</strong> {error}</div>}
        {statusMsg && <div className="ok-box">{statusMsg}</div>}

        {page === 1 && (
          <div>
            <div className="row" style={{ marginBottom: 16 }}>
              <button className="btn" onClick={() => runAction(() => refreshAllCore(userId))}>
                Refresh Predictions
              </button>
              <button
                className="btn secondary"
                onClick={() =>
                  runAction(async () => {
                    const ing = await api.ingestFile(userId, "casas", "data/raw/casas/aruba.txt");
                    const tr = await api.trainModel(userId, 6);
                    setStatusMsg(`Loaded CASAS Aruba (${ing.saved_count} events) and trained ${tr.model_version} (Acc=${tr.metrics.accuracy}).`);
                    await refreshAllCore(userId);
                  })
                }
              >
                Ingest & Retrain CASAS Aruba
              </button>
            </div>

            <div className="grid-3">
              <div className="card">
                <div className="metric-lbl">Predicted Next Activity</div>
                <div className="metric-val">{predictionData?.prediction?.predicted_activity || "No Data"}</div>
                <div style={{ marginTop: 8 }}>
                  {predictionData ? (
                    <StatusPill status={predictionData.prediction.abstain ? "low" : predictionData.prediction.predictability_band} />
                  ) : null}
                </div>
              </div>
              <div className="card">
                <div className="metric-lbl">Expected Start & Duration</div>
                <div className="metric-val">
                  {predictionData
                    ? `+${predictionData.prediction.predicted_start_offset_minutes} min / ${predictionData.prediction.predicted_duration_minutes} min`
                    : "—"}
                </div>
                <div className="subtitle">From latest completed episode</div>
              </div>
              <div className="card">
                <div className="metric-lbl">Predictability & Sensor Trust</div>
                <div className="metric-val">
                  {predictionData ? `${predictionData.prediction.predictability_score}/100` : "—"}
                </div>
                <div className="subtitle">
                  Trust Score: {predictionData?.sensor_trust_score ?? eventsSummary?.trust_summary?.mean_trust ?? "—"}
                </div>
              </div>
              <div className="card">
                <div className="metric-lbl">Routine Drift Radar</div>
                <div className="metric-val" style={{ fontSize: "1.2rem" }}>
                  <StatusPill status={driftData?.overall_status || "normal"} />
                </div>
                <div className="subtitle" style={{ marginTop: 8 }}>
                  Latest Drift Score: {driftData?.latest_drift_score ?? "0"} / 100
                </div>
              </div>
            </div>

            {dashboardSummary && (
              <>
                <div className="grid-2">
                  <div className="card">
                    <h3>Current Learned Routine Anchors</h3>
                    <table>
                      <thead>
                        <tr><th>Activity</th><th>Usual Hour</th><th>Median Dur</th><th>Count</th></tr>
                      </thead>
                      <tbody>
                        {(dashboardSummary.learned_routine || []).map((a) => (
                          <tr key={a.activity_label}>
                            <td><strong>{a.activity_label}</strong></td>
                            <td>{formatHour(a.usual_start_hour)}</td>
                            <td>{Math.round(a.usual_duration_min)} min</td>
                            <td>{a.count}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="card">
                    <h3>Daily Activity Timeline ({dashboardSummary.latest_date})</h3>
                    <table>
                      <thead>
                        <tr><th>Time (UTC)</th><th>Activity</th><th>Duration</th><th>Zone</th></tr>
                      </thead>
                      <tbody>
                        {(dashboardSummary.daily_timeline || []).slice(-12).map((ev) => (
                          <tr key={ev.event_id}>
                            <td>{ev.start_time.slice(11, 16)}</td>
                            <td><strong>{ev.activity_label}</strong></td>
                            <td>{ev.duration_minutes} m</td>
                            <td>{ev.coarse_location || "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="card">
                  <h3>Weekly Behaviour Summary (Total Hours Logged by Day of Week)</h3>
                  <div style={{ height: 240 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={dashboardSummary.weekly_summary}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                        <XAxis dataKey="day" stroke="#475569" />
                        <YAxis stroke="#475569" />
                        <Tooltip />
                        <Bar dataKey="total_hours" name="Total Hours" fill="#0ea5e9" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </>
            )}
          </div>
        )}

        {page === 2 && (
          <div>
            <div className="card">
              <h2>Next Activity Forecast & Confidence</h2>
              <div className="row" style={{ marginBottom: 14 }}>
                <button className="btn" onClick={() => runAction(async () => setPredictionData(await api.predictNext(userId)))}>
                  Predict Next Activity Now
                </button>
              </div>
              {predictionData && (
                <div className="grid-3">
                  <div className="subcard">
                    <div className="metric-lbl">Forecast</div>
                    <div className="metric-val">{predictionData.prediction.predicted_activity}</div>
                    <div style={{ marginTop: 6 }}>Abstain: <strong>{String(predictionData.prediction.abstain)}</strong></div>
                  </div>
                  <div className="subcard">
                    <div className="metric-lbl">Confidence (Raw / Trust-Adjusted)</div>
                    <div className="metric-val">
                      {Math.round(predictionData.prediction.raw_confidence * 100)}% / {Math.round(predictionData.prediction.trust_adjusted_confidence * 100)}%
                    </div>
                    <div className="progress-track">
                      <div className="progress-fill" style={{ width: `${Math.round(predictionData.prediction.trust_adjusted_confidence * 100)}%` }} />
                    </div>
                  </div>
                  <div className="subcard">
                    <div className="metric-lbl">Start Offset & Duration</div>
                    <div className="metric-val">
                      +{predictionData.prediction.predicted_start_offset_minutes}m / {predictionData.prediction.predicted_duration_minutes}m
                    </div>
                    <div className="subtitle">{predictionData.prediction.disclaimer}</div>
                  </div>
                </div>
              )}
            </div>

            <div className="grid-2">
              <div className="card">
                <h3>Feature 8: Prediction Expiry & Reforecast</h3>
                <p className="subtitle">Trigger an unexpected observation to test event-triggered schedule recalculation.</p>
                <div className="row" style={{ marginBottom: 14 }}>
                  <input value={obsAct} onChange={(e) => setObsAct(e.target.value)} placeholder="Observed actual activity" />
                  <button
                    className="btn secondary"
                    onClick={() =>
                      runAction(async () => {
                        const res = await api.expiryReforecast(userId, obsAct, new Date().toISOString());
                        setReforecastData(res);
                      })
                    }
                  >
                    Trigger Observation & Reforecast
                  </button>
                </div>
                {reforecastData && (
                  <div>
                    <div className="row" style={{ marginBottom: 10 }}>
                      <StatusPill status={reforecastData.expired ? "warn" : "ok"} />
                      <span>{reforecastData.reason}</span>
                      <span className="pill info">{reforecastData.update_latency_ms} ms</span>
                    </div>
                    <table>
                      <thead><tr><th>Step</th><th>Original Forecast</th><th>Updated Schedule</th></tr></thead>
                      <tbody>
                        {(reforecastData.updated_schedule || []).map((u, idx) => {
                          const orig = reforecastData.original_schedule?.[idx];
                          return (
                            <tr key={idx}>
                              <td>#{idx + 1}</td>
                              <td>{orig ? `${orig.activity_label} (${orig.expected_duration_minutes}m)` : "—"}</td>
                              <td><strong>{u.activity_label}</strong> ({u.expected_duration_minutes}m, {u.predictability_score}/100)</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="card">
                <h3>Feature 9: Routine Recovery Intelligence</h3>
                <p className="subtitle">Estimate downstream schedule shift after a late start (non-medical schedule model).</p>
                <div className="row" style={{ marginBottom: 14 }}>
                  <input value={disruptedAct} onChange={(e) => setDisruptedAct(e.target.value)} placeholder="Disrupted activity" />
                  <input type="number" step="0.5" value={actualHour} onChange={(e) => setActualHour(Number(e.target.value))} style={{ width: 90 }} />
                  <button
                    className="btn secondary"
                    onClick={() =>
                      runAction(async () => setRecoveryData(await api.routineRecovery(userId, disruptedAct, actualHour)))
                    }
                  >
                    Estimate Recovery
                  </button>
                </div>
                {recoveryData && (
                  <div>
                    <div className="row" style={{ marginBottom: 10 }}>
                      <span className="pill info">Recovery Index: {recoveryData.routine_recovery_index}/100</span>
                      <span className="pill warn">Delay: {recoveryData.disruption_delay_minutes} min</span>
                      <span className="pill ok">Est. Recovery: {recoveryData.estimated_recovery_hours} h</span>
                    </div>
                    <table>
                      <thead><tr><th>Activity</th><th>Usual</th><th>Estimated</th><th>Shift</th><th>Impact</th></tr></thead>
                      <tbody>
                        {(recoveryData.affected_activities || []).map((a, idx) => (
                          <tr key={idx}>
                            <td>{a.activity_label}</td>
                            <td>{formatHour(a.usual_start_hour)}</td>
                            <td>{formatHour(a.estimated_start_hour)}</td>
                            <td>+{a.shift_minutes}m</td>
                            <td><StatusPill status={a.impact_status} /></td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {page === 3 && (
          <div>
            <div className="card">
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
                <h2 style={{ margin: 0 }}>Feature 1: 24-Hour Predictability Profile</h2>
                <button className="btn" onClick={() => runAction(async () => setPredictability(await api.getPredictability(userId)))}>
                  Recompute Profile
                </button>
              </div>
              {predictability && (
                <div className="grid-2">
                  <div className="subcard">
                    <h4>Predictability Score by Hour of Day (0–100)</h4>
                    <div style={{ height: 270 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={predictability.hourly_profile}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                          <XAxis dataKey="hour" stroke="#475569" />
                          <YAxis stroke="#475569" domain={[0, 100]} />
                          <Tooltip />
                          <Bar dataKey="mean_predictability_score" name="Predictability" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                  <div className="subcard">
                    <h4>Selective Risk-Coverage ("I am not sure" Abstention Curve)</h4>
                    <div style={{ height: 270 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={predictability.risk_coverage}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                          <XAxis dataKey="threshold" stroke="#475569" />
                          <YAxis stroke="#475569" domain={[0, 1]} />
                          <Tooltip />
                          <Legend />
                          <Line type="monotone" dataKey="selective_accuracy" name="Selective Accuracy" stroke="#16a34a" strokeWidth={2} />
                          <Line type="monotone" dataKey="coverage" name="Coverage" stroke="#0284c7" strokeWidth={2} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {page === 4 && (
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <h2 style={{ margin: 0 }}>Feature 2: Routine Drift Radar</h2>
              <button className="btn" onClick={() => runAction(async () => setDriftData(await api.getDrift(userId)))}>
                Refresh Drift Scan
              </button>
            </div>
            {driftData && (
              <>
                <div className="grid-3">
                  <div className="subcard">
                    <div className="metric-lbl">Overall Drift Status</div>
                    <div style={{ marginTop: 8 }}><StatusPill status={driftData.overall_status} /></div>
                  </div>
                  <div className="subcard">
                    <div className="metric-lbl">Latest Drift Intensity</div>
                    <div className="metric-val">{driftData.latest_drift_score} / 100</div>
                  </div>
                  <div className="subcard">
                    <div className="metric-lbl">Rolling Baseline Window</div>
                    <div className="metric-val">{driftData.baseline_days_count} days</div>
                  </div>
                </div>
                <div style={{ height: 260, marginBottom: 18 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={driftData.timeline}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                      <XAxis dataKey="day" stroke="#475569" />
                      <YAxis stroke="#475569" domain={[0, 100]} />
                      <Tooltip />
                      <Line type="monotone" dataKey="drift_score_0_100" name="Drift Score" stroke="#f59e0b" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <h4>Recent Daily Drift Evaluations</h4>
                <table>
                  <thead><tr><th>Day</th><th>JSD</th><th>Drift Score</th><th>Trust</th><th>Status</th><th>Primary Shift</th></tr></thead>
                  <tbody>
                    {(driftData.timeline || []).slice(-10).reverse().map((pt) => (
                      <tr key={pt.day}>
                        <td>{pt.day}</td>
                        <td>{pt.jsd_score}</td>
                        <td>{pt.drift_score_0_100}</td>
                        <td>{pt.mean_sensor_trust}</td>
                        <td><StatusPill status={pt.status} /></td>
                        <td>{pt.dominant_shift_note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </div>
        )}

        {page === 5 && (
          <div className="card">
            <h2>Feature 3: What-If Time Machine</h2>
            <div className="banner">
              <strong>Simulation Notice:</strong> What-If rollouts reflect learned temporal associations, NOT proven causal effects.
            </div>
            <div className="row" style={{ marginBottom: 14 }}>
              <button className="btn secondary sm" onClick={() => setShiftMinutes(120)}>Preset: +2h Late (+120m)</button>
              <button className="btn secondary sm" onClick={() => setShiftMinutes(-60)}>Preset: 1h Early (-60m)</button>
              <input type="number" value={shiftMinutes} onChange={(e) => setShiftMinutes(Number(e.target.value))} style={{ width: 110 }} />
              <input value={replacementAct} onChange={(e) => setReplacementAct(e.target.value)} placeholder="Optional replacement activity" />
              <button
                className="btn"
                onClick={() =>
                  runAction(async () => {
                    const res = await api.runWhatIf(userId, {
                      shift_minutes: shiftMinutes,
                      replacement_activity: replacementAct.trim() || null,
                    });
                    setWhatIfData(res);
                  })
                }
              >
                Simulate Counterfactual
              </button>
            </div>
            {whatIfData && (
              <div>
                <p><strong>Scenario:</strong> {whatIfData.perturbation_description}</p>
                <div className="grid-2">
                  <div className="subcard">
                    <div className="metric-lbl">Normal Baseline Prediction</div>
                    <div className="metric-val">{whatIfData.baseline_activity}</div>
                    <div>Start Offset: +{whatIfData.baseline_start_offset_minutes} min</div>
                    <div>Duration: {whatIfData.baseline_duration_minutes} min</div>
                    <div>Confidence: {Math.round(whatIfData.baseline_confidence * 100)}%</div>
                  </div>
                  <div className="subcard" style={{ borderColor: whatIfData.activity_changed ? "#f59e0b" : "#22d3ee" }}>
                    <div className="metric-lbl">Simulated Counterfactual Output</div>
                    <div className="metric-val">{whatIfData.simulated_activity}</div>
                    <div>Start Offset: +{whatIfData.simulated_start_offset_minutes} min ({whatIfData.start_shift_minutes >= 0 ? "+" : ""}{whatIfData.start_shift_minutes}m)</div>
                    <div>Duration: {whatIfData.simulated_duration_minutes} min ({whatIfData.duration_shift_minutes >= 0 ? "+" : ""}{whatIfData.duration_shift_minutes}m)</div>
                    <div>Confidence: {Math.round(whatIfData.simulated_confidence * 100)}%</div>
                  </div>
                </div>
                <p className="subtitle">{whatIfData.disclaimer}</p>
              </div>
            )}
          </div>
        )}

        {page === 6 && (
          <div className="card">
            <h2>Feature 4: Prediction Influence Meter</h2>
            <div className="banner">
              Public datasets cannot observe how displaying a forecast alters behaviour; use the interactive trial logger below or run the simulated batch demo. Live multi-day user trials are future work.
            </div>
            <div className="row" style={{ marginBottom: 16 }}>
              <label className="row" style={{ gap: 6 }}>
                <input type="checkbox" checked={infDisplayed} onChange={(e) => setInfDisplayed(e.target.checked)} />
                Prediction Was Shown to User
              </label>
              <input value={infObserved} onChange={(e) => setInfObserved(e.target.value)} placeholder="User actual next activity" />
              <button
                className="btn"
                onClick={() =>
                  runAction(async () => {
                    const pred = predictionData?.prediction;
                    const res = await fetch(`/api/influence/${userId}`, {
                      method: "POST",
                      headers: { "Content-Type": "application/json" },
                      body: JSON.stringify({
                        prediction_id: pred?.prediction_id || "manual_trial",
                        was_displayed: infDisplayed,
                        predicted_activity: pred?.predicted_activity || "Relax",
                        observed_activity: infObserved,
                        reaction_delay_minutes: infDisplayed ? 2.5 : null,
                        consented: true,
                      }),
                    });
                    if (!res.ok) throw new Error("Failed to log influence observation");
                    setInfluenceData(await res.json());
                  })
                }
              >
                Log Live Trial Observation
              </button>
              <button className="btn secondary" onClick={() => runAction(async () => setInfluenceData(await api.simulateInfluenceDemo(userId)))}>
                Run Simulated 20-Trial Demo
              </button>
            </div>
            {influenceData && (
              <div className="grid-3">
                <div className="subcard">
                  <div className="metric-lbl">Shown Predictions Follow-Through</div>
                  <div className="metric-val">
                    {influenceData.displayed_match_rate !== null && influenceData.displayed_match_rate !== undefined
                      ? `${Math.round(influenceData.displayed_match_rate * 100)}%`
                      : "—"}
                  </div>
                  <div className="subtitle">Trials: {influenceData.displayed_count ?? 0}</div>
                </div>
                <div className="subcard">
                  <div className="metric-lbl">Hidden Predictions Follow-Through</div>
                  <div className="metric-val">
                    {influenceData.undisplayed_match_rate !== null && influenceData.undisplayed_match_rate !== undefined
                      ? `${Math.round(influenceData.undisplayed_match_rate * 100)}%`
                      : "—"}
                  </div>
                  <div className="subtitle">Trials: {influenceData.undisplayed_count ?? 0}</div>
                </div>
                <div className="subcard">
                  <div className="metric-lbl">Observed Match-Rate Delta</div>
                  <div className="metric-val">
                    {influenceData.observed_match_rate_delta !== null && influenceData.observed_match_rate_delta !== undefined
                      ? `${influenceData.observed_match_rate_delta >= 0 ? "+" : ""}${Math.round(influenceData.observed_match_rate_delta * 100)}%`
                      : "—"}
                  </div>
                  <div className="subtitle">{influenceData.is_simulated_demo ? "Simulated Demo Mode" : "Consented Logs"}</div>
                </div>
              </div>
            )}
          </div>
        )}

        {page === 7 && (
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <h2 style={{ margin: 0 }}>Feature 6: Why Timeline (Clock & Event Attribution)</h2>
              <button className="btn" onClick={() => runAction(async () => setPredictionData(await api.predictNext(userId)))}>
                Refresh Explanation
              </button>
            </div>
            {predictionData?.why_timeline && (
              <>
                <p className="subtitle">{predictionData.why_timeline.explanation_note}</p>
                <div className="grid-3">
                  {[
                    ["Hourly Clock Attention", predictionData.why_timeline.clock_importance.hourly_clock],
                    ["Daily Clock Attention", predictionData.why_timeline.clock_importance.daily_clock],
                    ["Weekly Clock Attention", predictionData.why_timeline.clock_importance.weekly_clock],
                  ].map(([lbl, w]) => (
                    <div className="subcard" key={lbl}>
                      <div className="metric-lbl">{lbl}</div>
                      <div className="metric-val">{Math.round(w * 100)}%</div>
                      <div className="progress-track">
                        <div className="progress-fill" style={{ width: `${Math.round(w * 100)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
                <table>
                  <thead><tr><th>Clock Branch</th><th>Relative Time</th><th>Activity</th><th>Attribution Weight</th></tr></thead>
                  <tbody>
                    {predictionData.why_timeline.top_contributors.map((c, i) => (
                      <tr key={i}>
                        <td><span className="pill info">{c.clock_branch}</span></td>
                        <td>{c.relative_time_label}</td>
                        <td><strong>{c.activity_label}</strong></td>
                        <td>{c.contribution_score}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </div>
        )}

        {page === 8 && (
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
              <h2 style={{ margin: 0 }}>Feature 7: 24-Hour Habit Fingerprint Wheel</h2>
              <button className="btn" onClick={() => runAction(async () => setWheelData(await api.getWheel(userId)))}>
                Refresh Wheel
              </button>
            </div>
            {wheelData && <HabitWheelSvg slices={wheelData.slices} />}
          </div>
        )}

        {page === 9 && (
          <div>
            <div className="card">
              <h2>Log & Label New Activity Episode</h2>
              <p className="subtitle">Add a labeled activity (or mark UNKNOWN to test Feature 12 Unknown Discovery).</p>
              <div className="row">
                <input value={newActLabel} onChange={(e) => setNewActLabel(e.target.value)} placeholder="Activity Label" />
                <input type="number" value={newActDuration} onChange={(e) => setNewActDuration(Number(e.target.value))} style={{ width: 90 }} placeholder="Minutes" />
                <input value={newActLocation} onChange={(e) => setNewActLocation(e.target.value)} placeholder="Zone / Room" />
                <label className="row" style={{ gap: 6 }}>
                  <input type="checkbox" checked={newActUnknown} onChange={(e) => setNewActUnknown(e.target.checked)} />
                  Flag as UNKNOWN
                </label>
                <button
                  className="btn"
                  onClick={() =>
                    runAction(async () => {
                      const labelToSave = newActUnknown ? "UNKNOWN" : newActLabel;
                      await api.logActivity(userId, {
                        activity_label: labelToSave,
                        start_time: new Date().toISOString(),
                        duration_minutes: newActDuration,
                        coarse_location: newActLocation,
                        is_unknown_activity: newActUnknown,
                      });
                      setStatusMsg(`Logged '${labelToSave}' (${newActDuration} min) into SQLite.`);
                      await refreshAllCore(userId);
                    })
                  }
                >
                  Save Labeled Activity
                </button>
              </div>
            </div>

            <div className="card">
              <h3>Dataset File Ingestion, Sensor Trust & Unknown Discovery</h3>
              <div className="row" style={{ marginBottom: 14 }}>
                <select value={datasetType} onChange={(e) => setDatasetType(e.target.value)}>
                  <option value="casas">CASAS Smart Home</option>
                  <option value="extrasensory">ExtraSensory CSV</option>
                  <option value="studentlife">StudentLife Sensing Dir</option>
                </select>
                <input value={filePath} onChange={(e) => setFilePath(e.target.value)} style={{ minWidth: 260 }} />
                <button
                  className="btn secondary"
                  onClick={() =>
                    runAction(async () => {
                      const res = await api.ingestFile(userId, datasetType, filePath);
                      setStatusMsg(`Ingested ${res.saved_count} events (skipped ${res.skipped_forgotten_count} forgotten).`);
                      await refreshAllCore(userId);
                    })
                  }
                >
                  Ingest Dataset File
                </button>
                <button className="btn" onClick={() => runAction(async () => setUnknownData(await api.scanUnknown(userId)))}>
                  Scan Unknown Activities (F12)
                </button>
              </div>

              {unknownData && (
                <div className="subcard" style={{ marginBottom: 16 }}>
                  <h4>Unknown Activity Discovery (Flagged: {unknownData.flagged_count})</h4>
                  {unknownData.clusters?.length ? (
                    unknownData.clusters.map((c) => (
                      <div key={c.cluster_id} className="row" style={{ marginBottom: 8 }}>
                        <span>{c.suggested_prompt}</span>
                        <input
                          placeholder="Assign human label"
                          value={unknownLabelInputs[c.cluster_id] || ""}
                          onChange={(e) => setUnknownLabelInputs({ ...unknownLabelInputs, [c.cluster_id]: e.target.value })}
                        />
                        <button
                          className="btn sm"
                          onClick={() =>
                            runAction(async () => {
                              const res = await api.confirmUnknown(
                                userId,
                                c.cluster_id,
                                unknownLabelInputs[c.cluster_id] || "Custom_Hobby"
                              );
                              setStatusMsg(`Confirmed '${res.assigned_label}' — expanded model vocabulary to ${res.vocab_size} classes.`);
                            })
                          }
                        >
                          Confirm & Expand Model
                        </button>
                      </div>
                    ))
                  ) : (
                    <p className="subtitle">No recurring unknown clusters detected in recent observations.</p>
                  )}
                </div>
              )}

              {eventsSummary && (
                <>
                  <p>
                    Stored Events: <strong>{eventsSummary.event_count}</strong> | Mean Sensor Trust:{" "}
                    <strong>{eventsSummary.trust_summary?.mean_trust}</strong>
                  </p>
                  <table>
                    <thead><tr><th>Start Time</th><th>Activity</th><th>Duration</th><th>Zone</th><th>Trust</th></tr></thead>
                    <tbody>
                      {(eventsSummary.events || []).slice(-10).reverse().map((e) => (
                        <tr key={e.event_id}>
                          <td>{e.start_time.slice(0, 19).replace("T", " ")}</td>
                          <td><strong>{e.activity_label}</strong></td>
                          <td>{e.duration_minutes} m</td>
                          <td>{e.coarse_location || "—"}</td>
                          <td>{e.overall_trust_score}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}
            </div>
          </div>
        )}

        {page === 10 && (
          <div className="card">
            <h2>Feature 5: Forget-This-Period (Privacy Unlearning)</h2>
            <p>
              Atomically deletes all stored events and predictions inside the selected date range, writes a permanent guard preventing silent reintroduction, and retrains a clean model from scratch.
            </p>
            <div className="row">
              <input value={forgetStart} onChange={(e) => setForgetStart(e.target.value)} />
              <input value={forgetEnd} onChange={(e) => setForgetEnd(e.target.value)} />
              <button
                className="btn danger"
                onClick={() =>
                  runAction(async () => {
                    const res = await api.forgetPeriod(userId, forgetStart, forgetEnd);
                    setStatusMsg(
                      `Purged ${res.deleted_event_count} events (${res.remaining_events_count} remaining); retrained clean model ${res.retrained_model_version}.`
                    );
                    await refreshAllCore(userId);
                  })
                }
              >
                Delete Date Range & Retrain Clean Model
              </button>
            </div>
          </div>
        )}

        {page === 11 && (
          <div>
            <div className="card">
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 12 }}>
                <div>
                  <h2 style={{ margin: 0 }}>Model Performance, Ablations & Few-Shot Transfer</h2>
                  {benchmarks?.source && <div className="subtitle">Dataset Source: {benchmarks.source}</div>}
                </div>
                <div className="row">
                  <button
                    className="btn secondary"
                    onClick={() =>
                      runAction(async () => {
                        const saved = await api.getLatestExperiments();
                        setBenchmarks({
                          comparison: saved.model_comparison,
                          ablation: saved.three_clock_ablation,
                          source: saved.data_source,
                        });
                        setFewShotData(saved.few_shot_curve);
                      })
                    }
                  >
                    Load Saved CASAS Aruba Results
                  </button>
                  <button className="btn" onClick={() => runAction(async () => setBenchmarks(await api.benchmarkModel(userId, 5)))}>
                    Run Live Benchmark
                  </button>
                </div>
              </div>

              {benchmarks && (
                <>
                  <div style={{ height: 260, marginBottom: 18 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={benchmarks.comparison}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                        <XAxis dataKey="model_name" stroke="#475569" />
                        <YAxis stroke="#475569" domain={[0, 1]} />
                        <Tooltip />
                        <Legend />
                        <Bar dataKey="accuracy" name="Accuracy" fill="#0284c7" />
                        <Bar dataKey="macro_f1" name="Macro F1" fill="#38bdf8" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <h3>Model & Baseline Comparison Table</h3>
                  <table>
                    <thead><tr><th>Model</th><th>Accuracy</th><th>Macro F1</th><th>Start MAE (m)</th><th>Duration MAE (m)</th><th>ECE</th></tr></thead>
                    <tbody>
                      {benchmarks.comparison.map((r) => (
                        <tr key={r.model_name}>
                          <td><strong>{r.model_name}</strong></td>
                          <td>{r.accuracy}</td>
                          <td>{r.macro_f1}</td>
                          <td>{r.start_mae_minutes}</td>
                          <td>{r.duration_mae_minutes}</td>
                          <td>{r.ece}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>

                  <h3 style={{ marginTop: 22 }}>Three-Clock Ablation Study</h3>
                  <table>
                    <thead><tr><th>Branch Subset</th><th>Accuracy</th><th>Macro F1</th><th>Start MAE (m)</th><th>Duration MAE (m)</th><th>ECE</th></tr></thead>
                    <tbody>
                      {benchmarks.ablation.map((r) => (
                        <tr key={r.model_name}>
                          <td><strong>{r.model_name}</strong></td>
                          <td>{r.accuracy}</td>
                          <td>{r.macro_f1}</td>
                          <td>{r.start_mae_minutes}</td>
                          <td>{r.duration_mae_minutes}</td>
                          <td>{r.ece}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </>
              )}

              {fewShotData && (
                <div style={{ marginTop: 24 }}>
                  <h3>Feature 11: Cross-Home Few-Shot Personalization (Milan → Aruba)</h3>
                  <div style={{ height: 230 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={fewShotData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#cbd5e1" />
                        <XAxis dataKey="adaptation_days" stroke="#475569" />
                        <YAxis stroke="#475569" domain={[0, 1]} />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="general_accuracy" name="Zero-Shot General" stroke="#64748b" strokeDasharray="4 4" />
                        <Line type="monotone" dataKey="personalized_accuracy" name="Few-Shot Personalized" stroke="#16a34a" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {page === 12 && (
          <div className="card" style={{ height: "calc(100vh - 150px)", minHeight: 540, display: "flex", flexDirection: "column" }}>
            <AiAssistantPanel userId={userId} contextMode="dashboard" />
          </div>
        )}
      </main>

      {aiDrawerOpen && page !== 12 && (
        <div className="ai-drawer" role="dialog" aria-label="ChronoSelf AI Collaborator">
          <AiAssistantPanel
            userId={userId}
            contextMode="dashboard"
            onClose={() => setAiDrawerOpen(false)}
          />
        </div>
      )}

      {!aiDrawerOpen && page !== 12 && (
        <button
          type="button"
          className="ai-fab-btn"
          aria-label="Open ChronoSelf AI Assistant"
          title="Ask ChronoSelf AI Collaborator"
          onClick={() => {
            setAiDrawerOpen(true);
            setNotifOpen(false);
            setGuardrailOpen(false);
          }}
        >
          <AiIconSvg size={22} />
          <span>Ask AI</span>
        </button>
      )}
    </div>
  );
}
