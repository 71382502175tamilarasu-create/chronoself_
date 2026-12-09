const BASE = "/api";
const FALLBACK_API = "http://127.0.0.1:8000/api";

async function doFetch(base, path, options) {
  return fetch(`${base}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
}

async function req(path, options = {}) {
  let res;
  try {
    res = await doFetch(BASE, path, options);
  } catch {
    res = await doFetch(FALLBACK_API, path, options);
  }

  const ct = res.headers.get("content-type") || "";
  if (
    res.status === 404 &&
    !ct.includes("application/json") &&
    typeof window !== "undefined" &&
    window.location.port !== "8000"
  ) {
    res = await doFetch(FALLBACK_API, path, options);
  }

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(
      err.detail ||
        `Request failed (${res.status}). Ensure ChronoSelf server is running at http://127.0.0.1:8000/app/.`
    );
  }
  return res.json();
}

export const api = {
  health: () => req("/health"),
  createSession: (userId, consentAccepted) =>
    req("/auth/session", {
      method: "POST",
      body: JSON.stringify({ user_id: userId, consent_accepted: consentAccepted }),
    }),
  ingestFile: (userId, dataset, filePath) =>
    req("/datasets/ingest-file", {
      method: "POST",
      body: JSON.stringify({ user_id: userId, dataset, file_path: filePath }),
    }),
  ingestEvents: (events) =>
    req("/datasets/ingest-events", {
      method: "POST",
      body: JSON.stringify({ events }),
    }),
  logActivity: (userId, payload) =>
    req(`/datasets/log-activity/${userId}`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getEvents: (userId) => req(`/datasets/events/${userId}`),
  trainModel: (userId, epochs = 10) =>
    req(`/models/train/${userId}?epochs=${epochs}`, { method: "POST" }),
  benchmarkModel: (userId, epochs = 6) =>
    req(`/models/benchmark/${userId}?epochs=${epochs}`, { method: "POST" }),
  predictNext: (userId) => req(`/predict/${userId}`),
  getPredictability: (userId) => req(`/predictability/${userId}`),
  getDrift: (userId) => req(`/drift/${userId}`),
  runWhatIf: (userId, payload) =>
    req(`/what-if/${userId}`, { method: "POST", body: JSON.stringify(payload) }),
  getWheel: (userId) => req(`/wheel/${userId}`),
  forgetPeriod: (userId, startTime, endTime) =>
    req(`/forget/${userId}`, {
      method: "POST",
      body: JSON.stringify({ start_time: startTime, end_time: endTime }),
    }),
  expiryReforecast: (userId, observedActivity, observedTime) =>
    req(`/expiry-reforecast/${userId}`, {
      method: "POST",
      body: JSON.stringify({ observed_activity: observedActivity, observed_time: observedTime }),
    }),
  routineRecovery: (userId, disruptedActivity, actualStartHour) =>
    req(`/recovery/${userId}`, {
      method: "POST",
      body: JSON.stringify({ disrupted_activity: disruptedActivity, actual_start_hour: actualStartHour }),
    }),
  scanUnknown: (userId) => req(`/unknown-discovery/${userId}/scan`, { method: "POST" }),
  confirmUnknown: (userId, clusterId, userLabel) =>
    req(`/unknown-discovery/${userId}/confirm`, {
      method: "POST",
      body: JSON.stringify({ cluster_id: clusterId, user_label: userLabel }),
    }),
  getInfluence: (userId) => req(`/influence/${userId}`),
  simulateInfluenceDemo: (userId) =>
    req(`/influence/${userId}/simulate-demo?n_trials=20`, { method: "POST" }),
  getSummary: (userId) => req(`/summary/${userId}`),
  getLatestExperiments: () => req("/experiments/latest"),
  evaluateFewShot: (sourceUserId, targetUserId) =>
    req("/few-shot/evaluate", {
      method: "POST",
      body: JSON.stringify({ source_user_id: sourceUserId, target_user_id: targetUserId }),
    }),
  assistantStatus: (userId) =>
    req(`/assistant/status?user_id=${encodeURIComponent(userId || "aruba_r1")}`),
  askAssistant: (payload) =>
    req("/assistant/ask", { method: "POST", body: JSON.stringify(payload) }),
};
