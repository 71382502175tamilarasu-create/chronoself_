const BASE = "/api";
const API_OVERRIDE_KEY = "chronoself_api_base";

function normalizeApiBase(raw) {
  const cleaned = String(raw || "").trim().replace(/\/+$/, "");
  if (!cleaned) return "";
  return cleaned.endsWith("/api") ? cleaned : `${cleaned}/api`;
}

export function getConfiguredApiBase() {
  if (typeof window !== "undefined") {
    try {
      const param = new URLSearchParams(window.location.search).get("api");
      if (param) {
        const norm = normalizeApiBase(param);
        localStorage.setItem(API_OVERRIDE_KEY, norm);
        return norm;
      }
      const saved = localStorage.getItem(API_OVERRIDE_KEY);
      if (saved) return normalizeApiBase(saved);
    } catch {
      // ignore storage errors
    }
  }
  const baked =
    typeof process !== "undefined" && process.env && process.env.CHRONOSELF_API_BASE
      ? normalizeApiBase(process.env.CHRONOSELF_API_BASE)
      : "";
  return baked;
}

export function setConfiguredApiBase(url) {
  if (typeof window === "undefined") return "";
  const norm = normalizeApiBase(url);
  try {
    if (norm) localStorage.setItem(API_OVERRIDE_KEY, norm);
    else localStorage.removeItem(API_OVERRIDE_KEY);
  } catch {
    // ignore storage errors
  }
  return norm;
}

export function isRemoteStaticHost() {
  if (typeof window === "undefined") return false;
  const h = window.location.hostname || "";
  return h !== "127.0.0.1" && h !== "localhost" && window.location.port !== "8000" && window.location.port !== "5173";
}

function getFallbackApi() {
  const override = getConfiguredApiBase();
  if (override) return override;
  if (typeof window === "undefined") return "http://127.0.0.1:8000/api";
  const proto = window.location.protocol === "https:" ? "https:" : "http:";
  const host =
    window.location.protocol === "file:" || !window.location.hostname
      ? "127.0.0.1"
      : window.location.hostname;
  return `${proto}//${host}:8000/api`;
}

async function doFetch(base, path, options) {
  return fetch(`${base}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
}

async function req(path, options = {}) {
  const overrideBase = getConfiguredApiBase();
  const isFileOrigin = typeof window !== "undefined" && window.location.protocol === "file:";
  const isLocalBackendPort =
    typeof window !== "undefined" &&
    (window.location.port === "8000" || window.location.port === "5173");
  const primaryBase = overrideBase || (isFileOrigin ? getFallbackApi() : BASE);
  const fallbackBase = getFallbackApi();

  let res;
  try {
    res = await doFetch(primaryBase, path, options);
  } catch (primaryErr) {
    if (!overrideBase && !isFileOrigin && !isLocalBackendPort && !isRemoteStaticHost()) {
      try {
        res = await doFetch(fallbackBase, path, options);
      } catch {
        throw new Error(
          `Cannot reach ChronoSelf backend at ${fallbackBase}. Start the server with run_project.ps1 or configure Backend API URL.`
        );
      }
    } else if (isRemoteStaticHost() && !overrideBase) {
      throw new Error(
        "No PyTorch backend server connected. Set your FastAPI Backend URL below (e.g. Render, Railway, or Cloudflare Tunnel) or run locally via run_project.ps1."
      );
    } else {
      throw new Error(
        `Cannot reach ChronoSelf backend at ${primaryBase} (${primaryErr?.message || "network error"}).`
      );
    }
  }

  const ct = res.headers.get("content-type") || "";
  if ((res.status === 404 || (res.ok && !ct.includes("application/json"))) && !isLocalBackendPort && !overrideBase) {
    if (isRemoteStaticHost()) {
      throw new Error(
        "ChronoSelf PyTorch/FastAPI backend is not hosted on Vercel serverless functions. Enter your hosted FastAPI Backend URL under Backend Connection below."
      );
    }
    try {
      res = await doFetch(fallbackBase, path, options);
    } catch {
      throw new Error(
        `Static page found without ChronoSelf API (/api unreachable and ${fallbackBase} offline). Run run_project.ps1 and open http://127.0.0.1:8000/app/.`
      );
    }
  }

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(
      err.detail ||
        `Request failed (${res.status}). Ensure ChronoSelf backend is reachable.`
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
