import React, { useState } from "react";
import { getConfiguredApiBase, isRemoteStaticHost, setConfiguredApiBase } from "../api/client";

export default function LoginPage({ initialUserId = "aruba_r1", onLogin, loading, error }) {
  const [userId, setUserId] = useState(initialUserId);
  const [roleLabel, setRoleLabel] = useState("Researcher / Student");
  const [consent, setConsent] = useState(true);
  const [localError, setLocalError] = useState("");
  const [showApiBox, setShowApiBox] = useState(() => isRemoteStaticHost());
  const [apiInput, setApiInput] = useState(() => getConfiguredApiBase());
  const [apiSavedMsg, setApiSavedMsg] = useState("");

  function handleSubmit(e) {
    e.preventDefault();
    const cleaned = userId.trim();
    if (!cleaned) {
      setLocalError("Please enter a valid User ID.");
      return;
    }
    if (!consent) {
      setLocalError("Explicit informed consent is required to access ChronoSelf.");
      return;
    }
    setLocalError("");
    onLogin(cleaned, consent, roleLabel);
  }

  return (
    <div className="login-shell">
      <div className="login-layout">
        <div className="login-card">
          <div className="brand" style={{ fontSize: "1.8rem", marginBottom: 4 }}>
            ChronoSelf
          </div>

          <div className="subtitle" style={{ marginBottom: 16 }}>
            Self-Aware Temporal Deep Learning System for Human Behaviour Pattern Prediction
          </div>

          <div className="banner" style={{ marginBottom: 16 }}>
            <strong>Privacy & Ethics Notice:</strong> ChronoSelf operates exclusively on consented,
            anonymised behavioural records. No medical or sensitive personal traits are inferred, and
            you may delete any date range at any time via <em>Forget-This-Period</em>.
          </div>

          {(localError || error) && (
            <div className="error-box">
              <strong>Sign-in Notice:</strong> {localError || error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="login-form">
            <div>
              <label className="field-label" htmlFor="login-userid">
                User / Resident ID
              </label>
              <input
                id="login-userid"
                value={userId}
                onChange={(e) => {
                  setUserId(e.target.value);
                  setLocalError("");
                }}
                placeholder="e.g. aruba_r1"
                style={{ width: "100%", marginTop: 6 }}
              />
              <div className="row" style={{ marginTop: 8 }}>
                <span className="subtitle" style={{ margin: 0 }}>Quick profiles:</span>
                <button
                  type="button"
                  className="btn secondary sm"
                  onClick={() => setUserId("aruba_r1")}
                >
                  aruba_r1 (CASAS Aruba)
                </button>
                <button
                  type="button"
                  className="btn secondary sm"
                  onClick={() => setUserId("demo_user")}
                >
                  demo_user (Fresh Workspace)
                </button>
              </div>
            </div>

            <div>
              <label className="field-label" htmlFor="login-role">
                Access Role
              </label>
              <select
                id="login-role"
                value={roleLabel}
                onChange={(e) => setRoleLabel(e.target.value)}
                style={{ width: "100%", marginTop: 6 }}
              >
                <option value="Researcher / Student">Researcher / Student</option>
                <option value="Demo Reviewer">Academic Evaluator</option>
                <option value="Personal Routine User">Consented User</option>
              </select>
            </div>

            <label
              className="subcard"
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 12,
                cursor: "pointer",
                borderColor: consent ? "rgba(56, 189, 248, 0.7)" : "var(--warn)",
              }}
            >
              <input
                type="checkbox"
                checked={consent}
                onChange={(e) => {
                  setConsent(e.target.checked);
                  if (e.target.checked) setLocalError("");
                }}
              />
              <div style={{ fontSize: "0.86rem", flex: 1 }}>
                <div style={{ marginBottom: 4 }}>
                  <span className={`pill ${consent ? "ok" : "warn"}`}>
                    {consent ? "Consent Accepted" : "Tick Box to Confirm Consent"}
                  </span>
                </div>
                I confirm that only consented or anonymised behavioural logs will be analyzed and
                predictions represent probabilistic estimates, not guaranteed outcomes.
              </div>
            </label>

            <button
              type="submit"
              className="btn"
              disabled={loading}
              style={{ width: "100%", padding: "12px 16px", fontSize: "0.95rem" }}
            >
              {loading ? "Signing In & Loading Workspace..." : "Sign In to ChronoSelf"}
            </button>
          </form>

          <div style={{ marginTop: 14, borderTop: "1px solid #bae6fd", paddingTop: 10 }}>
            <button
              type="button"
              className="btn secondary sm"
              onClick={() => setShowApiBox((prev) => !prev)}
            >
              {showApiBox ? "Hide Backend Connection" : "Backend Server URL (Remote / Vercel)"}
            </button>
            {showApiBox && (
              <div className="subcard" style={{ marginTop: 10 }}>
                <div className="field-label" style={{ marginBottom: 6 }}>
                  FastAPI Backend URL
                </div>
                <div className="row">
                  <input
                    value={apiInput}
                    onChange={(e) => {
                      setApiInput(e.target.value);
                      setApiSavedMsg("");
                    }}
                    placeholder="https://your-chronoself-backend.onrender.com"
                    style={{ flex: 1 }}
                  />
                  <button
                    type="button"
                    className="btn sm"
                    onClick={() => {
                      const saved = setConfiguredApiBase(apiInput);
                      setApiInput(saved);
                      setApiSavedMsg(saved ? `Using ${saved}` : "Reset to same-origin /api");
                    }}
                  >
                    Save URL
                  </button>
                </div>
                <div className="subtitle" style={{ marginTop: 6, marginBottom: 0 }}>
                  {apiSavedMsg ||
                    "Required when hosting frontend on Vercel without local Python. Host backend via Dockerfile (Render / Railway / HF Spaces / Cloudflare Tunnel)."}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
