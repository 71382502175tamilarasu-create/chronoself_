import React, { useEffect, useRef, useState } from "react";
import { api } from "../api/client";

export function AiIconSvg({ size = 18 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M12 2a4 4 0 0 0-4 4v1H6a3 3 0 0 0-3 3v3a3 3 0 0 0 3 3h1v2l3-2h4a4 4 0 0 0 4-4v-3a3 3 0 0 0-3-3h-1V6a4 4 0 0 0-4-4z" />
      <circle cx="9.5" cy="11.5" r="1" fill="currentColor" />
      <circle cx="14.5" cy="11.5" r="1" fill="currentColor" />
      <path d="M18.5 3.5l.7 1.4 1.4.7-1.4.7-.7 1.4-.7-1.4-1.4-.7 1.4-.7.7-1.4z" />
    </svg>
  );
}

function FormattedAnswer({ text }) {
  const blocks = String(text || "").split("\n\n");
  return (
    <div className="ai-answer-body">
      {blocks.map((block, bIdx) => (
        <div key={bIdx} style={{ marginBottom: bIdx < blocks.length - 1 ? 8 : 0 }}>
          {block.split("\n").map((line, lIdx) => {
            const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
            return (
              <div key={lIdx} style={{ marginTop: lIdx > 0 ? 3 : 0 }}>
                {parts.map((seg, pIdx) => {
                  if (seg.startsWith("**") && seg.endsWith("**")) {
                    return <strong key={pIdx}>{seg.slice(2, -2)}</strong>;
                  }
                  if (seg.startsWith("`") && seg.endsWith("`")) {
                    return <code key={pIdx} className="ai-inline-code">{seg.slice(1, -1)}</code>;
                  }
                  return <span key={pIdx}>{seg}</span>;
                })}
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

const LOGIN_PROMPTS = [
  "What happens if I use aruba_r1 vs demo_user?",
  "Why is informed consent required to sign in?",
  "How do the Three Clocks and 'I am not sure' work?",
  "How does Forget-This-Period protect my privacy?",
];

const DASHBOARD_PROMPTS = [
  "What is my current live prediction and predictability score?",
  "What is my Routine Drift Radar status right now?",
  "Compare Three-Clock vs LSTM, GRU, TCN, and Transformer.",
  "Explain What-If Time Machine and Why Timeline ethics.",
];

export default function AiAssistantPanel({
  userId = "aruba_r1",
  contextMode = "login",
  onClose,
  compact = false,
}) {
  const starterPrompts = contextMode === "login" ? LOGIN_PROMPTS : DASHBOARD_PROMPTS;
  const [status, setStatus] = useState(null);
  const [provider, setProvider] = useState("auto");
  const [modelName, setModelName] = useState("");
  const [endpointUrl, setEndpointUrl] = useState("http://127.0.0.1:11434");
  const [apiKey, setApiKey] = useState("");
  const [showSettings, setShowSettings] = useState(false);

  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      content:
        contextMode === "login"
          ? "Hi! I am **ChronoSelf AI Collaborator**. Ask me any doubt before signing in — privacy & consent, `aruba_r1` vs `demo_user`, the Three-Clock architecture, or connect an external AI (Ollama / Gemini / OpenAI)."
          : `Hi! I am **ChronoSelf AI Collaborator**, connected to live workspace \`${userId}\`. Ask me about your predictions, drift radar, predictability calibration, or benchmark comparisons.`,
      engine_used: "ChronoSelf Grounded AI",
      sources: ["ChronoSelf Knowledge Base"],
      suggested_questions: starterPrompts,
    },
  ]);

  const scrollRef = useRef(null);

  useEffect(() => {
    let active = true;
    api
      .assistantStatus(userId)
      .then((res) => {
        if (active) setStatus(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [userId]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, sending]);

  async function sendQuestion(textToSend) {
    const q = String(textToSend || input).trim();
    if (!q || sending) return;
    setInput("");

    const historyForApi = messages.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setSending(true);
    try {
      const res = await api.askAssistant({
        question: q,
        user_id: userId,
        history: historyForApi,
        provider,
        model_name: modelName.trim() || null,
        endpoint_url: provider === "ollama" || provider === "openai_compatible" ? endpointUrl.trim() || null : null,
        api_key: apiKey.trim() || null,
      });
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          engine_used: res.engine_used,
          external_error: res.external_error,
          sources: res.sources || [],
          suggested_questions: res.suggested_questions || [],
        },
      ]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Could not reach the ChronoSelf AI backend: ${err.message || err}. Make sure FastAPI is running on port 8000.`,
          engine_used: "Connection Notice",
          sources: [],
        },
      ]);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className={`ai-panel ${compact ? "compact" : ""}`}>
      <div className="ai-panel-header">
        <div className="row" style={{ gap: 8 }}>
          <span className="ai-avatar-badge">
            <AiIconSvg size={18} />
          </span>
          <div>
            <strong style={{ fontSize: "0.96rem", color: "#0369a1" }}>
              ChronoSelf AI Collaborator
            </strong>
            <div className="subtitle" style={{ marginBottom: 0, fontSize: "0.75rem" }}>
              {status
                ? `${status.knowledge_chunks} RAG chunks • ${status.event_count} live events (${status.user_id})`
                : "Grounded AI + Live Telemetry"}
            </div>
          </div>
        </div>
        <div className="row" style={{ gap: 6 }}>
          <button
            type="button"
            className="btn secondary sm"
            onClick={() => setShowSettings((prev) => !prev)}
            title="Configure Ollama, Gemini, or OpenAI collaboration"
          >
            {showSettings ? "Hide AI Link" : "Collaborate AI"}
          </button>
          {onClose && (
            <button type="button" className="btn secondary sm" onClick={onClose}>
              Close
            </button>
          )}
        </div>
      </div>

      {showSettings && (
        <div className="ai-settings-box">
          <div className="field-label" style={{ marginBottom: 6 }}>
            AI Engine / External Collaboration Provider
          </div>
          <select
            value={provider}
            onChange={(e) => setProvider(e.target.value)}
            style={{ width: "100%", marginBottom: 8 }}
          >
            <option value="auto">Auto (Env Collaborator or Local ChronoSelf RAG)</option>
            <option value="chronoself_rag">ChronoSelf Grounded AI (Local TF-IDF + Live Model)</option>
            <option value="ollama">Ollama Local LLM (Llama / Qwen / Gemma / Mistral)</option>
            <option value="gemini">Google Gemini API (Live External AI)</option>
            <option value="openai_compatible">OpenAI-Compatible (OpenAI / Groq / OpenRouter)</option>
          </select>

          {provider === "ollama" && (
            <div className="grid grid-2" style={{ gap: 8 }}>
              <input
                value={endpointUrl}
                onChange={(e) => setEndpointUrl(e.target.value)}
                placeholder="http://127.0.0.1:11434"
              />
              <input
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                placeholder="Model (e.g. llama3.2)"
              />
            </div>
          )}

          {(provider === "gemini" || provider === "openai_compatible") && (
            <div className="grid grid-2" style={{ gap: 8 }}>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="Session API Key (optional if in env)"
              />
              <input
                value={modelName}
                onChange={(e) => setModelName(e.target.value)}
                placeholder={provider === "gemini" ? "gemini-2.0-flash" : "gpt-4o-mini"}
              />
              {provider === "openai_compatible" && (
                <input
                  value={endpointUrl}
                  onChange={(e) => setEndpointUrl(e.target.value)}
                  placeholder="Base URL (e.g. https://api.openai.com/v1)"
                  style={{ gridColumn: "1 / -1" }}
                />
              )}
            </div>
          )}
          <div className="subtitle" style={{ marginTop: 6, marginBottom: 0, fontSize: "0.75rem" }}>
            Keys stay in browser session memory only; offline ChronoSelf Grounded AI answers automatically if external providers are unset.
          </div>
        </div>
      )}

      <div className="ai-messages" ref={scrollRef}>
        {messages.map((m, idx) => (
          <div key={idx} className={`ai-msg ${m.role === "user" ? "user" : "assistant"}`}>
            {m.role === "assistant" ? (
              <>
                <FormattedAnswer text={m.content} />
                {m.external_error && (
                  <div className="ai-fallback-note">{m.external_error}</div>
                )}
                {m.engine_used && (
                  <div className="ai-meta-row">
                    <span className="pill ok">{m.engine_used}</span>
                    {(m.sources || []).slice(0, 3).map((src, sIdx) => (
                      <span key={sIdx} className="pill info">{src}</span>
                    ))}
                  </div>
                )}
                {idx === messages.length - 1 && (m.suggested_questions || []).length > 0 && (
                  <div className="ai-chip-row">
                    {m.suggested_questions.map((sq, qIdx) => (
                      <button
                        key={qIdx}
                        type="button"
                        className="ai-chip"
                        disabled={sending}
                        onClick={() => sendQuestion(sq)}
                      >
                        {sq}
                      </button>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <div>{m.content}</div>
            )}
          </div>
        ))}
        {sending && (
          <div className="ai-msg assistant">
            <span className="pill info">Thinking with ChronoSelf AI...</span>
          </div>
        )}
      </div>

      <form
        className="ai-input-row"
        onSubmit={(e) => {
          e.preventDefault();
          sendQuestion();
        }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask any doubt (privacy, routine prediction, model benchmarks, AI setup)..."
          style={{ flex: 1 }}
        />
        <button type="submit" className="btn" disabled={sending || !input.trim()}>
          {sending ? "..." : "Ask AI"}
        </button>
      </form>
    </div>
  );
}
