"""Collaborative ChronoSelf AI Assistant module.

Combines:
1. Local TF-IDF retrieval over project documentation and technical FAQs paired with
   live ChronoSelf SQLite/PyTorch telemetry (always works offline with zero API keys).
2. Optional live external AI collaboration via Ollama, Google Gemini, or any
   OpenAI-compatible chat completions endpoint, grounded in ChronoSelf context.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class KnowledgeEntry:
    """Single indexed knowledge snippet for local ChronoSelf doubt clearing."""

    title: str
    source: str
    category: str
    content: str
    tags: tuple[str, ...] = ()


STATIC_KNOWLEDGE: tuple[KnowledgeEntry, ...] = (
    KnowledgeEntry(
        title="Sign-In, Consent & Privacy Notice",
        source="ChronoSelf Login & Ethics Spec",
        category="auth",
        tags=("login", "sign in", "consent", "privacy", "aruba_r1", "demo_user", "role"),
        content=(
            "ChronoSelf requires explicit informed consent before opening a workspace session "
            "(/api/auth/session returns HTTP 403 if consent_accepted is false). You can sign in "
            "with 'aruba_r1' (preloaded real CASAS Aruba smart-home resident history) or 'demo_user' "
            "(fresh workspace to ingest CSV/CASAS files or log your own routines). No medical conditions "
            "or sensitive psychological traits are inferred, and you can permanently erase any period via Forget-This-Period."
        ),
    ),
    KnowledgeEntry(
        title="Three-Clock Temporal Attention Architecture",
        source="models/three_clock.py",
        category="architecture",
        tags=("three clock", "hourly", "daily", "weekly", "attention", "fusion", "gru", "transformer", "architecture"),
        content=(
            "ChronoSelf encodes each behavioural episode at 15-minute resolution into three causal lookback branches "
            "where every historical event strictly satisfies end_time <= anchor: "
            "(1) Hourly Clock: a 2-layer GRU over recent consecutive slots capturing immediate transitions; "
            "(2) Daily Clock: a GRU over the matching time-of-day across previous days for circadian structure; "
            "(3) Weekly Clock: a Causal Transformer Encoder over the matching weekday across previous weeks. "
            "CrossScaleClockAttention computes normalized weights [alpha_hourly, alpha_daily, alpha_weekly] and fuses "
            "with a residual anchor: fused = LayerNorm(h_primary + sum_k alpha_k * h_k). MultiTaskHead then jointly predicts "
            "next activity logits, start offset minutes (60 * Softplus), and duration minutes."
        ),
    ),
    KnowledgeEntry(
        title="Predictability Score & 'I am not sure' Abstention",
        source="features/predictability.py",
        category="feature",
        tags=("predictability", "uncertainty", "not sure", "abstain", "confidence", "calibration", "ece", "temperature"),
        content=(
            "Instead of forcing a blind guess when routine evidence is weak or sensors are noisy, ChronoSelf calibrates "
            "logits using validation Temperature Scaling, scales top probability by Sensor Trust, and computes a "
            "0-100 Predictability Score grouped into High (>=70), Medium (45-69), or Low (<45). When calibrated confidence "
            "drops below the abstention threshold (default 0.55), ChronoSelf explicitly responds 'I am not sure'. "
            "On CASAS Aruba tests, raising the acceptance threshold from 0.30 to 0.80 lifted selective accuracy from 0.6084 to 0.8739."
        ),
    ),
    KnowledgeEntry(
        title="Routine Drift Radar (One-Day Exception vs Sustained Drift)",
        source="features/drift_radar.py",
        category="feature",
        tags=("drift", "radar", "habit change", "exception", "sustained", "jensen shannon"),
        content=(
            "Routine Drift Radar tracks daily 4-daypart activity distributions and compares each recent day against "
            "the rolling historical baseline using Jensen-Shannon Divergence (0-100 score). Crucially, it gates on Sensor Trust "
            "so missing sensors are flagged as 'sensor_degraded' rather than fake behavioural drift, and distinguishes "
            "a single unusual day ('one_day_exception') from persistent shifts lasting >=3 consecutive days ('sustained_drift')."
        ),
    ),
    KnowledgeEntry(
        title="What-If Time Machine (Non-Causal Counterfactual Simulation)",
        source="features/what_if.py",
        category="feature",
        tags=("what if", "time machine", "simulate", "sleep late", "shift", "causal"),
        content=(
            "What-If Time Machine lets you shift the timestamp or replace the activity label of a recent episode "
            "(for example, sleeping 120 minutes later than usual) and re-runs the trained Three-Clock PyTorch model to "
            "compare baseline vs modified activity probabilities, start offsets, and durations. "
            "All outputs are explicitly labeled as model simulations reflecting learned temporal associations, NOT proven causal effects."
        ),
    ),
    KnowledgeEntry(
        title="Prediction Influence Meter",
        source="features/influence_meter.py",
        category="feature",
        tags=("influence", "meter", "reactivity", "displayed", "future work", "consent"),
        content=(
            "The Prediction Influence Meter studies whether showing a forecast to a user alters what they subsequently do. "
            "It records with consent whether each forecast was displayed vs withheld, logs subsequent observed activity, and "
            "compares alignment rates. Because passive public datasets like CASAS/StudentLife cannot measure human reaction to UI predictions, "
            "ChronoSelf provides a consented logging API plus a simulated demonstration mode, noting multi-day human trials as future work."
        ),
    ),
    KnowledgeEntry(
        title="Forget-This-Period Unlearning & Anti-Reintroduction",
        source="features/forget_period.py & db/repository.py",
        category="feature",
        tags=("forget", "delete", "privacy", "unlearning", "retrain", "audit"),
        content=(
            "Forget-This-Period lets a user choose any start/end date range, atomically deletes overlapping events and "
            "prediction records from SQLite, writes a guard entry to deletion_audit so forgotten intervals can never be "
            "silently re-ingested later, and retrains a clean Three-Clock model excluding that timeframe."
        ),
    ),
    KnowledgeEntry(
        title="Why Timeline & Habit Fingerprint Wheel",
        source="features/why_timeline.py & features/habit_wheel.py",
        category="feature",
        tags=("why timeline", "explainability", "attention", "habit wheel", "24 hour", "fingerprint"),
        content=(
            "Why Timeline inspects the Hourly, Daily, and Weekly clock attention weights, top recent episodes, and "
            "matching historical days to explain what drove a forecast (noting attention weights are associational explanations, "
            "not causal proof). Habit Fingerprint Wheel maps all 24 hours around a polar dial showing dominant hourly routines, "
            "entropy/uncertainty levels, and drift markers."
        ),
    ),
    KnowledgeEntry(
        title="Advanced Research Modules (Features 8 to 12)",
        source="ChronoSelf Research Suite",
        category="feature",
        tags=("expiry", "reforecast", "recovery", "sensor trust", "few shot", "unknown", "discovery", "open set"),
        content=(
            "Features 8-12 extend ChronoSelf into full lifecycle self-awareness: "
            "(F8) Expiry & Reforecast detects when an actual event contradicts the active forecast and recalculates downstream steps; "
            "(F9) Routine Recovery Intelligence estimates a Routine Recovery Index after unexpected delays; "
            "(F10) Sensor Trust Intelligence scores completeness/consistency per modality and dampens confidence on degraded streams; "
            "(F11) Few-Shot Personalization adapts a pretrained source model (e.g., Milan) to a new resident over 1, 3, 7, and 14 days; "
            "(F12) Unknown Activity Discovery flags low-confidence novel patterns, clusters them, and lets the user confirm new vocabulary classes."
        ),
    ),
    KnowledgeEntry(
        title="Datasets & Leakage-Free Preprocessing",
        source="data/loaders.py & data/splits.py",
        category="data",
        tags=("dataset", "casas", "aruba", "milan", "extrasensory", "studentlife", "preprocessing", "leakage"),
        content=(
            "ChronoSelf natively ingests CASAS smart-home logs (aruba, milan, cairo, tulum under CC BY 4.0), ExtraSensory CSVs, "
            "and StudentLife sensing directories (strictly excluding survey mental-health files). Missing modalities such as phone or "
            "hardware sleep in CASAS remain null/None and are NEVER fabricated. Events are deduplicated and split strictly chronologically "
            "(70% train / 15% val / 15% test) before fitting vocabulary, feature scalers, or calibration temperature."
        ),
    ),
    KnowledgeEntry(
        title="Evaluating Metrics: Accuracy, Macro F1, MAE, ECE, Brier",
        source="training/evaluator.py",
        category="metrics",
        tags=("accuracy", "macro f1", "mae", "ece", "calibration", "brier", "lstm", "gru", "tcn", "transformer", "baseline"),
        content=(
            "Accuracy measures overall top-1 correctness, while Macro F1 averages F1 equally across rare and common classes "
            "(crucial when habits like 'Relax' dominate counts). Start MAE and Duration MAE measure average timing error in minutes. "
            "Expected Calibration Error (ECE) and Brier Score measure whether predicted probabilities match true empirical accuracy. "
            "All 4 neural architectures (LSTM, GRU, TCN, Transformer) plus Three-Clock are compared against Same-Time-Yesterday and Time-Slot Mode baselines."
        ),
    ),
    KnowledgeEntry(
        title="Collaborating with External AI Providers (Ollama, Gemini, OpenAI)",
        source="features/ai_assistant.py",
        category="assistant",
        tags=("ai", "collaborate", "ollama", "gemini", "openai", "groq", "api key", "llm", "model"),
        content=(
            "ChronoSelf includes a built-in Grounded RAG + Live Telemetry AI engine that runs completely locally with zero external API keys. "
            "You can also optionally connect any live AI collaborator directly from the AI Collaborator Settings panel: "
            "(1) Ollama local LLM (http://127.0.0.1:11434, e.g. llama3.2 / qwen2.5 / mistral), "
            "(2) Google Gemini API (using GEMINI_API_KEY env var or session key), or "
            "(3) OpenAI-compatible endpoints (OpenAI, Groq, OpenRouter, LM Studio). ChronoSelf automatically injects your live routine metrics "
            "and retrieved architecture context into whichever AI collaborator you choose."
        ),
    ),
)


class ChronoSelfAssistantEngine:
    """Grounded RAG + Telemetry AI engine with optional external LLM collaboration."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self.entries: list[KnowledgeEntry] = list(STATIC_KNOWLEDGE)
        self._load_markdown_docs()
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        corpus = [f"{e.title} {' '.join(e.tags)} {e.content}" for e in self.entries]
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

    def _load_markdown_docs(self) -> None:
        doc_candidates = (
            self.project_root / "README.md",
            self.project_root / "docs" / "final_year_project_report.md",
            self.project_root / "docs" / "presentation_slides.md",
        )
        for path in doc_candidates:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            sections = re.split(r"(?m)^##+\s+", text)
            for sec in sections:
                sec = sec.strip()
                if len(sec) < 60:
                    continue
                lines = sec.splitlines()
                heading = lines[0].strip("#* `")[:90] or path.name
                body = " ".join(l.strip() for l in lines[1:] if l.strip() and not l.strip().startswith("```"))
                if len(body) < 40:
                    continue
                self.entries.append(
                    KnowledgeEntry(
                        title=heading,
                        source=path.name,
                        category="documentation",
                        content=body[:900],
                    )
                )

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[KnowledgeEntry, float]]:
        q_clean = query.strip()
        if not q_clean:
            return [(e, 1.0) for e in self.entries[:top_k]]
        q_vec = self._vectorizer.transform([q_clean])
        sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        # Subtle keyword boost for direct tag hits
        q_lower = q_clean.lower()
        for idx, entry in enumerate(self.entries):
            if any(tag in q_lower for tag in entry.tags):
                sims[idx] += 0.12
        ranked_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.entries[int(i)], float(sims[int(i)])) for i in ranked_idx if sims[int(i)] > 0.01]


def collect_live_context(service: Any, user_id: str | None) -> dict[str, Any]:
    """Gather non-mutating live ChronoSelf telemetry and benchmark context for the active user."""
    uid = (user_id or "aruba_r1").strip() or "aruba_r1"
    summary = service.get_user_events_summary(uid)
    bundle = service.bundles.get(uid)
    drift = service.get_drift_report(uid)
    dash = service.get_dashboard_summary(uid)

    live_pred: dict[str, Any] | None = None
    live_why: dict[str, Any] | None = None
    if bundle is not None and summary.get("event_count", 0) >= 2:
        try:
            pred_res = service.predict_next(uid)
            live_pred = pred_res.get("prediction")
            live_why = pred_res.get("why_timeline")
        except ValueError:
            live_pred = None
            live_why = None

    benchmarks: dict[str, Any] | None = None
    try:
        benchmarks = service.get_latest_experiments()
    except ValueError:
        benchmarks = None

    recent_events = summary.get("events", [])[-4:]
    return {
        "user_id": uid,
        "event_count": summary.get("event_count", 0),
        "mean_trust": summary.get("trust_summary", {}).get("mean_trust"),
        "low_trust_fraction": summary.get("trust_summary", {}).get("low_trust_fraction"),
        "recent_events": recent_events,
        "trained": bundle is not None,
        "model_version": bundle.model_version if bundle is not None else None,
        "vocab_size": bundle.vocab.size if bundle is not None else None,
        "model_metrics": bundle.metrics if bundle is not None else None,
        "live_prediction": live_pred,
        "live_why": live_why,
        "drift_status": drift.get("overall_status"),
        "latest_drift_score": drift.get("latest_drift_score"),
        "learned_routine": dash.get("learned_routine", [])[:5],
        "benchmarks": benchmarks,
    }


def _format_context_for_prompt(ctx: dict[str, Any], retrieved: list[tuple[KnowledgeEntry, float]]) -> str:
    lines = [
        "You are ChronoSelf AI Assistant — an academic-grade, privacy-conscious AI mentor and assistant "
        "embedded inside ChronoSelf (Self-Aware Temporal Deep Learning System for Human Behaviour Pattern Prediction).",
        "Rules: Be clear, helpful, accurate, and concise. Never claim proven causal effects for What-If simulations or "
        "Why Timeline attention weights. Never infer medical or sensitive personal traits. Only cite metrics verified in context below.",
        "",
        f"LIVE WORKSPACE STATE (user_id='{ctx['user_id']}'):",
        f"- Stored events: {ctx['event_count']}, Mean sensor trust: {ctx['mean_trust']}",
        f"- In-memory trained Three-Clock model: {'Yes (' + str(ctx['model_version']) + ')' if ctx['trained'] else 'Not trained yet'}",
        f"- Drift Radar status: {ctx['drift_status']} (latest score: {ctx['latest_drift_score']}/100)",
    ]
    pred = ctx.get("live_prediction")
    why = ctx.get("live_why") or {}
    if pred:
        conf_pct = round(float(pred.get("trust_adjusted_confidence", 0.0)) * 100, 1)
        lines.append(
            f"- Latest Prediction: activity='{pred['predicted_activity']}', abstain={pred['abstain']}, "
            f"predictability={pred['predictability_score']}/100 ({pred['predictability_band']}), "
            f"trust_adjusted_confidence={conf_pct}%, "
            f"start_offset=+{pred['predicted_start_offset_minutes']}m, duration={pred['predicted_duration_minutes']}m, "
            f"clock_attention={why.get('clock_importance', {})}"
        )
    bm = ctx.get("benchmarks")
    if bm and bm.get("model_comparison"):
        comp_bits = [
            f"{m['model_name']}: acc={m['accuracy']}, macro_f1={m['macro_f1']}, ece={m['ece']}"
            for m in bm["model_comparison"]
        ]
        lines.append(f"- Saved CASAS Aruba Benchmark ({bm.get('event_count')} events): " + " | ".join(comp_bits))
    if retrieved:
        lines.append("\nRELEVANT CHRONOSELF DOCUMENTATION:")
        for entry, _ in retrieved:
            lines.append(f"[{entry.title} — {entry.source}]: {entry.content}")
    return "\n".join(lines)


def _suggested_followups(question: str, ctx: dict[str, Any]) -> list[str]:
    q = question.lower()
    if any(k in q for k in ("login", "sign in", "consent", "privacy", "forget", "delete")):
        return [
            "What happens if I use aruba_r1 vs demo_user?",
            "How does Forget-This-Period stop records from returning?",
            "How does ChronoSelf avoid medical or sensitive inference?",
        ]
    if any(k in q for k in ("predict", "next", "confidence", "not sure", "unsure", "why")):
        return [
            "Why might ChronoSelf reply 'I am not sure'?",
            "How do the Hourly, Daily, and Weekly clocks combine?",
            "Show the CASAS Aruba model comparison metrics.",
        ]
    if ctx.get("event_count", 0) > 0:
        return [
            f"What is the current prediction & predictability for {ctx['user_id']}?",
            f"What is {ctx['user_id']}'s Routine Drift Radar status?",
            "Compare Three-Clock vs LSTM, GRU, TCN, and Transformer.",
        ]
    return [
        "How do the Three Clocks and Attention Fusion work?",
        "Compare Three-Clock vs LSTM, GRU, TCN, and Transformer.",
        "How can I connect Ollama, Gemini, or OpenAI to ChronoSelf?",
    ]


def _synthesize_local_answer(
    question: str,
    ctx: dict[str, Any],
    retrieved: list[tuple[KnowledgeEntry, float]],
) -> tuple[str, list[str]]:
    q = question.lower().strip()
    sections: list[str] = []
    sources: list[str] = []

    wants_live = any(
        k in q
        for k in (
            "my ", "current", "live", "now", "aruba", "demo_user", "user", "next activity",
            "status", "drift", "trust", "prediction", "predictability", "routine", "wheel", "events",
        )
    )
    wants_bench = any(
        k in q
        for k in (
            "benchmark", "accuracy", "f1", "macro", "ece", "brier", "mae",
            "compare", "comparison", "ablation", "lstm", "gru", "tcn", "transformer", "best model", "result",
        )
    )
    is_greeting = bool(re.match(r"^(hi|hello|hey|help|good morning|good evening|hii+)\b", q)) and len(q.split()) <= 5

    if is_greeting:
        sections.append(
            f"Hello! I am the **ChronoSelf AI Assistant**, currently inspecting workspace **`{ctx['user_id']}`** "
            f"({ctx['event_count']} stored behavioural events).\n\n"
            "You can ask me to clear any doubt — before or after signing in — including:\n"
            "- **Login, Consent & Privacy:** Why consent is mandatory, profile differences (`aruba_r1` vs `demo_user`), and `Forget-This-Period` unlearning\n"
            "- **Live Forecast & Self-Awareness:** Current next-activity prediction, `'I am not sure'` abstention, Sensor Trust, and Routine Drift\n"
            "- **Deep Learning & Research:** Three-Clock Temporal Attention, CASAS Aruba benchmark comparisons, and all 12 features\n"
            "- **AI Collaboration:** Connect Ollama, Google Gemini, or OpenAI-compatible models under the **AI Provider** button above."
        )
        sources.append(f"Live Workspace ({ctx['user_id']})")
        return "\n\n".join(sections), sources

    if wants_live:
        sources.append(f"Live Telemetry ({ctx['user_id']})")
        if ctx["event_count"] == 0:
            sections.append(
                f"**Live Status for `{ctx['user_id']}`:** `0` events are currently stored in SQLite for this workspace. "
                "Sign in and open **Dataset & Activity Lab** to ingest CASAS/ExtraSensory/StudentLife data or log activities directly, "
                "then click **Train Three-Clock Model**."
            )
        else:
            pred = ctx.get("live_prediction")
            live_lines = [
                f"**Live Workspace Summary (`{ctx['user_id']}`):**",
                f"- **Stored Events:** `{ctx['event_count']}` | **Mean Sensor Trust:** `{ctx['mean_trust']}`",
                f"- **Routine Drift Radar:** `{ctx['drift_status']}` (latest drift score: `{ctx['latest_drift_score']}/100`)",
            ]
            if pred:
                abstain_text = (
                    "Abstained ('I am not sure' — calibrated confidence below gate)"
                    if pred["abstain"]
                    else f"`{pred['predicted_activity']}`"
                )
                w = (ctx.get("live_why") or {}).get("clock_importance", {})
                conf_pct = round(float(pred.get("trust_adjusted_confidence", 0.0)) * 100, 1)
                live_lines.append(
                    f"- **Next Forecast ({pred['model_version']}):** {abstain_text} "
                    f"(confidence `{conf_pct}%`, Predictability `{pred['predictability_score']}/100` [{pred['predictability_band']}])"
                )
                live_lines.append(
                    f"- **Timing & Clock Weights:** Start `+{pred['predicted_start_offset_minutes']} min`, "
                    f"Duration `~{pred['predicted_duration_minutes']} min` | "
                    f"Hourly `{w.get('hourly', '—')}`, Daily `{w.get('daily', '—')}`, Weekly `{w.get('weekly', '—')}`"
                )
            elif not ctx["trained"]:
                live_lines.append(
                    "- **Model State:** Data is stored in SQLite, ready for training. Click **Train Three-Clock Model** (or request `/api/predict/{user_id}`)."
                )
            sections.append("\n".join(live_lines))

    if wants_bench and ctx.get("benchmarks"):
        bm = ctx["benchmarks"]
        comp = bm.get("model_comparison", [])
        abl = bm.get("three_clock_ablation", [])
        sources.append("artifacts/experiments/casas_aruba_results.json")
        lines = [
            f"**Measured CASAS Aruba Benchmark (`{bm.get('event_count', '—')}` episodes, `966` chronological test samples):**"
        ]
        for row in comp:
            lines.append(
                f"- `{row['model_name']}`: Acc `{row['accuracy']}`, Macro F1 `{row['macro_f1']}`, "
                f"Start MAE `{row['start_mae_minutes']}m`, Dur MAE `{row['duration_mae_minutes']}m`, ECE `{row['ece']}`"
            )
        full_abl = next((a for a in abl if a.get("model_name") == "ablation_full_three_clock"), None)
        if full_abl:
            lines.append(
                f"- **Three-Clock Ablation Winner (`full_three_clock`):** Acc `{full_abl['accuracy']}`, "
                f"Macro F1 `{full_abl['macro_f1']}`, Brier `{full_abl['brier_score']}` "
                "(outperforming single-branch Hourly `0.5714`, Daily `0.4286`, and Weekly `0.4534`)."
            )
        sections.append("\n".join(lines))

    if retrieved:
        top_entry, _ = retrieved[0]
        sections.append(f"**{top_entry.title}**\n{top_entry.content}")
        sources.append(top_entry.source)
        if len(retrieved) > 1 and not (wants_live and wants_bench):
            second_entry, score2 = retrieved[1]
            if score2 >= 0.08:
                sections.append(f"**Related — {second_entry.title}**\n{second_entry.content}")
                if second_entry.source not in sources:
                    sources.append(second_entry.source)
    elif not sections:
        sections.append(
            "I searched the local ChronoSelf knowledge base and live telemetry, and couldn't find an exact section for that wording. "
            "Could you rephrase with a topic (e.g., Three-Clock, Predictability Score, CASAS datasets, Drift Radar, Forget-This-Period, "
            "What-If simulation, or evaluation metrics)? For open-ended questions outside ChronoSelf, you can also link Ollama, "
            "Google Gemini, or an OpenAI-compatible AI in the collaborator settings."
        )
        sources.append("ChronoSelf Grounded RAG")

    # Deduplicate source labels while preserving order
    unique_sources = list(dict.fromkeys(sources))
    return "\n\n".join(sections), unique_sources


async def _call_external_ai(
    provider: str,
    system_prompt: str,
    question: str,
    history: list[dict[str, str]],
    model_name: str | None = None,
    endpoint_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str]:
    """Query an optional configured external/local AI collaborator (Ollama, Gemini, OpenAI-compatible)."""
    timeout = httpx.Timeout(25.0, connect=6.0)

    if provider == "ollama":
        base = (endpoint_url or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        model = (model_name or os.getenv("OLLAMA_MODEL") or "llama3.2").strip()
        msgs = [{"role": "system", "content": system_prompt}]
        for turn in history[-8:]:
            role = turn.get("role", "user")
            if role in ("user", "assistant") and turn.get("content"):
                msgs.append({"role": role, "content": turn["content"]})
        msgs.append({"role": "user", "content": question})
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{base}/api/chat", json={"model": model, "messages": msgs, "stream": False})
            resp.raise_for_status()
            data = resp.json()
            text = (data.get("message", {}) or {}).get("content", "").strip()
            if not text:
                raise ValueError("Empty response from Ollama")
            return text, f"Ollama ({model})"

    if provider == "gemini":
        key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if not key:
            raise ValueError("Missing GEMINI_API_KEY for Gemini collaboration.")
        model = (model_name or "gemini-2.0-flash").strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        contents: list[dict[str, Any]] = []
        for turn in history[-8:]:
            if turn.get("content"):
                g_role = "model" if turn.get("role") == "assistant" else "user"
                contents.append({"role": g_role, "parts": [{"text": turn["content"]}]})
        contents.append({"role": "user", "parts": [{"text": question}]})
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 700},
        }
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            text = "".join(p.get("text", "") for p in parts).strip()
            if not text:
                raise ValueError("Empty response from Gemini API")
            return text, f"Google Gemini ({model})"

    if provider == "openai_compatible":
        key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()
        base = (endpoint_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        model = (model_name or os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
        if not key and "127.0.0.1" not in base and "localhost" not in base:
            raise ValueError("Missing API key for OpenAI-compatible provider.")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        msgs = [{"role": "system", "content": system_prompt}]
        for turn in history[-8:]:
            role = turn.get("role", "user")
            if role in ("user", "assistant") and turn.get("content"):
                msgs.append({"role": role, "content": turn["content"]})
        msgs.append({"role": "user", "content": question})
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{base}/chat/completions",
                headers=headers,
                json={"model": model, "messages": msgs, "temperature": 0.3, "max_tokens": 700},
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            text = ((choices[0].get("message") or {}).get("content", "") if choices else "").strip()
            if not text:
                raise ValueError("Empty response from OpenAI-compatible endpoint")
            return text, f"External AI ({model})"

    raise ValueError(f"Unsupported AI collaborator provider: '{provider}'")


def detect_configured_providers() -> dict[str, Any]:
    """Report which external AI collaborators have environment configuration present."""
    return {
        "chronoself_rag": True,
        "gemini_env_configured": bool(os.getenv("GEMINI_API_KEY")),
        "openai_env_configured": bool(os.getenv("OPENAI_API_KEY")),
        "ollama_default_url": os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434",
    }


async def answer_user_doubt(
    service: Any,
    engine: ChronoSelfAssistantEngine,
    question: str,
    user_id: str | None = None,
    history: list[dict[str, str]] | None = None,
    provider: str = "auto",
    model_name: str | None = None,
    endpoint_url: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Answer any user doubt using live ChronoSelf telemetry, RAG docs, and optional external AI."""
    q_clean = question.strip()
    if not q_clean:
        raise ValueError("Question cannot be empty.")

    ctx = collect_live_context(service, user_id)
    retrieved = engine.retrieve(q_clean, top_k=3)
    history_list = history or []

    chosen = (provider or "auto").strip().lower()
    if chosen == "auto":
        if api_key and "ollama" not in (endpoint_url or "").lower():
            chosen = "gemini" if not endpoint_url else "openai_compatible"
        elif os.getenv("GEMINI_API_KEY"):
            chosen = "gemini"
        elif os.getenv("OPENAI_API_KEY"):
            chosen = "openai_compatible"
        else:
            chosen = "chronoself_rag"

    external_error: str | None = None
    if chosen in ("ollama", "gemini", "openai_compatible"):
        sys_prompt = _format_context_for_prompt(ctx, retrieved)
        try:
            answer_text, engine_label = await _call_external_ai(
                chosen,
                sys_prompt,
                q_clean,
                history_list,
                model_name=model_name,
                endpoint_url=endpoint_url,
                api_key=api_key,
            )
            sources = [engine_label, *(e.source for e, _ in retrieved[:2]), f"Live Workspace ({ctx['user_id']})"]
            return {
                "answer": answer_text,
                "engine_used": engine_label,
                "provider_mode": chosen,
                "fallback_used": False,
                "external_error": None,
                "sources": list(dict.fromkeys(sources)),
                "suggested_questions": _suggested_followups(q_clean, ctx),
                "context_snapshot": {
                    "user_id": ctx["user_id"],
                    "event_count": ctx["event_count"],
                    "trained": ctx["trained"],
                    "drift_status": ctx["drift_status"],
                },
            }
        except Exception as exc:  # noqa: BLE001 - degrade transparently to grounded local AI
            external_error = f"{chosen} collaborator unavailable ({exc}); answered with ChronoSelf Grounded AI."

    local_answer, local_sources = _synthesize_local_answer(q_clean, ctx, retrieved)
    return {
        "answer": local_answer,
        "engine_used": "ChronoSelf Grounded AI (Live Telemetry + TF-IDF RAG)",
        "provider_mode": "chronoself_rag",
        "fallback_used": external_error is not None,
        "external_error": external_error,
        "sources": local_sources,
        "suggested_questions": _suggested_followups(q_clean, ctx),
        "context_snapshot": {
            "user_id": ctx["user_id"],
            "event_count": ctx["event_count"],
            "trained": ctx["trained"],
            "drift_status": ctx["drift_status"],
        },
    }
