# ChronoSelf: A Self-Aware Temporal Deep Learning System for Human Behaviour Pattern Prediction

**Final-Year Engineering Project Report**

---

## 1. Abstract

Human behaviour forecasting assistants must go beyond single-step activity classification: they must estimate *what* activity occurs next, *when* it starts, *how long* it lasts, *how reliable* the underlying sensor observations are, and *when to abstain* rather than guess blindly. **ChronoSelf** is a self-aware temporal deep learning system implemented in Python, PyTorch, FastAPI, SQLite, and React. It introduces a **Three-Clock Temporal Attention** architecture combining independent **Hourly** (Causal TCN), **Daily** (GRU), and **Weekly** (Causal Transformer) branches alongside comparative baselines (**LSTM**, **GRU**, **TCN**, **Transformer**, **Same-Time-Yesterday**, and **Time-Slot Mode**). Around this core predictor, ChronoSelf integrates twelve safety, interpretability, adaptation, and privacy modules: Predictability Score & Abstention (`"I am not sure"`), Routine Drift Radar, What-If Time Machine, Prediction Influence Meter, Forget-This-Period unlearning, Why Timeline, 24-hour Habit Fingerprint Wheel, Prediction Expiry & Reforecast, Routine Recovery Intelligence, Sensor Trust Intelligence, Few-Shot Personalization, and Unknown Activity Discovery. Evaluated on `6,441` deduplicated episodes from the public **CASAS Aruba** smart-home dataset (`966` chronological test samples at 15-minute slot resolution), neural sequence models outperform deterministic baselines (`0.5818–0.6035` accuracy vs. `0.3934–0.4327`). In the Three-Clock ablation study, the full **Hourly + Daily + Weekly** model achieves the highest accuracy (`0.5963`), highest Macro F1 (`0.3968`), lowest duration MAE (`25.40 min`), and lowest Brier score (`0.5317`) across all seven branch subsets (reaching `0.6035` accuracy and `0.4087` Macro F1 in the calibrated evaluation run). Abstaining below calibrated confidence `0.80` lifts selective accuracy from `0.6084` to `0.8739`, and cross-home few-shot transfer from **CASAS Milan** to **CASAS Aruba** improves test accuracy from `0.2689` (zero-shot) to `0.4789` (`0.3377` Macro F1) after 14 days of adaptation.

---

## 2. Introduction

Daily human routines exhibit simultaneous short-term transitions (e.g., cooking before eating), circadian structure (morning vs. evening periods), and weekly variations (weekday work vs. weekend leisure). Standard activity recognition systems evaluate each window in isolation and always output a hard top-1 prediction even when sensors fail, routines shift, or an unfamiliar activity appears. ChronoSelf frames daily behaviour prediction as a **calibrated, self-aware, privacy-preserving forecasting problem** that surfaces uncertainty (`"I am not sure"`), separates one-day exceptions from persistent routine drift, updates schedules upon unexpected events, and grants users exact period-level data deletion.

---

## 3. Problem Statement

Given a chronologically ordered, consented sequence of behavioural episodes $E = \{e_1, \dots, e_t\}$ with timestamps, activity labels, coarse locations, and modality reliability scores:
1. Jointly predict the next activity $y_{t+1}$, start offset $\Delta t_{\text{start}} \ge 0$, and duration $d_{t+1} \ge 0$ without future data leakage.
2. Calibrate predictive confidence under missing or inconsistent sensor readings and abstain when confidence is insufficient.
3. Detect sustained routine drift separately from isolated exceptions and sensor outages.
4. Support event-triggered schedule reforecasting, few-shot personalization for new users, open-set unknown discovery, and exact date-range forgetting.

---

## 4. Objectives

- Implement a leakage-free multi-dataset ingestion and preprocessing pipeline supporting **CASAS**, **ExtraSensory**, and **StudentLife** (sensing-only).
- Benchmark **LSTM**, **GRU**, **TCN**, and **Transformer** against deterministic baselines and the proposed **Three-Clock Temporal Attention** architecture across Accuracy, Macro F1, Start MAE, Duration MAE, ECE, and Brier Score.
- Implement and verify all twelve self-aware, explainable, adaptive, and privacy-preserving features inside a shared FastAPI + SQLite + React application.
- Conduct quantitative ablations, missing-data degradation tests, few-shot adaptation experiments, and reforecast latency evaluations.

---

## 5. Literature Review

- **Smart-Home & Mobile Behaviour Datasets:** Cook et al. (2013) introduced the CASAS smart-home architecture for longitudinal free-living ambient sensor monitoring; Vaizman et al. introduced ExtraSensory for multimodal smartphone/smartwatch context recognition; Wang et al. (2014) introduced StudentLife for longitudinal mobile sensing across 48 students.
- **Temporal Sequence Models:** Bai, Kolter, & Koltun (2018) demonstrated that dilated causal Temporal Convolutional Networks (TCNs) rival or exceed LSTMs/GRUs on sequence modeling benchmarks, motivating ChronoSelf's unified comparison of LSTM, GRU, TCN, and Transformer encoders.
- **Calibration & Uncertainty:** Guo et al. (2017) showed that modern neural networks tend toward overconfidence and proposed Temperature Scaling evaluated via Expected Calibration Error (ECE).
- **Novelty Positioning:** Individual mechanisms such as temporal attention, drift detection, counterfactual simulation, and unlearning exist in prior literature. ChronoSelf's primary contribution lies in integrating calibrated abstention, sensor-trust-weighted confidence, persistence-aware drift radar, exact period unlearning, and the Prediction Influence Meter protocol into one cohesive architecture (literature/patent checks via Google Scholar and Google Patents are recommended before claiming novelty in publication).

---

## 6. Existing System

Conventional human activity prediction pipelines suffer from five gaps:
1. Single-timescale windows that miss weekly or daily slot alignment.
2. Always-guess softmax outputs lacking calibration or an explicit `"I am not sure"` abstention gate.
3. Sensitivity to missing sensors that conflates sensor dropouts with real behavioural drift.
4. No mechanism for a user to purge a sensitive date range and cleanly retrain without silent reintroduction.
5. Lack of live schedule revision when an observed activity invalidates an active forecast.

---

## 7. Proposed System

ChronoSelf addresses these gaps through:
- **Core Three-Clock Model** fusing Hourly, Daily, and Weekly encoders via cross-scale attention.
- **Twelve Integrated Modules:** Predictability Score (F1), Routine Drift Radar (F2), What-If Time Machine (F3), Prediction Influence Meter (F4), Forget-This-Period (F5), Why Timeline (F6), Habit Fingerprint Wheel (F7), Expiry & Reforecast (F8), Routine Recovery Intelligence (F9), Sensor Trust Intelligence (F10), Few-Shot Personalization (F11), and Unknown Activity Discovery (F12).

---

## 8. System Architecture

```mermaid
flowchart TD
    RAW["Public Datasets (CASAS / ExtraSensory / StudentLife)"] --> LOAD["Loaders & Sensor Trust (F10)"]
    LOAD --> DB[("SQLite Store + Deletion Audit")]
    DB --> WIN["Three-Clock Window Builder"]
    WIN --> TC["Three-Clock Model (Hourly TCN + Daily GRU + Weekly Transformer)"]
    TC --> HEADS["Multi-Task Heads (Activity | Start Offset | Duration)"]
    HEADS --> F1["Predictability & Abstention (F1)"]
    TC --> F6["Why Timeline (F6)"]
    HEADS --> F3["What-If Simulator (F3)"]
    HEADS --> F8["Expiry & Reforecast (F8)"]
    DB --> F2["Drift Radar (F2)"]
    DB --> F5["Forget-This-Period (F5)"]
    F1 --> API["FastAPI REST API"]
    F2 --> API
    F3 --> API
    F5 --> API
    F6 --> API
    F8 --> API
    API --> UI["React Dashboard + Habit Wheel (F7)"]
```

---

## 9. Methodology

1. **Zero-Leakage Splitting:** Events are partitioned chronologically (`70%` train, `15%` validation, `15%` test) prior to fitting `ActivityVocabulary`, `NumericalFeatureScaler`, or validation temperature $T$.
2. **Causal Three-Clock Encoding:** At anchor $t = e_i.\text{end\_time}$, `windowing.py` constructs:
   - Hourly sequence $\mathbf{X}^{(H)}_t \in \mathbb{R}^{L_H \times 15}$
   - Daily same-time-of-day sequence $\mathbf{X}^{(D)}_t \in \mathbb{R}^{L_D \times 15}$
   - Weekly same-weekday sequence $\mathbf{X}^{(W)}_t \in \mathbb{R}^{L_W \times 15}$
   All historical lookups satisfy `event.end_time <= anchor`.
3. **Attention Fusion & Hour-Scaled Loss:** Cross-scale attention computes $\boldsymbol{\alpha} = [\alpha_H, \alpha_D, \alpha_W]$ and $\mathbf{z}_t = \sum_k \alpha_k \mathbf{h}_k$. Timing heads predict in hours internally ($60 \cdot \text{Softplus}(\cdot)$) under balanced Cross-Entropy + Huber loss.
4. **Sensor-Trust-Aware Abstention:** Calibrated max probability is attenuated by `overall_trust_score`; below threshold $\tau$, ChronoSelf outputs `"I am not sure"`.

---

## 10. Dataset Description

- **Primary Benchmark — CASAS Aruba (`data/raw/casas/aruba.txt`, CC BY 4.0):** `6,477` raw episodes (`6,441` after deduplication) spanning `2010-11-04` to `2011-06-11`, `11` annotated activities (`Relax`, `Meal_Preparation`, `Leave_Home`, `Enter_Home`, `Sleeping`, `Eating`, `Work`, `Bed_to_Toilet`, `Wash_Dishes`, `Housekeeping`, `Respirate`) plus `UNKNOWN` token. Phone and dedicated hardware sleep sensors are absent in CASAS and remain `None` (never fabricated).
- **Cross-Home Transfer Source — CASAS Milan (`data/raw/casas/milan.txt`):** `2,352` episodes harmonized via `CASAS_SHARED_ACTIVITY_MAP` for Few-Shot Personalization.
- **Additional Adapters:** ExtraSensory (`load_extrasensory_csv`) and StudentLife (`load_studentlife_dir`, strictly excluding `survey/` mental-health files).

---

## 11. Algorithm Design

- **Algorithm 1 — Three-Clock Attention Forward Pass:** Encode slot embeddings $\to$ process Hourly (`GRUEncoder`, 2 layers), Daily (`GRUEncoder`, 1 layer), Weekly (`TransformerSequenceEncoder`) $\to$ compute residual cross-scale attention fusion (`LayerNorm(h_primary + sum_k alpha_k h_k)`) $\to$ apply `MultiTaskHead`.
- **Algorithm 2 — Persistence-Aware Drift Radar:** Compute daily 4-daypart $\times C$ activity distributions, evaluate Jensen-Shannon Divergence against rolling baseline, check `mean_sensor_trust >= 0.45`, and classify spikes into `one_day_exception` vs. `sustained_drift` (`>= 3` consecutive days).
- **Algorithm 3 — Forget-This-Period:** Atomically delete overlapping `events` and `predictions`, insert permanent guard into `deletion_audit` to block silent reintroduction, and retrain a fresh model artifact.

---

## 12. Implementation

- **Backend:** Modular Python 3.12 package under `src/chronoself/` (`data/`, `db/`, `models/`, `features/`, `training/`, `api/`) backed by SQLite (`chronoself.db`) and FastAPI (`routes.py`, `service.py`).
- **Frontend:** React + Vite dashboard (`frontend/src/App.jsx`, `frontend/src/components/HabitWheelSvg.jsx`) providing all 12 views connected directly to FastAPI endpoints.
- **Verification:** `29` core/feature unit tests plus `1` end-to-end FastAPI integration test (`pytest`).

---

## 13. Results and Discussion

All metrics below are directly measured on **CASAS Aruba** (`966` chronological test samples, 15-minute slot resolution, `10` training epochs) in `artifacts/experiments/casas_aruba_results.json`:

1. **Three-Clock Ablation Confirmation:** Adding Daily and Weekly clocks with residual cross-scale fusion improves accuracy from `0.5714` (`hourly_only`) to `0.5963` (`full_three_clock`) and Macro F1 from `0.3550` to `0.3968`, confirming multi-timescale value over any single or pair branch (`daily_only` `0.4286`, `weekly_only` `0.4534`, `hourly_daily` `0.5890`, `hourly_weekly` `0.5807`, `daily_weekly` `0.4493`).
2. **Selective Risk-Coverage (Predictability Score):** Raising the confidence threshold monotonically improves accuracy on accepted predictions: `0.6084` (at `0.30`, coverage `0.9886`) $\to$ `0.6767` (at `0.50`, coverage `0.7236`) $\to$ `0.7944` (at `0.70`, coverage `0.3323`) $\to$ `0.8739` (at `0.80`, coverage `0.2298`).
3. **Cross-Home Few-Shot Transfer (Milan $\to$ Aruba):** Zero-shot accuracy `0.2689` (`0.1728` Macro F1) improves to `0.2739` (1 day), `0.2814` (3 days), `0.4224` (7 days), and `0.4789` (`0.3377` Macro F1) after 14 days of target-resident adaptation.
4. **Missing-Sensor Degradation:** Under `0%`, `25%`, and `50%` sensor channel dropout, Sensor Trust scales mean trust-adjusted confidence down from `0.6322` $\to$ `0.5496` $\to$ `0.4661`, while accuracy degrades smoothly (`0.6035` $\to$ `0.5932` $\to$ `0.5818`).
5. **Honest Edge-Case Observations:**
   - **Open-Set Holdout (`Bed_to_Toilet`):** Achieved `0.0` precision/recall at `unknown_activity_threshold = 0.50` because next-step forecasts from the *prior* event (`Sleeping`) stay above `0.50` confidence before novel-event sensors are observed.
   - **Routine Recovery Error (`284.57 min` MAE on Aruba):** Frequent multi-occurrence activities (`Relax`: 2,919 episodes; `Meal_Preparation`: 1,606 episodes) happen multiple times per day, so comparing against a single daily median start hour yields wide dispersion.
   - **Reforecast Latency:** Mean `416.19 ms` (`483.50 ms` max) over 3 triggers.

---

## 14. Performance Comparison

| Model | Accuracy | Macro F1 | Start MAE (min) | Duration MAE (min) | ECE | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_same_time_yesterday` | 0.3934 | 0.1106 | 17.17 | 53.45 | 0.1941 | 0.8577 |
| `baseline_time_slot_mode` | 0.4327 | 0.1641 | 16.93 | 28.69 | 0.0857 | 0.7069 |
| `lstm` | 0.5818 | 0.3666 | 14.12 | 26.21 | 0.0587 | 0.5504 |
| `gru` | 0.5870 | 0.3833 | 14.04 | 26.27 | 0.0624 | 0.5534 |
| `tcn` | 0.5911 | 0.3637 | **13.68** | **25.27** | **0.0425** | **0.5301** |
| `transformer` | **0.6035** | **0.3838** | 14.07 | 26.00 | 0.0629 | 0.5343 |
| `three_clock` (comparison run) | 0.5818 | 0.3832 | 14.02 | 25.39 | 0.0791 | 0.5342 |
| `three_clock` (ablation full / calibrated) | 0.5963 / **0.6035** | 0.3968 / **0.4087** | 14.26 / **13.64** | 25.40 / **24.35** | 0.0475 / 0.0557 | 0.5317 / **0.5275** |

Generated plots in `artifacts/figures_aruba/`: `model_comparison.png`, `three_clock_ablation.png`, `selective_risk_coverage.png`, `few_shot_curve.png`.

---

## 15. Advantages and Limitations

**Advantages:** Leakage-free chronological pipelines, explicit `"I am not sure"` abstention, sensor-fault-aware confidence, atomic date-range unlearning with anti-reintroduction guards, and reproducible CLI benchmarking.  
**Limitations:** Public passive datasets (CASAS, ExtraSensory, StudentLife) do not record how real users react to displayed predictions; therefore, the **Prediction Influence Meter** currently operates in consented logging / simulated demonstration mode. What-If rollouts and Why Timeline attributions express model associations, not proven causal mechanisms.

---

## 16. Future Enhancements

- Multi-week consented human-subject deployment to empirically evaluate the **Prediction Influence Meter** under randomized prediction display.
- Episode-level (post-observation) anomaly scoring to strengthen open-set Unknown Activity recall.
- On-device federated personalization to avoid centralizing raw home or smartphone logs.

---

## 17. Conclusion

ChronoSelf demonstrates a complete, testable, academically defensible framework for human behaviour prediction. By pairing multi-timescale temporal modeling with calibrated abstention, sensor trust scoring, drift separation, and exact period deletion, it prioritizes reliability, transparency, and user agency over opaque top-1 guessing.

---

## 18. References

1. Cook, D. J., Crandall, A. S., Thomas, B. L., & Krishnan, N. C. (2013). CASAS: A smart home in a box. *IEEE Computer*, 46(7), 62–69.
2. Vaizman, Y., Ellis, K., & Lanckriet, G. Recognizing detailed human context in-the-wild from smartphones and smartwatches. *IEEE Pervasive Computing*.
3. Wang, R., Chen, F., Chen, Z., Li, T., Harari, G., Tignor, S., Zhou, X., Ben-Zeev, D., & Campbell, A. T. (2014). StudentLife: Assessing mental health, academic performance and behavioral trends of college students using smartphones. *ACM UbiComp*.
4. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
5. Bai, S., Kolter, J. Z., & Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. *arXiv:1803.01271*.
