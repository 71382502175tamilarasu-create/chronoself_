"""Three-Clock Multi-Timescale Window Builder.

Builds strictly causal (hourly, daily, weekly) sequence windows anchored at each
completed event so future observations never leak into input tensors.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from chronoself.config import ChronoSelfConfig
from chronoself.data.preprocessing import ActivityVocabulary, NumericalFeatureScaler
from chronoself.data.schema import CanonicalEvent


# 15 continuous features per time slot:
# 5 cyclical/calendar + 5 scaled numerics + 4 missingness flags + 1 slot_observed flag
CONTINUOUS_FEATURE_DIM = 15


@dataclass
class ThreeClockSampleSet:
    """Numpy tensor bundle ready for PyTorch Dataset wrapping and baseline eval."""

    hourly_act_ids: np.ndarray        # (N, L_H) int64
    hourly_feats: np.ndarray          # (N, L_H, 15) float32
    daily_act_ids: np.ndarray         # (N, L_D) int64
    daily_feats: np.ndarray           # (N, L_D, 15) float32
    weekly_act_ids: np.ndarray        # (N, L_W) int64
    weekly_feats: np.ndarray          # (N, L_W, 15) float32

    target_activity_id: np.ndarray    # (N,) int64
    target_start_offset_min: np.ndarray  # (N,) float32
    target_duration_min: np.ndarray   # (N,) float32
    anchor_trust_scores: np.ndarray   # (N,) float32
    anchor_timestamps: list[datetime] # length N

    def __len__(self) -> int:
        return int(self.target_activity_id.shape[0])


def _scale_value(value: float | None, col: str, scaler: NumericalFeatureScaler) -> tuple[float, float]:
    """Scale one scalar using train-fitted statistics and return (scaled, is_missing)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0, 1.0
    mean = scaler.means.get(col, 0.0)
    std = scaler.stds.get(col, 1.0)
    return float((value - mean) / std), 0.0


def _slot_vector(
    slot_time: datetime,
    active_event: CanonicalEvent | None,
    vocab: ActivityVocabulary,
    scaler: NumericalFeatureScaler,
) -> tuple[int, np.ndarray]:
    """Encode a single historical time slot without accessing anything after slot_time."""
    minute_of_day = slot_time.hour * 60 + slot_time.minute + slot_time.second / 60.0
    dow = slot_time.weekday()

    vec = np.zeros(CONTINUOUS_FEATURE_DIM, dtype=np.float32)
    vec[0] = math.sin(2.0 * math.pi * minute_of_day / 1440.0)
    vec[1] = math.cos(2.0 * math.pi * minute_of_day / 1440.0)
    vec[2] = math.sin(2.0 * math.pi * dow / 7.0)
    vec[3] = math.cos(2.0 * math.pi * dow / 7.0)
    vec[4] = 1.0 if dow >= 5 else 0.0

    if active_event is None:
        # Mark all sensor numerics missing and slot_observed=0
        vec[6] = 1.0   # duration_missing
        vec[8] = 1.0   # movement_missing
        vec[10] = 1.0  # phone_missing
        vec[12] = 1.0  # sleep_missing
        vec[14] = 0.0  # slot_observed
        return 0, vec

    act_id = vocab.encode(active_event.activity_label)
    dur_s, dur_m = _scale_value(active_event.duration_minutes, "duration_minutes", scaler)
    mov_s, mov_m = _scale_value(active_event.movement_intensity, "movement_intensity", scaler)
    phn_s, phn_m = _scale_value(active_event.phone_usage_ratio, "phone_usage_ratio", scaler)
    slp_s, slp_m = _scale_value(active_event.sleep_indicator, "sleep_indicator", scaler)
    trs_s, _ = _scale_value(active_event.sensor_trust.overall_trust_score, "overall_trust_score", scaler)

    vec[5] = dur_s
    vec[6] = dur_m
    vec[7] = mov_s
    vec[8] = mov_m
    vec[9] = phn_s
    vec[10] = phn_m
    vec[11] = slp_s
    vec[12] = slp_m
    vec[13] = trs_s
    vec[14] = 1.0  # slot_observed
    return act_id, vec


def _find_causal_event_at(
    slot_time: datetime,
    anchor_time: datetime,
    events: Sequence[CanonicalEvent],
    event_starts: Sequence[datetime],
) -> CanonicalEvent | None:
    """
    Find the latest event active at or just before slot_time, strictly bounded
    by slot_time <= anchor_time and event.start_time <= slot_time.
    """
    if slot_time > anchor_time:
        return None
    idx = bisect.bisect_right(event_starts, slot_time) - 1
    while idx >= 0:
        cand = events[idx]
        if cand.start_time <= slot_time <= cand.end_time and cand.end_time <= anchor_time:
            return cand
        if cand.end_time < slot_time:
            break
        idx -= 1
    return None


def build_three_clock_samples(
    target_events: Sequence[CanonicalEvent],
    history_events: Sequence[CanonicalEvent],
    vocab: ActivityVocabulary,
    scaler: NumericalFeatureScaler,
    config: ChronoSelfConfig,
) -> ThreeClockSampleSet:
    """
    Build Three-Clock samples for consecutive transitions (e_i -> e_{i+1}) in target_events.

    `history_events` can include prior splits (e.g., train history when building val/test
    windows) while causal lookups strictly forbid reading any event after anchor_time.
    """
    ordered_targets = sorted(target_events, key=lambda e: (e.user_id, e.start_time, e.end_time))
    history_by_user: dict[str, list[CanonicalEvent]] = {}
    starts_by_user: dict[str, list[datetime]] = {}
    for ev in sorted(history_events, key=lambda e: (e.user_id, e.start_time, e.end_time)):
        history_by_user.setdefault(ev.user_id, []).append(ev)
        starts_by_user.setdefault(ev.user_id, []).append(ev.start_time)

    L_H = config.hourly_window_steps
    L_D = config.daily_history_days
    L_W = config.weekly_history_weeks
    slot_delta = timedelta(minutes=config.slot_minutes)

    h_ids, h_feats = [], []
    d_ids, d_feats = [], []
    w_ids, w_feats = [], []
    y_act, y_start, y_dur, trusts, anchors = [], [], [], [], []

    for idx in range(len(ordered_targets) - 1):
        cur_ev = ordered_targets[idx]
        nxt_ev = ordered_targets[idx + 1]
        if cur_ev.user_id != nxt_ev.user_id:
            continue

        anchor = cur_ev.end_time
        user_hist = history_by_user.get(cur_ev.user_id, [])
        user_starts = starts_by_user.get(cur_ev.user_id, [])

        # Branch 1: Hourly Clock (L_H steps ending at anchor)
        ha_row = np.zeros(L_H, dtype=np.int64)
        hf_row = np.zeros((L_H, CONTINUOUS_FEATURE_DIM), dtype=np.float32)
        for step in range(L_H):
            t_slot = anchor - slot_delta * (L_H - 1 - step)
            ev = _find_causal_event_at(t_slot, anchor, user_hist, user_starts)
            aid, vec = _slot_vector(t_slot, ev, vocab, scaler)
            ha_row[step] = aid
            hf_row[step] = vec

        # Branch 2: Daily Clock (same time-of-day across past L_D days, oldest -> newest)
        da_row = np.zeros(L_D, dtype=np.int64)
        df_row = np.zeros((L_D, CONTINUOUS_FEATURE_DIM), dtype=np.float32)
        for d_idx in range(L_D):
            days_back = L_D - d_idx
            t_slot = anchor - timedelta(days=days_back)
            ev = _find_causal_event_at(t_slot, anchor, user_hist, user_starts)
            aid, vec = _slot_vector(t_slot, ev, vocab, scaler)
            da_row[d_idx] = aid
            df_row[d_idx] = vec

        # Branch 3: Weekly Clock (same weekday & time-of-day across past L_W weeks)
        wa_row = np.zeros(L_W, dtype=np.int64)
        wf_row = np.zeros((L_W, CONTINUOUS_FEATURE_DIM), dtype=np.float32)
        for w_idx in range(L_W):
            weeks_back = L_W - w_idx
            t_slot = anchor - timedelta(weeks=weeks_back)
            ev = _find_causal_event_at(t_slot, anchor, user_hist, user_starts)
            aid, vec = _slot_vector(t_slot, ev, vocab, scaler)
            wa_row[w_idx] = aid
            wf_row[w_idx] = vec

        start_offset = max(0.0, (nxt_ev.start_time - anchor).total_seconds() / 60.0)
        duration = max(0.0, nxt_ev.duration_minutes)

        h_ids.append(ha_row)
        h_feats.append(hf_row)
        d_ids.append(da_row)
        d_feats.append(df_row)
        w_ids.append(wa_row)
        w_feats.append(wf_row)
        y_act.append(vocab.encode(nxt_ev.activity_label))
        y_start.append(start_offset)
        y_dur.append(duration)
        trusts.append(cur_ev.sensor_trust.overall_trust_score)
        anchors.append(anchor)

    if not y_act:
        return ThreeClockSampleSet(
            hourly_act_ids=np.zeros((0, L_H), dtype=np.int64),
            hourly_feats=np.zeros((0, L_H, CONTINUOUS_FEATURE_DIM), dtype=np.float32),
            daily_act_ids=np.zeros((0, L_D), dtype=np.int64),
            daily_feats=np.zeros((0, L_D, CONTINUOUS_FEATURE_DIM), dtype=np.float32),
            weekly_act_ids=np.zeros((0, L_W), dtype=np.int64),
            weekly_feats=np.zeros((0, L_W, CONTINUOUS_FEATURE_DIM), dtype=np.float32),
            target_activity_id=np.zeros((0,), dtype=np.int64),
            target_start_offset_min=np.zeros((0,), dtype=np.float32),
            target_duration_min=np.zeros((0,), dtype=np.float32),
            anchor_trust_scores=np.zeros((0,), dtype=np.float32),
            anchor_timestamps=[],
        )

    return ThreeClockSampleSet(
        hourly_act_ids=np.stack(h_ids),
        hourly_feats=np.stack(h_feats),
        daily_act_ids=np.stack(d_ids),
        daily_feats=np.stack(d_feats),
        weekly_act_ids=np.stack(w_ids),
        weekly_feats=np.stack(w_feats),
        target_activity_id=np.array(y_act, dtype=np.int64),
        target_start_offset_min=np.array(y_start, dtype=np.float32),
        target_duration_min=np.array(y_dur, dtype=np.float32),
        anchor_trust_scores=np.array(trusts, dtype=np.float32),
        anchor_timestamps=anchors,
    )
