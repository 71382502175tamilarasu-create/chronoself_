"""Simple deterministic baselines for rigorous academic benchmarking."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np

from chronoself.data.windowing import ThreeClockSampleSet


@dataclass
class BaselinePredictions:
    """Standardized baseline outputs matching neural model evaluation contracts."""

    activity_probs: np.ndarray        # (N, C)
    pred_activity_ids: np.ndarray     # (N,)
    pred_start_offset_min: np.ndarray # (N,)
    pred_duration_min: np.ndarray     # (N,)


class SameTimeYesterdayBaseline:
    """
    Predicts the activity observed at the same time-of-day yesterday
    (last entry in daily_act_ids), falling back to global training mode.
    """

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.global_mode: int = 1 if num_classes > 1 else 0
        self.class_median_start: dict[int, float] = {}
        self.class_median_dur: dict[int, float] = {}
        self.global_median_start: float = 0.0
        self.global_median_dur: float = 30.0

    def fit(self, train_samples: ThreeClockSampleSet) -> "SameTimeYesterdayBaseline":
        if len(train_samples) == 0:
            return self
        counts = Counter(int(y) for y in train_samples.target_activity_id if y > 0)
        if counts:
            self.global_mode = counts.most_common(1)[0][0]

        self.global_median_start = float(np.median(train_samples.target_start_offset_min))
        self.global_median_dur = float(np.median(train_samples.target_duration_min))

        by_class_start: dict[int, list[float]] = defaultdict(list)
        by_class_dur: dict[int, list[float]] = defaultdict(list)
        for y, s, d in zip(
            train_samples.target_activity_id,
            train_samples.target_start_offset_min,
            train_samples.target_duration_min,
        ):
            by_class_start[int(y)].append(float(s))
            by_class_dur[int(y)].append(float(d))

        for cid, vals in by_class_start.items():
            self.class_median_start[cid] = float(np.median(vals))
            self.class_median_dur[cid] = float(np.median(by_class_dur[cid]))
        return self

    def predict(self, samples: ThreeClockSampleSet) -> BaselinePredictions:
        n = len(samples)
        probs = np.zeros((n, self.num_classes), dtype=np.float32)
        pred_ids = np.zeros(n, dtype=np.int64)
        pred_start = np.zeros(n, dtype=np.float32)
        pred_dur = np.zeros(n, dtype=np.float32)

        for i in range(n):
            # daily_act_ids is ordered oldest -> yesterday (-1)
            yest = int(samples.daily_act_ids[i, -1]) if samples.daily_act_ids.shape[1] > 0 else 0
            if yest <= 0:
                # Try any recent non-zero daily slot before falling back to global mode
                nonzero = [int(x) for x in samples.daily_act_ids[i] if x > 0]
                chosen = nonzero[-1] if nonzero else self.global_mode
                conf = 0.45 if nonzero else 0.25
            else:
                chosen = yest
                conf = 0.70

            chosen = min(chosen, self.num_classes - 1)
            pred_ids[i] = chosen
            remainder = (1.0 - conf) / max(1, self.num_classes - 1)
            probs[i, :] = remainder
            probs[i, chosen] = conf
            pred_start[i] = self.class_median_start.get(chosen, self.global_median_start)
            pred_dur[i] = self.class_median_dur.get(chosen, self.global_median_dur)

        return BaselinePredictions(probs, pred_ids, pred_start, pred_dur)


class TimeSlotFrequencyBaseline:
    """Predicts the most frequent training activity for the same hour-of-day."""

    def __init__(self, num_classes: int) -> None:
        self.num_classes = num_classes
        self.hour_probs: dict[int, np.ndarray] = {}
        self.global_probs: np.ndarray = np.full(num_classes, 1.0 / max(1, num_classes), dtype=np.float32)
        self.hour_median_start: dict[int, float] = {}
        self.hour_median_dur: dict[int, float] = {}
        self.global_median_start: float = 0.0
        self.global_median_dur: float = 30.0

    def fit(self, train_samples: ThreeClockSampleSet) -> "TimeSlotFrequencyBaseline":
        if len(train_samples) == 0:
            return self
        global_counts = np.zeros(self.num_classes, dtype=np.float32)
        hour_counts: dict[int, np.ndarray] = defaultdict(
            lambda: np.zeros(self.num_classes, dtype=np.float32)
        )
        hour_starts: dict[int, list[float]] = defaultdict(list)
        hour_durs: dict[int, list[float]] = defaultdict(list)

        for ts, y, s, d in zip(
            train_samples.anchor_timestamps,
            train_samples.target_activity_id,
            train_samples.target_start_offset_min,
            train_samples.target_duration_min,
        ):
            h = ts.hour
            yi = int(y)
            if 0 <= yi < self.num_classes:
                global_counts[yi] += 1.0
                hour_counts[h][yi] += 1.0
            hour_starts[h].append(float(s))
            hour_durs[h].append(float(d))

        if global_counts.sum() > 0:
            self.global_probs = global_counts / global_counts.sum()
        self.global_median_start = float(np.median(train_samples.target_start_offset_min))
        self.global_median_dur = float(np.median(train_samples.target_duration_min))

        for h, cnts in hour_counts.items():
            # Laplace-smoothed empirical probabilities
            smoothed = cnts + 0.5
            self.hour_probs[h] = (smoothed / smoothed.sum()).astype(np.float32)
            self.hour_median_start[h] = float(np.median(hour_starts[h]))
            self.hour_median_dur[h] = float(np.median(hour_durs[h]))
        return self

    def predict(self, samples: ThreeClockSampleSet) -> BaselinePredictions:
        n = len(samples)
        probs = np.zeros((n, self.num_classes), dtype=np.float32)
        pred_ids = np.zeros(n, dtype=np.int64)
        pred_start = np.zeros(n, dtype=np.float32)
        pred_dur = np.zeros(n, dtype=np.float32)

        for i, ts in enumerate(samples.anchor_timestamps):
            h = ts.hour
            p = self.hour_probs.get(h, self.global_probs)
            probs[i] = p
            pred_ids[i] = int(np.argmax(p))
            pred_start[i] = self.hour_median_start.get(h, self.global_median_start)
            pred_dur[i] = self.hour_median_dur.get(h, self.global_median_dur)

        return BaselinePredictions(probs, pred_ids, pred_start, pred_dur)
