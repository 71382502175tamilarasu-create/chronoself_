"""Zero-leakage chronological train/validation/test splitting."""

from __future__ import annotations

from datetime import timedelta
from typing import Iterable

from chronoself.config import ChronoSelfConfig
from chronoself.data.schema import CanonicalEvent, ChronologicalSplit


def compute_chronological_split(
    events: Iterable[CanonicalEvent],
    config: ChronoSelfConfig,
) -> ChronologicalSplit:
    """
    Derive strict non-overlapping time boundaries from sorted events.

    Splits by index quantile timestamps so train < val < test chronologically,
    preventing future observations from leaking into training or scaling.
    """
    ordered = sorted(events, key=lambda e: e.start_time)
    if len(ordered) < 4:
        raise ValueError("Need at least 4 events to create train/val/test chronological split")

    n = len(ordered)
    train_idx = max(1, min(n - 3, int(n * config.train_ratio)))
    val_idx = max(train_idx + 1, min(n - 2, int(n * (config.train_ratio + config.val_ratio))))

    train_start = ordered[0].start_time
    train_end = ordered[train_idx].start_time
    val_end = ordered[val_idx].start_time
    test_end = ordered[-1].end_time + timedelta(seconds=1)

    # Guard against duplicate boundary timestamps on dense bursts
    if train_end <= train_start:
        train_end = train_start + timedelta(seconds=1)
    if val_end <= train_end:
        val_end = train_end + timedelta(seconds=1)
    if test_end <= val_end:
        test_end = val_end + timedelta(seconds=1)

    return ChronologicalSplit(
        train_start=train_start,
        train_end=train_end,
        val_end=val_end,
        test_end=test_end,
    )


def partition_events(
    events: Iterable[CanonicalEvent],
    split: ChronologicalSplit,
) -> tuple[list[CanonicalEvent], list[CanonicalEvent], list[CanonicalEvent]]:
    """Partition events strictly by start_time into (train, val, test)."""
    train: list[CanonicalEvent] = []
    val: list[CanonicalEvent] = []
    test: list[CanonicalEvent] = []

    for ev in sorted(events, key=lambda e: e.start_time):
        if split.train_start <= ev.start_time < split.train_end:
            train.append(ev)
        elif split.train_end <= ev.start_time < split.val_end:
            val.append(ev)
        elif split.val_end <= ev.start_time <= split.test_end:
            test.append(ev)

    return train, val, test
