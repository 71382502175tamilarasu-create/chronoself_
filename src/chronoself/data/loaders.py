"""Dataset adapters for CASAS Smart Home and ExtraSensory public datasets.

Only columns/modalities genuinely present in each source are populated;
absent modalities remain None rather than being fabricated.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
import pandas as pd

from chronoself.data.schema import CanonicalEvent, DatasetSource
from chronoself.features.sensor_trust import ModalityObservation, SensorTrustEvaluator


def _parse_casas_timestamp(date_str: str, time_str: str) -> Optional[datetime]:
    """Parse CASAS date + time tokens into UTC datetime."""
    raw = f"{date_str} {time_str}"
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


CASAS_SHARED_ACTIVITY_MAP: dict[str, str] = {
    "Sleep": "Sleeping",
    "Kitchen_Activity": "Meal_Preparation",
    "Desk_Activity": "Work",
    "Dining_Rm_Activity": "Eating",
    "Watch_TV": "Relax",
    "Read": "Relax",
    "Chores": "Housekeeping",
    "Master_Bedroom_Activity": "Sleeping",
}


def load_casas_file(
    file_path: Path,
    user_id: str = "casas_resident_1",
    sensor_room_map: Optional[dict[str, str]] = None,
    label_map: Optional[dict[str, str]] = None,
    trust_evaluator: Optional[SensorTrustEvaluator] = None,
) -> list[CanonicalEvent]:
    """
    Load a WSU CASAS annotated sensor log (e.g. Aruba) into CanonicalEvent episodes.

    Expected line format:
        YYYY-MM-DD HH:MM:SS(.ffffff) <SENSOR_ID> <STATE> [<ACTIVITY> [begin|end]]
    """
    evaluator = trust_evaluator or SensorTrustEvaluator()
    room_map = sensor_room_map or {}
    act_map = label_map or {}
    events: list[CanonicalEvent] = []

    active_activity: Optional[str] = None
    active_start: Optional[datetime] = None
    active_sensors: list[str] = []
    active_motion_ons = 0
    prev_episode_end: Optional[datetime] = None
    bad_timestamp_seen = False
    episode_idx = 0

    def _emit_episode(
        label: str,
        start_dt: datetime,
        end_dt: datetime,
        sensors: list[str],
        motion_ons: int,
        unclosed: bool,
    ) -> None:
        nonlocal episode_idx, prev_episode_end
        if end_dt < start_dt:
            end_dt = start_dt

        duration_min = max(1.0 / 60.0, (end_dt - start_dt).total_seconds() / 60.0)
        movement_rate = motion_ons / duration_min if sensors else None

        primary_sensor = max(set(sensors), key=sensors.count) if sensors else None
        coarse_loc = room_map.get(primary_sensor, primary_sensor) if primary_sensor else None

        gap_min = 0.0
        if prev_episode_end is not None:
            gap_min = max(0.0, (start_dt - prev_episode_end).total_seconds() / 60.0)

        trust = evaluator.score_observation(
            DatasetSource.CASAS,
            ModalityObservation(
                timestamp_valid=not bad_timestamp_seen,
                gap_from_prev_minutes=gap_min,
                location_present=coarse_loc is not None,
                movement_value=movement_rate,
                phone_ratio=None,      # CASAS has no phone usage sensor
                sleep_indicator=None,  # CASAS has no dedicated sleep hardware sensor
                unclosed_episode=unclosed,
            ),
        )
        episode_idx += 1
        events.append(
            CanonicalEvent(
                event_id=f"{user_id}_casas_{episode_idx:06d}",
                user_id=user_id,
                dataset=DatasetSource.CASAS,
                start_time=start_dt,
                end_time=end_dt,
                activity_label=label,
                is_unknown_activity=(label.upper() == "UNKNOWN"),
                coarse_location=coarse_loc,
                phone_usage_ratio=None,
                sleep_indicator=None,
                movement_intensity=round(movement_rate, 4) if movement_rate is not None else None,
                sensor_trust=trust,
                consented=True,
            )
        )
        prev_episode_end = end_dt

    with Path(file_path).open("r", encoding="utf-8", errors="replace") as f:
        last_valid_dt: Optional[datetime] = None
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue

            ts = _parse_casas_timestamp(parts[0], parts[1])
            if ts is None:
                bad_timestamp_seen = True
                continue
            last_valid_dt = ts

            sensor_id = parts[2]
            state = parts[3].upper()
            raw_label = parts[4] if len(parts) >= 5 else None
            label = act_map.get(raw_label, raw_label) if raw_label else None
            boundary = parts[5].lower() if len(parts) >= 6 else None

            is_motion_on = sensor_id.startswith("M") and state == "ON"

            if label and boundary == "begin":
                if active_activity is not None and active_start is not None:
                    # Previous episode never saw an explicit 'end'
                    _emit_episode(
                        active_activity,
                        active_start,
                        ts,
                        active_sensors,
                        active_motion_ons,
                        unclosed=True,
                    )
                active_activity = label
                active_start = ts
                active_sensors = [sensor_id]
                active_motion_ons = 1 if is_motion_on else 0
            elif label and boundary == "end":
                if active_activity == label and active_start is not None:
                    active_sensors.append(sensor_id)
                    if is_motion_on:
                        active_motion_ons += 1
                    _emit_episode(
                        active_activity,
                        active_start,
                        ts,
                        active_sensors,
                        active_motion_ons,
                        unclosed=False,
                    )
                    active_activity = None
                    active_start = None
                    active_sensors = []
                    active_motion_ons = 0
                    bad_timestamp_seen = False
            elif label and boundary is None:
                # Line-level annotated CASAS format (no explicit begin/end token)
                if active_activity is None:
                    active_activity = label
                    active_start = ts
                    active_sensors = [sensor_id]
                    active_motion_ons = 1 if is_motion_on else 0
                elif active_activity == label:
                    active_sensors.append(sensor_id)
                    if is_motion_on:
                        active_motion_ons += 1
                else:
                    _emit_episode(
                        active_activity,
                        active_start,
                        ts,
                        active_sensors,
                        active_motion_ons,
                        unclosed=False,
                    )
                    active_activity = label
                    active_start = ts
                    active_sensors = [sensor_id]
                    active_motion_ons = 1 if is_motion_on else 0
                    bad_timestamp_seen = False
            elif active_activity is not None:
                active_sensors.append(sensor_id)
                if is_motion_on:
                    active_motion_ons += 1

        if active_activity is not None and active_start is not None and last_valid_dt is not None:
            _emit_episode(
                active_activity,
                active_start,
                last_valid_dt,
                active_sensors,
                active_motion_ons,
                unclosed=True,
            )

    return events


_EXTRASENSORY_ACTIVITY_PRIORITY: tuple[tuple[str, str], ...] = (
    ("label:SLEEPING", "Sleeping"),
    ("label:EATING", "Eating"),
    ("label:COOKING", "Cooking"),
    ("label:COMPUTER_WORK", "Computer_Work"),
    ("label:FIX_walking", "Walking"),
    ("label:FIX_running", "Running"),
    ("label:SITTING", "Sitting"),
    ("label:OR_standing", "Standing"),
    ("label:LYING_DOWN", "Lying_Down"),
)


def _extract_extrasensory_location(row: pd.Series) -> Optional[str]:
    for col, loc_name in (
        ("label:LOC_home", "Home"),
        ("label:LOC_main_workplace", "Workplace"),
        ("label:IN_A_CAR", "In_Car"),
        ("label:ON_A_BUS", "On_Bus"),
        ("label:OR_indoors", "Indoors"),
        ("label:OR_outdoors", "Outdoors"),
    ):
        if col in row.index and pd.notna(row[col]) and float(row[col]) >= 0.5:
            return loc_name
    return None


def _extract_extrasensory_activity(row: pd.Series) -> str:
    for col, label in _EXTRASENSORY_ACTIVITY_PRIORITY:
        if col in row.index and pd.notna(row[col]) and float(row[col]) >= 0.5:
            return label
    return "UNKNOWN"


def load_extrasensory_csv(
    csv_path: Path,
    user_id: str,
    max_step_gap_minutes: float = 5.0,
    trust_evaluator: Optional[SensorTrustEvaluator] = None,
) -> list[CanonicalEvent]:
    """
    Load a UCSD ExtraSensory per-user CSV file into CanonicalEvent episodes.

    Merges contiguous 1-minute windows sharing the same primary activity label
    while preserving genuine NaN sensor dropout into SensorModalityQuality.
    """
    evaluator = trust_evaluator or SensorTrustEvaluator()
    df = pd.read_csv(csv_path)
    if "timestamp" not in df.columns:
        raise ValueError(f"ExtraSensory CSV {csv_path} is missing required 'timestamp' column")

    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if df.empty:
        return []

    events: list[CanonicalEvent] = []
    phone_cols = [c for c in df.columns if c.startswith("phone_state:")]
    acc_col = next(
        (c for c in ("raw_acc:magnitude_stats:mean", "proc_gyro:magnitude_stats:mean") if c in df.columns),
        None,
    )

    cur_label: Optional[str] = None
    cur_start: Optional[datetime] = None
    cur_end: Optional[datetime] = None
    cur_locs: list[str] = []
    cur_movs: list[float] = []
    cur_phones: list[float] = []
    cur_sleeps: list[float] = []
    prev_end: Optional[datetime] = None
    ep_idx = 0

    def _flush() -> None:
        nonlocal ep_idx, prev_end
        if cur_label is None or cur_start is None or cur_end is None:
            return
        loc = max(set(cur_locs), key=cur_locs.count) if cur_locs else None
        mov = sum(cur_movs) / len(cur_movs) if cur_movs else None
        phone = sum(cur_phones) / len(cur_phones) if cur_phones else None
        sleep = sum(cur_sleeps) / len(cur_sleeps) if cur_sleeps else None

        gap_min = 0.0
        if prev_end is not None:
            gap_min = max(0.0, (cur_start - prev_end).total_seconds() / 60.0)

        trust = evaluator.score_observation(
            DatasetSource.EXTRASENSORY,
            ModalityObservation(
                timestamp_valid=True,
                gap_from_prev_minutes=gap_min,
                location_present=loc is not None,
                movement_value=mov,
                phone_ratio=phone,
                sleep_indicator=sleep,
            ),
        )
        ep_idx += 1
        events.append(
            CanonicalEvent(
                event_id=f"{user_id}_es_{ep_idx:06d}",
                user_id=user_id,
                dataset=DatasetSource.EXTRASENSORY,
                start_time=cur_start,
                end_time=cur_end,
                activity_label=cur_label,
                is_unknown_activity=(cur_label == "UNKNOWN"),
                coarse_location=loc,
                phone_usage_ratio=round(phone, 4) if phone is not None else None,
                sleep_indicator=round(sleep, 4) if sleep is not None else None,
                movement_intensity=round(mov, 4) if mov is not None else None,
                sensor_trust=trust,
                consented=True,
            )
        )
        prev_end = cur_end

    for _, row in df.iterrows():
        ts = datetime.fromtimestamp(float(row["timestamp"]), tz=timezone.utc)
        row_end = ts + timedelta(minutes=1)
        label = _extract_extrasensory_activity(row)
        loc = _extract_extrasensory_location(row)

        mov: Optional[float] = None
        if acc_col is not None and pd.notna(row[acc_col]):
            mov = max(0.0, float(row[acc_col]))

        phone: Optional[float] = None
        if phone_cols:
            vals = [float(row[c]) for c in phone_cols if pd.notna(row[c])]
            if vals:
                phone = max(0.0, min(1.0, sum(vals) / len(vals)))

        sleep: Optional[float] = None
        if "label:SLEEPING" in row.index and pd.notna(row["label:SLEEPING"]):
            sleep = max(0.0, min(1.0, float(row["label:SLEEPING"])))

        continues = (
            cur_label == label
            and cur_end is not None
            and (ts - cur_end).total_seconds() / 60.0 <= max_step_gap_minutes
        )
        if not continues:
            _flush()
            cur_label = label
            cur_start = ts
            cur_end = row_end
            cur_locs = [loc] if loc is not None else []
            cur_movs = [mov] if mov is not None else []
            cur_phones = [phone] if phone is not None else []
            cur_sleeps = [sleep] if sleep is not None else []
        else:
            cur_end = row_end
            if loc is not None:
                cur_locs.append(loc)
            if mov is not None:
                cur_movs.append(mov)
            if phone is not None:
                cur_phones.append(phone)
            if sleep is not None:
                cur_sleeps.append(sleep)

    _flush()
    return events


_STUDENTLIFE_ACTIVITY_MAP: dict[int, str] = {
    0: "Stationary",
    1: "Walking",
    2: "Running",
    3: "UNKNOWN",
}


def _load_interval_csv(path: Path) -> list[tuple[float, float]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "start" not in df.columns or "end" not in df.columns:
        return []
    df = df.dropna(subset=["start", "end"])
    return [(float(r["start"]), float(r["end"])) for _, r in df.iterrows()]


def _in_any_interval(ts_epoch: float, intervals: list[tuple[float, float]]) -> bool:
    for s, e in intervals:
        if s <= ts_epoch <= e:
            return True
    return False


def load_studentlife_dir(
    sensing_root: Path,
    student_uid: str = "u00",
    max_step_gap_minutes: float = 5.0,
    trust_evaluator: Optional[SensorTrustEvaluator] = None,
) -> list[CanonicalEvent]:
    """
    Load Dartmouth StudentLife sensing-only tables for one student UID.

    Reads sensing/activity/activity_<uid>.csv and optional sensing/phonelock,
    sensing/dark, and sensing/wifi_location tables. Explicitly ignores survey/
    mental-health data to satisfy ethics constraints.
    """
    evaluator = trust_evaluator or SensorTrustEvaluator()
    root = Path(sensing_root)
    # Support passing either the dataset root containing sensing/ or sensing/ itself
    sensing_dir = root / "sensing" if (root / "sensing").is_dir() else root

    act_file = sensing_dir / "activity" / f"activity_{student_uid}.csv"
    if not act_file.exists():
        raise FileNotFoundError(f"StudentLife activity file not found: {act_file}")

    act_df = pd.read_csv(act_file)
    act_df.columns = [c.strip().lower() for c in act_df.columns]
    if "timestamp" not in act_df.columns or "activity inference" not in act_df.columns:
        raise ValueError(f"Unexpected StudentLife activity columns in {act_file}: {list(act_df.columns)}")

    act_df = act_df.dropna(subset=["timestamp", "activity inference"]).sort_values("timestamp")
    if act_df.empty:
        return []

    lock_intervals = _load_interval_csv(sensing_dir / "phonelock" / f"phonelock_{student_uid}.csv")
    dark_intervals = _load_interval_csv(sensing_dir / "dark" / f"dark_{student_uid}.csv")
    has_lock = len(lock_intervals) > 0
    has_dark = len(dark_intervals) > 0

    wifi_file = sensing_dir / "wifi_location" / f"wifi_location_{student_uid}.csv"
    wifi_times: list[tuple[float, str]] = []
    if wifi_file.exists():
        wdf = pd.read_csv(wifi_file)
        wdf.columns = [c.strip().lower() for c in wdf.columns]
        if "time" in wdf.columns and "location" in wdf.columns:
            wdf = wdf.dropna(subset=["time", "location"]).sort_values("time")
            wifi_times = [(float(r["time"]), str(r["location"]).strip()) for _, r in wdf.iterrows()]

    events: list[CanonicalEvent] = []
    cur_label: Optional[str] = None
    cur_start: Optional[datetime] = None
    cur_end: Optional[datetime] = None
    cur_movs: list[float] = []
    cur_phones: list[float] = []
    cur_sleeps: list[float] = []
    cur_locs: list[str] = []
    prev_end: Optional[datetime] = None
    ep_idx = 0
    wifi_idx = 0

    def _flush() -> None:
        nonlocal ep_idx, prev_end
        if cur_label is None or cur_start is None or cur_end is None:
            return
        loc = max(set(cur_locs), key=cur_locs.count) if cur_locs else None
        mov = sum(cur_movs) / len(cur_movs) if cur_movs else None
        phone = sum(cur_phones) / len(cur_phones) if cur_phones else None
        sleep = sum(cur_sleeps) / len(cur_sleeps) if cur_sleeps else None
        gap_min = max(0.0, (cur_start - prev_end).total_seconds() / 60.0) if prev_end else 0.0

        trust = evaluator.score_observation(
            DatasetSource.STUDENTLIFE,
            ModalityObservation(
                timestamp_valid=True,
                gap_from_prev_minutes=gap_min,
                location_present=loc is not None,
                movement_value=mov,
                phone_ratio=phone,
                sleep_indicator=sleep,
            ),
        )
        ep_idx += 1
        events.append(
            CanonicalEvent(
                event_id=f"{student_uid}_sl_{ep_idx:06d}",
                user_id=student_uid,
                dataset=DatasetSource.STUDENTLIFE,
                start_time=cur_start,
                end_time=cur_end,
                activity_label=cur_label,
                is_unknown_activity=(cur_label == "UNKNOWN"),
                coarse_location=loc,
                phone_usage_ratio=round(phone, 4) if phone is not None else None,
                sleep_indicator=round(sleep, 4) if sleep is not None else None,
                movement_intensity=round(mov, 4) if mov is not None else None,
                sensor_trust=trust,
                consented=True,
            )
        )
        prev_end = cur_end

    for _, row in act_df.iterrows():
        epoch = float(row["timestamp"])
        ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
        row_end = ts + timedelta(minutes=1)
        code = int(float(row["activity inference"]))
        label = _STUDENTLIFE_ACTIVITY_MAP.get(code, "UNKNOWN")
        mov_val = float(code) if code in (0, 1, 2) else 0.5

        phone_val = (0.0 if _in_any_interval(epoch, lock_intervals) else 1.0) if has_lock else None
        sleep_val = (1.0 if (_in_any_interval(epoch, dark_intervals) and code == 0) else 0.0) if has_dark else None

        loc_val: Optional[str] = None
        if wifi_times:
            while wifi_idx + 1 < len(wifi_times) and wifi_times[wifi_idx + 1][0] <= epoch:
                wifi_idx += 1
            if abs(wifi_times[wifi_idx][0] - epoch) <= 1800.0:
                loc_val = wifi_times[wifi_idx][1]

        continues = (
            cur_label == label
            and cur_end is not None
            and (ts - cur_end).total_seconds() / 60.0 <= max_step_gap_minutes
        )
        if not continues:
            _flush()
            cur_label = label
            cur_start = ts
            cur_end = row_end
            cur_movs = [mov_val]
            cur_phones = [phone_val] if phone_val is not None else []
            cur_sleeps = [sleep_val] if sleep_val is not None else []
            cur_locs = [loc_val] if loc_val is not None else []
        else:
            cur_end = row_end
            cur_movs.append(mov_val)
            if phone_val is not None:
                cur_phones.append(phone_val)
            if sleep_val is not None:
                cur_sleeps.append(sleep_val)
            if loc_val is not None:
                cur_locs.append(loc_val)

    _flush()
    return events
