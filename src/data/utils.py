import numpy as np
import pandas as pd
import logging
from typing import Optional
logger = logging.getLogger(__name__)


def iterate_first_day(timestamps: pd.Series) -> int:
    """
    计算第一周第一天的行数
    """
    target_time = "2023-05-09 00:00:00"
    target_time = pd.to_datetime(target_time)
    line_len = -1
    for timestamp in timestamps:
        line_len += 1
        if timestamp.weekday() == target_time.weekday() and timestamp.time() == target_time.time():
            return line_len
    raise ValueError(
        f"failed to find first-day timestamp with weekday={target_time.weekday()} "
        f"and time={target_time.time()}"
    )


def get_circular_trace(disk_trace: pd.DataFrame, trace_len: int) -> Optional[np.ndarray]:
    """
    return :ndarray, shape(trace_len, 2), columns=[bandwidth, IOPS]
    """
    begin_line = iterate_first_day(disk_trace["timestamp"])
    if begin_line < 0 or begin_line >= len(disk_trace):
        raise ValueError(
            f"begin_line out of range: begin_line={begin_line}, trace_length={len(disk_trace)}"
        )

    timestamps = disk_trace["timestamp"]
    last_timestamp = timestamps.iloc[-1]
    target_timestamp = last_timestamp + pd.Timedelta("5 min")
    target_weekday = target_timestamp.weekday()
    target_time = target_timestamp.time()
    all_weekdays = timestamps.dt.weekday
    all_times = timestamps.dt.time
    mask_match = (all_weekdays == target_weekday) & (
        all_times == target_time)
    matches = np.where(mask_match)[0]
    if len(matches) == 0:
        return None
    start_index = matches[-1]
    base_trace = disk_trace.iloc[begin_line:][["bandwidth", "IOPS"]].to_numpy()
    append_trace = disk_trace.iloc[start_index:][["bandwidth", "IOPS"]].to_numpy()
    if len(append_trace) == 0:
        return None
    len_base = len(base_trace)

    if len_base >= trace_len:
        circular_trace = base_trace[:trace_len]
    else:
        len_needed = trace_len - len_base
        num_repeats = int(np.ceil(len_needed / len(append_trace)))
        padding = np.tile(append_trace, (num_repeats, 1))[:len_needed]
        circular_trace = np.concatenate([base_trace, padding], axis=0)
    return circular_trace.copy()
