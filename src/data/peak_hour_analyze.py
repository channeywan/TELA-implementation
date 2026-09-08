import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from collections import defaultdict
import matplotlib.pyplot as plt
import logging
import joblib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import DirConfig, DataConfig, WarehouseConfig, TestConfig
from data.utils import iterate_first_day, get_circular_trace
from data.loader import DiskDataLoader
from visualization.plotter import TelaPlotter
logger = logging.getLogger(__name__)

def analyze_peak_hours(df: pd.DataFrame, disks_trace: dict, window_length: str):
    peak_hour_counts = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int)))
    valley_hour_counts = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int)))
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"处理 {window_length}"):
        disk_id = row['disk_ID']
        cluster_index = row['cluster_index']
        week_bandwidth = get_circular_trace(disks_trace[cluster_index][disk_id], iterate_first_day(
            disks_trace[cluster_index][disk_id]["timestamp"]), 288*7)
        if week_bandwidth is None:
            continue
        shifted_bandwidth = np.roll(week_bandwidth, -12)
        week_df = pd.DataFrame({
            'datetime': pd.date_range(start='2023-05-09 00:00:00', periods=len(week_bandwidth), freq='5min'),
            'bandwidth': shifted_bandwidth
        }).set_index('datetime')
        daily_peak_timestamps = week_df['bandwidth'].resample(f'{window_length}').mean().resample('D').apply(
            lambda x: x.idxmax() if (not x.empty and x.max() > x.mean()*1.1) else pd.NaT
        )
        daily_valley_timestamps = week_df['bandwidth'].resample(f'{window_length}').mean().resample('D').apply(
            lambda x: x.idxmin() if (not x.empty and x.min() < x.mean()*0.9) else pd.NaT
        )
        daily_valley_timestamps = daily_valley_timestamps.dropna()
        valley_hours = daily_valley_timestamps.dt.hour
        for hour in valley_hours:
            valley_hour_counts[cluster_index][disk_id][hour] += 1
        # if daily_peak_timestamps.dropna().empty:
        #     daily_peak_timestamps = week_df['bandwidth'].resample(f'{window_length}').apply(lambda x: x.max() if (not x.empty and x.max() > x.mean()*1.1) else np.nan).resample('D').apply(
        #         lambda x: x.idxmax() if (not x.empty and x.max() > 0) else pd.NaT)
        daily_peak_timestamps = daily_peak_timestamps.dropna()
        peak_hours = daily_peak_timestamps.dt.hour
        for hour in peak_hours:
            peak_hour_counts[cluster_index][disk_id][hour] += 1
    return peak_hour_counts, valley_hour_counts


def peak_hour_frequency():
    disks_trace = DiskDataLoader().load_all_trace()
    items = DiskDataLoader().load_selected_items()
    peak_hour_counts, valley_hour_counts = analyze_peak_hours(
        items, disks_trace, window_length='6h')
    save_dir = os.path.join(DirConfig.TEMP_DIR, 'peak_valley_analyze')
    os.makedirs(save_dir, exist_ok=True)
    # with open(os.path.join(save_dir, 'peak_hour_counts.csv'), 'w') as f:
    #     for cluster_index, disk_dict in peak_hour_counts.items():
    #         for disk_id, hour_dict in disk_dict.items():
    #             f.write(f"{cluster_index},{disk_id}\n")
    #     logger.info(
    #         f"peak_hour_counts saved to {os.path.join(save_dir, 'peak_hour_counts.csv')}")
    frequently_peak_hours_ratio = []
    frequently_valley_hours_ratio = []
    for disk_dict in peak_hour_counts.values():
        for hour_dict in disk_dict.values():
            frequently_peak_hours_ratio.append(
                np.max(np.array(list(hour_dict.values())))/np.sum(np.array(list(hour_dict.values()))))
    for disk_dict in valley_hour_counts.values():
        for hour_dict in disk_dict.values():
            frequently_valley_hours_ratio.append(
                np.max(np.array(list(hour_dict.values())))/np.sum(np.array(list(hour_dict.values()))))
    frequently_peak_hours_ratio = np.array(frequently_peak_hours_ratio)
    frequently_valley_hours_ratio = np.array(frequently_valley_hours_ratio)
    np.savetxt(os.path.join(save_dir, 'frequently_peak_hours_ratio.txt'),
               frequently_peak_hours_ratio, delimiter=',')
    np.savetxt(os.path.join(save_dir, 'frequently_valley_hours_ratio.txt'),
               frequently_valley_hours_ratio, delimiter=',')
    TelaPlotter().plot_figure_2(frequently_peak_hours_ratio,
                                frequently_valley_hours_ratio, save_dir=save_dir)


def plot_all_disks_peak_hour_distribution(peak_hour_counts: dict, window_length: str):
    output_dir = os.path.join(
        TestConfig.TEST_DIR, 'peak_hour_distribution', window_length)
    os.makedirs(output_dir, exist_ok=True)
    for cluster_index, disk_dict in peak_hour_counts.items():
        os.makedirs(os.path.join(
            output_dir, f'{cluster_index}'), exist_ok=True)
        for disk_id, hour_dict in disk_dict.items():
            counts_list = [hour_dict.get(hour, 0) for hour in range(24)]
            plt.bar(range(24), counts_list)
            plt.xlabel('Hour')
            plt.ylabel('Count')
            plt.title(f'{cluster_index} {disk_id} Peak Hour Distribution')
            plt.savefig(os.path.join(output_dir, f'{cluster_index}', f'{disk_id}.png'),
                        dpi=300, bbox_inches='tight')
            plt.close()
if __name__ == "__main__":
    peak_hour_frequency()