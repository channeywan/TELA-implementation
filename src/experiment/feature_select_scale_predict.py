import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from algorithms.TIDAL import TIDAL
from data.loader import DiskDataLoader
import logging
from tqdm import tqdm
from collections import defaultdict
from config.settings import DataConfig, DirConfig, WarehouseConfig, TestConfig
from data.utils import iterate_first_day, get_circular_trace
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    max_error,
    explained_variance_score,
    r2_score,
    normalized_mutual_info_score
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OrdinalEncoder
import os
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, ParameterGrid, RandomizedSearchCV
import pickle
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s,File "%(pathname)s", line %(lineno)d, %(message)s',
    handlers=[
        logging.FileHandler('relevance_analysis.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
def analyze_peak_hours(df: pd.DataFrame, disks_trace: dict, window_length: str,shift_timestamp=-12):
    peak_hours_list = []
    valley_hours_list = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"处理 {window_length}"):
        disk_id = row['disk_ID']
        cluster_index = row['cluster_index']
        week_bandwidth = get_circular_trace(disks_trace[cluster_index][disk_id], iterate_first_day(
            disks_trace[cluster_index][disk_id]["timestamp"]), 288*7)
        if week_bandwidth is None:
            valley_hours_list.append(np.nan)
            peak_hours_list.append(np.nan)
            continue
        shifted_bandwidth = np.roll(week_bandwidth, shift_timestamp)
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
        # if daily_peak_timestamps.dropna().empty:
        #     daily_peak_timestamps = week_df['bandwidth'].resample(f'{window_length}').apply(lambda x: x.max() if (not x.empty and x.max() > x.mean()*1.1) else np.nan).resample('D').apply(
        #         lambda x: x.idxmax() if (not x.empty and x.max() > 0) else pd.NaT)
        daily_peak_timestamps = daily_peak_timestamps.dropna()
        if daily_valley_timestamps.empty:
            valley_hours_list.append(np.nan)
        else:
            valley_hours_list.append(daily_valley_timestamps.dt.hour.max())
            
        if daily_peak_timestamps.empty:
            peak_hours_list.append(np.nan)
        else:
            peak_hours_list.append(daily_peak_timestamps.dt.hour.max())
    df = df.copy() 
    df["valley_hour"] = valley_hours_list
    df["peak_hour"] = peak_hours_list
    return df
def train_random_forest_with_params(train_items, test_items, features):
    X_train = train_items[["business_type"]].copy()
    X_test = test_items[["business_type"]].copy()

    y_train = train_items["avg_bandwidth"]
    y_test = test_items["avg_bandwidth"]

    encoder = OrdinalEncoder(
        handle_unknown='use_encoded_value', unknown_value=-1)

    X_train[["business_type"]] = encoder.fit_transform(X_train[["business_type"]])
    X_test[["business_type"]] = encoder.transform(X_test[["business_type"]])

    # 1. 直接将确定好的超参数传入 RandomForestRegressor
    best_rf = RandomForestRegressor(
        bootstrap=False,
        max_depth=None,
        max_features='sqrt',
        min_samples_leaf=1,
        min_samples_split=2,
        n_estimators=338,
        random_state=42, # 保持与之前相同的随机种子以复现结果
        n_jobs=6,        # 你可以根据服务器配置调整这里的核心数
        verbose=0
    )

    # 2. 直接在训练集上拟合模型
    best_rf.fit(X_train, y_train)

    # 3. 提取特征重要性
    feature_names = X_train.columns.tolist()
    importances = best_rf.feature_importances_
    feature_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)

    logger.info("RandomForest Feature Importances:")
    logger.info(feature_imp_df)


    # 4. 在测试集上进行预测
    y_pred = best_rf.predict(X_test)
    y_pred = np.maximum(y_pred, 0)
    return y_test, y_pred
def evaluate_models(y_test, y_pred):
    logger.info(f"R² Score : {r2_score(y_test, y_pred):.6f}")
    logger.info(
        f"log R² Score : {r2_score(np.log1p(y_test), np.log1p(y_pred)):.6f}")
    logger.info(f"mean bandwidth : {np.mean(y_test):.6f}")

def analyze_feature_phase_nmi(window_length='6h', shift_timestamp=-12):
    """
    计算各特征与云盘负载相位之间的 NMI 相关性
    
    参数:
    df: 包含特征和相位标签的完整 DataFrame
    features: 数值型/配置型特征列表 (如 cpu, memory, capacity)
    phase_column: 已经计算好的相位列名 (例如里面的值是 1 到 n 的窗口编号)
    """
    
    all_features = ["disk_capacity", "vm_cpu", "vm_memory","disk_if_VIP", "disk_type", "volume_type", "business_type"]
    items,traces = DiskDataLoader().load_items_and_trace(DataConfig.CLUSTER_DIR_LIST)
    items_with_peak_valley = analyze_peak_hours(
        items, traces, window_length=window_length, shift_timestamp=shift_timestamp)
    df=items_with_peak_valley[all_features+["peak_hour", "valley_hour"]].copy()
    df=df.dropna(subset=["peak_hour", "valley_hour"])
    peak_nmi_scores = []
    valley_nmi_scores = []
    for col in all_features:
        # 提取特征列和目标相位列，自动处理可能存在的缺失值（如果需要的话，可以在这里 fillna）
        feature_data = df[col]
        peak_hours = df["peak_hour"]
        valley_hours = df["valley_hour"]
        peak_nmi_scores.append(normalized_mutual_info_score(feature_data, peak_hours))
        valley_nmi_scores.append(normalized_mutual_info_score(feature_data, valley_hours))
    nmi_df = pd.DataFrame({
        'Feature': all_features,
        'peak_NMI_Score': peak_nmi_scores,
        'valley_NMI_Score': valley_nmi_scores
    }).sort_values(by='peak_NMI_Score', ascending=False)
    logger.info(f"NMI Scores for features with window_length={window_length} and shift_timestamp={shift_timestamp}:")
    logger.info("\n" + nmi_df.to_string(index=False)+f"\n")
    
    return nmi_df
if __name__ == "__main__":
    # cluster_index_list = DataConfig.CLUSTER_DIR_LIST
    # logger.info(f"cluster_index_list: {cluster_index_list}")
    # loader = DiskDataLoader()
    # items = loader.load_items(cluster_index_list)
    # items["avg_bandwidth"] = np.log1p(items["avg_bandwidth"])
    # train_items, test_items = train_test_split(
    #     items, test_size=0.2, random_state=42)
    # features = ["disk_capacity", "vm_cpu", "vm_memory"]
    # y_test, y_pred = train_random_forest_with_params(
    #         train_items, test_items, features)
    # y_test = np.expm1(y_test)
    # y_pred = np.expm1(y_pred)
    # evaluate_models(y_test, y_pred)
    window_length_list = ['1h', '2h','3h', '4h', '6h', '12h']
    # window_length_list = ['6h']
    shift_timestamp_list = [-24,-12,-6,0,6,12,24]
    # shift_timestamp_list = [-12]
    for window_length in window_length_list:
        for shift_timestamp in shift_timestamp_list:
            analyze_feature_phase_nmi(window_length=window_length, shift_timestamp=shift_timestamp)