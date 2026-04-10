import sys
import os
from pathlib import Path
import logging
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
from scipy.spatial import distance
from scipy.stats import wasserstein_distance, pearsonr
import seaborn as sns
import matplotlib.pyplot as plt
import itertools
import random
from tqdm import tqdm
import multiprocessing as mp
import pandas as pd
from data.loader import DiskDataLoader
from config.settings import DirConfig
from algorithms.TIDAL import TIDAL
from data.utils import get_circular_trace as get_circular_trace_util
from data.utils import iterate_first_day as iterate_first_day_util
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s,File "%(pathname)s", line %(lineno)d, %(message)s',
    handlers=[
        logging.FileHandler('trace_similarity.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
def convert_trace_to_vector(trace_df: pd.DataFrame,trace_vector_interval: str):
        week_bandwidth = get_circular_trace_util(
            trace_df, iterate_first_day_util(trace_df['timestamp']), 288*7)
        shifted_bandwidth=week_bandwidth
        #主实验需要将断点设置在5点钟，需要取消下面的注释
        # shifted_bandwidth = np.roll(week_bandwidth, -60)
        week_df = pd.DataFrame({
            'datetime': pd.date_range(start='2023-05-09 00:00:00', periods=len(week_bandwidth), freq='5min'),
            'bandwidth': shifted_bandwidth
        }).set_index('datetime')
        bandwidth_trace_resamples = week_df["bandwidth"].resample(
            trace_vector_interval).mean()
        trace_vector = bandwidth_trace_resamples.groupby(
            bandwidth_trace_resamples.index.time).mean()
        trace_vector = trace_vector/trace_vector.sum()  
        return trace_vector
def plot_heatmap(df_matrix, title, filename):
    plt.rcParams['font.family'] = [
            'serif'
        ]
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(20, 16))
    # 相似度矩阵：越大（越相似）颜色越深，选用蓝绿色系
    sns.heatmap(df_matrix, annot=False, cmap="YlGnBu", square=True, 
                linewidths=0.5, cbar_kws={'label': 'Similarity Score'})
    plt.title(title, fontsize=20, pad=20)
    plt.xlabel("Business Type", fontsize=16)
    plt.ylabel("Business Type", fontsize=16)
    plt.xticks(rotation=90, fontsize=12)
    plt.yticks(rotation=0, fontsize=12)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
def compute_class_pair_metrics(args):
    """
    接收一个包含两个向量的元组，返回四种相似度。
    """
    name_i, name_j, vecs_i, vecs_j = args
    if name_i == name_j:
        pairs = list(itertools.combinations(vecs_i, 2))
    else:
        pairs = list(itertools.product(vecs_i, vecs_j))
    count = len(pairs)
    if count == 0:
        return name_i, name_j, 0, 0, 0, 0, 0, 0, 0, 0, 0
    sum_js = sum_cos = sum_emd = sum_pearson = 0.0
    for p, q in pairs:
        # 1. JS 散度相似度
        sum_js += (1.0 - distance.jensenshannon(p, q, base=2))
        # 2. 余弦相似度
        sum_cos += (1.0 - distance.cosine(p, q))
        # 3. 推土机距离相似度 (EMD)
        coords = np.arange(len(p))
        sum_emd += (1.0 / (1.0 + wasserstein_distance(coords, coords, u_weights=p, v_weights=q)))
        # 4. 皮尔逊相关系数
        corr, _ = pearsonr(p, q)
        if np.isnan(corr): corr = 0 # 防止方差为0时出现 NaN
        sum_pearson += ((corr + 1.0) / 2.0)
    avg_js = sum_js / count
    avg_cos = sum_cos / count   
    avg_emd = sum_emd / count
    avg_pearson = sum_pearson / count
    return name_i, name_j, avg_js, avg_cos, avg_emd, avg_pearson, sum_js, sum_cos, sum_emd, sum_pearson, count
class TraceSimilarityEvaluator:
    def evaluate_cluster_distances(self, df, filter_threshold, vector_col='trace_vector', label_col='business_type'):
        grouped = {}
        for b_type, group in df.groupby(label_col):
            vecs = group[vector_col].tolist()
            vecs = [v for v in vecs if np.max(v) >= filter_threshold]
            logger.info(f"业务类型 {b_type} 有 {len(vecs)} 个向量（过滤后）")
            if len(vecs) >= 2:
                grouped[b_type] = vecs

        class_names = list(grouped.keys())
        n_classes = len(class_names)
        tasks = []
        for i in range(n_classes):
            for j in range(i, n_classes):
                tasks.append((class_names[i], class_names[j], grouped[class_names[i]], grouped[class_names[j]]))
        matrix_js = np.zeros((n_classes, n_classes))
        matrix_cos = np.zeros((n_classes, n_classes))
        matrix_emd = np.zeros((n_classes, n_classes))
        matrix_pearson = np.zeros((n_classes, n_classes))
        global_intra_sums = [0, 0, 0, 0]
        global_inter_sums = [0, 0, 0, 0]
        global_intra_count = 0
        global_inter_count = 0
 
        num_cores = max(1, mp.cpu_count() - 4) 
        logger.info(f"启动进程池，使用 {num_cores} 个 CPU 核心进行并行计算")

        with mp.Pool(processes=num_cores) as pool:
            results = list(tqdm(
                pool.imap_unordered(compute_class_pair_metrics, tasks),
                total=len(tasks),
                desc="计算距离矩阵"
            ))

        name2idx = {name: idx for idx, name in enumerate(class_names)}
        
        for res in results:
            name_i, name_j, avg_js, avg_cos, avg_emd, avg_pearson, s_js, s_cos, s_emd, s_p, count = res
            
            idx_i, idx_j = name2idx[name_i], name2idx[name_j]
            matrix_js[idx_i, idx_j] = matrix_js[idx_j, idx_i] = avg_js
            matrix_cos[idx_i, idx_j] = matrix_cos[idx_j, idx_i] = avg_cos
            matrix_emd[idx_i, idx_j] = matrix_emd[idx_j, idx_i] = avg_emd
            matrix_pearson[idx_i, idx_j] = matrix_pearson[idx_j, idx_i] = avg_pearson
            if name_i == name_j:
                global_intra_count += count
                global_intra_sums[0] += s_js; global_intra_sums[1] += s_cos
                global_intra_sums[2] += s_emd; global_intra_sums[3] += s_p
            else:
                global_inter_count += count
                global_inter_sums[0] += s_js; global_inter_sums[1] += s_cos
                global_inter_sums[2] += s_emd; global_inter_sums[3] += s_p
        logger.info("=" * 40)
        logger.info("全局评估结果汇总 (数值越大代表越相似)")
        logger.info("=" * 40)
        metrics_names = ["JS散度", "Cosine", "EMD推土机", "Pearson"]
        for i, m_name in enumerate(metrics_names):
            a_intra = global_intra_sums[i] / global_intra_count if global_intra_count else 0
            a_inter = global_inter_sums[i] / global_inter_count if global_inter_count else 0
            logger.info(f"{m_name:>10} | 类内相似度: {a_intra:.4f} | 类间相似度: {a_inter:.4f}")
        logger.info("=" * 40)
        matrices = {
            "JSD": pd.DataFrame(matrix_js, index=class_names, columns=class_names),
            "Cosine": pd.DataFrame(matrix_cos, index=class_names, columns=class_names),
            "EMD": pd.DataFrame(matrix_emd, index=class_names, columns=class_names),
            "Pearson": pd.DataFrame(matrix_pearson, index=class_names, columns=class_names)
        }
        save_dir = os.path.join(DirConfig.MOTIVATION_DIR, "trace_similarity")
        os.makedirs(save_dir, exist_ok=True)
        for name, df_mat in matrices.items():
            # 保存 CSV
            csv_path = os.path.join(save_dir, f"distance_matrix_{name}_{trace_vector_interval}_{filter_threshold}.csv")
            df_mat.to_csv(csv_path)
            
            # 画图 (对角线是类内相似度，越大颜色越深)
            plot_heatmap(df_mat, title=f"{name}_{trace_vector_interval}_{filter_threshold} Similarity Matrix", 
                              filename=os.path.join(save_dir, f"heatmap_{name}_{trace_vector_interval}_{filter_threshold}.png"))

        return matrices
if __name__ == "__main__":
    trace_vector_interval_list=["5min", "30min", "1h","2h","3h", "4h", "6h","8h", "12h"]
    filter_threshold_list=[0, 0.1, 0.2, 0.3, 0.4,0.5,0.6,0.7]
    evaluator = TraceSimilarityEvaluator()
    disks_trace = DiskDataLoader().load_all_trace()
    selected_items = DiskDataLoader().load_selected_items()
    for trace_vector_interval in trace_vector_interval_list:
        logger.info(f"正在处理时间间隔: {trace_vector_interval}")
        records = []
        for _, row in selected_items.iterrows():
            tv = convert_trace_to_vector(disks_trace[row["cluster_index"]][row["disk_ID"]],trace_vector_interval
            )
            records.append(
                {"business_type": row["business_type"], "trace_vector": tv}
            )
        df = pd.DataFrame(records)
        for filter_threshold in filter_threshold_list:
            logger.info(f"正在处理过滤阈值: {filter_threshold}")
            evaluator.evaluate_cluster_distances(df,filter_threshold)