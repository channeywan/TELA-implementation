import sys
import os
import pickle
from pathlib import Path
import logging
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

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

def convert_trace_to_vector(trace_df: pd.DataFrame, trace_vector_interval: str):
    week_bandwidth = get_circular_trace_util(
        trace_df, iterate_first_day_util(trace_df['timestamp']), 288*7)
    shifted_bandwidth = week_bandwidth
    # 主实验需要将断点设置在5点钟，需要取消下面的注释
    # shifted_bandwidth = np.roll(week_bandwidth, -60)
    week_df = pd.DataFrame({
        'datetime': pd.date_range(start='2023-05-09 00:00:00', periods=len(week_bandwidth), freq='5min'),
        'bandwidth': shifted_bandwidth
    }).set_index('datetime')
    bandwidth_trace_resamples = week_df["bandwidth"].resample(
        trace_vector_interval).mean()
    trace_vector = bandwidth_trace_resamples.groupby(
        bandwidth_trace_resamples.index.time).mean()
    trace_vector = trace_vector / trace_vector.sum()  
    return trace_vector

class TraceSimilarityEvaluator:
    def __init__(self):
        # 自动检测并挂载 GPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cuda':
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"🚀 成功检测到 GPU: {gpu_name}，开启算力狂飙模式！")
        else:
            logger.warning("未检测到 GPU，将回退到 CPU 张量计算...")

    def evaluate_cluster_distances(self, df, interval, threshold, vector_col='trace_vector', label_col='business_type'):
        # 1. 过滤不满足阈值的数据
        filtered_df = df[df[vector_col].apply(lambda x: np.max(x) >= threshold)]
        
        vecs = filtered_df[vector_col].tolist()
        labels = filtered_df[label_col].tolist()
        unique_labels = list(set(labels))
        n_items = len(vecs)
        
        logger.info(f"阈值 {threshold} 下，过滤后共保留 {n_items} 个 disk trace。类别数: {len(unique_labels)}")
        if n_items < 2:
            logger.warning("保留的 trace 数量不足2个，无法计算相似度，跳过本轮...")
            return
        
        # 2. 将数据装载到 GPU 并预处理
        # [N, D] 矩阵
        V = torch.tensor(np.array(vecs), dtype=torch.float32, device=self.device)
        
        # 预计算 Cosine 依赖的归一化矩阵
        V_norm = V / V.norm(dim=1, keepdim=True).clamp(min=1e-12)
        
        # 预计算 Pearson 依赖的去均值归一化矩阵
        V_cent = V - V.mean(dim=1, keepdim=True)
        V_cent_norm = V_cent / V_cent.norm(dim=1, keepdim=True).clamp(min=1e-12)
        
        # 预计算 EMD 依赖的累积分布函数 (CDF)
        CDF_V = torch.cumsum(V, dim=1)
        
        # 3. 生成上三角的所有笛卡尔积对索引 (避免重复计算 i,j 和 j,i)
        idx_i, idx_j = torch.triu_indices(n_items, n_items, offset=1)
        num_pairs = idx_i.shape[0]
        
        logger.info(f"准备计算 {num_pairs} 个组合对的 4 种距离矩阵...")

        # 为了防止 N 极大时显存爆炸(OOM)，采用 Batching 切块计算 (每次处理 200万 对)
        # 4090D 24G 显存跑 200 万毫无压力
        batch_size = 2_000_000 
        
        jsd_all, cos_all, emd_all, pearson_all = [], [], [], []

        for b in tqdm(range(0, num_pairs, batch_size), desc="GPU 矩阵运算中"):
            b_i = idx_i[b:b+batch_size].to(self.device)
            b_j = idx_j[b:b+batch_size].to(self.device)

            # 提取当前 Batch 的左右向量
            v_i, v_j = V[b_i], V[b_j]

            # --- Cosine Similarity ---
            cos_sim = torch.sum(V_norm[b_i] * V_norm[b_j], dim=1)
            
            # --- Pearson Correlation ---
            pearson_sim = (torch.sum(V_cent_norm[b_i] * V_cent_norm[b_j], dim=1) + 1.0) / 2.0
            
            # --- EMD (Wasserstein Distance) ---
            # 1D EMD 在归一化下等价于 CDF 的绝对误差和
            emd_dist = torch.sum(torch.abs(CDF_V[b_i] - CDF_V[b_j]), dim=1)
            emd_sim = 1.0 / (1.0 + emd_dist)
            
            # --- JSD (Jensen-Shannon Divergence base 2) ---
            m = 0.5 * (v_i + v_j)
            log_vi = torch.log2(v_i + 1e-12)
            log_vj = torch.log2(v_j + 1e-12)
            log_m = torch.log2(m + 1e-12)
            
            kl_pm = torch.sum(v_i * (log_vi - log_m), dim=1)
            kl_qm = torch.sum(v_j * (log_vj - log_m), dim=1)
            jsd = 0.5 * kl_pm + 0.5 * kl_qm
            # SciPy返回的是距离(开平方)，相似度为 1 - 距离
            js_dist = torch.sqrt(torch.clamp(jsd, min=0.0))
            jsd_sim = 1.0 - js_dist

            # 转移回 CPU 内存保存，避免 GPU 显存堆积
            jsd_all.append(jsd_sim.cpu())
            cos_all.append(cos_sim.cpu())
            emd_all.append(emd_sim.cpu())
            pearson_all.append(pearson_sim.cpu())

        # 拼接全量一维结果数组 (NumPy)
        metrics_arrays = {
            "JSD": torch.cat(jsd_all).numpy(),
            "Cosine": torch.cat(cos_all).numpy(),
            "EMD": torch.cat(emd_all).numpy(),
            "Pearson": torch.cat(pearson_all).numpy()
        }
        
        # 4. 利用 NumPy 向量化操作进行快速的类内/类间结果分组
        idx_i_np = idx_i.numpy()
        idx_j_np = idx_j.numpy()
        labels_np = np.array(labels)
        
        # 映射回具体标签
        labels_i = labels_np[idx_i_np]
        labels_j = labels_np[idx_j_np]

        metrics_names = ["JSD", "Cosine", "EMD", "Pearson"]
        results_dict = {
            m: {label: {'intra': [], 'inter': []} for label in unique_labels} 
            for m in metrics_names
        }

        logger.info("正在进行向量结果归集与分组分类...")
        for label in unique_labels:
            # 找到组合中含有当前 label 的布尔掩码
            mask_i = (labels_i == label)
            mask_j = (labels_j == label)
            
            # 类内 (同时属于该类)
            mask_intra = mask_i & mask_j
            # 类间 (只有一个属于该类，异或操作)
            mask_inter = mask_i ^ mask_j

            for m_name in metrics_names:
                results_dict[m_name][label]['intra'] = metrics_arrays[m_name][mask_intra].tolist()
                results_dict[m_name][label]['inter'] = metrics_arrays[m_name][mask_inter].tolist()

        # 5. 聚合计算平均值并输出标准 Log
        logger.info("=" * 70)
        logger.info(f"[评估配置] -> Interval: {interval} | Threshold: {threshold}")
        logger.info("=" * 70)
        
        for m in metrics_names:
            logger.info(f"--- 距离度量: {m} ---")
            for label in unique_labels:
                intra_arr = results_dict[m][label]['intra']
                inter_arr = results_dict[m][label]['inter']
                
                avg_intra = np.mean(intra_arr) if intra_arr else 0.0
                avg_inter = np.mean(inter_arr) if inter_arr else 0.0
                
                a = 1.0 - avg_intra
                b = 1.0 - avg_inter
                denominator = max(a, b)
                silhouette = (b - a) / denominator if denominator > 0 else 0.0
                
                logger.info(f"类别: {label:<15} | 类内平均相似度: {avg_intra:.4f} | 类间平均相似度: {avg_inter:.4f} | 伪轮廓系数: {silhouette:.4f}")
        
        logger.info("=" * 70)

        # 6. 将不同指标分开独立存储
        save_dir = os.path.join(DirConfig.MOTIVATION_DIR, "trace_similarity_pairs")
        os.makedirs(save_dir, exist_ok=True)
        
        for m in metrics_names:
            save_path = os.path.join(save_dir, f"sim_pairs_arrays_{m}_{interval}_{threshold}.pkl")
            
            final_save_dict = {
                "config": {
                    "interval": interval,
                    "threshold": threshold,
                    "metric": m
                },
                "data": results_dict[m]
            }
            
            with open(save_path, 'wb') as f:
                pickle.dump(final_save_dict, f)
                
            logger.info(f"[{m}] 相似度数据已独立保存至: {save_path}")
        logger.info("\n")

if __name__ == "__main__":
    trace_vector_interval_list = ["5min", "30min", "1h", "2h", "3h", "4h", "6h", "8h", "12h"]
    filter_threshold_list = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    evaluator = TraceSimilarityEvaluator()
    
    disks_trace = DiskDataLoader().load_all_trace()
    selected_items = DiskDataLoader().load_selected_items()
    
    for trace_vector_interval in trace_vector_interval_list:
        logger.info(f"正在处理时间间隔: {trace_vector_interval}")
        records = []
        for _, row in selected_items.iterrows():
            tv = convert_trace_to_vector(
                disks_trace[row["cluster_index"]][row["disk_ID"]], trace_vector_interval
            )
            records.append(
                {"business_type": row["business_type"], "trace_vector": tv}
            )
        df = pd.DataFrame(records)
        
        for filter_threshold in filter_threshold_list:
            logger.info(f"正在处理过滤阈值: {filter_threshold}")
            evaluator.evaluate_cluster_distances(df, trace_vector_interval, filter_threshold)