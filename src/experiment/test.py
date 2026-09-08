import os
import pickle
import pandas as pd
import numpy as np
import logging
import math
import matplotlib.pyplot as plt
import seaborn as sns

# ================= 全局绘图样式设置 =================
plt.rcParams['font.family'] = ['serif']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="white", rc={
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "xtick.bottom": True,
    "ytick.left": True,
    "xtick.major.size": 2, 
    "ytick.major.size": 2
})

# ================= 日志设置 =================
logging.basicConfig(level=logging.INFO,handlers=[
        logging.FileHandler('test.log', encoding='utf-8'),
        logging.StreamHandler()
    ])
logger = logging.getLogger(__name__)

trace_vector_interval_list = ["5min", "30min", "1h", "2h"]
filter_threshold_list = [0, 0.1, 0.2, 0.3]
metric_name_list = ["JSD", "Cosine", "EMD", "Pearson"]

# 创建一个专门存放图片的文件夹
plot_save_dir = "/data/tidal_info/tidal/output/motivation/trace_similarity_pairs/plots"
os.makedirs(plot_save_dir, exist_ok=True)

# 定义每行最多展示的类别数量
MAX_ITEMS_PER_ROW = 9

for trace_vector_interval in trace_vector_interval_list:
    for filter_threshold in filter_threshold_list:
        for metric_name in metric_name_list:
            rows = []
            pkl_path = f"/data/tidal_info/tidal/output/motivation/trace_similarity_pairs/sim_pairs_arrays_{metric_name}_{trace_vector_interval}_{filter_threshold}.pkl"
            
            # 如果文件不存在则跳过
            if not os.path.exists(pkl_path):
                logger.warning(f"File not found: {pkl_path}")
                continue
                
            with open(pkl_path, 'rb') as f:
                pkl_data = pickle.load(f)
            data = pkl_data["data"]
            
            for business_type in data:
                intra = data[business_type]["intra"]
                inter = data[business_type]["inter"]
                if len(intra) == 0:
                    continue
                mean_intra = np.mean(intra) if len(intra) > 0 else 0.0
                mean_inter = np.mean(inter) if len(inter) > 0 else 0.0
                silhouette = (mean_intra - mean_inter) 
                rows.append({
                    "business_type": business_type,
                    "mean_intra": mean_intra,
                    "mean_inter": mean_inter,
                    "silhouette": silhouette
                })
            
            records = pd.DataFrame(rows)
            # 判空保护
            if records.empty:
                logger.warning(f"No valid records for {trace_vector_interval}, {filter_threshold}, {metric_name}. Skipping plot.")
                continue

            # 按轮廓系数排序
            records.sort_values(by="silhouette", ascending=False, inplace=True)
            logger.info(f"trace_vector_interval: {trace_vector_interval}, filter_threshold: {filter_threshold}, metric_name: {metric_name}")
            
            # 【修改点 1】提取所有有效的 business_type，不再截断前7个
            all_business_types = records["business_type"].tolist()
            total_types = len(all_business_types)
            
            # 计算需要的行数 (子图数量)
            num_rows = math.ceil(total_types / MAX_ITEMS_PER_ROW)
            
            # ================= 开始绘图 =================
            # 动态调整画布大小：宽度固定为 10，高度随行数增加 (每行 3.5 英寸)
            fig, axes = plt.subplots(num_rows, 1, figsize=(10, 3.5 * num_rows), dpi=300)
            
            # 确保 axes 始终是一个可迭代的数组（即便只有 1 行）
            axes = np.atleast_1d(axes)
            
            # 【修改点 2】分块遍历，生成每一行的子图
            for row_idx in range(num_rows):
                ax = axes[row_idx]
                
                # 截取当前行负责渲染的 categories (最多 9 个)
                start_idx = row_idx * MAX_ITEMS_PER_ROW
                end_idx = min((row_idx + 1) * MAX_ITEMS_PER_ROW, total_types)
                current_types = all_business_types[start_idx:end_idx]
                
                # 为当前行的类别构建长表格数据
                plot_records = []
                for b_type in current_types:
                    for val in data[b_type]["intra"]:
                        plot_records.append({"Business_Type": b_type, "Similarity_Type": "Intra", "Value": val})
                    for val in data[b_type]["inter"]:
                        plot_records.append({"Business_Type": b_type, "Similarity_Type": "Inter", "Value": val})
                        
                plot_df = pd.DataFrame(plot_records)
                plot_df['Business_Type'] = pd.Categorical(plot_df['Business_Type'], categories=current_types, ordered=True)
                plot_df['Similarity_Type'] = pd.Categorical(plot_df['Similarity_Type'], categories=["Intra", "Inter"], ordered=True)
                
                # 在当前子图 (ax) 上绘制箱线图
                sns.boxplot(
                    data=plot_df,
                    x="Business_Type",
                    y="Value",
                    hue="Similarity_Type",
                    palette={"Intra": "#3d5c6f", "Inter": "#e47159"},
                    linewidth=1.0,         
                    width=0.6,             
                    showfliers=False,      
                    ax=ax
                )
                
                # ================= 细节美化 =================
                ax.set_ylabel(f"{metric_name} Score", fontsize=9, labelpad=5)
                ax.set_xlabel("") 
                
                # 设置刻度标签样式
                plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8, color="black")
                plt.setp(ax.get_yticklabels(), fontsize=8, color="black")
                
                # 图例逻辑：只在第一行的最上方保留图例，其余行的图例隐藏，避免画面杂乱
                if row_idx == 0:
                    handles, labels = ax.get_legend_handles_labels()
                    ax.legend(
                        handles, labels, title="", loc="upper center", 
                        bbox_to_anchor=(0.5, 1.15), ncol=2, frameon=False, 
                        fontsize=8, handlelength=1.5
                    )
                else:
                    if ax.get_legend() is not None:
                        ax.get_legend().remove()
                
                ax.grid(False)
            
            # 自动调整子图之间的间距，防止坐标轴文字重叠
            plt.tight_layout()
            
            # ================= 动态保存图片 =================
            save_filename = f"Boxplot_{metric_name}_{trace_vector_interval}_{filter_threshold}.png"
            save_path = os.path.join(plot_save_dir, save_filename)
            plt.savefig(save_path, format="png", bbox_inches='tight')
            
            plt.close(fig) 
            logger.info(f"Plot saved successfully to: {save_filename} (Rows: {num_rows}, Total Types: {total_types})\n" + "-"*50)