import pickle
import pandas as pd
import numpy as np # 引入 numpy 方便计算均值

pkl_path = "/data/tidal_info/tidal/output/motivation/trace_similarity_pairs/sim_pairs_arrays_Cosine_30min_0.1.pkl" 
csv_save_path = "trace_similarity_for_R.csv"

target_types = [
    "media-news-portal", "game-service", "infra-jumpbox", "infra-message-queue", 
    "gov-public-service", "media-video-streaming", "compute-simulation","infra-coordination"
]

type_mapping = {
    "media-news-portal": "Media/news",
    "game-service": "Gaming",
    "infra-jumpbox": "Infra-jumpbox",
    "infra-message-queue": "Infra-message-queue",
    "gov-public-service": "Gov-Public-service",
    "media-video-streaming": "Media/video/streaming",
    "compute-simulation": "Compute/simulation",
    "infra-coordination": "Infra-coordination"
}

with open(pkl_path, 'rb') as f:
    pkl_data = pickle.load(f)

metrics_data = pkl_data["data"]

# 1. 预先计算类内相似度(Intra)均值，并排序
intra_means = {}
for b_type in target_types:
    if b_type in metrics_data:
        intra_arr = metrics_data[b_type]['intra']
        # 计算均值，加上长度判断防止空数组报错
        mean_val = np.median(intra_arr) if len(intra_arr) > 0 else 0
        intra_means[b_type] = mean_val

# 根据类内均值从大到小 (reverse=True) 对业务类型名进行排序
sorted_b_types = sorted(intra_means.keys(), key=lambda x: intra_means[x], reverse=True)

# 2. 按照排好序的业务类型构建列表，并应用 type_mapping 映射名称
records = []
for b_type in sorted_b_types:
    mapped_name = type_mapping.get(b_type, b_type)
    
    intra_arr = metrics_data[b_type]['intra']
    for val in intra_arr:
        records.append({
            "Business_Type": mapped_name,
            "Similarity_Type": "Intra", 
            "Value": val
        })
            
    inter_arr = metrics_data[b_type]['inter']
    for val in inter_arr:
        records.append({
            "Business_Type": mapped_name,
            "Similarity_Type": "Inter",
            "Value": val
        })

df = pd.DataFrame(records)
df.to_csv(csv_save_path, index=False)

for b_type in sorted_b_types:
    print(f"{type_mapping.get(b_type, b_type)}: {intra_means[b_type]:.4f}")