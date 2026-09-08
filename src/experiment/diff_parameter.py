from sklearn.metrics import root_mean_squared_error as rmse, r2_score
import os
import pandas as pd
import numpy as np
import sys
import logging
from pathlib import Path

from transformers.models.deprecated import jukebox
sys.path.insert(0, str(Path(__file__).parent.parent))
from visualization.plotter import TelaPlotter,EvaluationPlotter,MotivationPlotter
from config.settings import DirConfig, DataConfig, WarehouseConfig, TestConfig
from data.loader import DiskDataLoader
from algorithms.TIDAL import TIDAL
from algorithms.TIDAL_with_filter import TIDAL as TIDAL_with_filter
from algorithms.TIDAL_without_filter import TIDAL as TIDAL_without_filter
from algorithms.TIDAL_cpu_with_filter import TIDAL as TIDAL_cpu_with_filter
from algorithms.TIDAL_cpu import TIDAL as TIDAL_cpu
from algorithms.TELA import TELA
from algorithms.SCDA import SCDA
from algorithms.ODA import ODA
from algorithms.Oracle import Oracle
from algorithms.round_robin import RoundRobin
from sklearn.model_selection import train_test_split
from scipy.stats import gaussian_kde
from scipy.optimize import brentq
from typing import List, Optional, Sequence, Tuple, Union
import pickle
import matplotlib.pyplot as plt
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
def softpercentile(data: List[float], percentile: float) -> float:
        kde=gaussian_kde(data)
        threshold=brentq(lambda x: kde.integrate_box_1d(-np.inf, x) - percentile, 0, 2016)
        return threshold
def run_all_algorithms(train_items, test_items):
    algorithm_name_list = ["ODA", "TELA",
                           "SCDA", "Oracle", "TIDAL", "RoundRobin"]
    for algorithm_name in algorithm_name_list:
        analyzer = getattr(sys.modules[__name__], algorithm_name)()
        analyzer.place_items_number_list = place_items_number_list
        analyzer.train_items = train_items
        analyzer.test_items = test_items
        analyzer.run()
def diff_tau(train_items, test_items):
    tau_list = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for tau in tau_list:
        tidal_analyzer = TIDAL()
        tidal_analyzer.unknown_threshold = tau
        tidal_analyzer.train_items = train_items
        tidal_analyzer.test_items = test_items
        tidal_analyzer.run()
def diff_K(train_items, test_items):
    K_list = [3,6,12,24]
    for K in K_list:
        tidal_analyzer = TIDAL()
        tidal_analyzer.trace_vector_interval = K
        tidal_analyzer.warehouse_trace_vector = np.zeros(
            (int(24/K), WarehouseConfig.WAREHOUSE_NUMBER))
        tidal_analyzer.train_items = train_items
        tidal_analyzer.test_items = test_items
        tidal_analyzer.run()
def diff_M(train_items, test_items):
    M_list = [2, 3, 4, 5, 6]
    for M in M_list:
        tidal_analyzer = TIDAL()
        tidal_analyzer.min_bandwidth_warehouse_num = M
        tidal_analyzer.train_items = train_items
        tidal_analyzer.test_items = test_items
        tidal_analyzer.run()
def diff_target(train_items, test_items):
    target_list = ["min_delta_util_var", "min_util_var", "min_load_var", "min_delta_load_var", "min_peak_load_before_placement","min_peak_load_after_placement"]
    for target in target_list:
        tidal_analyzer = TIDAL()
        tidal_analyzer.target = target
        tidal_analyzer.train_items = train_items
        tidal_analyzer.test_items = test_items
        tidal_analyzer.run()
def find_best_random_state_with_noise_ratio(train_items, test_items):
    otf=[]
    Spatial_Imbalance=[]
    Temporal_Imbalance=[]
    Mean_Duration=[]
    for random_state in range(50):
        epoch_otf=[]
        epoch_Spatial_Imbalance=[]
        epoch_Temporal_Imbalance=[]
        epoch_Mean_Duration=[]
        noise_ratio_list = [0,0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
        for noise_ratio in noise_ratio_list:
            tidal_analyzer = TIDAL()
            tidal_analyzer.random_state = random_state
            tidal_analyzer.noise_ratio = noise_ratio
            tidal_analyzer.train_items = train_items
            tidal_analyzer.test_items = test_items
            tidal_analyzer.run()
            epoch_otf.append(tidal_analyzer.overload_percentage)
            epoch_Spatial_Imbalance.append(tidal_analyzer.space_imbalance)
            epoch_Temporal_Imbalance.append(tidal_analyzer.time_imbalance)
            epoch_Mean_Duration.append(np.mean(tidal_analyzer.overload_duration))
        otf.append(epoch_otf)
        Spatial_Imbalance.append(epoch_Spatial_Imbalance)
        Temporal_Imbalance.append(epoch_Temporal_Imbalance)
        Mean_Duration.append(epoch_Mean_Duration)
    otf=np.array(otf)
    Spatial_Imbalance=np.array(Spatial_Imbalance)
    Temporal_Imbalance=np.array(Temporal_Imbalance)
    Mean_Duration=np.array(Mean_Duration)
    mean_otf=np.mean(otf,axis=0)
    mean_Spatial_Imbalance=np.mean(Spatial_Imbalance,axis=0)
    mean_Temporal_Imbalance=np.mean(Temporal_Imbalance,axis=0)
    mean_Mean_Duration=np.mean(Mean_Duration,axis=0)
    EvaluationPlotter().plot_figure_11_test(save_dir=DirConfig.EVALUATION_DIR,otf=mean_otf,time_imbalance=mean_Temporal_Imbalance,space_imbalance=mean_Spatial_Imbalance,mean_duration=mean_Mean_Duration)
    result={}
    result["otf"]=otf
    result["Spatial_Imbalance"]=Spatial_Imbalance
    result["Temporal_Imbalance"]=Temporal_Imbalance
    result["Mean_Duration"]=Mean_Duration
    result["random_state"]=range(50)
    with open("diff_random_state_noise_ratio_result.pkl","wb") as f:
        pickle.dump(result,f)
def find_suitable_config_on_tela(train_items, test_items):
    for violation_window_size in [500,600,700,800,900,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3200,3400,3600,3800,4000,4200,4400,4600,4800,5000,5200,5400,5600,5800,6000]:
        for max_violation_occurrence in range(10,violation_window_size-10,10):
            tela_analyzer = TELA()
            tela_analyzer.train_items = train_items
            tela_analyzer.test_items = test_items
            tela_analyzer.violation_window_size = violation_window_size
            tela_analyzer.max_violation_occurrence = max_violation_occurrence
            tela_analyzer.place_items_number_list = place_items_number_list
            tela_analyzer.run()
            EvaluationPlotter().plot_figure_2_test(save_dir=os.path.join(DirConfig.EVALUATION_DIR,"testfigure2"),tela_overload_duration=tela_analyzer.overload_duration,violation_count=tela_analyzer.violation_count,violation_window_size=violation_window_size,max_violation_occurrence=max_violation_occurrence)

def plot_custom_two_lines(data1,name1, data2,name2, save_path):

    plt.rcParams['font.family'] = ['serif']
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=300)

    x_values = [0, 0.2, 0.4, 0.6, 0.8, 1]

    ax.plot(x_values, data1, color="#E47159", marker='o', 
            markersize=14, linewidth=4.5, alpha=0.9, zorder=3,label=name1)
            
    ax.plot(x_values, data2, color="#7BA3B8", marker='D', 
            markersize=11, linewidth=4.5, alpha=0.9, zorder=3,label=name2)

    ax.set_xticks(x_values)
    ax.set_xticklabels(['0', '0.2', '0.4', '0.6', '0.8', '1'], fontsize=20)
    ax.tick_params(axis='y', labelsize=20)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.grid(False)
    ax.legend(fontsize=16, frameon=False, 
              loc='lower center', bbox_to_anchor=(0.5, -0.4), ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
def diff_hashcode_ratio_with_filter(train_items, test_items):
    hashcode_ratio_list = [0.2,0.4,0.6,0.8,1]
    # save_dir = os.path.join(DirConfig.EVALUATION_DIR, "diff_hashcode_ratio")
    # os.makedirs(save_dir, exist_ok=True)
    # for random_state in range(400):
    #     epoch_with_filter_otf=[]
    #     epoch_without_filter_otf=[]
    #     for hashcode_ratio in hashcode_ratio_list:
    #         logger.info(f"hashcode_ratio: {hashcode_ratio}")
    #         tidal_with_filter = TIDAL_with_filter()
    #         tidal_with_filter.hashcode_ratio = hashcode_ratio
    #         tidal_with_filter.random_state = random_state
    #         tidal_with_filter.train_items = train_items
    #         tidal_with_filter.test_items = test_items
    #         tidal_with_filter.run()
    #         epoch_with_filter_otf.append(tidal_with_filter.otf)
    #         tidal_without_filter = TIDAL_without_filter()
    #         tidal_without_filter.hashcode_ratio = hashcode_ratio
    #         tidal_without_filter.random_state = random_state
    #         tidal_without_filter.train_items = train_items
    #         tidal_without_filter.test_items = test_items
    #         tidal_without_filter.run()
    #         epoch_without_filter_otf.append(tidal_without_filter.otf)
    #     plot_custom_two_lines(epoch_with_filter_otf, "With Filter", epoch_without_filter_otf, "Without Filter", os.path.join(save_dir, f"diff_hashcode_otf_random_state_{random_state}.png"))
    for hashcode_ratio in hashcode_ratio_list:
        tidal_cpu_with_filter = TIDAL_cpu_with_filter()
        tidal_cpu_with_filter.hashcode_ratio = hashcode_ratio
        tidal_cpu_with_filter.train_items = train_items
        tidal_cpu_with_filter.test_items = test_items
        tidal_cpu_with_filter.run()
        tidal_cpu = TIDAL_cpu()
        tidal_cpu.hashcode_ratio = hashcode_ratio
        tidal_cpu.train_items = train_items
        tidal_cpu.test_items = test_items
        tidal_cpu.run()
def plot_diff_bussines_type_trace_vector():
    df_filtered = DiskDataLoader().load_selected_items()
    tidal_analyzer = TIDAL()
    tidal_analyzer.trace_vector_interval = 1
    df_filtered["trace_vector"] = [
        tidal_analyzer.convert_trace_to_vector(
            tidal_analyzer.disks_trace[row["cluster_index"]][row["disk_ID"]]
        )
        for _, row in df_filtered.iterrows()
    ]
    df_filtered = df_filtered[df_filtered["trace_vector"].apply(lambda x: x.max() > 0.1)].copy()
    df_filtered["legend_label"] = df_filtered.apply(
        lambda row: f"{row['cluster_index']}_{row['disk_ID']}", axis=1
    )
    grouped = df_filtered.groupby("business_type")
    print(f"各业务类型数据量:\n{grouped.size()}\n")
    save_dir = os.path.join(DirConfig.MOTIVATION_DIR, "figure1")
    os.makedirs(save_dir, exist_ok=True)
    for business_type, group in grouped:
        vecs = group["trace_vector"].tolist()
        trace_vector_df = pd.DataFrame(vecs, index=group["legend_label"])
        trace_vector_df = trace_vector_df.apply(pd.to_numeric, errors="coerce")
        MotivationPlotter().plot_figure_1_test(
            save_dir=os.path.join(DirConfig.MOTIVATION_DIR, "figure1"),
            business_type=business_type,
            trace_vector_df=trace_vector_df,
        )
def selected_items_trace_vector_for_motivation():
    tidal_analyzer = TIDAL()
    tidal_analyzer.trace_vector_interval = 1
    selected_items = DiskDataLoader().load_selected_items()
    items = selected_items[(selected_items["business_type"] == "education-learning")|(selected_items["business_type"] == "game-service")|(selected_items["business_type"] == "office-system")].copy()
    items["trace_vector"] = [
        tidal_analyzer.convert_trace_to_vector(
            tidal_analyzer.disks_trace[row["cluster_index"]][row["disk_ID"]]
        )
        for _, row in items.iterrows()
    ]
    items["legend_label"] = items.apply(
        lambda row: f"({row['cluster_index']},'{row['disk_ID']}'),", axis=1
    )
    game_service_items = items[items["business_type"] == "game-service"]
    office_system_items = items[items["business_type"] == "office-system"]
    education_items = items[items["business_type"] == "education-learning"]
    game_mask=game_service_items["trace_vector"].apply(lambda x: (x[6]<0.16)&(x[7]<0.16)&(x[8]<0.16) &(x[9]<0.16) &(x[10]<0.16)&(x[14]<0.16) &(x[15]<0.16) &(x[16]<0.16) &(x[17]<0.16) &(x[18]<0.16) )
    game_service_items=game_service_items[game_mask].copy()
    office_system_items=office_system_items[office_system_items["trace_vector"].apply(lambda x: (x[0]<0.18) & (x[1]<0.18) & (x[2]<0.18)&(x[3]<0.18)&(x[4]<0.18)&(x[5]<0.18)&(x[23]<0.18))].copy()
    education_items=education_items[education_items["trace_vector"].apply(lambda x: (x[11]<0.25)& (x[2]<0.25))].copy()

    trace_vector_df_1 = pd.DataFrame(game_service_items["trace_vector"].tolist(), index=game_service_items["legend_label"])
    print("game_items:\n")
    print(*trace_vector_df_1.index)
    trace_vector_df_2 = pd.DataFrame(office_system_items["trace_vector"].tolist(), index=office_system_items["legend_label"])
    print("office_system_items:\n")
    print(*trace_vector_df_2.index)
    trace_vector_df_3 = pd.DataFrame(education_items["trace_vector"].tolist(), index=education_items["legend_label"])
    print("education_items:\n")
    print(*trace_vector_df_3.index)
    trace_vector_df_1 = trace_vector_df_1.apply(pd.to_numeric, errors="coerce")
    trace_vector_df_2 = trace_vector_df_2.apply(pd.to_numeric, errors="coerce")
    trace_vector_df_3 = trace_vector_df_3.apply(pd.to_numeric, errors="coerce")
    MotivationPlotter().plot_figure_1_test(
        save_dir=os.path.join(DirConfig.MOTIVATION_DIR, "figure1_test"),
        business_type="game-service",trace_vector_df=trace_vector_df_1)
    MotivationPlotter().plot_figure_1_test(
        save_dir=os.path.join(DirConfig.MOTIVATION_DIR, "figure1_test"),
        business_type="office-system",trace_vector_df=trace_vector_df_2)
    MotivationPlotter().plot_figure_1_test(
        save_dir=os.path.join(DirConfig.MOTIVATION_DIR, "figure1_test"),
        business_type="education-learning",trace_vector_df=trace_vector_df_3)

def plot_same_config_disks_trace(trace_vector_interval: int = 1):
    #4cpu_8g
    pairs_1 = [(511,'6aadda85-7ae3-475d-9b83-370e4d830548'),(704,"23592583-ba47-4d46-96c2-72ac57de8748"),(704,"c64d0022-9dfb-41b3-88df-3b7a2c7e3a4f"),(407,"bfbdc674-582f-481e-8137-3830d00c1b53"),(653,"df0e97df-77cf-494e-8ee7-08883ec6e75e"),(560,"d5255074-6cbe-4c30-91b7-aa0d55e560ca"),(529,"d29cc5ab-8879-4b35-86da-e4b356475af9"),(662,"89b763d1-b24b-494d-a857-2e0262948096"),(477,"23e68416-0f45-4933-ac51-75ebcfe66ac6"),(698,'299921d2-753f-4df8-b650-e291742b76f7')]
    pairs_2=[(407,'9f81526b-c7c7-4ee3-8b6c-ccafc833fa9b'),(487,'004ba85a-05ec-472d-beea-82ea88103476'),(408,"9993cab0-d8f8-4de0-83fd-c0b5ea92aaa4"),(685,'b7e77bac-91d5-4f4d-b566-9b221a3a4af5'),(567,'37f01d0c-366a-4d82-b89a-04d3fff9c167'),(477,'99d92401-89b9-479f-882c-a855caf727c3'),(414,'48682a7d-bd0f-4cab-b6e9-8ee4955c1f38'),(486,'ed12d816-858d-4611-8965-d3f80e2c293e'),(662,'2b76a750-abce-42ee-b138-12ec1554eaf0'),(486,'24fc31c2-553d-4aaa-84aa-ae24783ab344'),(562,'12c05dbb-4a9f-48fb-8cec-15c8dc0939d0'),(413,"f671783d-c982-4e98-8450-f05eddce7b2f"),(547,'161d27d4-0c67-4032-b073-cd81ab3dfbb9'),(656,'073f7655-ad03-4b21-b9a2-1608fff39792'),(486,'52fb17c5-5495-48c1-be8a-b17ccde49a7a'),(564,'d08821c8-470c-4753-88e0-61a99eb6430e'),(570,'19b75da4-9c3c-4cc6-8200-2b75cdb2a354'),(578,'480dbff0-6ce9-4f8a-839a-767ffc635b8f'),(546,'a7d9a80d-c5dc-47f1-99bd-d84ec3a5c030'),(571,'818b0692-b2db-42cd-a66f-48e4440aad61'),(686,'9b0f4b0b-577f-42ba-9ec7-0e3c4cd72b17'),(704,'9b0f4b0b-577f-42ba-9ec7-0e3c4cd72b17'),(589,'6f8ff345-a5fe-47f3-8c22-741163fc67ba'),(578,'31c48493-0b8c-42e3-b73e-d5455aa38398'),(704,'6f8ff345-a5fe-47f3-8c22-741163fc67ba')]
    tidal = TIDAL()
    tidal.trace_vector_interval = trace_vector_interval
    trace_series_list_1 = []
    trace_series_list_2 = []
    for cluster_index, disk_id in pairs_1:
        trace_df_1 = tidal.disks_trace[cluster_index][disk_id]
        trace_series_list_1.append(tidal.convert_trace_to_vector(trace_df_1))
    
    for cluster_index, disk_id in pairs_2:
        trace_df_2 = tidal.disks_trace[cluster_index][disk_id]
        trace_series_list_2.append(tidal.convert_trace_to_vector(trace_df_2))
    
    trace_vector_df_1 = pd.DataFrame(trace_series_list_1).apply(pd.to_numeric, errors="coerce")
    trace_vector_df_2 = pd.DataFrame(trace_series_list_2).apply(pd.to_numeric, errors="coerce")
    trace_vector_df_1.to_csv("trace_vector_df_1.csv")
    trace_vector_df_2.to_csv("trace_vector_df_2.csv")
    # out_dir = DirConfig.MOTIVATION_DIR
    # os.makedirs(out_dir, exist_ok=True)
    # MotivationPlotter().plot_figure_1a(
    #     save_dir=out_dir,
    #     trace_vector_df_1=trace_vector_df_1,
    #     trace_vector_df_2=trace_vector_df_2,
    # )
    return 
def plot_3_business_type_items_trace_vector():
    tidal_analyzer = TIDAL()
    tidal_analyzer.trace_vector_interval = 1
    selected_items = DiskDataLoader().load_selected_items()
    items = selected_items[(selected_items["business_type"] == "education-learning")|(selected_items["business_type"] == "game-service")|(selected_items["business_type"] == "office-system")].copy()
    items["trace_vector"] = [
        tidal_analyzer.convert_trace_to_vector(
            tidal_analyzer.disks_trace[row["cluster_index"]][row["disk_ID"]]
        )
        for _, row in items.iterrows()
    ]
    items["legend_label"] = items.apply(
        lambda row: f"({row['cluster_index']},'{row['disk_ID']}'),", axis=1
    )
    game_service_items = items[items["business_type"] == "game-service"]
    office_system_items = items[items["business_type"] == "office-system"]
    education_items = items[items["business_type"] == "education-learning"]
    game_mask=game_service_items["trace_vector"].apply(lambda x: (x[6]<0.16)&(x[7]<0.16)&(x[8]<0.16) &(x[9]<0.16) &(x[10]<0.16)&(x[14]<0.16) &(x[15]<0.16) &(x[16]<0.16) &(x[17]<0.16) &(x[18]<0.16) )
    game_service_items=game_service_items[game_mask].copy()
    office_system_items=office_system_items[office_system_items["trace_vector"].apply(lambda x: (x[0]<0.18) & (x[1]<0.18) & (x[2]<0.18)&(x[3]<0.18)&(x[4]<0.18)&(x[5]<0.18)&(x[23]<0.18))].copy()
    education_items=education_items[education_items["trace_vector"].apply(lambda x: (x[11]<0.25)& (x[2]<0.25))].copy()
    MotivationPlotter().plot_figure_1b(
        DirConfig.MOTIVATION_DIR,game_service_items["trace_vector"],education_items["trace_vector"],office_system_items["trace_vector"])
if __name__ == "__main__":
    place_items_number_list = [5200, 5400, 5500,
                               5600, 5700, 5800, 5900, 6000, 6048]
    selected_items = DiskDataLoader().load_selected_items()
    train_items, test_items = train_test_split(selected_items, test_size=0.3, random_state=42)
    # diff_hashcode_ratio_with_filter(train_items, test_items)
    plot_same_config_disks_trace(trace_vector_interval=1)
    


   
    