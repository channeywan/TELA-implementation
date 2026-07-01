from data.loader import DiskDataLoader
from config.settings import WarehouseConfig, DirConfig, DataConfig
import pandas as pd
import os
import joblib
from tqdm import tqdm
from data.utils import get_circular_trace
class DumpTrace:
    def __init__(self):
        self.disk_data_loader = DiskDataLoader()

    def dump_trace(self):
        '''
        all_trace.pkl:[cluster_index][disk_id][timestamp, bandwidth, IOPS]
        '''
        all_trace={}
        for cluster_index in DataConfig.CLUSTER_DIR_LIST:
            items = self.disk_data_loader.load_items(
                cluster_index_list=[cluster_index])
            if len(items) == 0:
                continue
            trace_db = {}
            for _, item in tqdm(items.iterrows(), total=len(items), desc=f"Dumping cluster {cluster_index} trace"):
                disk_id = item['disk_ID']
                trace_dir = os.path.join(DirConfig.TRACE_ROOT,
                                         f"153_10077{cluster_index}", f"{disk_id}.csv")
                traces = pd.read_csv(trace_dir, sep=',')
                traces.columns = ["timestamp", "read_IOPS",
                                  "write_IOPS", "read_BW", "write_BW"]
                traces["timestamp"] = pd.to_datetime(traces["timestamp"])
                traces["bandwidth"] = traces["read_BW"] + traces["write_BW"]
                traces["IOPS"]= traces["read_IOPS"] + traces["write_IOPS"]
                trace_db[disk_id] = traces[["timestamp",
                                           "bandwidth", "IOPS"]]
            joblib.dump(trace_db, os.path.join(
                DirConfig.CLUSTER_TRACE_DB_ROOT, f"cluster_{cluster_index}_trace.pkl"))
            all_trace[cluster_index] = trace_db
        joblib.dump(all_trace, os.path.join(
            DirConfig.CLUSTER_TRACE_DB_ROOT, f"all_trace.pkl"))
    def dump_aligned_trace(self):
        '''
        all_aligned_trace.pkl:[cluster_index][disk_id][bandwidth, IOPS]
        '''
        all_aligned_trace={}
        for cluster_index in DataConfig.CLUSTER_DIR_LIST:
            items = self.disk_data_loader.load_items(
                cluster_index_list=[cluster_index])
            if len(items) == 0:
                continue
            aligned_trace_db = {}
            for _, item in tqdm(items.iterrows(), total=len(items), desc=f"Dumping cluster {cluster_index} aligned trace"):
                disk_id = item['disk_ID']
                trace_dir = os.path.join(DirConfig.TRACE_ROOT,
                                         f"153_10077{cluster_index}", f"{disk_id}.csv")
                traces = pd.read_csv(trace_dir, sep=',')
                traces.columns = ["timestamp", "read_IOPS",
                                  "write_IOPS", "read_BW", "write_BW"]
                traces["timestamp"] = pd.to_datetime(traces["timestamp"])
                traces["bandwidth"] = traces["read_BW"] + traces["write_BW"]
                traces["IOPS"]= traces["read_IOPS"] + traces["write_IOPS"]
                circular_trace = get_circular_trace(traces[["timestamp",
                                           "bandwidth", "IOPS"]],288*7)
                aligned_trace_db[disk_id] = pd.DataFrame(
                    circular_trace,
                    columns=["bandwidth", "IOPS"],
                )
            all_aligned_trace[cluster_index] = aligned_trace_db
        joblib.dump(all_aligned_trace, os.path.join(
            DirConfig.CLUSTER_TRACE_DB_ROOT, f"all_aligned_trace.pkl"))
