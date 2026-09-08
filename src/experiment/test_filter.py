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
from data.utils import NoiseFilter
from data.utils import inject_hashcode
from algorithms.TIDAL import TIDAL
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
if __name__ == "__main__":
    hashcode_ratio=0.2
    selected_items = DiskDataLoader().load_selected_items()
    selected_items
    train_items, test_items = train_test_split(selected_items, test_size=0.2, random_state=42)
    items = test_items[["description", "business_type"]].copy()
    items["inject"] = False
    items = inject_hashcode(items,hashcode_ratio,random_state=42)
    items["is_random_noise"] =False
    noise_filter = NoiseFilter()
    noise_mask = items["description"].apply(noise_filter.is_random_noise)
    items.loc[noise_mask, "is_random_noise"] = True
    noise_items = items[noise_mask]
    noise_items.sort_values(by="business_type",inplace=True,ascending=False)
    noise_items.to_csv("noise_items.csv",index=False)
    error_items = noise_items[noise_items['business_type']!='generic-unknown']
    inject_items=items[items['inject']==True]
    inject_items.sort_values(by="is_random_noise",inplace=True,ascending=False)
    inject_items.to_csv("inject_items.csv",index=False)
    interception_rate=len(inject_items[inject_items['is_random_noise']==True])/len(inject_items)
    print(f"interception_rate: {interception_rate}")
    print(f"error_interception_rate: {len(noise_items[noise_items['business_type']!='generic-unknown'])/len(noise_items)}")