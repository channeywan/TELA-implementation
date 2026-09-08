import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer


_THIS_DIR = Path(__file__).resolve().parent
_SRC_DIR = _THIS_DIR.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from config.settings import DirConfig
from data.loader import DiskDataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="评估 TIDAL_cpu.py 前缀缓存命中率和命中样本 pre_business_type 准确率。"
    )
    parser.add_argument("--prefix-ratio", type=float, default=0.4, help="disk_name 前缀比例阈值。")
    parser.add_argument("--test-size", type=float, default=0.3, help="train_test_split 的 test_size。")
    parser.add_argument(
        "--split-random-state", type=int, default=42, help="train_test_split 的 random_state。"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=os.path.join(DirConfig.MODEL_DISTILL_DIR, "distilbert-base-multilingual-cased"),
        help="HuggingFace 分类模型目录。",
    )
    parser.add_argument(
        "--unknown-threshold",
        type=float,
        default=0.6,
        help="低于该置信度时将标签置为 generic-unknown。",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="BERT 推理 batch 大小。")
    return parser.parse_args()


def build_cache(items: pd.DataFrame, prefix_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    items = items.copy()
    items["disk_name"] = items["disk_name"].astype(str)
    items["disk_prefix"] = items["disk_name"].apply(lambda x: x[: int(len(x) * prefix_ratio)])
    items["cache_key"] = items["project_name"] + "_" + items["vm_name"] + "_" + items["disk_prefix"]
    cache_items = items.groupby("cache_key")["description"].first().reset_index()
    return items, cache_items


@torch.no_grad()
def infer_labels(
    descriptions: list[str],
    model,
    tokenizer,
    batch_size: int,
    unknown_threshold: float,
    device: torch.device,
) -> list[str]:
    labels: list[str] = []
    id2label = model.config.id2label
    for i in range(0, len(descriptions), batch_size):
        batch_text = descriptions[i : i + batch_size]
        inputs = tokenizer(
            batch_text,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            max_length=128,
        ).to(device)
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1)
        max_probs, pred_ids = torch.max(probs, dim=-1)
        batch_confs = max_probs.detach().cpu().numpy()
        batch_ids = pred_ids.detach().cpu().numpy()
        batch_labels = np.array([id2label[int(pid)] for pid in batch_ids], dtype=object)
        batch_labels[batch_confs < unknown_threshold] = "generic-unknown"
        labels.extend(batch_labels.tolist())
    return labels


def main() -> None:
    args = parse_args()
    selected_items = DiskDataLoader().load_selected_items()
    _train_items, test_items = train_test_split(
        selected_items, test_size=args.test_size, random_state=args.split_random_state
    )
    test_items = test_items.reset_index(drop=True).copy()

    for col in ("description", "project_name", "vm_name", "disk_name", "business_type"):
        if col not in test_items.columns:
            raise RuntimeError(f"测试数据缺少列: {col}")
        test_items[col] = test_items[col].fillna("").astype(str)

    test_items = test_items[test_items["description"].str.len() > 0].reset_index(drop=True)
    items, cache_items = build_cache(test_items, args.prefix_ratio)

    total = len(items)
    unique_keys = len(cache_items)
    hit_count = total - unique_keys
    hit_ratio = hit_count / total if total else 0.0

    device = torch.device("cpu")
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model.eval()

    cache_items["pre_business_type"] = infer_labels(
        cache_items["description"].tolist(),
        model=model,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        unknown_threshold=args.unknown_threshold,
        device=device,
    )

    merged = items.merge(cache_items[["cache_key", "pre_business_type"]], on="cache_key", how="left")
    hit_mask = merged.duplicated("cache_key", keep="first")
    hit_samples = merged[hit_mask].copy()
    hit_sample_count = len(hit_samples)
    hit_pre_business_type_accuracy = (
        (hit_samples["pre_business_type"] == hit_samples["business_type"]).mean()
        if hit_sample_count
        else 0.0
    )

    print(f"prefix_ratio: {args.prefix_ratio:.4f}")
    print(f"test_samples: {total}")
    print(f"unique_cache_keys: {unique_keys}")
    print(f"cache_hit_count: {hit_count}")
    print(f"cache_hit_ratio: {hit_ratio:.6f}")
    print(f"hit_samples: {hit_sample_count}")
    print(f"hit_pre_business_type_accuracy: {hit_pre_business_type_accuracy:.6f}")


if __name__ == "__main__":
    main()
