import os
import numpy as np


class DirConfig:

    # 项目根目录
    PROJECT_ROOT = os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))

    # 数据目录
    TRACE_ROOT = "/data/Tencent_CVD/workload/0521"
    CLUSTER_INFO_ROOT = "/data/tidal_info/tidal2/cluster_info"
    CLUSTER_TRACE_DB_ROOT = "/data/tidal_info/cluster_trace_db"
    # 输出目录
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")
    VISUALIZATION_TRACE_DIR = os.path.join(OUTPUT_DIR, "visualization_trace")
    STATISTIC_DIR = os.path.join(OUTPUT_DIR, "statistic")
    PLACEMENT_DIR = os.path.join(OUTPUT_DIR, "placement")
    ODA_DIR = os.path.join(PLACEMENT_DIR, "ODA")
    SCDA_DIR = os.path.join(PLACEMENT_DIR, "SCDA")
    TELA_DIR = os.path.join(PLACEMENT_DIR, "Tela")
    Oracle_DIR = os.path.join(PLACEMENT_DIR, "Oracle")
    TIDAL_DIR = os.path.join(PLACEMENT_DIR, "TIDAL")
    RoundRobin_DIR = os.path.join(PLACEMENT_DIR, "RoundRobin")
    # 模型保存目录
    MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
    TEMP_DIR = os.path.join(OUTPUT_DIR, "temp")
    TRASH_DIR = os.path.join(TEMP_DIR, "trash")
    INTERMEDIATE_DIR = os.path.join(TEMP_DIR, "intermediate")
    MOTIVATION_DIR = os.path.join(OUTPUT_DIR, "motivation")
    EVALUATION_DIR = os.path.join(OUTPUT_DIR, "evaluation")
    # 确保目录存在

    @classmethod
    def ensure_dirs(cls):
        """确保必要的目录存在"""
        for dir_path in [
            cls.OUTPUT_DIR,
            cls.VISUALIZATION_TRACE_DIR,
            cls.STATISTIC_DIR,
            cls.PLACEMENT_DIR,
            cls.ODA_DIR,
            cls.SCDA_DIR,
            cls.TELA_DIR,
            cls.Oracle_DIR,
            cls.TIDAL_DIR,
            cls.RoundRobin_DIR,
            cls.MODEL_DIR,
            cls.TEMP_DIR,
            cls.TRASH_DIR,
            cls.INTERMEDIATE_DIR,
            cls.MOTIVATION_DIR,
            cls.EVALUATION_DIR,
        ]:
            os.makedirs(dir_path, exist_ok=True)


class DataConfig:
    # Dataset membership is fixed so configured aggregate resource means remain
    # reproducible. Algorithm estimators and placement order use the CLI seed.
    DATASET_SPLIT_RANDOM_STATE = 42

    # 选择分析的集群列表
    # 400, 401, 405, 406, 407, 408, 413, 414, 415, 436, 437, 452, 456, 458, 476, 477, 478, 486, 487, 511, 517, 518, 519,
    # 520, 521, 529, 532, 538, 546, 547, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 576, 577, 578, 588,
    # 589, 602, 604, 605, 606, 609, 610, 650, 652, 653, 656, 662, 674, 676, 677, 685, 686, 697, 698, 700
    CLUSTER_INDEX_LIST_ODA = [407, 408, 415, 436, 437, 456, 458,
                              511, 517, 518, 520, 538, 546, 560, 564, 565, 566, 567, 577, 588]
    CLUSTER_INDEX_LIST_TRAIN = [400, 401, 405, 406,
                                413, 414, 452, 476, 477, 478, 486, 487, 519]
    CLUSTER_INDEX_LIST_PREDICT = [407, 408, 415, 436, 437, 456, 458,
                                  511, 517, 518, 520, 538, 546, 560, 564, 565, 566, 567, 577, 588]
    CLUSTER_INDEX_LIST_ORACLE = [407, 408, 415, 436, 437, 456, 458,
                                 511, 517, 518, 520, 538, 546, 560, 564, 565, 566, 567, 577, 588]
    REQUEST_BUSINESS_TYPE_CLUSTER_INDEX_LIST = [400, 401, 405, 406, 413, 414, 452, 476, 477, 478, 486, 487, 519, 521, 529, 532, 547, 561, 562, 563, 568, 569, 570, 571, 576,
                                                578, 589, 602, 604, 605, 606, 609, 610, 650, 652, 653, 656, 662, 674, 676, 677, 685, 686, 697, 698, 700, 704, 709, 727, 735, 736, 742, 748, 752, 753, 754, 756, 757, 771]
    SELECT_CLUSTER_INDEX_LIST = [407, 408, 415, 436, 437, 456, 458,
                                 511, 517, 518, 520, 538, 546, 560, 564, 565, 566, 567, 577, 588]
    CLUSTER_DIR_LIST = [400, 401, 405, 406, 407, 408, 413, 414, 415, 436, 437, 452, 456, 458, 476, 477, 478, 486, 487, 511, 517, 518, 519,
                        520, 521, 529, 532, 538, 546, 547, 560, 561, 562, 563, 564, 565, 566, 567, 568, 569, 570, 571, 576, 577, 578, 588,
                        589, 602, 604, 605, 606, 609, 610, 650, 652, 653, 656, 662, 674, 676, 677, 685, 686, 697, 698, 700, 704, 709, 727, 735, 736,
                        742, 748, 752, 753, 754, 756, 757, 771]

    # 评价时间数量（一周，每个采样点 5 分钟）
    EVALUATE_TIME_NUMBER = 2016
    MAX_BANDWIDTH_THRESHOLD = 1e7
    # Default target for the flat-subset search. Placement counts come from the
    # active dataset partition rather than a global constant.
    DEFAULT_FLAT_SUBSET_SIZE = 22_023

    # 云盘最小生命周期（时间戳）
    MIN_TIMESTAMP_NUM = 2016
    TRACE_LEN = 288 * 7

    # 时序间隔
    TIME_INTERVAL = 1

    # 时间窗口长度(小时)for coach
    TIME_WINDOW_LENGTH = 4

    # 检测的时间窗口大小for tela
    VIOLATION_WINDOW_SIZE = 4500

    # 一个时间窗口内发生违反SLA的次数，超过即满载
    MAX_VIOLATION_OCCURRENCE = 2000
    MAX_OVERLOAD_LIFETIME_OCCURRENCE = 150
    RESERVATION_RATE_FOR_MONITOR = 0.8
    WINDOWS_LENGTH_IN_ONE_DAY = [
        "5min",  "30min", "1h","2h" ,"3h", "4h", "6h", "8h"]
    TRACE_VECTOR_INTERVAL = 12
    BUSINESS_TYPE_LIST = ["game-service", "office-system", "gov-public-service", "corp-website-portal", "ecommerce-retail", "local-service-delivery", "media-video-streaming", "media-news-portal", "finance-payment", "data-collection-delivery", "ai-machine-learning", "dev-test-env", "education-learning", "community-social-forum",
                          "compute-simulation", "personal-use", "iot-saas-platform", "logistics-mobility", "travel-hospitality", "infra-node", "infra-coordination", "infra-database", "infra-message-queue", "infra-cloud-function", "infra-jumpbox", "infra-cache", "infra-logging-monitoring", "generic-autoscaling", "generic-unknown"]


class ModelConfig:
    """模型相关配置"""

    # 阈值设置
    IO_LINE = 100
    BANDWIDTH_LINE = 25

    # 聚类参数
    SCDA_CLUSTER_K = 3
    TELA_CLUSTER_K = 5

    # 预留比例
    RESERVATION_RATE = 0.95

    EPISODES = 1

    # 监控预留率（用于SLA违反检测）
    RESERVATION_RATE_FOR_MONITOR = 0.8
    PEAK_PREDICTION_TOLERANCE_FACTOR = 1.3

    # These are the effective monitor values hard-coded by the original
    # placement implementation.  Naming them here keeps that behavior while
    # making the active configuration explicit and reusable.
    PLACEMENT_VIOLATION_WINDOW_SIZE = 1600
    PLACEMENT_MAX_VIOLATION_OCCURRENCE = 650


class WarehouseConfig:
    WAREHOUSE_NUMBER = 6
    CAPACITY_RATIO = np.full(WAREHOUSE_NUMBER, 1.3, dtype=np.float64)
    BANDWIDTH_RATIO = np.full(WAREHOUSE_NUMBER, 1.2, dtype=np.float64)

    # Each mean is the corresponding placement-pool sum divided by the six
    # warehouses. Bandwidth uses the per-disk avg_bandwidth metadata field.
    DATASET_RESOURCE_MEANS = {
        "random_30_70": {
            "capacity_mean": 9_176_038 / WAREHOUSE_NUMBER,
            "bandwidth_mean": 5_198_047_463.990_08 / WAREHOUSE_NUMBER,
        },
        "flat_22023": {
            "capacity_mean": 5_353_398 / WAREHOUSE_NUMBER,
            "bandwidth_mean": 1_750_580_205.966_766 / WAREHOUSE_NUMBER,
        },
    }

    @classmethod
    def resource_means(cls, dataset_mode: str) -> tuple[float, float]:
        try:
            configured = cls.DATASET_RESOURCE_MEANS[dataset_mode]
        except KeyError as exc:
            raise ValueError(
                f"no warehouse resource means configured for {dataset_mode!r}"
            ) from exc
        return (
            float(configured["capacity_mean"]),
            float(configured["bandwidth_mean"]),
        )

    @classmethod
    def warehouse_max(cls, dataset_mode: str) -> np.ndarray:
        capacity_mean, bandwidth_mean = cls.resource_means(dataset_mode)
        return np.column_stack(
            (
                cls.CAPACITY_RATIO * capacity_mean,
                cls.BANDWIDTH_RATIO * bandwidth_mean,
            )
        )
