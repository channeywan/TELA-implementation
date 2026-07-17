from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS_CSV = Path(
    "/data/tidal_info/tidal2/output/motivation/"
    "config_description_workload_prediction/model_metrics.csv"
)
OUTPUT_DIR = METRICS_CSV.parent

MODEL_ORDER = ["lightgbm", "randomforest", "xgboost"]
MODEL_LABELS = {
    "lightgbm": "LightGBM",
    "randomforest": "Random Forest",
    "xgboost": "XGBoost",
}
FEATURE_SETS = [
    ("config_only", "Config only"),
    ("config_plus_nearest_description_target", "Config + nearest description target"),
]
TARGETS = [
    ("avg_bandwidth", "Bandwidth"),
    ("avg_IOPS", "IOPS"),
]


def normalize_model_name(model_name):
    return str(model_name).strip().lower().replace("_", "")


def load_metrics(csv_path):
    df = pd.read_csv(csv_path)
    required_columns = {
        "r2",
        "log_r2",
        "target",
        "feature_set",
        "model",
        "log_target",
    }

    df = df.copy()
    df["model_key"] = df["model"].map(normalize_model_name)
    return df[df["model_key"].isin(MODEL_ORDER)]


def metric_values(df, *, feature_set, target, log_target, metric):
    selected = df[
        (df["feature_set"] == feature_set)
        & (df["target"] == target)
        & (df["log_target"] == log_target)
    ]
    selected.to_csv(OUTPUT_DIR / f"selected_{feature_set}_{target}_{log_target}.csv")
    values = (
        selected.drop_duplicates(subset=["model_key"], keep="last")
        .set_index("model_key")
        .reindex(MODEL_ORDER)[metric]
    )
    if values.isna().any():
        missing_models = [MODEL_LABELS[key] for key in values[values.isna()].index]
        raise ValueError(
            "Missing data for "
            f"feature_set={feature_set}, target={target}, "
            f"log_target={log_target}, metric={metric}: "
            + ", ".join(missing_models)
        )
    return values


def plot_metric(df, *, log_target, metric, output_name, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    x_labels = [MODEL_LABELS[key] for key in MODEL_ORDER]

    for row_index, (target, target_label) in enumerate(TARGETS):
        for col_index, (feature_set, feature_label) in enumerate(FEATURE_SETS):
            ax = axes[row_index][col_index]
            values = metric_values(
                df,
                feature_set=feature_set,
                target=target,
                log_target=log_target,
                metric=metric,
            )
            bars = ax.bar(x_labels, values.values, color=colors, width=0.62)
            ax.set_title(f"{target_label} | {feature_label}", fontsize=11)
            ax.set_ylim(0, max(1.0, values.max() * 1.15))
            ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
            ax.tick_params(axis="x", rotation=18)

            for bar, value in zip(bars, values.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

            if col_index == 0:
                ax.set_ylabel(metric)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_path = OUTPUT_DIR / output_name
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def main():
    df = load_metrics(METRICS_CSV)
    output_paths = [
        plot_metric(
            df,
            log_target=False,
            metric="r2",
            output_name="r2_log_target_false.png",
            title="R2 when log_target=false",
        ),
        plot_metric(
            df,
            log_target=True,
            metric="r2",
            output_name="r2_log_target_true.png",
            title="R2 when log_target=true",
        ),
        # plot_metric(
        #     df,
        #     log_target=True,
        #     metric="log_r2",
        #     output_name="log_r2_log_target_true.png",
        #     title="Log R2 when log_target=true",
        # ),
    ]
    for output_path in output_paths:
        print(output_path)


if __name__ == "__main__":
    main()
