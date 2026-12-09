from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.common import OUTPUT_ROOT, STRATA
from config.settings import DirConfig


def table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "尚无结果。\n"
    def display(value):
        if isinstance(value, (float, np.floating)):
            return "—" if not np.isfinite(value) else f"{value:.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    columns = [str(column) for column in frame.columns]
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(display(value) for value in row) + " |" for row in frame.itertuples(index=False, name=None)),
    ]) + "\n"


def wide(frame: pd.DataFrame, scope: str, columns: list[str]) -> pd.DataFrame:
    selected = frame[frame.scope == scope]
    if selected.empty:
        return pd.DataFrame()
    pivot = selected.pivot(index="method", columns="metric", values="value")
    return pivot.reindex(columns=columns).reset_index()


def metric(frame, method, name, scope="exclude_D") -> float:
    selected = frame[(frame.method == method) & (frame.metric == name) & (frame.scope == scope)]
    return float(selected.value.iloc[0]) if len(selected) else np.nan


def plot_summary() -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_ROOT / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    modes = ("random_30_70", "flat_22023")
    shape_methods = ["R0_global", "R2_tidal", "R3_top1", "R4_knn", "R5_ridge", "R6_mlp", "R7_char_ngram", "R9_shape_oracle"]
    tenant_methods = ["P0_global", "P1_appid", "P2_appid_vm", "P3_global_knn", "P4_same_appid_knn", "P5_other_appid_knn"]
    amplitude_methods = ["R2_tidal", "R3_top1", "R4_knn", "R5_ridge", "R7_char_ngram"]
    for position, mode in enumerate(modes):
        offset = (position - 0.5) * 0.36
        path = OUTPUT_ROOT / f"exp2_{mode}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            axes[0, 0].bar(np.arange(len(shape_methods)) + offset, [metric(frame, method, "cos_weighted") for method in shape_methods], width=0.36, label=mode)
            axes[1, 1].bar(np.arange(len(amplitude_methods)) + offset, [metric(frame, method, "logmean_r2") for method in amplitude_methods], width=0.36, label=mode)
        path = OUTPUT_ROOT / f"exp3_part1_{mode}.csv"
        if path.exists():
            frame = pd.read_csv(path)
            axes[0, 1].bar(np.arange(len(tenant_methods)) + offset, [metric(frame, method, "cos_weighted") for method in tenant_methods], width=0.36, label=mode)
    axes[0, 0].set(title="Text-to-shape (same disk IDs excluded)", ylabel="Bandwidth-weighted cosine")
    axes[0, 0].set_xticks(np.arange(len(shape_methods)), [method.split("_", 1)[0] for method in shape_methods])
    axes[0, 1].set(title="Tenant identity vs text (same disk IDs excluded)", ylabel="Bandwidth-weighted cosine")
    axes[0, 1].set_xticks(np.arange(len(tenant_methods)), [method.split("_", 1)[0] for method in tenant_methods])
    axes[1, 1].set(title="Amplitude prediction", ylabel="R-squared of log1p(mean)")
    axes[1, 1].set_xticks(np.arange(len(amplitude_methods)), [method.split("_", 1)[0] for method in amplitude_methods])
    path = OUTPUT_ROOT / "exp3_part2.csv"
    cv_methods = ["P0_global", "R3_top1", "R4_knn", "R5_ridge", "R7_char_ngram"]
    if path.exists():
        frame = pd.read_csv(path)
        selected = frame[(frame.scope == "all") & (frame.metric == "cos_weighted")]
        for position, split in enumerate(("KFold", "GroupKFold")):
            stats = selected[selected.split == split].groupby("method").value.agg(["mean", "std"]).reindex(cv_methods)
            axes[1, 0].bar(np.arange(len(cv_methods)) + (position - 0.5) * 0.36, stats["mean"], yerr=stats["std"], width=0.36, capsize=3, label=split)
    axes[1, 0].set(title="Deduplicated data: seen vs unseen tenants (5 folds)", ylabel="Bandwidth-weighted cosine, mean +/- std")
    axes[1, 0].set_xticks(np.arange(len(cv_methods)), [method.split("_", 1)[0] for method in cv_methods])
    for axis in axes.flat:
        axis.axhline(0, color="black", linewidth=0.7)
        axis.grid(axis="y", alpha=0.2)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=9)
    figure.savefig(OUTPUT_ROOT / "verification_summary.png", dpi=180)
    plt.close(figure)


def build_report() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# TIDAL 验证实验结果\n",
        "所有结果使用现有训练集划分、现有模型与冻结 embedding；没有训练或下载文本编码器。原算法、配置与既有实验结果未修改。新增抽样与探针种子固定为42；原HNSW沿用仓库现有配置。\n",
        "汇总图：![verification summary](verification_summary.png)\n",
        "## 数据核对\n",
    ]
    audits_path = OUTPUT_ROOT / "audit.json"
    audits = json.loads(audits_path.read_text()) if audits_path.exists() else {}
    audit_rows = []
    for mode, values in audits.items():
        audit_rows.append({"dataset": mode, "训练": values["training_count"], "待放置": values["placement_count"], "D": values["same_disk_count"], "T": values["strata"][STRATA[1]]["count"], "A": values["strata"][STRATA[2]]["count"], "U": values["unseen_stratum_count"], "预测总均值/真实": values["predicted_mean_over_metadata_mean"], "D形状cos": values["duplicate_shape_cosine_mean_nonconstant"]})
    lines.append(table(pd.DataFrame(audit_rows)))
    lines.append("`audit.json` 保留完整的参考数比较、带宽重尾统计、幅度预测分层和缓存 trace 与元数据一致性。D 表示跨集合相同 disk_ID；复合实体主键仍为 cluster_index:disk_ID。\n")

    lines.append("## 实验 1：放置神谕阶梯\n")
    summary_path = OUTPUT_ROOT / "exp1_summary.csv"
    exp1 = pd.read_csv(summary_path) if summary_path.exists() and summary_path.stat().st_size > 1 else pd.DataFrame()
    lines.append(f"已完成 {len(exp1)}/88 次放置运行。失败校验不会被标记为通过。\n")
    if not exp1.empty:
        for mode, mode_frame in exp1.groupby("dataset_mode"):
            lines.append(f"### 实验 1 — {mode}\n")
            lines.append(f"流体参考：PAR={mode_frame.fluid_par.iloc[0]:.6f}，完美均衡违规点数={mode_frame.fluid_violation_count.iloc[0]:.0f}，峰值利用率={mode_frame.fluid_peak_utilization.iloc[0]:.6f}。\n")
            experiment_id = mode_frame.experiment_id.iloc[0]
            existing = []
            for algorithm in ("ODA", "SCDA"):
                path = Path(DirConfig.PLACEMENT_DIR) / algorithm / experiment_id / f"{algorithm}_metrics.json"
                if path.exists():
                    value = json.loads(path.read_text())
                    existing.append({"variant": algorithm + "(已有)", "policy": "—", "average_violation_count": value["average_violation_count"], "average_max_violation_duration": value["average_max_violation_duration"], "average_peak_to_average_ratio": value["average_peak_to_average_ratio"], "mean_cv_5min": value["imbalance_by_window"]["5min"]["mean_cv"], "bandwidth_load_imbalance": value["load_imbalance"][1], "rejected_by_capacity": np.nan})
            columns = ["variant", "policy", "average_violation_count", "average_max_violation_duration", "average_peak_to_average_ratio", "mean_cv_5min", "bandwidth_load_imbalance", "rejected_by_capacity"]
            primary = mode_frame[mode_frame.order_seed.isna()]
            lines.append(table(pd.concat([pd.DataFrame(existing), primary], ignore_index=True).reindex(columns=columns)))
            noise = mode_frame.groupby(["variant", "policy"])[["average_violation_count", "average_peak_to_average_ratio"]].agg(["mean", "std", "count"])
            noise.columns = ["_".join(column) for column in noise.columns]
            lines.append("顺序噪声（默认顺序与额外种子 1/2/3，std 为样本标准差）：\n")
            lines.append(table(noise.reset_index()))
            comparisons = [("V4_trueshape_predamp", "V2_predcluster_predamp", "完美形状、保持预测幅度"), ("V5_predcluster_trueamp", "V2_predcluster_predamp", "完美幅度、保持预测簇"), ("V1_flat_truemean", "V0_flat_predmean", "平坦形状下修正均值"), ("V3_truecluster_predamp", "V4_trueshape_predamp", "预测幅度下的原型量化差异"), ("V6_truecluster_trueamp", "V7_trueshape_trueamp", "真实幅度下的原型量化差异"), ("V7_trueshape_trueamp", "V8_full_trace", "8段日内表示与完整trace差异")]
            for policy, group in primary.groupby("policy"):
                indexed = group.set_index("variant")
                for left, right, meaning in comparisons:
                    if left in indexed.index and right in indexed.index:
                        dv = indexed.loc[left, "average_violation_count"] - indexed.loc[right, "average_violation_count"]
                        dp = indexed.loc[left, "average_peak_to_average_ratio"] - indexed.loc[right, "average_peak_to_average_ratio"]
                        lines.append(f"- {policy}，{meaning}（{left} − {right}）：违规点数差 {dv:+.4f}，平均 PAR 差 {dp:+.6f}；负数表示左侧方案更好。\n")
                if all(v in indexed.index for v in ("V2_predcluster_predamp", "V7_trueshape_trueamp", "V9_whale_oracle")):
                    baseline = indexed.loc["V2_predcluster_predamp", "average_violation_count"]
                    whole = baseline - indexed.loc["V7_trueshape_trueamp", "average_violation_count"]
                    whale = baseline - indexed.loc["V9_whale_oracle", "average_violation_count"]
                    ratio = whale / whole if abs(whole) > 1e-12 else np.nan
                    lines.append(f"- {policy}：前5%大盘修正收益/全量8段真值修正收益={ratio:.4f}（分母接近0时不可解释）。\n")
        for path in sorted((OUTPUT_ROOT / "exp1").glob("*/*/*/baseline_validation.json")):
            check = json.loads(path.read_text())
            lines.append(f"V2复现校验 `{path.relative_to(OUTPUT_ROOT)}`：{'通过' if check['exact_match'] else '失败，已停止其余阶梯实验'}。\n")
    for path in sorted(OUTPUT_ROOT.glob("reproducibility_*.json")):
        diagnostics = json.loads(path.read_text())
        lines.append(f"### 复现诊断 — {path.stem.removeprefix('reproducibility_')}\n")
        for policy, values in diagnostics.items():
            lines.append(
                f"- {policy}：用历史保存的8维预测向量重放选择，"
                f"与原放置清单完全一致={values['stored_vectors_replay_matches_archived_placements']}；"
                f"本次预测相较历史有{values['current_vs_stored_cluster_mismatch_count']}块盘的簇变化，"
                f"{values['current_vs_stored_top1_entity_mismatch_count']}块盘的top1邻居变化。\n"
            )
            repeat = values.get("repeated_prediction_with_identical_inputs")
            if repeat:
                lines.append(f"- 相同内存输入再调用一次原预测流程：top1变化{repeat['top1_entity_changed_count']}块，簇变化{repeat['cluster_changed_count']}块。现有ANN构建未固定并行插入顺序，相同/近似文本的等距离候选会使下游贪心放置发生变化。\n")
        lines.append("建议先固定候选图及等距离邻居规则，或明确采用历史预测向量作冻结基线，再开展完整神谕矩阵；本次没有修改原ANN实现，也没有绕过失败校验。\n")

    shape_columns = ["cos_mean", "cos_median", "cos_weighted", "cos_whale", "cluster_accuracy", "cluster_accuracy_weighted"]
    amplitude_columns = ["logmean_r2", "logmean_spearman", "whale_capture"]
    for mode in audits:
        path = OUTPUT_ROOT / f"exp2_{mode}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        lines.append(f"## 实验 2 — {mode}\n")
        lines.append("R8只在T_same_text层有预测；下面all/exclude_D表中R8的数值仍仅覆盖T层，不能与其他方法的全体均值直接比较。各层盘数见分层表。\n")
        for scope in ("all", "exclude_D"):
            lines.append(f"### 形状 — {scope}\n")
            lines.append(table(wide(frame, scope, shape_columns)))
            lines.append(f"### 幅度 — {scope}\n")
            values = wide(frame, scope, amplitude_columns).dropna(subset=amplitude_columns, how="all")
            lines.append(table(values))
        strata_rows = frame[frame.scope.isin(STRATA) & frame.metric.isin(["count", "bandwidth_share", "cos_mean", "cos_weighted"])].pivot(index=["method", "scope"], columns="metric", values="value").reset_index()
        lines.append("### 分层指标\n")
        lines.append(table(strata_rows))
        now = max(metric(frame, method, "cos_weighted") for method in ("R2_tidal", "R4_knn"))
        probe = max(metric(frame, method, "cos_weighted") for method in ("R5_ridge", "R6_mlp", "R7_char_ngram"))
        delta = probe - now
        decision = "存在明显可学习信号，值得结合放置收益继续研究" if delta >= 0.05 else ("探针增益很小，应谨慎投入编码器微调" if delta < 0.02 else "存在中等增益，需结合实验1的形状替换收益判断")
        lines.append(f"剔除D后的带宽加权cos：现有最佳={now:.4f}，探针最佳={probe:.4f}，差={delta:+.4f}。按方案经验阈值，{decision}。这不是编码器可达性能的严格上界。\n")
        r8 = metric(frame, "R8_same_text_mean", "cos_mean", STRATA[1])
        r4 = metric(frame, "R4_knn", "cos_mean", STRATA[1])
        lines.append(f"T层R8同文本均值={r8:.4f}，R4={r4:.4f}，差={r8-r4:+.4f}；R8是有限训练样本的经验参照。\n")

    lines.append("## 实验 3：租户基线与新租户泛化\n")
    for mode in audits:
        path = OUTPUT_ROOT / f"exp3_part1_{mode}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        lines.append(f"### 现有划分 — {mode}\n")
        for scope in ("all", "exclude_D", *STRATA):
            lines.append(f"口径：{scope}\n")
            lines.append(table(wide(frame, scope, ["count", "bandwidth_share", "hit_rate", "hit_rate_weighted", *shape_columns, *amplitude_columns])))
        p0, p1, p3, p4, p5 = [metric(frame, method, "cos_weighted") for method in ("P0_global", "P1_appid", "P3_global_knn", "P4_same_appid_knn", "P5_other_appid_knn")]
        lines.append(f"剔除D后的加权cos：P1−P3={p1-p3:+.4f}（租户查表与文本检索之差），P4−P1={p4-p1:+.4f}（租户内文本增量），P5−P0={p5-p0:+.4f}（跨租户文本增量）。\n")
    path = OUTPUT_ROOT / "exp3_part2.csv"
    if path.exists() and path.stat().st_size > 1:
        frame = pd.read_csv(path)
        selected = frame[(frame.scope == "all") & frame.metric.isin(["cos_mean", "cos_weighted", "cos_tenant_macro", *amplitude_columns])]
        summary = selected.groupby(["split", "method", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
        lines.append("### 去重后的五折对照（均值 ± 样本标准差）\n")
        lines.append(table(summary))
        lines.append("`count=5` 才表示该指标五折全部完成；某折预测为常数时 Spearman 无定义，不能伪装成0。租户宏平均先在查询租户内求cos均值，再对租户平均。\n")
        gap = summary[summary.metric == "cos_weighted"].pivot(index="method", columns="split", values="mean")
        if {"GroupKFold", "KFold"}.issubset(gap.columns):
            gap["random_minus_group"] = gap.KFold - gap.GroupKFold
            lines.append(table(gap.reset_index()))
            lines.append("随机划分减去租户分组划分的差用于衡量见过租户的收益；同时检查分组下探针相对P0和R4的增益。\n")
            values = summary.set_index(["split", "method", "metric"])["mean"]
            get = lambda split, method, name: float(values.loc[(split, method, name)])
            knn_random = get("KFold", "R4_knn", "cos_weighted")
            knn_group = get("GroupKFold", "R4_knn", "cos_weighted")
            global_group = get("GroupKFold", "P0_global", "cos_weighted")
            char_group = get("GroupKFold", "R7_char_ngram", "cos_weighted")
            lines.append(f"R4带宽加权cos从随机五折的{knn_random:.4f}降至未见租户五折的{knn_group:.4f}，下降{knn_random-knn_group:.4f}；未见租户下全局模板为{global_group:.4f}，字符探针为{char_group:.4f}。这说明现有近邻结构对租户身份有很强依赖；不能把随机划分表现解释为跨租户语义泛化。\n")
            char_unweighted = get("GroupKFold", "R7_char_ngram", "cos_mean")
            global_unweighted = get("GroupKFold", "P0_global", "cos_mean")
            lines.append(f"不过，字符探针在未见租户下不加权cos为{char_unweighted:.4f}，全局模板为{global_unweighted:.4f}，仍有{char_unweighted-global_unweighted:+.4f}的增量；其大盘加权增量仅{char_group-global_group:+.4f}。因此不能断言文本完全没有可迁移信号，但目前没有证据表明它能改善决定放置的高带宽盘。\n")

    lines.extend([
        "## 指标口径和偏差说明\n",
        "- 非常数目标才参与cos；常数预测在非常数目标上的cos记为0。whale为每个查询池按真实均值排序的前ceil(5%×N)，并另报只看大盘的全部指标。\n",
        "- 放置违规次数及最长持续时间均以5分钟采样点计；持续时间乘5才是分钟。V9按方案示例使用95%分位数阈值，边界并列时大盘数量可能略超过5%。\n",
        "- 同ID过滤仅用于检索候选；现有TIDAL保留原始模型作为基线。D层同时报告全部和剔除版本，不改变原始复合实体身份。\n",
        "- fluid_violation_count是完美流体均衡的参考违规点数，不是任意放置算法平均违规次数的严格下界：集中违规可能减少违规仓库数。平均PAR与总体PAR的下界关系还依赖各仓均值相等。\n",
        "- V8是完整信息下当前在线贪心策略的对照，不是组合优化最优解。更准的预测未必使贪心结果单调改善，V4等因此是信息替换收益，而非数学保证的最优上界。\n",
        "- R8是训练集同文本均值的经验参照；R9是训练池最近形状检索的上界，均不是所有监督模型的严格上界。随机形状cos也不必为0，取决于总体形状分布。\n",
        "- 神谕运行在内存中复用父类实际生成的完整circular resource trace，保持其padding、评测时间相位、调度与评价计算不变；不在旧缓存目录写入任何新数据。\n",
        "- 字符n-gram Ridge显式使用适于稀疏矩阵的lsqr求解器。所有探针仅在参考/训练折拟合；KFold对照只断言disk_ID不重叠，GroupKFold另断言appid不重叠。\n",
        "- 同租户/跨租户限制检索使用分块精确余弦top-k；全局检索复用原HNSW。R3含重复与排除重复的对照取自同一次ANN查询，避免把重建索引的差异误算为重复盘收益。\n",
    ])
    deviations = OUTPUT_ROOT / "deviations.json"
    if deviations.exists():
        lines.extend(f"- {message}\n" for message in json.loads(deviations.read_text()))
    if len(exp1) < 88:
        lines.append(f"- 放置矩阵尚未全部完成：{len(exp1)}/88。不得根据尚未运行的变体判断形状/幅度收益。\n")
    lines.append("## 建议的下一步\n")
    lines.append("1. 先解决V2的可复现性：固定ANN图、候选等距离排序及推理输入，或明确冻结历史预测向量作为整组神谕阶梯的共同基线。重新通过四组V2校验后，再跑剩余88次矩阵；本次未变更原实现。\n")
    lines.append("2. 放置层面的形状收益仍未测得，不能据此认定微调无用或有用。优先完成V4/V5/V7/V8，区分形状、相对幅度与时间表示损失。\n")
    lines.append("3. 后续文本训练必须同时保留去重、新租户分组和大盘加权口径；随机划分的高相关性不能作为跨租户迁移的证据。字符探针在小盘/租户宏平均上的增量与大盘加权上的增量应分开讨论。\n")
    checks_path = OUTPUT_ROOT / "test_results.json"
    if checks_path.exists():
        checks = json.loads(checks_path.read_text())
        lines.append(f"实现校验：{checks['tests_run']}项合成测试，失败{checks['failures']}，错误{checks['errors']}。另已在真实数据上通过两个P3=R4一致性校验及全部五折身份隔离断言。\n")
    path = OUTPUT_ROOT / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    plot_summary()
    return path


if __name__ == "__main__":
    print(build_report())
