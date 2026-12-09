"""Build a Word atlas with original PNG bytes embedded, using only stdlib."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output" / "motivation"
OUTPUT = ROOT / "docs" / "MOTIVATION_FIGURE_ATLAS.docx"

FIGURES = [
    {
        "title": "图 1｜语义相近，不等于时序负载相同",
        "path": "topk_trace_similarity/dtw-window24/trace_similarity_vs_semantic_similarity_origin.png",
        "read": "横轴是描述文本的语义相似度，纵轴是带宽 trace 相似度；蓝点为 HNSW 找到的最近邻盘，红点为随机配对。",
        "meaning": "语义最近邻整体比随机配对更容易有相似 trace，但即使语义相似度接近 1，蓝点的 trace 相似度仍从很低分布到很高。描述信息可以提供线索，不能直接当作峰谷形状的确定性标签。",
    },
    {
        "title": "图 2｜语义聚类内部的带宽形状仍有差异",
        "path": "description_cluster_and_trace_similarity/threshold0.9-dtw-window24/cluster_overview_bandwidth.png",
        "read": "每个圆代表一个簇；蓝色为描述聚类，红色为大小匹配的随机簇。横轴越靠右表示簇内文本越相似，纵轴 DTW 距离越低表示带宽时序越相近。",
        "meaning": "蓝色簇的文本相似度普遍很高，但带宽 DTW 距离横跨约 15–55，说明高文本一致性并不保证负载时序一致。圆的面积对应簇规模，不能把某个点等同于单块云盘。",
    },
    {
        "title": "图 3｜时间聚合窗口与相似性判别力",
        "path": "shift_resample_trace_similarity/discrimination_metrics_by_window.png",
        "read": "四个面板分别是最近邻与随机配对的均值差、Cohen’s d、最近邻胜过随机配对的概率，以及语义/trace 的 Spearman 相关；横轴为重采样分钟数，不同颜色是时间平移。",
        "meaning": "窗口变大时原始相似度差略增，但效应量、胜率和秩相关总体下降；不同平移曲线几乎重合。180 分钟是兼顾去噪和形状分辨率的工程折中，并非这张图证明的全局最优。",
    },
    {
        "title": "图 4｜一天内存在多种典型峰谷形状",
        "path": "trace_cluster_shape_classifier/trace_cluster_centers.png",
        "read": "八条原型曲线对应 3 小时粒度的一天平均负载形状；纵轴是每条 trace 标准化后的 z-score，故主要比较峰谷时刻，而不是绝对带宽大小。",
        "meaning": "清晨峰、白天峰、晚间峰和夜间峰等形状确实存在，为利用峰谷互补进行放置提供动机。注意：本图来自独立的 KMeans 探索实验；后面的调参混淆矩阵采用 spherical KMeans，两图的簇编号不能逐一对照。",
    },
    {
        "title": "图 5｜形状分类仍存在明显混淆",
        "path": "trace_cluster_classifier_tuning/best_confusion_matrix_normalized.png",
        "read": "纵轴是真实簇，横轴是预测簇；每一行归一化为 1，对角线表示该簇的召回率。最终测试采用 8 个 spherical KMeans 簇和随机森林。",
        "meaning": "簇 0、3、4 的召回约 0.65–0.68，簇 1、2、6 仅约 0.26–0.34；最终测试 macro-F1 为 0.520。当前预测可作为软信息，但还不足以明确保证峰谷互补。",
    },
    {
        "title": "图 6｜配置与描述邻居对均值预测的帮助",
        "path": "config_description_workload_prediction/best_result/r2_log_target_false.png",
        "read": "上排预测带宽均值，下排预测 IOPS 均值；左列只用配置，右列加入最近描述邻居的目标值；柱高是原始目标尺度上的 R²。",
        "meaning": "例如 LightGBM 的带宽 R² 从 0.550 提升到 0.660，IOPS 从 0.530 提升到 0.629。邻居信息有价值，但 R² 仍远非 1；这是独立的均值预测实验，不应直接等同于放置实验的最终效果。",
    },
    {
        "title": "图 7｜对数目标训练会改变原尺度 R²",
        "path": "config_description_workload_prediction/best_result/r2_log_target_true.png",
        "read": "与图 6 同一类模型，但训练时对目标作对数变换；图上 R² 仍在原尺度评价。",
        "meaning": "只用配置时带宽 R² 约 0.28–0.37，加入邻居目标后可达约 0.58–0.67。对数变换可能改善某些误差特性，却不能仅凭这张图断言均值偏差已解决；还需检查预测/真实比、残差和放置侧结果。",
    },
    {
        "title": "图 8｜全部 33,079 块盘与选择规模的折中",
        "path": "flat_bandwidth_subset_all_cv_groups/flat_bandwidth_subset.png",
        "read": "上图为全部盘的 7 日、5 分钟带宽总和；中图将总和除以周均值；下图绿色为贪心选择过程中总和的 CV，其他曲线为五个单盘 CV 分位组在已选集合中的比例。",
        "meaning": "全部盘的聚合 CV 为 0.1912，明显保留周期峰值。随着选择规模增长，低单盘 CV 组占比下降；约 22,000 附近出现目标函数突变，故这里适合作为进一步检查的候选规模，但突变也可能受批量贪心过程影响，不能单凭图像称为理论阈值。",
    },
    {
        "title": "图 9｜从全量池选择 22,023 块盘并交换细化",
        "path": "flat_bandwidth_subset_22023_refined/flat_bandwidth_subset.png",
        "read": "第一行是所选盘的带宽总和，第二行蓝线是所选集合、橙线是同规模随机集合的归一化曲线，第三行是选择历史及五个单盘 CV 组占比；红星表示 swap refinement 后的结果。",
        "meaning": "从 33,079 块盘中选 22,023 块后，聚合 CV 为 0.0244，随机子集 CV 中位数约 0.1922。但最低 CV 组约占 29.6%（原始总体约 20%），存在偏向低波动盘的选择偏差；图中少数瞬时深谷也未消失。",
    },
    {
        "title": "图 10｜共享候选池下的 22,023 块盘结果",
        "path": "shared_flat_bandwidth_subset_22023/flat_bandwidth_subset.png",
        "read": "与图 9 的读法相同，但这里先固定随机 30/70 数据划分，仅在其中 23,156 块测试候选盘里选择 22,023 块，便于与共用训练集的随机划分方案比较。",
        "meaning": "聚合 CV 为 0.0601，随机同规模子集 CV 中位数约 0.1893；五个单盘 CV 组在所选集合中约各占 19%–21%。由于候选池不同，不能把图 9 与图 10 的 CV 差异归因于同一种算法的优劣，且平缓的真实负载不等于预测放置已经有效。",
    },
]

N = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
    "cp": "http://schemas.openxmlformats.org/package/2006/metadata/core-properties",
    "dc": "http://purl.org/dc/elements/1.1/",
    "dcterms": "http://purl.org/dc/terms/",
    "xsi": "http://www.w3.org/2001/XMLSchema-instance",
    "vt": "http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes",
    "ep": "http://schemas.openxmlformats.org/officeDocument/2006/extended-properties",
}
for prefix, uri in N.items():
    if prefix not in {"pr", "ct", "ep", "vt"}:
        ET.register_namespace(prefix, uri)


def q(prefix: str, local: str) -> str:
    return f"{{{N[prefix]}}}{local}"


def sub(parent: ET.Element, prefix: str, tag: str, **attrs: str) -> ET.Element:
    return ET.SubElement(parent, q(prefix, tag), {q(*k.split("_", 1)) if "_" in k else k: v for k, v in attrs.items()})


def xml_bytes(element: ET.Element) -> bytes:
    return ET.tostring(element, encoding="utf-8", xml_declaration=True)


def add_paragraph(body: ET.Element, text: str, style: str = "Normal", page_break: bool = False) -> None:
    p = sub(body, "w", "p")
    ppr = sub(p, "w", "pPr")
    sub(ppr, "w", "pStyle", w_val=style)
    if page_break:
        sub(ppr, "w", "pageBreakBefore")
    run = sub(p, "w", "r")
    t = sub(run, "w", "t")
    t.text = text


def png_dimensions(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Expected PNG input")
    return struct.unpack(">II", data[16:24])


def add_picture(body: ET.Element, image_number: int, data: bytes, title: str) -> None:
    width, height = png_dimensions(data)
    max_cx = int(10.3 * 914400)
    max_cy = int(5.2 * 914400)
    scale = min(max_cx / width, max_cy / height)
    cx, cy = round(width * scale), round(height * scale)

    p = sub(body, "w", "p")
    ppr = sub(p, "w", "pPr")
    sub(ppr, "w", "jc", w_val="center")
    sub(ppr, "w", "spacing", w_after="80")
    drawing = sub(sub(p, "w", "r"), "w", "drawing")
    inline = sub(drawing, "wp", "inline", distT="0", distB="0", distL="0", distR="0")
    sub(inline, "wp", "extent", cx=str(cx), cy=str(cy))
    sub(inline, "wp", "docPr", id=str(image_number), name=f"Figure {image_number}", descr=title)
    frame = sub(inline, "wp", "cNvGraphicFramePr")
    sub(frame, "a", "graphicFrameLocks", noChangeAspect="1")
    graphic = sub(inline, "a", "graphic")
    data_node = sub(graphic, "a", "graphicData", uri=N["pic"])
    picture = sub(data_node, "pic", "pic")
    nv = sub(picture, "pic", "nvPicPr")
    sub(nv, "pic", "cNvPr", id=str(image_number), name=f"figure_{image_number}.png")
    sub(nv, "pic", "cNvPicPr")
    fill = sub(picture, "pic", "blipFill")
    sub(fill, "a", "blip", r_embed=f"rId{image_number + 2}")
    stretch = sub(fill, "a", "stretch")
    sub(stretch, "a", "fillRect")
    shape = sub(picture, "pic", "spPr")
    transform = sub(shape, "a", "xfrm")
    sub(transform, "a", "off", x="0", y="0")
    sub(transform, "a", "ext", cx=str(cx), cy=str(cy))
    geometry = sub(shape, "a", "prstGeom", prst="rect")
    sub(geometry, "a", "avLst")


def style(parent: ET.Element, name: str, size: int, bold: bool = False, before: int = 0, after: int = 80) -> None:
    node = sub(parent, "w", "style", w_type="paragraph", w_styleId=name)
    sub(node, "w", "name", w_val=name)
    ppr = sub(node, "w", "pPr")
    sub(ppr, "w", "spacing", w_before=str(before), w_after=str(after), w_line="240", w_lineRule="auto")
    rpr = sub(node, "w", "rPr")
    sub(rpr, "w", "rFonts", w_ascii="Aptos", w_hAnsi="Aptos", w_eastAsia="Microsoft YaHei")
    if bold:
        sub(rpr, "w", "b")
    sub(rpr, "w", "sz", w_val=str(size))


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sources = [(SOURCE / figure["path"]).read_bytes() for figure in FIGURES]

    styles = ET.Element(q("w", "styles"))
    style(styles, "Normal", 19)
    style(styles, "Title", 34, True, after=240)
    style(styles, "Subtitle", 22, after=180)
    style(styles, "Heading1", 25, True, after=140)
    style(styles, "Caption", 19, after=90)
    style(styles, "Source", 15, after=40)

    document = ET.Element(q("w", "document"))
    body = sub(document, "w", "body")
    add_paragraph(body, "TIDAL｜Motivation 关键图册", "Title")
    add_paragraph(body, "原图嵌入 · 中文读图说明 · 可直接复制图片", "Subtitle")
    add_paragraph(body, "整理范围：output/motivation 中的 613 张 PNG；精选 10 张构成研究动机与当前证据链。", "Normal")
    add_paragraph(body, "阅读顺序：语义与 trace 的关系 → 时间分辨率 → 形状与均值预测 → 平缓子集选择。", "Normal")
    add_paragraph(body, "使用说明：每张图作为 Word 内嵌图片保存，双击或右键可复制原图；文档未使用外链，也未将图片写成 Markdown 引用。", "Normal")
    add_paragraph(body, "解释边界：前七张是动机/预测实验，后三张是带宽真实 trace 的子集选择。真实 trace 的平缓性不能自动证明预测放置收益。", "Normal")
    add_paragraph(body, "图目", "Heading1")
    for figure in FIGURES:
        add_paragraph(body, figure["title"], "Normal")

    for index, (figure, source_bytes) in enumerate(zip(FIGURES, sources), start=1):
        add_paragraph(body, figure["title"], "Heading1", page_break=True)
        add_picture(body, index, source_bytes, figure["title"])
        add_paragraph(body, "读图：" + figure["read"], "Caption")
        add_paragraph(body, "说明：" + figure["meaning"], "Caption")
        add_paragraph(body, "原图：output/motivation/" + figure["path"], "Source")

    section = sub(body, "w", "sectPr")
    sub(section, "w", "pgSz", w_w="16838", w_h="11906", w_orient="landscape")
    sub(section, "w", "pgMar", w_top="750", w_right="700", w_bottom="750", w_left="700", w_header="350", w_footer="350", w_gutter="0")

    content_types = ET.Element(q("ct", "Types"))
    ET.SubElement(content_types, q("ct", "Default"), {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"})
    ET.SubElement(content_types, q("ct", "Default"), {"Extension": "xml", "ContentType": "application/xml"})
    ET.SubElement(content_types, q("ct", "Default"), {"Extension": "png", "ContentType": "image/png"})
    for part, mime in [
        ("/word/document.xml", "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"),
        ("/word/styles.xml", "application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"),
        ("/docProps/core.xml", "application/vnd.openxmlformats-package.core-properties+xml"),
        ("/docProps/app.xml", "application/vnd.openxmlformats-officedocument.extended-properties+xml"),
    ]:
        ET.SubElement(content_types, q("ct", "Override"), {"PartName": part, "ContentType": mime})

    root_rels = ET.Element(q("pr", "Relationships"))
    for rid, target, reltype in [
        ("rId1", "word/document.xml", "officeDocument"),
        ("rId2", "docProps/core.xml", "metadata/core-properties"),
        ("rId3", "docProps/app.xml", "extended-properties"),
    ]:
        ET.SubElement(root_rels, q("pr", "Relationship"), {"Id": rid, "Type": "http://schemas.openxmlformats.org/" + ("package/2006/relationships/" if rid == "rId2" else "officeDocument/2006/relationships/") + reltype, "Target": target})

    word_rels = ET.Element(q("pr", "Relationships"))
    ET.SubElement(word_rels, q("pr", "Relationship"), {"Id": "rId1", "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles", "Target": "styles.xml"})
    for index in range(1, len(FIGURES) + 1):
        ET.SubElement(word_rels, q("pr", "Relationship"), {"Id": f"rId{index + 2}", "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", "Target": f"media/figure_{index}.png"})

    core = ET.Element(q("cp", "coreProperties"))
    sub(core, "dc", "title").text = "TIDAL Motivation 关键图册"
    sub(core, "dc", "creator").text = "TIDAL project"
    sub(core, "dc", "description").text = "精选图表、原始图片副本与中文说明"
    created = sub(core, "dcterms", "created", xsi_type="dcterms:W3CDTF")
    created.text = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    app = ET.Element(q("ep", "Properties"))
    sub(app, "ep", "Application").text = "TIDAL figure atlas builder"

    with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in [
            ("[Content_Types].xml", xml_bytes(content_types)),
            ("_rels/.rels", xml_bytes(root_rels)),
            ("docProps/core.xml", xml_bytes(core)),
            ("docProps/app.xml", xml_bytes(app)),
            ("word/document.xml", xml_bytes(document)),
            ("word/styles.xml", xml_bytes(styles)),
            ("word/_rels/document.xml.rels", xml_bytes(word_rels)),
        ]:
            archive.writestr(name, data)
        for index, source_bytes in enumerate(sources, start=1):
            archive.writestr(f"word/media/figure_{index}.png", source_bytes)
    print(f"Created {OUTPUT} with {len(FIGURES)} embedded original PNGs")


if __name__ == "__main__":
    build()
