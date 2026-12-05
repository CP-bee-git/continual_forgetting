"""Build an independent, audit-oriented ABCDEF experiment report.

The script intentionally does not modify the existing report builder or result
exporter.  It accepts a run directory so a later full-dataset run can be
reported without changing this file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "程序/模型与日志/ABCDEF_main_20261201_0241"
DEFAULT_OUTPUT = ROOT / "报告/ABCDEF_full_experiment_report_draft.docx"
DATA_ROOT = ROOT / "数据集"

DOMAIN_NAMES = {
    "A_CWRU": "A · CWRU",
    "B_JNU": "B · JNU",
    "C_UESTC": "C · UESTC",
    "D_Ottawa": "D · Ottawa",
    "E_PU": "E · PU",
    "F_SEU": "F · SEU",
}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "macro_recall": "Macro-Recall",
    "loss": "Loss",
}
CLASS_KEYS = ("normal", "inner_race", "outer_race")


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def first_present(mapping: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def ordered_stages(stages: list[Any]) -> list[str]:
    """Keep the protocol order instead of lexical order (after_F < initial_A)."""
    names = list(dict.fromkeys(str(stage) for stage in stages))
    rank = {"initial_A": 0}
    for index, letter in enumerate("BCDEFGHIJKLMNOPQRSTUVWXYZ", start=1):
        rank[f"after_{letter}"] = index
    return sorted(names, key=lambda name: (rank.get(name, 10_000), name))


def ordered_tasks(tasks: list[Any]) -> list[str]:
    names = list(dict.fromkeys(str(task) for task in tasks))
    rank = {f"{letter}_": index for index, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
    return sorted(names, key=lambda name: (rank.get(name[:2], 10_000), name))


def number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def values(records: list[dict[str, Any]], key: str) -> list[float]:
    result = []
    for record in records:
        value = number(record.get(key))
        if value is not None:
            result.append(value)
    return result


def stats(items: list[float]) -> tuple[float | None, float | None]:
    if not items:
        return None, None
    return mean(items), stdev(items) if len(items) > 1 else 0.0


def fmt(value: Any, digits: int = 3) -> str:
    numeric = number(value)
    return "NA" if numeric is None else f"{numeric:.{digits}f}"


def fmt_pct(value: Any, digits: int = 2) -> str:
    numeric = number(value)
    return "NA" if numeric is None else f"{100 * numeric:.{digits}f}%"


def fmt_mean_std(items: list[float], percentage: bool = False) -> str:
    avg, deviation = stats(items)
    if avg is None:
        return "NA"
    if percentage:
        return f"{100 * avg:.2f} ± {100 * (deviation or 0):.2f}%"
    return f"{avg:.4f} ± {(deviation or 0):.4f}"


def relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT.parent))
    except ValueError:
        return str(path)


def load_run(run: Path) -> dict[str, Any]:
    config = read_json(run / "run_config.json")
    combined = read_json(run / "stage_metrics.json")
    seeds: dict[str, dict[str, Any]] = {}

    if combined:
        for key, value in combined.items():
            if isinstance(value, dict) and isinstance(value.get("scores"), dict):
                seeds[str(key)] = value

    if not seeds:
        for child in sorted(run.iterdir()) if run.is_dir() else []:
            if not child.is_dir() or not child.name.isdigit():
                continue
            stage_metrics = read_json(child / "stage_metrics.json")
            if stage_metrics.get("scores"):
                seeds[child.name] = stage_metrics

    stages = as_list(config.get("stages"))
    tasks = as_list(config.get("tasks"))
    if not stages:
        stages = ordered_stages([stage for seed in seeds.values() for stage in as_dict(seed.get("scores"))])
    else:
        stages = ordered_stages(stages)
    if not tasks:
        task_set = as_dict(config.get("experiments")).get("ABCDEF", [])
        tasks = list(task_set) if task_set else ordered_tasks([task for seed in seeds.values()
            for stage in as_dict(seed.get("scores")).values()
            for task in as_dict(stage)])
    tasks = ordered_tasks(tasks)

    return {
        "path": run,
        "exists": run.exists(),
        "config": config,
        "seeds": seeds,
        "stages": stages,
        "tasks": tasks,
        "split_manifests": read_json(run / "split_manifests.json"),
        "full_manifest": read_json(DATA_ROOT / "full_dataset_manifest.json"),
    }


def score_records(run_data: dict[str, Any], stage: str, task: str) -> list[dict[str, Any]]:
    records = []
    for seed_data in run_data["seeds"].values():
        score = as_dict(as_dict(seed_data.get("scores")).get(stage)).get(task)
        if isinstance(score, dict):
            records.append(score)
    return records


def score_by_seed(run_data: dict[str, Any], stage: str, task: str) -> dict[str, dict[str, Any]]:
    result = {}
    for seed, seed_data in run_data["seeds"].items():
        score = as_dict(as_dict(seed_data.get("scores")).get(stage)).get(task)
        if isinstance(score, dict):
            result[seed] = score
    return result


def intro_stage(task: str, tasks: list[str], stages: list[str]) -> str | None:
    try:
        index = tasks.index(task)
    except ValueError:
        return None
    return stages[index] if index < len(stages) else None


def set_run_font(run: Any, size: float = 9.5, bold: bool = False) -> None:
    run.font.name = "Noto Sans CJK JP"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK JP")
    run.font.size = Pt(size)
    run.bold = bold


def set_cell(cell: Any, text: Any, bold: bool = False, size: float = 8.5) -> None:
    cell.text = str(text)
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            set_run_font(run, size=size, bold=bold)


def add_table(doc: Document, headers: list[Any], rows: list[list[Any]], size: float = 8.5) -> Any:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell(cell, header, bold=True, size=size)
    for row in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            set_cell(cell, value, size=size)
    return table


def add_landscape_section(doc: Document) -> None:
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)


def audit_rows(run_data: dict[str, Any]) -> list[list[Any]]:
    rows = []
    manifests = as_dict(run_data.get("split_manifests"))
    for task in run_data["tasks"]:
        manifest = as_dict(manifests.get(task))
        records = as_list(manifest.get("records"))
        counts = as_dict(manifest.get("counts"))
        labels = sorted({str(record.get("label", "NA")) for record in records})
        rates = sorted({str(record.get("native_rate_hz", "NA")) for record in records})
        rows.append([
            task,
            DOMAIN_NAMES.get(task, task),
            len(records) if records else "NA",
            ", ".join(labels) or "NA",
            ", ".join(rates) or "NA",
            sum(int(as_dict(counts.get(split)).get(label, 0) or 0)
                for split in ("train", "validation", "test")
                for label in as_dict(counts.get(split))) if counts else "NA",
            sum(int(v or 0) for v in as_dict(counts.get("train")).values()) if counts else "NA",
            sum(int(v or 0) for v in as_dict(counts.get("validation")).values()) if counts else "NA",
            sum(int(v or 0) for v in as_dict(counts.get("test")).values()) if counts else "NA",
        ])
    return rows


def full_audit_rows(run_data: dict[str, Any]) -> list[list[Any]]:
    rows = []
    datasets = as_dict(run_data.get("full_manifest").get("datasets"))
    for dataset, manifest in datasets.items():
        records = as_list(as_dict(manifest).get("records"))
        status_counts: dict[str, int] = {}
        for record in records:
            status = str(as_dict(record).get("record_status", "unknown"))
            status_counts[status] = status_counts.get(status, 0) + 1
        rows.append([
            dataset,
            as_dict(manifest).get("scope", "NA"),
            len(records),
            status_counts.get("mapped_three_class", 0),
            status_counts.get("unmapped_extra_class", 0),
            status_counts.get("raw_record", 0),
            as_dict(manifest).get("source", "local scan"),
        ])
    return rows


def log_summary(run: Path, seed: str) -> list[Any]:
    path = run / seed / "training_log.csv"
    if not path.exists():
        return [seed, "NA", "NA", "NA", relative(path), "NA"]
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, UnicodeError, csv.Error):
        return [seed, "NA", "NA", "NA", relative(path), "NA"]
    stages = sorted({row.get("stage", "") for row in rows if row.get("stage")})
    updates = sum(int(float(row.get("update_steps", 0) or 0)) for row in rows)
    last = rows[-1] if rows else {}
    return [seed, len(rows), ", ".join(stages) or "NA", updates, relative(path), last.get("stage", "NA")]


def checkpoint_rows(run: Path, seeds: list[str], stages: list[str]) -> list[list[Any]]:
    rows = []
    for seed in seeds:
        for stage in stages:
            filename = "wdcnn_" + stage + ".pt"
            path = run / seed / filename
            rows.append([seed, stage, "存在" if path.exists() else "缺失", relative(path)])
    return rows


def build_doc(run_data: dict[str, Any], output: Path) -> None:
    run = run_data["path"]
    config = run_data["config"]
    stages = run_data["stages"]
    tasks = run_data["tasks"]
    seeds = sorted(run_data["seeds"])

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    normal = doc.styles["Normal"]
    normal.font.name = "Noto Sans CJK JP"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Noto Sans CJK JP")
    normal.font.size = Pt(10.5)

    title = doc.add_heading("ABCDEF 六数据集持续学习遗忘实验报告（独立草稿）", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph(
        "报告生成日期：2026-12-04；本文件由独立报告生成器生成，不覆盖原有“持续学习(遗忘探索).docx”。"
    )
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("1. 报告状态与实验范围", 1)
    if run_data["exists"] and seeds:
        status = f"已读取 run：{relative(run)}；发现 {len(seeds)} 个包含 stage_metrics 的 seed。"
    elif run_data["exists"]:
        status = f"run 目录存在但尚未发现可用 stage_metrics：{relative(run)}。本报告保留配置和审计占位。"
    else:
        status = f"指定 run 尚不存在：{relative(run)}。本报告是待训练占位稿，数值字段以 NA 表示。"
    doc.add_paragraph(status)
    doc.add_paragraph(
        "实验主题是固定三类标签空间下的跨数据集/跨域顺序学习：normal=0、inner_race=1、outer_race=2。"
        "A 组可从工况、设备和采样系统变化角度观察，B 组可从同一滚动轴承诊断主题的跨数据集迁移角度观察；"
        "两组共用同一六域序列，不是两组统计独立的重复实验。"
    )
    doc.add_paragraph(
        "完整数据集要求与当前 run 状态分开记录。若指定 run 仍使用 PU/SEU 选定文件，报告会明确标为 selected subset，"
        "不会将其写成完整数据集泛化结果。"
    )

    doc.add_heading("2. 数据集与审计清单", 1)
    add_table(
        doc,
        ["域", "名称", "记录数", "标签", "原生采样率(Hz)", "总窗口数", "训练窗", "验证窗", "测试窗"],
        audit_rows(run_data),
    )
    doc.add_paragraph(
        "窗口数来自 run 的 split_manifests.json；记录数、标签、采样率和路径应与数据集审计 manifest 交叉核对。"
        "当前仓库中的 PU 与 SEU 审计文件分别为 `数据集/external/pu_domain_manifest.json` 和 "
        "`数据集/external/seu_domain_manifest.json`；若未来 full run 使用新的 manifest，应将其路径写入 run 配置。"
    )
    full_rows = full_audit_rows(run_data)
    if full_rows:
        doc.add_heading("2.1 本地全集文件审计（可选输入）", 2)
        add_table(
            doc,
            ["数据集", "扫描范围", "本地记录数", "三分类", "额外类别", "未映射", "来源字段"],
            full_rows,
            size=8,
        )
        doc.add_paragraph(
            "本表读取 `数据集/full_dataset_manifest.json`。其 scope 为 local_available_files_only，"
            "只说明当前工作区可见文件，不能证明远程数据源已经完整下载；完整数据集训练仍需在 run 的 split manifest、"
            "下载清单和校验记录中单独确认。"
        )
    doc.add_paragraph(
        "审计结论占位：数据完整性 [待核验]；重复记录/跨 split 泄漏 [待核验]；标签映射 [待核验]；"
        "采样率与重采样依据 [待核验]；完整数据集覆盖率 [待核验]。"
    )

    doc.add_heading("3. 训练配置与模型", 1)
    config_rows = []
    for key in (
        "task_set", "steps_per_domain", "batch_size", "lr", "optimizer", "requested_device",
        "checkpoint_selection", "replay", "shared_model_state", "training_bn", "split",
    ):
        value = config.get(key, "NA")
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
        config_rows.append([key, value])
    config_rows.append(["seeds", ", ".join(str(seed) for seed in config.get("seeds", seeds)) or ", ".join(seeds) or "NA"])
    device = as_dict(config.get("device_diagnostics"))
    for key in ("python", "python_version", "torch", "torch_cuda", "cuda_available", "gpu"):
        config_rows.append([f"device.{key}", device.get(key, "NA")])
    add_table(doc, ["配置项", "值"], config_rows, size=8.5)
    doc.add_paragraph(
        "模型结构、可训练参数量和输入处理应以 run_config.json 与代码版本为准。若 full run 修改网络规模，"
        "本节会原样呈现 run 配置，不使用旧 ABCD 报告中的参数量替代新实验记录。"
    )

    add_landscape_section(doc)
    doc.add_heading("4. 逐阶段结果矩阵", 1)
    doc.add_paragraph("单元格格式为 seed 均值 ± seed 间样本标准差；缺失字段显示为 NA。未见域的阶段分数仅作 zero-shot 诊断。")
    for metric, label in METRIC_LABELS.items():
        doc.add_heading(label, 2)
        headers = ["阶段"] + [DOMAIN_NAMES.get(task, task) for task in tasks]
        rows = []
        for stage in stages:
            row = [stage]
            for task in tasks:
                row.append(fmt_mean_std(values(score_records(run_data, stage, task), metric), percentage=metric != "loss"))
            rows.append(row)
        add_table(doc, headers, rows, size=8)

    doc.add_heading("4.1 三类 Recall（末阶段）", 2)
    final_stage = stages[-1] if stages else None
    class_rows = []
    if final_stage:
        for task in tasks:
            records = score_records(run_data, final_stage, task)
            recalls = [as_dict(record.get("per_class_recall")) for record in records]
            class_rows.append([
                task,
                *[fmt_mean_std([number(item.get(key)) for item in recalls if number(item.get(key)) is not None], percentage=True)
                  for key in CLASS_KEYS],
            ])
    add_table(doc, ["域", "Normal", "Inner-race", "Outer-race"], class_rows, size=8)

    doc.add_heading("4.2 即时遗忘与历史最佳基准", 2)
    forget_rows = []
    for stage_index, stage in enumerate(stages):
        for task_index, task in enumerate(tasks):
            if task_index >= len(stages) or stage_index < task_index:
                continue
            baseline_stage = stages[task_index]
            baseline_by_seed = score_by_seed(run_data, baseline_stage, task)
            current_by_seed = score_by_seed(run_data, stage, task)
            paired = [
                (
                    number(baseline_by_seed[seed].get("accuracy")),
                    number(current_by_seed[seed].get("accuracy")),
                )
                for seed in sorted(set(baseline_by_seed) & set(current_by_seed))
            ]
            paired = [(base, current) for base, current in paired if base is not None and current is not None]
            if not paired:
                continue
            baseline = [base for base, _ in paired]
            current = [now for _, now in paired]
            forget = [base - now for base, now in paired]
            forget_rows.append([
                stage,
                task,
                baseline_stage,
                fmt_mean_std(baseline, percentage=True),
                fmt_mean_std(current, percentage=True),
                fmt_mean_std(forget, percentage=True),
            ])
    add_table(doc, ["阶段", "旧域", "基准阶段", "基准 Accuracy", "当前 Accuracy", "即时遗忘"], forget_rows, size=8)
    doc.add_paragraph(
        "即时遗忘定义为同一 seed 下“该域首次学习阶段 Accuracy − 当前阶段 Accuracy”。"
        "如果后续导出器采用历史最佳基准或 Macro-F1 作为主指标，应在正式报告中明确替换公式，避免混用。"
    )

    doc.add_heading("5. 训练日志与模型文件", 1)
    log_rows = [log_summary(run, seed) for seed in seeds]
    add_table(doc, ["Seed", "日志行数", "阶段", "累计 update_steps", "日志路径", "末行阶段"], log_rows, size=8)
    doc.add_paragraph(f"stdout 日志候选路径：{relative(run.parent / (run.name + '_stdout.log'))}。")
    doc.add_paragraph("日志表只报告可读取的 CSV 事实；若训练尚未开始、CSV 尚未生成或字段不完整，保留 NA，不推断训练成功。")

    checkpoint_rows_data = checkpoint_rows(run, seeds, stages)
    add_table(doc, ["Seed", "阶段", "状态", "Checkpoint 路径"], checkpoint_rows_data, size=8)

    doc.add_heading("6. 结果解释与限制", 1)
    for text in (
        "本报告只描述指定 run 的实测或已记录字段，不把 zero-shot 分数当作遗忘，也不把单一阶段的新域高分当作持续学习整体成功。",
        "如果当前 run 的 PU/SEU 仍是 K005/KI04/KA04、SEU 30_2 Channel2 等选定配置，结论必须限定为六个数据源的选定子集实验。",
        "A-C、E-F 若按同一原始记录的时间顺序切分，窗口之间可能存在相关性；应在完整数据集实验中优先采用独立轴承、试件、记录或 trial 级留出。",
        "不同数据集同时改变了设备、传感器、采样率、转速、故障制造方式和数据来源，性能变化不能因果归因于某一个单独工况变量。",
        "若模型参数量、训练步数或数据覆盖发生变化，不能直接将新结果与旧 ABCD 结果作公平的性能排名，必须同时报告配置差异。",
    ):
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("7. 数据与文献引用占位", 1)
    for text in (
        "[REF-DATA-A] CWRU Bearing Data Center：待补官方数据页、访问日期、下载文件校验值。",
        "[REF-DATA-B] JNU Bearing Dataset：待补原始仓库或论文 DOI、下载版本和校验值。",
        "[REF-DATA-C] UESTC Bearing Dataset：待补原始来源、版本和校验值。",
        "[REF-DATA-D] Ottawa Bearing Dataset v2：待补数据集 DOI、版本、完整记录清单和校验值。",
        "[REF-DATA-E] Paderborn University Bearing Data Center：待补官方来源、完整归档范围、下载版本和校验值。",
        "[REF-DATA-F] Southeast University dataset：待补作者仓库/论文、完整工况范围、通道说明和校验值。",
        "[REF-METHOD-01] WDCNN 原始方法或本项目模型实现：待补可核验论文/代码引用。",
        "[REF-CL-01] 持续学习/灾难性遗忘基础文献：待补 DOI、版本和正文中对应论断。",
    ):
        doc.add_paragraph(text, style="List Bullet")
    doc.add_paragraph(
        "引用占位不会被自动填充为未经核验的文献。正式提交前应逐条补充 DOI、数据版本、访问日期、"
        "文件校验值和对应正文论断。"
    )

    doc.add_heading("8. 可复现路径", 1)
    doc.add_paragraph(f"指定 run：{relative(run)}")
    doc.add_paragraph(f"报告输入配置：{relative(run / 'run_config.json')}")
    doc.add_paragraph(f"阶段指标：{relative(run / 'stage_metrics.json')}")
    doc.add_paragraph(f"数据切分清单：{relative(run / 'split_manifests.json')}")
    doc.add_paragraph(f"输出文件：{relative(output)}")
    doc.add_paragraph("生成命令示例：python build_abcdef_full_report.py --run <run_directory> --output <output.docx>")

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN, help="ABCDEF run directory")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="output DOCX path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_data = load_run(args.run.expanduser().resolve())
    build_doc(run_data, args.output.expanduser().resolve())
    print(args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
