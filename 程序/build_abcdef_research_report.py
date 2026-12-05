#!/usr/bin/env python3
"""Build a Chinese, audit-first DOCX report from a new ABCDEF run.

The input is intentionally strict about the new run shape.  It never falls
back to the legacy ABCDEF artifacts or to the old reference report.  Missing
artifacts remain visible as "未记录"/"待核验"; no metric is inferred.

Example:
    python build_abcdef_research_report.py --run <dir> --output <output.docx>
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable
import warnings

try:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "Noto Sans CJK SC"
    matplotlib.rcParams["axes.unicode_minus"] = False
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - the document still works without charts.
    plt = None

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("A_CWRU", "B_JNU", "C_UESTC", "D_Ottawa", "E_PU", "F_SEU")
STAGES = ("initial_A", "after_B", "after_C", "after_D", "after_E", "after_F")
GROUPS = ("condition_holdout", "shared_topic")
CLASS_NAMES = ("normal", "inner_race", "outer_race", "ball", "combined")
MAIN_METRICS = ("accuracy", "macro_f1", "macro_recall", "loss")
REPORT_METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro-F1",
    "macro_recall": "Macro-Recall",
    "loss": "Loss",
}
LOG_FIELDS = {
    "stage",
    "task",
    "epoch",
    "update_steps",
    "windows_seen",
    "train_loss",
    "train_accuracy",
    "val_accuracy",
    "val_macro_f1",
    "elapsed_seconds",
    "peak_cuda_mib",
}
DOMAIN_LABELS = {
    "A_CWRU": "A · CWRU",
    "B_JNU": "B · JNU",
    "C_UESTC": "C · UESTC",
    "D_Ottawa": "D · Ottawa",
    "E_PU": "E · PU",
    "F_SEU": "F · SEU",
}
STAGE_LABELS = {
    "initial_A": "A 初训",
    "after_B": "B 后",
    "after_C": "C 后",
    "after_D": "D 后",
    "after_E": "E 后",
    "after_F": "F 后",
}
SOURCE_REFERENCES = {
    "A_CWRU": (
        "CWRU Bearing Data Center",
        "https://engineering.case.edu/bearingdatacenter/download-data-file\nhttps://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data\nhttps://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data",
        "官方数据中心、12 kHz 与 48 kHz drive-end 页面。",
    ),
    "B_JNU": (
        "JNU Bearing Dataset",
        "https://github.com/ClarkGableWang/JNU-Bearing-Dataset/tree/75b33611b51649d1da8ff5999397899420753e5b",
        "固定 Git commit：75b33611b51649d1da8ff5999397899420753e5b。",
    ),
    "C_UESTC": (
        "UESTC Bearing Dataset",
        "https://github.com/ChangLiu2024/UESTC-Bearing-Dataset/tree/782c6ddddcd63e0ef97019dbfeec9887e36bca1e",
        "固定 Git commit：782c6ddddcd63e0ef97019dbfeec9887e36bca1e。",
    ),
    "D_Ottawa": (
        "Ottawa Bearing Dataset v2",
        "https://data.mendeley.com/datasets/v43hmbwxpm/2",
        "DOI：10.17632/v43hmbwxpm.2；固定版本 2。",
    ),
    "E_PU": (
        "Paderborn University Bearing Data Center",
        "https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter\nhttps://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/operating-conditions\nhttps://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/bearing-damage\nhttps://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download\nhttps://groups.uni-paderborn.de/kat/BearingDataCenter/",
        "官方数据中心、工况、损伤、下载页与目录索引。",
    ),
    "F_SEU": (
        "Southeast University mechanical datasets",
        "https://github.com/cathysiyu/Mechanical-datasets/tree/9732a2820f4cdf91fa7d1d0cc95442376660f5dd",
        "固定 Git commit：9732a2820f4cdf91fa7d1d0cc95442376660f5dd。",
    ),
}


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def integer(value: Any) -> int | None:
    numeric = number(value)
    if numeric is None or numeric < 0 or not numeric.is_integer():
        return None
    return int(numeric)


def read_json(path: Path) -> tuple[Any, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return {}, "缺失"
    except (OSError, UnicodeError) as error:
        return {}, f"读取失败：{error}"
    except json.JSONDecodeError as error:
        return {}, f"JSON 无效：第 {error.lineno} 行"


def sample_stats(items: Iterable[float]) -> tuple[float | None, float | None]:
    values = list(items)
    if not values:
        return None, None
    return mean(values), stdev(values) if len(values) > 1 else 0.0


def fmt_number(value: Any, digits: int = 4) -> str:
    numeric = number(value)
    return "未记录" if numeric is None else f"{numeric:.{digits}f}"


def fmt_count(value: Any) -> str:
    numeric = integer(value)
    return "未记录" if numeric is None else str(numeric)


def fmt_mean_std(values: list[float], percentage: bool = False, digits: int = 2) -> str:
    average, deviation = sample_stats(values)
    if average is None:
        return "未记录"
    if percentage:
        return f"{100 * average:.{digits}f} ± {100 * (deviation or 0):.{digits}f}%"
    return f"{average:.{digits}f} ± {(deviation or 0):.{digits}f}"


def short_json(value: Any, limit: int = 140) -> str:
    if value in (None, ""):
        return "未记录"
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":")) if isinstance(value, (dict, list)) else str(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def stage_index(stage: str) -> int:
    try:
        return STAGES.index(stage)
    except ValueError:
        return 10_000


def task_index(task: str) -> int:
    try:
        return TASKS.index(task)
    except ValueError:
        return 10_000


def seed_block(mapping: dict[str, Any], seed: Any) -> dict[str, Any]:
    return as_dict(mapping.get(str(seed)) if str(seed) in mapping else mapping.get(seed))


def metric_is_valid(metric: Any) -> bool:
    if not isinstance(metric, dict):
        return False
    if str(metric.get("split", metric.get("evaluation_split", "test"))).lower() != "test":
        return False
    for field in ("accuracy", "loss", "macro_f1", "macro_recall"):
        value = number(metric.get(field))
        if value is None or (field != "loss" and not 0 <= value <= 1) or (field == "loss" and value < 0):
            return False
    sample_count = integer(metric.get("n"))
    if sample_count is None or sample_count < 1:
        return False
    recalls = metric.get("per_class_recall")
    if not isinstance(recalls, dict) or any(name not in recalls for name in CLASS_NAMES):
        return False
    if any(value is not None and (number(value) is None or not 0 <= float(value) <= 1) for value in recalls.values()):
        return False
    matrix = metric.get("confusion_matrix")
    if matrix is not None:
        if not isinstance(matrix, list) or len(matrix) != len(CLASS_NAMES):
            return False
        if any(not isinstance(row, list) or len(row) != len(CLASS_NAMES) for row in matrix):
            return False
        cells = [integer(cell) for row in matrix for cell in row]
        if any(cell is None for cell in cells) or sum(cells) != sample_count:
            return False
    return True


def metric_recall(metric: dict[str, Any], class_name: str) -> float | None:
    recalls = metric.get("per_class_recall")
    if not isinstance(recalls, dict):
        return None
    value = number(recalls.get(class_name))
    return value if value is not None and 0 <= value <= 1 else None


def record_id(record: dict[str, Any]) -> str:
    for key in (
        "split_group",
        "group_id",
        "entity_id",
        "bearing_id",
        "specimen_id",
        "source_record_id",
        "raw_record_id",
        "record_id",
        "recording_id",
        "trial_id",
        "file_hash",
        "sha256",
        "source_path",
        "path",
        "filename",
        "file",
        "id",
    ):
        if record.get(key) not in (None, ""):
            return str(record[key])
    identity = {key: value for key, value in record.items() if key not in {"split", "partition", "subset"}}
    return json.dumps(identity, ensure_ascii=False, sort_keys=True)


def record_splits(record: dict[str, Any]) -> list[str]:
    value = record.get("split", record.get("partition", record.get("subset")))
    if isinstance(value, str):
        return [value.lower()]
    if isinstance(value, list):
        return [str(item).lower() for item in value]
    return []


def audit_split_manifest(manifest: Any) -> dict[str, Any]:
    data = as_dict(manifest)
    counts = as_dict(data.get("counts"))
    split_names = ("train", "validation", "test")
    totals = {}
    for split in split_names:
        split_counts = counts.get(split)
        if not isinstance(split_counts, dict) or any(integer(value) is None for value in split_counts.values()):
            totals[split] = None
        else:
            totals[split] = sum(integer(value) or 0 for value in split_counts.values())
    records = as_list(data.get("records"))
    by_id: dict[str, set[str]] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        splits = record_splits(item)
        if not splits:
            continue
        by_id.setdefault(record_id(item), set()).update(splits)
    overlap = sorted(key for key, values in by_id.items() if len(values.intersection(split_names)) > 1)
    has_all_counts = all(isinstance(counts.get(split), dict) for split in split_names)
    if overlap:
        status = "发现 train/validation/test 交叉"
    elif records and by_id and all(record_splits(as_dict(item)) for item in records):
        status = "无记录级交叉"
    elif records and by_id:
        status = "部分记录缺 split 标签"
    elif has_all_counts:
        status = "仅有计数；记录级待核验"
    else:
        status = "切分信息缺失"
    return {
        "train": totals["train"],
        "validation": totals["validation"],
        "test": totals["test"],
        "records": len(records) if records else None,
        "status": status,
        "overlap": overlap,
    }


def validate_run(run: Path) -> dict[str, Any]:
    files: dict[str, dict[str, Any]] = {}
    loaded: dict[str, Any] = {}
    errors: list[str] = []
    warnings: list[str] = []
    for name in ("run_config.json", "coverage.json", "split_manifests.json", "stage_metrics.json"):
        value, error = read_json(run / name)
        loaded[name] = value
        files[name] = {"exists": (run / name).is_file(), "error": error}
        if error:
            errors.append(f"{name}：{error}")

    config = as_dict(loaded["run_config.json"])
    configured_groups_raw = as_dict(config.get("groups"))
    group_config_ok = set(configured_groups_raw) == set(GROUPS) and all(
        isinstance(configured_groups_raw.get(group), dict)
        and isinstance(configured_groups_raw[group].get("description"), str)
        and bool(configured_groups_raw[group]["description"].strip())
        and isinstance(configured_groups_raw[group].get("split_policy"), str)
        and bool(configured_groups_raw[group]["split_policy"].strip())
        for group in GROUPS
    )
    model_config = as_dict(config.get("model"))
    preprocessing_config = as_dict(config.get("preprocessing"))
    device_config = as_dict(config.get("device"))
    config_shape = (
        config.get("tasks") == list(TASKS)
        and config.get("stages") == list(STAGES)
        and config.get("class_names") == list(CLASS_NAMES)
        and group_config_ok
        and config.get("seeds") == [2026, 2027, 2028]
        and all(key in config for key in ("epochs", "batch_size", "learning_rate", "status"))
        and all(key in model_config for key in ("name", "trainable_parameters", "baseline_class_matched_parameters", "layers", "buffers", "width"))
        and isinstance(model_config.get("layers"), list)
        and isinstance(model_config.get("buffers"), list)
        and all(key in preprocessing_config for key in ("window", "stride", "target_rate", "zscore"))
        and all(key in device_config for key in ("device", "gpu", "torch", "torch_cuda", "python", "cudnn"))
    )
    if not config_shape:
        errors.append("run_config.json：不是确认的新 ABCDEF schema；旧 seed→scores 格式不会被读取。")

    configured_seeds = [str(integer(seed)) for seed in as_list(config.get("seeds")) if integer(seed) is not None]
    configured_groups = [group for group in GROUPS if group in as_dict(config.get("groups"))]
    metrics_root = as_dict(loaded["stage_metrics.json"])
    coverage = as_dict(loaded["coverage.json"])
    manifests = as_dict(loaded["split_manifests.json"])
    valid_metrics = 0
    main_metric_count = 0
    control_metric_count = 0
    metric_problems: list[str] = []
    for group in GROUPS:
        group_metrics = as_dict(metrics_root.get(group))
        if not group_metrics:
            metric_problems.append(f"stage_metrics：缺少组 {group}")
        for seed in configured_seeds:
            block = seed_block(group_metrics, seed)
            scores = as_dict(block.get("scores"))
            controls = as_dict(block.get("single_domain"))
            for stage in STAGES:
                stage_scores = as_dict(scores.get(stage))
                for task in TASKS:
                    metric = stage_scores.get(task)
                    if metric_is_valid(metric):
                        valid_metrics += 1
                        main_metric_count += 1
                    elif metric is not None:
                        metric_problems.append(f"{group}/{seed}/{stage}/{task}：指标字段无效或非 test")
            for task, metric in controls.items():
                if metric_is_valid(metric):
                    valid_metrics += 1
                    control_metric_count += 1
            if block and not isinstance(block.get("single_domain"), dict):
                metric_problems.append(f"{group}/{seed}：缺少 single_domain")
    if metric_problems:
        warnings.extend(metric_problems[:30])
        if len(metric_problems) > 30:
            warnings.append(f"另有 {len(metric_problems) - 30} 条指标问题未展开。")

    expected_coverage = as_dict(coverage.get("datasets"))
    coverage_issues = []
    for task in TASKS:
        item = as_dict(expected_coverage.get(task))
        expected = integer(item.get("expected_records"))
        verified = integer(item.get("verified_records"))
        if not item:
            coverage_issues.append(f"{task}: 缺失")
        elif expected is None or verified is None or expected != verified or not item.get("status"):
            coverage_issues.append(f"{task}: expected/verified/status 未闭合")
    coverage_ok = bool(coverage) and coverage.get("complete") is True and not coverage_issues
    if not coverage_ok:
        warnings.append("coverage.json 未证明六个数据域均已完成覆盖；报告进入部分模式。")

    split_audits: dict[str, dict[str, dict[str, Any]]] = {}
    split_ok = True
    for group in GROUPS:
        split_audits[group] = {}
        group_manifest = as_dict(manifests.get(group))
        for task in TASKS:
            audit = audit_split_manifest(group_manifest.get(task))
            split_audits[group][task] = audit
            if (
                audit["status"] != "无记录级交叉"
                or any(audit[split] is None for split in ("train", "validation", "test"))
                or not audit["test"]
            ):
                split_ok = False
            if audit["overlap"]:
                errors.append(f"split_manifests：{group}/{task} 存在跨 split 重复记录。")
    if not manifests:
        errors.append("split_manifests.json：缺失或为空。")

    n_mismatches: list[str] = []
    for group in GROUPS:
        group_metrics = as_dict(metrics_root.get(group))
        for seed in configured_seeds:
            block = seed_block(group_metrics, seed)
            for stage in STAGES:
                for task in TASKS:
                    metric = as_dict(as_dict(as_dict(block.get("scores")).get(stage)).get(task))
                    n_value = integer(metric.get("n"))
                    test_count = split_audits.get(group, {}).get(task, {}).get("test")
                    if metric and (n_value is None or test_count is None or n_value != test_count):
                        n_mismatches.append(f"{group}/{seed}/{stage}/{task}: n={n_value}, test窗={test_count}")
    if n_mismatches:
        warnings.append(f"有 {len(n_mismatches)} 个指标 n 与 split test 计数不一致；未改写 n。")

    artifact_rows: list[dict[str, Any]] = []
    artifacts_complete = True
    for group in GROUPS:
        for seed in configured_seeds:
            folder = run / group / seed
            log_path = folder / "training_log.csv"
            log_exists = log_path.is_file()
            log_rows = []
            log_error = None
            if log_exists:
                try:
                    with log_path.open(newline="", encoding="utf-8") as stream:
                        reader = csv.DictReader(stream)
                        log_rows = list(reader)
                        missing_fields = LOG_FIELDS.difference(reader.fieldnames or [])
                        if missing_fields:
                            log_error = "日志缺字段：" + ", ".join(sorted(missing_fields))
                except (OSError, UnicodeError, csv.Error) as error:
                    log_error = f"日志不可读：{error}"
            else:
                log_error = "日志缺失"
            if log_exists and not log_error:
                expected_pairs = set(zip(STAGES, TASKS))
                observed_pairs = {
                    (row.get("stage", ""), row.get("task", ""))
                    for row in log_rows
                }
                if not expected_pairs.issubset(observed_pairs):
                    log_error = "日志阶段/任务不完整"
                elif any(not row.get("stage") or not row.get("task") for row in log_rows):
                    log_error = "日志含空 stage/task 行"
            checkpoint_states = {}
            for stage in STAGES:
                checkpoint = folder / f"wdcnn_{stage}.pt"
                checkpoint_states[stage] = checkpoint.is_file() and checkpoint.stat().st_size > 0
            row = {
                "group": group,
                "seed": seed,
                "log": log_path,
                "log_exists": log_exists,
                "log_rows": len(log_rows),
                "log_stages": sorted({row.get("stage", "") for row in log_rows if row.get("stage")}),
                "log_error": log_error,
                "checkpoints": checkpoint_states,
            }
            artifact_rows.append(row)
            if log_error or not all(checkpoint_states.values()):
                artifacts_complete = False

    status_completed = config.get("status") == "completed"
    if not status_completed:
        warnings.append(f"run_config.status={config.get('status', '未记录')}，不是 completed。")
    final = bool(
        run.is_dir()
        and config_shape
        and status_completed
        and coverage_ok
        and split_ok
        and not n_mismatches
        and main_metric_count == len(GROUPS) * len(configured_seeds) * len(STAGES) * len(TASKS)
        and control_metric_count == len(GROUPS) * len(configured_seeds) * len(TASKS)
        and artifacts_complete
        and not errors
    )
    if final:
        mode = "final"
    elif valid_metrics:
        mode = "partial"
    else:
        mode = "draft"
    if not run.is_dir():
        errors.append(f"run 目录不存在：{run}")
    return {
        "path": run,
        "files": files,
        "config": config,
        "coverage": coverage,
        "manifests": manifests,
        "metrics": metrics_root,
        "configured_seeds": configured_seeds,
        "configured_groups": configured_groups,
        "split_audits": split_audits,
        "artifact_rows": artifact_rows,
        "errors": errors,
        "warnings": warnings,
        "n_mismatches": n_mismatches,
        "valid_metrics": valid_metrics,
        "main_metric_count": main_metric_count,
        "mode": mode,
        "new_schema": config_shape,
    }


def metric_records(data: dict[str, Any], group: str, stage: str, task: str, field: str) -> list[float]:
    values: list[float] = []
    group_metrics = as_dict(data["metrics"].get(group))
    for seed in data["configured_seeds"]:
        metric = as_dict(as_dict(as_dict(seed_block(group_metrics, seed).get("scores")).get(stage)).get(task))
        if metric_is_valid(metric):
            value = number(metric.get(field))
            if value is not None:
                values.append(value)
    return values


def metric_dicts(data: dict[str, Any], group: str, stage: str, task: str) -> list[dict[str, Any]]:
    values = []
    group_metrics = as_dict(data["metrics"].get(group))
    for seed in data["configured_seeds"]:
        metric = as_dict(as_dict(as_dict(seed_block(group_metrics, seed).get("scores")).get(stage)).get(task))
        if metric_is_valid(metric):
            values.append(metric)
    return values


def score_for_seed(data: dict[str, Any], group: str, seed: str, stage: str, task: str) -> dict[str, Any] | None:
    group_metrics = as_dict(data["metrics"].get(group))
    metric = as_dict(as_dict(as_dict(seed_block(group_metrics, seed).get("scores")).get(stage)).get(task))
    return metric if metric_is_valid(metric) else None


def forgetting_values(data: dict[str, Any], group: str) -> list[tuple[int, list[float], list[float], list[float]]]:
    values: list[tuple[int, list[float], list[float], list[float]]] = []
    for stage_pos, stage in enumerate(STAGES):
        instant: list[float] = []
        historical: list[float] = []
        bwt: list[float] = []
        for task_pos, task in enumerate(TASKS):
            if task_pos >= stage_pos:
                continue
            first_stage = STAGES[task_pos]
            for seed in data["configured_seeds"]:
                first = score_for_seed(data, group, seed, first_stage, task)
                current = score_for_seed(data, group, seed, stage, task)
                if not first or not current:
                    continue
                first_accuracy = number(first.get("accuracy"))
                current_accuracy = number(current.get("accuracy"))
                if first_accuracy is None or current_accuracy is None:
                    continue
                history = []
                for old_stage in STAGES[task_pos:stage_pos]:
                    old_score = score_for_seed(data, group, seed, old_stage, task)
                    if old_score and number(old_score.get("accuracy")) is not None:
                        history.append(float(old_score["accuracy"]))
                if not history:
                    continue
                instant.append((first_accuracy - current_accuracy) * 100)
                historical.append((max(history) - current_accuracy) * 100)
                bwt.append((current_accuracy - first_accuracy) * 100)
        values.append((stage_pos, instant, historical, bwt))
    return values


def forgetting_rows(data: dict[str, Any], group: str) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for stage_pos, instant, historical, bwt in forgetting_values(data, group):
        stage = STAGES[stage_pos]
        rows.append([
            STAGE_LABELS.get(stage, stage),
            stage,
            len(instant),
            fmt_mean_std(instant),
            fmt_mean_std(historical),
            fmt_mean_std(bwt),
            "未见旧域" if stage_pos == 0 else ("未记录" if not instant else "已计算"),
        ])
    return rows


def set_run_font(run: Any, size: float = 9.5, bold: bool = False, color: str | None = None) -> None:
    run.font.name = "Noto Sans CJK SC"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def shade_cell(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell(cell: Any, text: Any, bold: bool = False, size: float = 8.5, fill: str | None = None) -> None:
    cell.text = str(text)
    if fill:
        shade_cell(cell, fill)
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_after = Pt(0)
        for run in paragraph.runs:
            set_run_font(run, size=size, bold=bold, color="FFFFFF" if fill else None)


def add_table(doc: Document, headers: list[Any], rows: list[list[Any]], size: float = 8.5) -> Any:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for cell, header in zip(table.rows[0].cells, headers):
        set_cell(cell, header, bold=True, size=size, fill="17365D")
    for index, row in enumerate(rows):
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            set_cell(cell, value, size=size, fill="EEF4F9" if index % 2 == 0 else None)
    return table


def add_landscape_section(doc: Document) -> None:
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)


def add_portrait_section(doc: Document) -> None:
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)


def set_document_style(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Noto Sans CJK SC"
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")
    normal.font.size = Pt(10.5)
    for style_name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        style = doc.styles[style_name]
        style.font.name = "Noto Sans CJK SC"
        style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Noto Sans CJK SC")


def add_status_banner(doc: Document, data: dict[str, Any]) -> None:
    labels = {"final": "最终报告", "partial": "部分报告", "draft": "设计草稿（未发现有效新指标）"}
    color = {"final": "1F6E43", "partial": "9A6700", "draft": "8A1C1C"}[data["mode"]]
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(labels[data["mode"]])
    set_run_font(run, size=12, bold=True, color=color)
    doc.add_paragraph(
        f"输入 run：{data['path']}。本报告只读取该目录中的新 schema artifacts；不读取旧 ABCDEF 报告、旧汇总或旧运行目录。"
    )
    if data["mode"] != "final":
        doc.add_paragraph(
            "部分/草稿模式：缺失或未完成的数据保留为“未记录/待核验”，不补写、不推断、不生成伪造指标。"
        )


def group_description(data: dict[str, Any], group: str) -> tuple[str, str]:
    config_group = as_dict(as_dict(data["config"].get("groups")).get(group))
    return str(config_group.get("description", "未记录")), str(config_group.get("split_policy", "未记录"))


def add_protocol_section(doc: Document, data: dict[str, Any]) -> None:
    doc.add_heading("1. 报告状态与实验范围", level=1)
    status_rows = [
        ["运行状态", data["config"].get("status", "未记录")],
        ["覆盖状态", "complete=true" if data["coverage"].get("complete") is True else "未证明完整"],
        ["数据完整性异常", short_json(data["coverage"].get("integrity_exclusions", []), 220)],
        ["新 schema", "通过" if data["new_schema"] else "未通过"],
        ["有效新指标数", str(data["valid_metrics"])],
        ["种子", ", ".join(data["configured_seeds"]) or "未记录"],
        ["主序列", " → ".join(TASKS)],
        ["标签空间", ", ".join(CLASS_NAMES)],
    ]
    add_table(doc, ["项目", "记录"], status_rows, size=9)
    if data["errors"]:
        doc.add_paragraph("阻断项：", style="List Bullet")
        for text in data["errors"][:12]:
            doc.add_paragraph(text, style="List Bullet 2")
    if data["warnings"]:
        doc.add_paragraph("警告与缺失项：", style="List Bullet")
        for text in data["warnings"][:16]:
            doc.add_paragraph(text, style="List Bullet 2")

    doc.add_heading("2. 两个实验组", level=1)
    group_rows = []
    for group in GROUPS:
        description, split_policy = group_description(data, group)
        group_rows.append([group, description, split_policy, "无 replay；独立域控制按同一协议匹配" if group in as_dict(data["config"].get("groups")) else "未记录"])
    add_table(doc, ["组 ID", "研究问题/描述", "切分政策", "方法约束"], group_rows, size=8.5)
    doc.add_paragraph(
        "condition_holdout 只在 runner 明确记录的预定义工况留出上作主比较；shared_topic 将可用工况纳入同主题实验，"
        "优先按 repeat/specimen 分组、无独立实体时再按 chronology。两组结果分开呈现，不将两组当作统计独立样本。"
    )


def coverage_rows(data: dict[str, Any]) -> list[list[Any]]:
    rows = []
    datasets = as_dict(data["coverage"].get("datasets"))
    for task in TASKS:
        item = as_dict(datasets.get(task))
        fixed = SOURCE_REFERENCES.get(task, ("未记录", "未记录", "未记录"))
        rows.append([
            task,
            item.get("source_expected_records", item.get("expected_records", "未记录")),
            item.get("verified_records", "未记录"),
            item.get("status", "未记录"),
            short_json(item.get("natural_label_counts")),
            short_json(item.get("source", fixed[0]), 90),
            fixed[1],
        ])
    return rows


def split_rows(data: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for group in GROUPS:
        for task in TASKS:
            audit = data["split_audits"].get(group, {}).get(task, {})
            rows.append([
                group,
                task,
                audit.get("records", "未记录"),
                audit.get("train", "未记录"),
                audit.get("validation", "未记录"),
                audit.get("test", "未记录"),
                audit.get("status", "切分信息缺失"),
            ])
    return rows


def add_data_section(doc: Document, data: dict[str, Any]) -> None:
    doc.add_heading("3. 数据覆盖与切分审计", level=1)
    doc.add_paragraph("覆盖表只报告 coverage.json 的输入字段；来源完整发布范围与本次训练纳入范围分开，不把来源清单自动等同于已训练数据。")
    add_table(doc, ["域", "来源预期记录", "已验证可用记录", "状态", "原生标签计数", "coverage 来源", "固定来源锚点"], coverage_rows(data), size=7.5)
    if data["coverage"].get("integrity_exclusions"):
        doc.add_paragraph(
            "来源异常按已校验的原始归档和成员 hash 显式列出，不生成替代信号。该 run 可记录可读数据上的实验结果，"
            "但覆盖状态仍为不完整，不能标为六数据集严格全量完成。"
        )
    doc.add_heading("3.1 train / validation / test 计数与交叉检查", level=2)
    add_table(doc, ["组", "域", "记录数", "训练窗", "验证窗", "测试窗", "记录级检查"], split_rows(data), size=8)
    doc.add_paragraph(
        "主阶段分数按 stage_metrics.json 的 test 指标读取；validation 只作为训练期间的记录和切分审计计数，"
        "不参与 AF/BWT。若记录级 split ID 未提供，报告明确标为“仅有计数；记录级待核验”，不会把它写成无泄漏。"
    )


def config_rows(data: dict[str, Any]) -> list[list[Any]]:
    config = data["config"]
    model = as_dict(config.get("model"))
    preprocessing = as_dict(config.get("preprocessing"))
    device = as_dict(config.get("device"))
    return [
        ["epochs", config.get("epochs", "未记录")],
        ["batch_size", config.get("batch_size", "未记录")],
        ["learning_rate", config.get("learning_rate", "未记录")],
        ["model.name", model.get("name", "未记录")],
        ["model.trainable_parameters", model.get("trainable_parameters", "未记录")],
        ["model.baseline_class_matched_parameters", model.get("baseline_class_matched_parameters", "未记录")],
        ["model.width", model.get("width", "未记录")],
        ["preprocessing", short_json(preprocessing, 240)],
        ["device", short_json(device, 240)],
        ["seeds", ", ".join(data["configured_seeds"]) or "未记录"],
        ["status", config.get("status", "未记录")],
    ]


def add_config_section(doc: Document, data: dict[str, Any]) -> None:
    doc.add_heading("4. 模型、预处理与运行参数", level=1)
    add_table(doc, ["配置项", "值"], config_rows(data), size=8.5)
    model = as_dict(data["config"].get("model"))
    layers = as_list(model.get("layers"))
    buffers = as_list(model.get("buffers"))
    if layers:
        doc.add_heading("4.1 可训练层参数", level=2)
        add_table(doc, ["层名", "shape", "numel"], [[item.get("name", "未记录"), short_json(item.get("shape")), item.get("numel", "未记录")] for item in layers if isinstance(item, dict)], size=8)
    else:
        doc.add_paragraph("可训练层参数：未记录。")
    if buffers:
        doc.add_heading("4.2 buffers", level=2)
        add_table(doc, ["buffer 名", "shape", "numel"], [[item.get("name", "未记录"), short_json(item.get("shape")), item.get("numel", "未记录")] for item in buffers if isinstance(item, dict)], size=8)
    else:
        doc.add_paragraph("模型 buffers：未记录。")
    doc.add_paragraph(
        "主结果不替换为旧报告中的参数量；本节只显示 run_config.json 的记录。BatchNorm/shared_bn 若有附加分数，"
        "只作为敏感性结果，不覆盖无 replay 主序列。"
    )


def matrix_rows(data: dict[str, Any], group: str, field: str) -> list[list[Any]]:
    rows = []
    for stage in STAGES:
        row = [STAGE_LABELS.get(stage, stage)]
        for task in TASKS:
            values = metric_records(data, group, stage, task, field)
            row.append(fmt_mean_std(values, percentage=field != "loss"))
        rows.append(row)
    return rows


def n_matrix_rows(data: dict[str, Any], group: str) -> list[list[Any]]:
    rows = []
    for stage in STAGES:
        row = [STAGE_LABELS.get(stage, stage)]
        for task in TASKS:
            values = [float(metric["n"]) for metric in metric_dicts(data, group, stage, task) if integer(metric.get("n")) is not None]
            row.append(fmt_mean_std(values, digits=0))
        rows.append(row)
    return rows


def final_recall_rows(data: dict[str, Any], group: str) -> list[list[Any]]:
    rows = []
    for task_pos, task in enumerate(TASKS):
        stage = STAGES[-1]
        metrics = metric_dicts(data, group, stage, task)
        if not metrics:
            available = [candidate for candidate in reversed(STAGES) if metric_dicts(data, group, candidate, task)]
            stage = available[0] if available else STAGES[-1]
            metrics = metric_dicts(data, group, stage, task)
        cells = [group, task, STAGE_LABELS.get(stage, stage)]
        for class_name in CLASS_NAMES:
            values = [value for metric in metrics if (value := metric_recall(metric, class_name)) is not None]
            cells.append(fmt_mean_std(values, percentage=True) if values else "不可用")
        rows.append(cells)
    return rows


def shared_bn_rows(data: dict[str, Any], group: str) -> list[list[Any]]:
    rows = []
    group_metrics = as_dict(data["metrics"].get(group))
    for stage in STAGES:
        row = [STAGE_LABELS.get(stage, stage)]
        for task in TASKS:
            values = []
            for seed in data["configured_seeds"]:
                block = seed_block(group_metrics, seed)
                metric = as_dict(as_dict(block.get("shared_bn_scores")).get(stage)).get(task)
                if metric_is_valid(metric) and number(metric.get("accuracy")) is not None:
                    values.append(float(metric["accuracy"]))
            row.append(fmt_mean_std(values, percentage=True))
        rows.append(row)
    return rows


def chart_bytes(data: dict[str, Any], group: str, kind: str) -> io.BytesIO | None:
    if plt is None:
        return None
    if kind == "accuracy":
        fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=160)
        for task in TASKS:
            values = [metric_records(data, group, stage, task, "accuracy") for stage in STAGES]
            means = [100 * sample_stats(item)[0] if sample_stats(item)[0] is not None else math.nan for item in values]
            if any(math.isfinite(value) for value in means):
                ax.plot([STAGE_LABELS[stage] for stage in STAGES], means, marker="o", linewidth=1.8, label=DOMAIN_LABELS[task])
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{group}：固定测试集 Accuracy 阶段轨迹")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=3, frameon=False, fontsize=8)
    else:
        rows = forgetting_values(data, group)
        af = [sample_stats(item[2])[0] if sample_stats(item[2])[0] is not None else math.nan for item in rows]
        bwt = [sample_stats(item[3])[0] if sample_stats(item[3])[0] is not None else math.nan for item in rows]
        fig, ax = plt.subplots(figsize=(9.5, 4.0), dpi=160)
        ax.plot([STAGE_LABELS[STAGES[item[0]]] for item in rows], af, marker="o", linewidth=1.8, label="AF（历史最佳基准）")
        ax.plot([STAGE_LABELS[STAGES[item[0]]] for item in rows], bwt, marker="o", linewidth=1.8, label="BWT（首次学习基准）")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("百分点（pp）")
        ax.set_title(f"{group}：旧域 AF / BWT")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    stream = io.BytesIO()
    fig.savefig(stream, format="png", bbox_inches="tight")
    plt.close(fig)
    stream.seek(0)
    return stream


def add_group_results(doc: Document, data: dict[str, Any], group: str) -> None:
    description, split_policy = group_description(data, group)
    add_landscape_section(doc)
    doc.add_heading(f"5. {group}：阶段结果", level=1)
    doc.add_paragraph(f"描述：{description}")
    doc.add_paragraph(f"切分政策：{split_policy}")
    doc.add_paragraph("矩阵单元格为各声明 seed 的均值 ± 样本标准差；缺少有效 test 指标时显示“未记录”。")
    for field in MAIN_METRICS:
        doc.add_heading(REPORT_METRIC_LABELS[field] + " 阶段矩阵", level=2)
        add_table(doc, ["阶段", *[DOMAIN_LABELS[task] for task in TASKS]], matrix_rows(data, group, field), size=7.5)
    doc.add_heading("测试窗口数矩阵", level=2)
    add_table(doc, ["阶段", *[DOMAIN_LABELS[task] for task in TASKS]], n_matrix_rows(data, group), size=7.5)
    doc.add_heading("AF / BWT", level=2)
    add_table(doc, ["阶段", "阶段 ID", "参与样本数", "即时遗忘（pp）", "AF：历史最佳（pp）", "BWT：首次学习（pp）", "状态"], forgetting_rows(data, group), size=8)
    doc.add_paragraph(
        "即时遗忘 = R[j,j] − R[t,j]；AF = mean(max历史分数 − 当前分数)，BWT = mean(当前旧域分数 − 首次学习分数)。"
        "只纳入已学习旧域；未见域只作 zero-shot 诊断，不进入 AF/BWT。"
    )
    accuracy_chart = chart_bytes(data, group, "accuracy")
    if accuracy_chart:
        doc.add_picture(accuracy_chart, width=Inches(9.2))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph("图：该组固定测试集 Accuracy 轨迹。")
    af_chart = chart_bytes(data, group, "forgetting")
    if af_chart:
        doc.add_picture(af_chart, width=Inches(9.2))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph("图：该组旧域 AF/BWT 轨迹；图中缺失点不做插值。")
    doc.add_heading("末阶段/最近可用阶段的逐类 Recall", level=2)
    add_table(doc, ["组", "域", "使用阶段", *CLASS_NAMES], final_recall_rows(data, group), size=7.5)
    group_metrics = as_dict(data["metrics"].get(group))
    has_shared_bn = any(as_dict(seed_block(group_metrics, seed).get("shared_bn_scores")) for seed in data["configured_seeds"])
    if has_shared_bn:
        doc.add_heading("共享 BN 附加敏感性（不进入主 AF/BWT）", level=2)
        add_table(doc, ["阶段", *[DOMAIN_LABELS[task] for task in TASKS]], shared_bn_rows(data, group), size=7.5)


def add_controls_section(doc: Document, data: dict[str, Any]) -> None:
    add_portrait_section(doc)
    doc.add_heading("6. 单域控制与独立审计", level=1)
    rows = []
    for group in GROUPS:
        group_metrics = as_dict(data["metrics"].get(group))
        for task in TASKS:
            values = []
            ns = []
            for seed in data["configured_seeds"]:
                metric = as_dict(seed_block(group_metrics, seed).get("single_domain")).get(task)
                if metric_is_valid(metric):
                    if number(metric.get("accuracy")) is not None:
                        values.append(float(metric["accuracy"]))
                    if integer(metric.get("n")) is not None:
                        ns.append(float(metric["n"]))
            rows.append([group, task, fmt_mean_std(values, percentage=True), fmt_mean_std(ns, digits=0), "已记录" if values else "未记录"])
    add_table(doc, ["组", "域", "独立域 Accuracy", "test n", "状态"], rows, size=8.5)
    doc.add_paragraph(
        "单域控制是与顺序阶段匹配的可学性/上限参照，不是抗遗忘方法排名。若控制缺失，主结果仍可报告，但不能把未学习的新域低分解释为遗忘。"
    )


def add_artifact_section(doc: Document, data: dict[str, Any]) -> None:
    doc.add_heading("7. 日志、检查点与 QA", level=1)
    rows = []
    for item in data["artifact_rows"]:
        checkpoint_text = ", ".join(f"{stage}:{'存在' if present else '缺失'}" for stage, present in item["checkpoints"].items()) or "未检查"
        rows.append([
            item["group"],
            item["seed"],
            "存在" if item["log_exists"] else "缺失",
            item["log_rows"],
            ", ".join(item["log_stages"]) or "未记录",
            item["log_error"] or "可读",
            checkpoint_text,
        ])
    add_table(doc, ["组", "seed", "日志", "日志行数", "日志阶段", "日志 QA", "checkpoint"], rows, size=7.5)
    checks = []
    for name, passed, detail in (
        ("新 schema", data["new_schema"], "run_config.tasks/stages/class_names/groups 等"),
        ("coverage 完整", data["coverage"].get("complete") is True, "coverage.complete=true"),
        ("stage metrics", data["main_metric_count"] == len(GROUPS) * len(data["configured_seeds"]) * len(STAGES) * len(TASKS), "所有组/seed/阶段/域均有有效 test 指标"),
        ("记录级无交叉", not any(audit["overlap"] for group in data["split_audits"].values() for audit in group.values()), "split manifest record ID"),
        ("日志与检查点", all(not item["log_error"] and all(item["checkpoints"].values()) for item in data["artifact_rows"]), "每组/seed 的 CSV 与六阶段 checkpoint"),
        ("run status", data["config"].get("status") == "completed", "run_config.status"),
    ):
        checks.append([name, "通过" if passed else "未通过/待核验", detail])
    add_table(doc, ["QA 项", "状态", "判定依据"], checks, size=8.5)
    doc.add_paragraph(
        "只有全部必要 QA 通过时才标记“最终报告”。否则保留“部分报告”或“设计草稿”，并在表格中保留缺失状态。"
    )


def add_sources_section(doc: Document, data: dict[str, Any], output: Path) -> None:
    doc.add_heading("8. 数据来源、限制与复现", level=1)
    doc.add_paragraph("以下来源锚点固定于研究笔记；coverage.json 中的 source 字段用于说明本次 run 实际采用的来源/版本，不能覆盖固定引用的可追溯性。")
    source_rows = []
    for index, task in enumerate(TASKS, 1):
        name, url, note = SOURCE_REFERENCES[task]
        source_rows.append([f"[{index}]", task, name, url, note])
    add_table(doc, ["编号", "域", "来源", "固定 URL / DOI / commit", "说明"], source_rows, size=7.2)
    for text in (
        "不同数据源同时改变设备、传感器、采样率、转速/工况、故障制造方式和记录结构；condition_holdout 的结果不能被写成单一工况变量的因果效应。",
        "shared_topic 侧重统一标签主题下的跨来源顺序学习；两组共享数据家族和模型协议时，不进行独立样本式的组间显著性结论。",
        "优先按独立 repeat/specimen/record 划分；没有独立实体时才按 chronology。窗口切分、标准化和重采样不能跨 split 使用测试信息。",
        "未记录的 confusion_matrix 或 per_class_recall 显示为不可用；不从 Accuracy、Macro-F1 或其他字段反推逐类 Recall。",
    ):
        doc.add_paragraph(text, style="List Bullet")
    doc.add_heading("复现输入与命令", level=2)
    for path in ("run_config.json", "coverage.json", "split_manifests.json", "stage_metrics.json"):
        doc.add_paragraph(str(data["path"] / path))
    doc.add_paragraph(f"输出：{output}")
    doc.add_paragraph("命令：python continual_forgetting/程序/build_abcdef_research_report.py --run <dir> --output <docx>")
    doc.add_paragraph("本文件为新报告生成器输出；旧版“持续学习(遗忘探索).docx”和旧 ABCDEF 汇总保持不变。")


def build_doc(data: dict[str, Any], output: Path) -> None:
    doc = Document()
    set_document_style(doc)
    title = doc.add_heading("持续学习——ABCDEF 遗忘研究报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph("双协议：工况留出 × 同主题跨来源；独立域控制与审计优先")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_status_banner(doc, data)
    add_protocol_section(doc, data)
    add_data_section(doc, data)
    add_config_section(doc, data)
    if data["valid_metrics"]:
        for group in GROUPS:
            add_group_results(doc, data, group)
        add_controls_section(doc, data)
    else:
        add_portrait_section(doc)
        doc.add_heading("5. 结果占位（无有效新指标）", level=1)
        doc.add_paragraph(
            "当前 run 尚未提供可验证的 stage_metrics test 指标；本报告不生成 Accuracy、AF、BWT 或逐类 Recall 数值。"
            "runner 完成后，重新执行同一命令即可填充结果。"
        )
    add_artifact_section(doc, data)
    add_sources_section(doc, data, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="new run directory")
    parser.add_argument("--output", type=Path, required=True, help="output DOCX path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run = args.run.expanduser().resolve()
    output = args.output.expanduser().resolve()
    data = validate_run(run)
    build_doc(data, output)
    print(f"{data['mode']}: {output}")


if __name__ == "__main__":
    main()
