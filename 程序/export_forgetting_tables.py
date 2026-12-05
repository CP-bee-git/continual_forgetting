import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "程序/模型与日志/ABCDEF_main_20261201_0241"


ALL_TASKS = ["A_CWRU", "B_JNU", "C_UESTC", "D_Ottawa", "E_PU", "F_SEU"]
ALL_STAGES = ["initial_A", "after_B", "after_C", "after_D", "after_E", "after_F"]
STAGE_LABELS = {
    "initial_A": "初训 A",
    "after_B": "训练 B 后",
    "after_C": "训练 C 后",
    "after_D": "训练 D 后",
    "after_E": "训练 E 后",
    "after_F": "训练 F 后",
}
HEADERS = [
    "阶段", "阶段 ID", "测试域", "窗口数", "Accuracy", "Macro F1", "Macro Recall", "Loss",
    "正常 Recall", "内圈 Recall", "外圈 Recall", "相对首次训练下降 (pp)", "F_j(t) (pp)",
    "AF (pp)", "BWT (pp)",
]
METRICS = [
    ("Accuracy", "正确预测窗口数 / 测试窗口总数", "总体分类正确率。"),
    ("Macro F1", "三个类别 F1 的算术平均", "同时考虑各类别的 precision 与 recall。"),
    ("Macro Recall", "三个类别 Recall 的算术平均", "等权观察各类别，减少类别比例差异影响。"),
    ("Loss", "平均交叉熵", "观察模型对真实标签的置信程度。"),
    ("三类 Recall", "该类正确预测窗口数 / 该类真实窗口数", "定位哪类标签出现退化。"),
    ("相对首次训练下降", "R[j,j] - R[t,j]", "正值表示该域相对首次学完时的 Accuracy 下降。"),
    ("F_j(t)", "max(R[k,j], j <= k < t) - R[t,j]", "相对该域当前阶段之前历史最佳 Accuracy 的下降。"),
    ("AF", "mean(F_j(t)), 仅纳入 j < t", "当前阶段对已学旧域的平均遗忘。"),
    ("BWT", "mean(R[t,j] - R[j,j]), 仅纳入 j < t", "负值表示当前阶段对旧域整体产生负向后效。"),
]


def stage_ids(tasks):
    return ALL_STAGES[:len(tasks)]


def metrics_rows(result, tasks):
    scores = result["scores"]
    stages = stage_ids(tasks)
    rows = []
    for index, stage in enumerate(stages):
        drops, forgetting = [], []
        for position, task in enumerate(tasks):
            record = scores[stage][task]
            rec = record["per_class_recall"]
            drop = forget = None
            if position < index:
                accuracy = record["accuracy"]
                first_accuracy = scores[stages[position]][task]["accuracy"]
                best_accuracy = max(scores[previous][task]["accuracy"]
                                    for previous in stages[position:index])
                drop = 100 * (first_accuracy - accuracy)
                forget = 100 * (best_accuracy - accuracy)
                drops.append(drop)
                forgetting.append(forget)
            rows.append([
                STAGE_LABELS[stage], stage, task, record["n"], record["accuracy"],
                record["macro_f1"], record["macro_recall"], record["loss"], rec["normal"],
                rec["inner_race"], rec["outer_race"], drop, forget, None, None,
            ])
        if forgetting:
            rows.append([
                STAGE_LABELS[stage], stage, "旧域汇总", None, None, None, None, None, None,
                None, None, None, None, mean(forgetting), -mean(drops),
            ])
    return rows


def style_row(sheet, row, color):
    for cell in sheet[row]:
        cell.fill = PatternFill("solid", fgColor=color)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.alignment = Alignment(vertical="center", wrap_text=True)


def table(sheet, title, headers, rows, formats):
    if sheet["A1"].value is not None:
        sheet.append([None])
    sheet.append([title])
    sheet.merge_cells(start_row=sheet.max_row, start_column=1, end_row=sheet.max_row,
                      end_column=len(headers))
    style_row(sheet, sheet.max_row, "17365A")
    sheet.row_dimensions[sheet.max_row].height = 23
    sheet.append(headers)
    style_row(sheet, sheet.max_row, "356185")
    sheet.row_dimensions[sheet.max_row].height = 32
    for index, row in enumerate(rows):
        sheet.append(["—" if item is None else item for item in row])
        for cell in sheet[sheet.max_row]:
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if cell.column in formats:
                cell.number_format = formats[cell.column]
            if index % 2 == 0:
                cell.fill = PatternFill("solid", fgColor="EEF4F9")


def mean_rows(rows):
    result = []
    for repeated in zip(*rows.values()):
        base = repeated[0]
        result.append([
            *base[:4],
            *(None if base[col] is None else mean(row[col] for row in repeated)
              for col in range(4, len(HEADERS))),
        ])
    return result


def std_rows(rows):
    result = []
    for repeated in zip(*rows.values()):
        base = repeated[0]
        values = [None if base[col] is None else stdev(row[col] for row in repeated)
                  for col in range(4, len(HEADERS))]
        result.append([*base[:4], *values])
    return result


def budget_rows(results, tasks, manifests):
    rows = []
    for seed, result in results.items():
        for stage in stage_ids(tasks):
            entry = result["training_budgets"][stage]
            task = entry["task"]
            validation = sum(manifests[task]["counts"]["validation"].values())
            test = sum(manifests[task]["counts"]["test"].values())
            rows.append([
                seed, STAGE_LABELS[stage], stage, task, entry["train_windows"],
                entry["unique_windows_used"], entry["windows_seen"], entry["tail_dropped"],
                entry["budget_skipped"], entry["update_steps"], validation, test,
            ])
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", *HEADERS])
        writer.writerows(rows)


def export(experiment, results, config, manifests, reports):
    tasks = ALL_TASKS[:len(experiment)]
    stages = stage_ids(tasks)
    seeds = list(results)
    raw_rows = {seed: metrics_rows(results[seed], tasks) for seed in seeds}
    summary_rows = mean_rows(raw_rows)
    deviation_rows = std_rows(raw_rows) if len(seeds) > 1 else []

    workbook = Workbook()
    notes = workbook.active
    notes.title = "指标说明"
    table(notes, "指标与计算口径", ["指标", "简要公式", "含义"], METRICS, {})
    table(notes, "实验设置", ["项目", "设置", "解释"], [
        ("任务序列", " -> ".join(tasks), "固定标签空间：normal=0, inner_race=1, outer_race=2。"),
        ("主检查点", " -> ".join(stages), "只导出实际存在的六阶段主实验检查点。"),
        ("遗忘纳入范围", "j < t", "未见域只作 zero-shot 诊断，不纳入 AF/BWT。"),
        ("重复与汇总", ", ".join(seeds), "先逐 seed 计算遗忘，再计算 seed 均值和样本标准差。"),
        ("再学习", "未纳入", "ABCDEF 主运行没有 relearn_ABCDEF 阶段，不虚构再学习结果。"),
    ], {})
    for column, width in zip("ABC", (26, 67, 75)):
        notes.column_dimensions[column].width = width

    sheet = workbook.create_sheet("实验记录")
    score_formats = {
        5: "0.00%", 6: "0.00%", 7: "0.00%", 8: "0.0000", 9: "0.00%", 10: "0.00%",
        11: "0.00%", 12: "0.00", 13: "0.00", 14: "0.00", 15: "0.00",
    }
    table(sheet, f"{experiment} 各阶段固定测试集结果（种子均值）", HEADERS,
          summary_rows, score_formats)
    if deviation_rows:
        table(sheet, f"{experiment} 各阶段固定测试集结果（种子标准差）", HEADERS,
              deviation_rows, score_formats)

    budgets = budget_rows(results, tasks, manifests)
    table(sheet, "各阶段实际训练量", [
        "种子", "阶段", "阶段 ID", "训练域", "可用训练窗口", "见过的不同窗口",
        "累计训练窗口", "丢弃尾批窗口", "预算未取用", "优化器步数", "验证窗口", "测试窗口",
    ], budgets, {})
    for seed, rows in raw_rows.items():
        table(sheet, f"种子 {seed} 逐阶段测试结果", HEADERS, rows, score_formats)
    widths = (19, 15, 18, 12, 14, 14, 17, 12, 15, 15, 15, 22, 15, 13, 13)
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.freeze_panes = "D3"
    for tab in workbook:
        tab.sheet_view.showGridLines = False
    workbook.active = 1

    workbook_path = reports / f"{experiment}遗忘实验对比.xlsx"
    workbook.save(workbook_path)
    write_csv(reports / f"{experiment}_逐阶段结果.csv",
              [[seed, *row] for seed, rows in raw_rows.items() for row in rows])

    summary = {
        "experiment": experiment,
        "tasks": tasks,
        "stages": stages,
        "seeds": seeds,
        "source_run": config.get("source_run", ""),
        "metrics": {
            "mean": summary_rows,
            "std": deviation_rows,
        },
        "budgets": budgets,
        "raw_results": results,
    }
    (reports / f"{experiment}_遗忘汇总.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(workbook_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=OUTPUT)
    parser.add_argument("--reports", type=Path, default=ROOT / "报告")
    parser.add_argument("--experiment", default="ABCDEF")
    args = parser.parse_args()
    results, config, manifests = [
        json.loads((args.run / filename).read_text(encoding="utf-8"))
        for filename in ("stage_metrics.json", "run_config.json", "split_manifests.json")
    ]
    experiment = args.experiment.upper()
    if not experiment or any(letter not in "ABCDEF" for letter in experiment):
        raise SystemExit(f"unsupported experiment: {args.experiment}")
    config["source_run"] = str(args.run.resolve())
    args.reports.mkdir(parents=True, exist_ok=True)
    export(experiment, results, config, manifests, args.reports)


if __name__ == "__main__":
    main()
