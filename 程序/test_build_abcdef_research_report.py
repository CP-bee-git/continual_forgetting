import json
import tempfile
import unittest
from pathlib import Path

from docx import Document

from build_abcdef_research_report import (
    CLASS_NAMES,
    GROUPS,
    STAGES,
    TASKS,
    build_doc,
    validate_run,
)


def metric(accuracy: float, n: int = 4) -> dict:
    confusion = [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES]
    confusion[0][0] = n
    return {
        "accuracy": accuracy,
        "loss": 1.0 - accuracy,
        "macro_f1": accuracy,
        "macro_recall": accuracy,
        "n": n,
        "per_class_recall": {name: accuracy for name in CLASS_NAMES},
        "confusion_matrix": confusion,
    }


def write_fixture(root: Path, *, complete: bool = True, legacy_metrics: bool = False) -> Path:
    run = root / "new_run_fixture"
    run.mkdir()
    config = {
        "tasks": list(TASKS),
        "stages": list(STAGES),
        "class_names": list(CLASS_NAMES),
        "groups": {
            "condition_holdout": {"description": "工况留出", "split_policy": "预定义工况 test"},
            "shared_topic": {"description": "同主题", "split_policy": "repeat/specimen 优先"},
        },
        "seeds": [2026, 2027, 2028],
        "epochs": 2,
        "batch_size": 8,
        "learning_rate": 0.001,
        "model": {
            "name": "FixtureWDCNN",
            "trainable_parameters": 10,
            "baseline_class_matched_parameters": 10,
            "width": 16,
            "layers": [{"name": "conv", "shape": [4, 1, 3], "numel": 12}],
            "buffers": [{"name": "bn.running_mean", "shape": [4], "numel": 4}],
        },
        "preprocessing": {"window": 8, "stride": 4, "target_rate": 12000, "zscore": "per-window"},
        "device": {"device": "cpu", "gpu": None, "torch": "fixture", "torch_cuda": None, "python": "fixture", "cudnn": None},
        "status": "completed" if complete else "running",
    }
    (run / "run_config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    coverage = {
        "scope": "fixture",
        "complete": complete,
        "datasets": {
            task: {
                "expected_records": 2,
                "verified_records": 2 if complete else 1,
                "status": "verified" if complete else "partial",
                "source": "fixture source",
                "natural_label_counts": {"normal": 1, "inner_race": 1},
            }
            for task in TASKS
        },
    }
    (run / "coverage.json").write_text(json.dumps(coverage, ensure_ascii=False), encoding="utf-8")

    manifests = {}
    for group in GROUPS:
        manifests[group] = {}
        for task in TASKS:
            manifests[group][task] = {
                "counts": {"train": {"normal": 2}, "validation": {"normal": 1}, "test": {"normal": 4}},
                "records": [
                    {"record_id": f"{group}-{task}-train", "split": "train"},
                    {"record_id": f"{group}-{task}-validation", "split": "validation"},
                    {"record_id": f"{group}-{task}-test", "split": "test"},
                ],
            }
    (run / "split_manifests.json").write_text(json.dumps(manifests, ensure_ascii=False), encoding="utf-8")

    metrics = {}
    for group in GROUPS:
        metrics[group] = {}
        for seed in (2026, 2027, 2028):
            scores = {}
            for stage_pos, stage in enumerate(STAGES):
                scores[stage] = {}
                for task_pos, task in enumerate(TASKS):
                    scores[stage][task] = metric(0.95 - 0.03 * max(stage_pos - task_pos, 0) - 0.005 * (seed - 2026))
            metrics[group][str(seed)] = {
                "scores": scores,
                "single_domain": {task: metric(0.9 - 0.01 * task_pos) for task_pos, task in enumerate(TASKS)},
                "shared_bn_scores": {stage: dict(scores[stage]) for stage in STAGES},
            }
    if legacy_metrics:
        metrics = {"2026": {"scores": {"initial_A": {"A_CWRU": metric(0.9)}}}}
    if not complete and not legacy_metrics:
        for group in GROUPS:
            for seed in (2026, 2027, 2028):
                metrics[group][str(seed)]["scores"]["after_F"].pop("F_SEU")
    (run / "stage_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False), encoding="utf-8")

    for group in GROUPS:
        for seed in (2026, 2027, 2028):
            folder = run / group / str(seed)
            folder.mkdir(parents=True)
            if complete:
                fields = [
                    "stage", "task", "epoch", "update_steps", "windows_seen", "train_loss",
                    "train_accuracy", "val_accuracy", "val_macro_f1", "elapsed_seconds", "peak_cuda_mib",
                ]
                with (folder / "training_log.csv").open("w", newline="", encoding="utf-8") as stream:
                    stream.write(",".join(fields) + "\n")
                    for stage, task in zip(STAGES, TASKS):
                        stream.write(f"{stage},{task},1,1,4,0.1,0.9,0.8,0.8,0.1,0\n")
                for stage in STAGES:
                    (folder / f"wdcnn_{stage}.pt").write_bytes(b"fixture checkpoint")
    return run


class BuildReportTest(unittest.TestCase):
    def test_complete_fixture_is_final_and_has_two_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            run = write_fixture(Path(directory))
            data = validate_run(run)
            self.assertEqual(data["mode"], "final")
            self.assertEqual(data["valid_metrics"], 2 * 3 * (6 * 6 + 6))
            output = Path(directory) / "report.docx"
            build_doc(data, output)
            document = Document(output)
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
            self.assertIn("condition_holdout", text)
            self.assertIn("shared_topic", text)
            self.assertIn("AF / BWT", text)
            self.assertIn("固定 URL / DOI / commit", "\n".join(cell.text for table in document.tables for row in table.rows for cell in row.cells))
            self.assertGreater(len(document.tables), 8)

    def test_partial_fixture_does_not_invent_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            run = write_fixture(Path(directory), complete=False)
            data = validate_run(run)
            self.assertEqual(data["mode"], "partial")
            output = Path(directory) / "partial.docx"
            build_doc(data, output)
            document = Document(output)
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
            table_text = "\n".join(cell.text for table in document.tables for row in table.rows for cell in row.cells)
            self.assertIn("部分报告", text)
            self.assertIn("未证明完整", table_text)
            self.assertIn("未记录", table_text)
            self.assertEqual(data["main_metric_count"], 2 * 3 * 6 * 6 - 2 * 3)

    def test_legacy_seed_root_is_not_used(self):
        with tempfile.TemporaryDirectory() as directory:
            run = write_fixture(Path(directory), legacy_metrics=True)
            data = validate_run(run)
            self.assertEqual(data["mode"], "draft")
            self.assertEqual(data["valid_metrics"], 0)
            output = Path(directory) / "draft.docx"
            build_doc(data, output)
            text = "\n".join(paragraph.text for paragraph in Document(output).paragraphs)
            self.assertIn("未发现有效新指标", text)
            self.assertNotIn("0.9000", text)


if __name__ == "__main__":
    unittest.main()
