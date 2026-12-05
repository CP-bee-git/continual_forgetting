import json
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_full_dataset_sequence as runner


class FullDatasetRunnerTest(unittest.TestCase):
    def test_time_ranges_keep_validation_samples_out_of_training(self):
        import numpy as np

        signal = np.arange(8192, dtype=np.float64)
        spec = {
            "filename": "health_20_0.csv",
            "dataset": "SEU",
            "rate": runner.TARGET_RATE,
            "protocol_split": "train",
            "time_ranges": [
                {"split": "train", "start_sample": 0, "stop_sample": 4096},
                {"split": "validation", "start_sample": 4096, "stop_sample": 8192},
            ],
        }
        splits = runner._record_splits(spec, signal)
        self.assertEqual(set(splits), {"train", "validation"})
        self.assertEqual(len(splits["train"]), 5)
        self.assertEqual(len(splits["validation"]), 5)

    def test_time_ranges_reject_gaps_and_overlap(self):
        import numpy as np

        signal = np.arange(8192, dtype=np.float64)
        spec = {
            "filename": "health_20_0.csv",
            "dataset": "SEU",
            "rate": runner.TARGET_RATE,
            "time_ranges": [
                {"split": "train", "start_sample": 0, "stop_sample": 4096},
                {"split": "validation", "start_sample": 4097, "stop_sample": 8192},
            ],
        }
        with self.assertRaisesRegex(ValueError, "Invalid or overlapping"):
            runner._record_splits(spec, signal)

    def test_split_audit_merge_deduplicates_across_seeds(self):
        audit = {
            "counts": {split: {label: 0 for label in runner.CLASS_NAMES} for split in ("train", "validation", "test")},
            "records": [{
                "id": "record-1", "split_group": "group-1", "splits": ["train", "validation"],
                "path": "record.csv", "filename": "record.csv", "label": "normal",
                "windows": {"train": 10, "validation": 2},
            }],
        }
        for split in ("train", "validation"):
            audit["counts"][split]["normal"] = audit["records"][0]["windows"][split]
        merged = {}
        runner._merge_split_audit(merged, "A_CWRU", audit, {"train", "validation"})
        runner._merge_split_audit(merged, "A_CWRU", audit, {"train", "validation"})
        result = merged["A_CWRU"]
        self.assertEqual(result["counts"]["train"]["normal"], 10)
        self.assertEqual(result["counts"]["validation"]["normal"], 2)
        self.assertEqual(len(result["records"]), 2)

    def test_load_domain_skips_records_assigned_to_another_split(self):
        import numpy as np

        records = [
            {"path": Path("train.csv"), "filename": "train.csv", "dataset": "CWRU", "label": "normal", "rate": runner.TARGET_RATE, "protocol_split": "train"},
            {"path": Path("test.csv"), "filename": "test.csv", "dataset": "CWRU", "label": "normal", "rate": runner.TARGET_RATE, "protocol_split": "test"},
        ]
        with patch.object(runner, "read_signal", return_value=np.arange(8192, dtype=np.float64)) as read_signal:
            data, audit = runner.load_domain(records, {"test"})
        self.assertEqual(read_signal.call_count, 1)
        self.assertEqual([record["filename"] for record in audit["records"]], ["test.csv"])
        self.assertGreater(len(data["test"][1]), 0)

    def test_filename_mapping_covers_five_class_ontology(self):
        cases = [
            ("CWRU", "118.mat", "ball"),
            ("JNU", "ib600_2.csv", "inner_race"),
            ("UESTC", "B_800_1.mat", "ball"),
            ("Ottawa", "B-A-1.mat", "ball"),
            ("Ottawa", "C-D-3.mat", "combined"),
            ("PU", "N09_M07_F10_K005_1.mat", "normal"),
            ("PU", "N15_M07_F10_KB04_1.mat", "ball"),
            ("PU", "N15_M07_F10_KI14_1.mat", "combined"),
            ("SEU", "combined_30_2.csv", "combined"),
        ]
        for dataset, filename, expected in cases:
            with self.subTest(dataset=dataset, filename=filename):
                self.assertEqual(runner.label_from_filename(dataset, filename), expected)

    def test_unmapped_label_and_missing_file_are_rejected(self):
        self.assertIsNone(runner.label_from_filename("JNU", "mystery.csv"))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = {
                "datasets": {
                    name: {"records": []}
                    for name in runner.DATASETS
                }
            }
            manifest["datasets"]["CWRU"]["records"] = [
                {"dataset": "CWRU", "path": "missing/97.mat", "filename": "97.mat", "sample_rate_hz": 12000}
            ]
            with self.assertRaisesRegex(FileNotFoundError, "CWRU.*97.mat"):
                runner.prepare_specs(manifest, root)

    def test_manifest_loader_does_not_accept_unknown_records(self):
        manifest = {"datasets": {name: {"records": []} for name in runner.DATASETS}}
        manifest["datasets"]["JNU"]["records"] = [
            {"dataset": "JNU", "path": "unknown.csv", "filename": "unknown.csv", "sample_rate_hz": 50000}
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unknown.csv"
            path.write_text("0\n" * 5000)
            with self.assertRaisesRegex(ValueError, "unmapped label"):
                runner.prepare_specs(manifest, Path(temporary))

    def test_short_domain_uses_replacement_to_reach_requested_budget(self):
        import torch

        model = runner.WDCNN(num_classes=len(runner.CLASS_NAMES))
        data = {
            "train": (torch.randn(3, runner.WINDOW), torch.tensor([0, 1, 2])),
            "validation": (torch.randn(4, runner.WINDOW), torch.tensor([0, 1, 2, 0])),
        }
        fields = ["seed", "stage", "task", "epoch", "update_steps", "windows_seen", "train_loss", "train_accuracy", "val_accuracy", "val_macro_f1", "elapsed_seconds", "peak_cuda_mib"]
        stream = io.StringIO()
        result = runner.train_stage(
            model, data, torch.device("cpu"), seed=7, task="A_CWRU", stage="initial_A", steps=3,
            batch_size=4, lr=0.001, writer=runner.csv.DictWriter(stream, fieldnames=fields), stream=stream,
        )
        self.assertEqual(result["update_steps"], 3)
        self.assertEqual(result["windows_seen"], 12)
        one_pass = runner.train_stage(
            model, data, torch.device("cpu"), seed=8, task="A_CWRU", stage="initial_A", steps=0,
            batch_size=2, lr=0.001, writer=runner.csv.DictWriter(io.StringIO(), fieldnames=fields), stream=io.StringIO(),
        )
        self.assertEqual(one_pass["update_steps"], 1)
        self.assertEqual(one_pass["windows_seen"], 3)

    def test_known_pu_integrity_exception_is_admitted_but_never_called_complete(self):
        manifest = {
            "complete": False, "source_inventory_complete": True, "training_admissible": True,
            "exclusions": {"PU_unreadable_official_members": [{
                "id": "N15_M01_F10_KA08_2", "dataset": "PU",
                "kind": "unreadable_official_mat_member", "archive": "KA08.rar",
                "archive_sha256": "aa5c16a379859f67018e23818d671bd12a5c820eb75d02d3a037a16b8a06fd7f",
                "member": "KA08/N15_M01_F10_KA08_2.mat",
                "member_sha256": "e137cbb2368caa8bd56889eff8609d2569d2c196a85107e16aa4740437f2ccb3",
                "reason": "Expecting matrix here",
            }]},
            "datasets": {dataset: {"records": [{"label": "normal"}]} for dataset in runner.DATASETS},
        }
        coverage = runner._coverage(manifest)
        self.assertTrue(coverage["admitted_with_declared_exclusions"])
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["datasets"]["E_PU"]["source_expected_records"], 2560)
        self.assertEqual(coverage["datasets"]["E_PU"]["source_integrity_exclusions"], 1)

        manifest["exclusions"]["PU_unreadable_official_members"][0]["member_sha256"] = "0" * 64
        self.assertFalse(runner._coverage(manifest)["admitted_with_declared_exclusions"])

    def test_six_stage_smoke_writes_auditable_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for label, filename in (
                ("normal", "n.csv"),
                ("inner_race", "ib.csv"),
                ("outer_race", "ob.csv"),
                ("ball", "ball.csv"),
                ("combined", "combined.csv"),
            ):
                path = root / filename
                values = [str(((index * (len(records) + 2)) % 101) / 50 - 1) for index in range(18000)]
                path.write_text("\n".join(values), encoding="utf-8")
                records.append({
                    "path": filename,
                    "filename": filename,
                    "label": label,
                    "sample_rate_hz": 12000,
                })
            manifest = {
                "scope": "test_fixture", "complete": True, "source_inventory_complete": True,
                "training_admissible": True, "exclusions": {"PU_unreadable_official_members": []},
                "datasets": {
                    dataset: {"records": [
                        dict(row, dataset=dataset, id=f"{dataset}-{row['label']}-{split}",
                             protocols={"shared_topic": {"split": split, "split_group": f"{dataset}-{row['label']}-{split}"}})
                        for row in records for split in ("train", "validation", "test")] }
                    for dataset in runner.DATASETS
                },
                "sources": {dataset: "test fixture" for dataset in runner.DATASETS},
            }
            manifest["datasets"]["Ottawa"]["records"] = []
            for label, prefix in zip(runner.CLASS_NAMES, ("H", "I", "O", "B", "C")):
                for trial in (1, 2, 3):
                    manifest["datasets"]["Ottawa"]["records"].append({
                        "dataset": "Ottawa",
                        "path": records[runner.CLASS_NAMES.index(label)]["path"],
                        "filename": f"{prefix}-A-{trial}.mat",
                        "label": label,
                        "sample_rate_hz": 12000,
                        "id": f"Ottawa-{label}-{trial}",
                        "protocols": {"shared_topic": {"split": {1: "train", 2: "validation", 3: "test"}[trial], "split_group": f"Ottawa-trial-{trial}"}},
                    })
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            output = root / "run"
            with patch.object(runner, "load_domain", wraps=runner.load_domain) as load_domain:
                runner.run_experiment(
                    manifest_path=manifest_path,
                    root=root,
                    output=output,
                    seeds=[7],
                    steps=1,
                    batch_size=2,
                    learning_rate=0.001,
                    device=torch_device_cpu(),
                    workers=0,
                    protocols=("shared_topic",),
                )
                test_loads = [call for call in load_domain.call_args_list if len(call.args) > 1 and call.args[1] == {"test"}]
                self.assertEqual(len(test_loads), len(runner.TASKS))

            config = json.loads((output / "run_config.json").read_text())
            metrics = json.loads((output / "stage_metrics.json").read_text())
            self.assertEqual(config["class_names"], list(runner.CLASS_NAMES))
            self.assertIn("up to 1 batches", config["training_budget"])
            self.assertEqual(len(metrics["shared_topic"]["7"]["scores"]), 6)
            scores = metrics["shared_topic"]["7"]["scores"]
            self.assertEqual(len(scores["after_F"]), 6)
            self.assertEqual(len(metrics["shared_topic"]["7"]["single_domain"]), 6)
            log = output / "shared_topic" / "7" / "training_log.csv"
            self.assertTrue(log.is_file())
            self.assertEqual(len(list(log.parent.glob("wdcnn_*.pt"))), 6)
            self.assertEqual(set(json.loads((output / "split_manifests.json").read_text())), {"shared_topic"})


def torch_device_cpu():
    import torch

    return torch.device("cpu")


if __name__ == "__main__":
    unittest.main()
