from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

import build_abcdef_full_release_manifest as builder


class FullReleaseManifestTest(unittest.TestCase):
    def test_five_class_ontology_keeps_ball_and_combined_distinct(self):
        self.assertEqual(builder.LABELS, ("normal", "inner_race", "outer_race", "ball", "combined"))
        self.assertEqual(builder._canonical("ball_fault", "Ottawa", "b"), "ball")
        self.assertEqual(builder._canonical("combined_fault", "Ottawa", "c"), "combined")
        with self.assertRaisesRegex(builder.ManifestError, "unknown explicit class"):
            builder._canonical("unknown", "Ottawa", "x")

    def test_jnu_anchored_label_and_speed_parser_rejects_unknown_names(self):
        self.assertEqual(builder._jnu_label_and_rpm("tb1000_2.csv", "tb1000_2"), ("ball", 1000))
        with self.assertRaisesRegex(builder.ManifestError, "unrecognized class/speed"):
            builder._jnu_label_and_rpm("xb1000_2.csv", "xb1000_2")

    def test_uestc_five_parts_share_group_and_holdout_split(self):
        rows = [
            {"id": f"B_{rpm}_{part}", "dataset": "UESTC", "label": "ball", "rpm": rpm, "part": part}
            for rpm in (800, 1000, 1200, 1400) for part in range(1, 6)
        ]
        builder._assign_grouped(rows, "UESTC", "shared_topic", lambda row: f"UESTC:{row['label']}:{row['rpm']}rpm")
        for row in rows:
            split = "test" if row["rpm"] == 1400 else "validation" if row["rpm"] == 1000 else "train"
            row["protocols"] = {"shared_topic": row["protocols"]["shared_topic"], "condition_holdout": {
                "split": split, "split_group": f"UESTC:ball:{row['rpm']}rpm"}}
        test_parts = [row for row in rows if row["rpm"] == 1400]
        self.assertEqual({row["protocols"]["shared_topic"]["split_group"] for row in test_parts}, {"UESTC:ball:1400rpm"})
        self.assertEqual(len({row["protocols"]["shared_topic"]["split"] for row in test_parts}), 1)
        self.assertEqual({row["protocols"]["condition_holdout"]["split"] for row in test_parts}, {"test"})

    def test_seu_temporal_ranges_cover_signal_without_overlap(self):
        rows = [
            {"id": "health_20_0", "label": "normal", "condition": "20_0", "signal_samples": 10000},
            {"id": "health_30_2", "label": "normal", "condition": "30_2", "signal_samples": 10000},
        ]
        builder._assignments({"SEU": rows})
        for protocol in builder.PROTOCOLS:
            assignment = rows[0]["protocols"][protocol]
            self.assertEqual(assignment["split"], "train")
            self.assertEqual(assignment["time_range_unit"], "sample_index")
            self.assertEqual(assignment["time_ranges"], [
                {"split": "train", "start_sample": 0, "stop_sample": 7000},
                {"split": "validation", "start_sample": 7000, "stop_sample": 10000},
            ])
        builder._validate_assignments({"SEU": rows})

    def test_protocol_assignments_are_complete_grouped_and_have_three_roles(self):
        datasets = {name: [] for name in builder.DATASETS}
        for label in builder.LABELS:
            for condition in ("0 HP", "1 HP", "2 HP"):
                rid = f"cwru-{label}-{condition}"
                datasets["CWRU"].append({"id": rid, "dataset": "CWRU", "label": label,
                    "condition": "3 HP" if condition == "2 HP" else condition, "source_split_group": rid})
        for label, prefix in (("normal", "n"), ("inner_race", "ib"), ("outer_race", "ob"), ("ball", "tb")):
            for rpm in (600, 800, 1000):
                rid = f"{prefix}{rpm}_1"
                datasets["JNU"].append({"id": rid, "dataset": "JNU", "label": label, "rpm": rpm})
        for label in builder.LABELS:
            for rpm in (800, 1000, 1200, 1400):
                datasets["UESTC"].append({"id": f"{label}-{rpm}", "dataset": "UESTC", "label": label,
                    "rpm": rpm, "part": 1})
        for label, code in zip(builder.LABELS, "HIOBC"):
            for profile in "ABCD":
                for trial in (1, 2, 3):
                    datasets["Ottawa"].append({"id": f"{code}-{profile}-{trial}", "dataset": "Ottawa",
                        "label": label, "profile": profile, "trial": trial})
        for label in ("normal", "inner_race", "outer_race"):
            for bearing_num in range(3):
                for condition in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F10"):
                    datasets["PU"].append({"id": f"{label}-{bearing_num}-{condition}", "dataset": "PU",
                        "label": label, "bearing": f"{label}-K{bearing_num}", "condition": condition})
        for label, name in zip(builder.LABELS, ("health", "inner", "outer", "ball", "comb")):
            for condition in ("20_0", "30_2"):
                datasets["SEU"].append({"id": f"{name}_{condition}", "dataset": "SEU", "label": label,
                    "condition": condition, "signal_samples": 10000})

        builder._assignments(datasets)
        builder._validate_assignments(datasets)
        for records in datasets.values():
            for row in records:
                self.assertEqual(set(row["protocols"]), set(builder.PROTOCOLS))
                for assignment in row["protocols"].values():
                    self.assertIn(assignment["split"], {"train", "validation", "test"})
                    self.assertTrue(assignment["split_group"])
        self.assertEqual({r["protocols"]["condition_holdout"]["split"] for r in datasets["JNU"] if r["rpm"] == 1000}, {"test"})
        self.assertEqual({r["protocols"]["condition_holdout"]["split"] for r in datasets["UESTC"] if r["rpm"] == 1400}, {"test"})
        self.assertEqual({r["protocols"]["condition_holdout"]["split"] for r in datasets["Ottawa"] if r["profile"] == "D"}, {"test"})
        self.assertEqual({r["protocols"]["shared_topic"]["split"] for r in datasets["Ottawa"] if r["trial"] == 3}, {"test"})
        self.assertEqual({r["protocols"]["shared_topic"]["split_group"] for r in datasets["Ottawa"] if r["trial"] == 3}, {"Ottawa:trial:3"})

    def test_pinned_file_hash_size_and_csv_shape_are_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "jnu.csv"
            np.savetxt(path, np.linspace(0, 1, 4096), delimiter=",")
            size = path.stat().st_size
            git = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
            row = {"id": "n600", "dataset": "JNU", "path": "jnu.csv", "format": "csv",
                   "signal_column": 0, "_expected_size": size, "_expected_git_blob_sha1": git}
            builder._verify_payload(row, root)
            self.assertEqual(row["signal_samples"], 4096)
            self.assertEqual(len(row["sha256"]), 64)
            self.assertEqual(row["hash_verification"], "pinned_git_blob_sha1")

            row["_expected_git_blob_sha1"] = "0" * 40
            with self.assertRaisesRegex(builder.ManifestError, "Git blob SHA-1 mismatch"):
                builder._verify_payload(row, root)

    def test_mat_variable_shape_and_source_sha_are_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "signal.mat"
            signal = np.arange(4096, dtype=np.float64).reshape(-1, 1)
            savemat(path, {"X100_DE_time": signal})
            row = {"id": "cwru-100", "dataset": "CWRU", "path": path.name, "format": "mat",
                   "variable": "X100_DE_time", "sample_count": 4096, "_expected_size": path.stat().st_size,
                   "_expected_sha256": builder._sha256(path),
                   "_expected_signal_sha256": hashlib.sha256(np.ascontiguousarray(signal.reshape(-1), dtype="<f8").view(np.uint8)).hexdigest()}
            builder._verify_payload(row, root)
            self.assertEqual(row["signal_samples"], 4096)
            row_without_count = {key: value for key, value in row.items() if key != "sample_count"}
            builder._verify_payload(row_without_count, root)
            self.assertEqual(row_without_count["signal_samples"], 4096)
            row["variable"] = "wrong_variable"
            with self.assertRaisesRegex(builder.ManifestError, "MAT variable"):
                builder._verify_payload(row, root)

    def test_seu_csv_reads_the_declared_numeric_column_and_npy_is_vector_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for suffix, delimiter in (("csv", ","), ("tsv", "\t")):
                csv_path = root / f"seu.{suffix}"
                with csv_path.open("w", encoding="utf-8", newline="") as stream:
                    stream.write(delimiter.join(("Title:", "ball_20_0_1-10")) + delimiter * 8 + "\n")
                    stream.write(delimiter.join(("Total", "Data", "Rows", "4096")) + delimiter * 5 + "\n")
                    stream.write(delimiter.join(("Legend", *(f"Channel{i}" for i in range(1, 9)))) + "\n")
                    stream.write("Data" + delimiter * 8 + "\n")
                    for index in range(4096):
                        stream.write(delimiter.join(str(index + column) for column in range(8)) + delimiter + "\n")
                row = {"id": f"health_20_0_{suffix}", "dataset": "SEU", "path": csv_path.name, "format": "csv",
                       "signal_column": 1, "numeric_rows_only": True}
                builder._verify_payload(row, root)
                self.assertEqual(row["signal_samples"], 4096)

            npy_path = root / "signal.npy"
            np.save(npy_path, np.arange(4096, dtype=np.float32), allow_pickle=False)
            row = {"id": "N15_K005_1", "dataset": "PU", "path": npy_path.name, "format": "npy",
                   "sample_count": 4096, "dtype": "float32", "_expected_sha256": builder._sha256(npy_path)}
            builder._verify_payload(row, root)
            self.assertEqual(row["signal_samples"], 4096)

    def test_pu_inventory_accepts_only_the_pinned_unreadable_source_member(self):
        bearings = [f"K{i:02d}" for i in range(1, 32)] + ["KA08"]
        archives = {"official_index_archive_count": 32, "files": [
            {"name": f"{bearing}.rar", "bearing": bearing,
             "sha256": builder.PU_KNOWN_BAD_MEMBER["archive_sha256"] if bearing == "KA08" else f"{i:064x}"}
            for i, bearing in enumerate(bearings, 1)
        ]}
        expected = {
            f"{condition}_{bearing}_{trial}"
            for bearing in bearings
            for condition in ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10")
            for trial in range(1, 21)
        }
        records = [{"id": record_id} for record_id in sorted(expected - {builder.PU_KNOWN_BAD_ID})]
        errors = [dict(builder.PU_KNOWN_BAD_MEMBER)]
        exclusions = builder._validate_pu_inventory(records, errors, archives)
        self.assertEqual([row["id"] for row in exclusions], [builder.PU_KNOWN_BAD_ID])
        self.assertEqual(builder._validate_pu_inventory(
            [{"id": record_id} for record_id in sorted(expected)], [], archives), [])

        tampered = [dict(errors[0], member_sha256="0" * 64)]
        with self.assertRaisesRegex(builder.ManifestError, "member_sha256"):
            builder._validate_pu_inventory(records, tampered, archives)
        with self.assertRaisesRegex(builder.ManifestError, "single documented unreadable"):
            builder._validate_pu_inventory(records[:-1], errors, archives)

    def test_source_manifest_loading_fails_closed_when_release_sources_are_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(builder.ManifestError, "Required local source manifest"):
                builder._read_sources(Path(temp))

    def test_split_counts_preserve_seu_temporal_roles(self):
        rows = [{"protocols": {protocol: {"split": "train", "split_group": "SEU:20_0",
                  "time_ranges": [{"split": "train", "start_sample": 0, "stop_sample": 7},
                                  {"split": "validation", "start_sample": 7, "stop_sample": 10}]}
                 for protocol in builder.PROTOCOLS}}]
        self.assertEqual(builder._split_counts(rows, "condition_holdout"), {"train": 1, "validation": 1, "test": 0})


if __name__ == "__main__":
    unittest.main()
