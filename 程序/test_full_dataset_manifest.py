import json
import tempfile
import unittest
from pathlib import Path

from full_dataset_manifest import build_manifest


class FullDatasetManifestTest(unittest.TestCase):
    def test_scans_all_dataset_roots_and_classifies_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = [
                "数据集/cwru/raw/12k_DE/97.mat",
                "数据集/cwru/raw/12k_DE/118.mat",
                "数据集/external/jnu/raw/n600.csv",
                "数据集/external/jnu/raw/unknown.csv",
                "数据集/external/uestc/raw/N_1000_1.mat",
                "数据集/ottawa/raw/extracted/1 Data collected from a healthy bearing/H-A-1.mat",
                "数据集/ottawa/raw/extracted/4 Data collected from a bearing with ball fault/B-A-1.mat",
                "数据集/external/pu/extracted/K005/K005_1.mat",
                "数据集/external/pu/extracted/other/unknown.mat",
                "数据集/external/seu/health_30_2.csv",
            ]
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"not-read-by-scanner")
            (root / "数据集/cwru/manifest.csv").parent.mkdir(parents=True, exist_ok=True)
            (root / "数据集/cwru/manifest.csv").write_text(
                "filename,file_id,label,sample_rate_hz\n"
                "97.mat,97,normal,12000\n"
                "118.mat,118,ball,12000\n",
                encoding="utf-8",
            )

            manifest = build_manifest(root)

            self.assertEqual(manifest["record_count"], len(files))
            self.assertEqual(manifest["counts"], {
                "raw_record": 2,
                "mapped_three_class": 6,
                "unmapped_extra_class": 2,
            })
            self.assertEqual(manifest["datasets"]["CWRU"]["counts"]["unmapped_extra_class"], 1)
            self.assertEqual(manifest["datasets"]["Ottawa"]["counts"]["unmapped_extra_class"], 1)
            self.assertEqual(manifest["datasets"]["PU"]["counts"]["raw_record"], 1)
            self.assertEqual(manifest["datasets"]["JNU"]["counts"]["raw_record"], 1)
            self.assertFalse(manifest["downloads_performed"])
            self.assertFalse(manifest["payloads_read"])
            self.assertFalse(manifest["checksums_computed"])

    def test_json_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_manifest(root)
            encoded = json.dumps(manifest, ensure_ascii=False)
            decoded = json.loads(encoded)
            self.assertEqual(decoded["record_count"], 0)
            self.assertEqual(set(decoded["datasets"]), {"CWRU", "JNU", "UESTC", "Ottawa", "PU", "SEU"})


if __name__ == "__main__":
    unittest.main()
