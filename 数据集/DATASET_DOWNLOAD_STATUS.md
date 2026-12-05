# Dataset Status

Updated: 2026-12-01

## A/B/C/D datasets

- A: CWRU, 12 kHz drive-end, 0 HP.
- B: JNU Bearing Dataset, selected 600 rpm normal, inner-race, and outer-race
  records under `external/jnu/raw/`.
- C: UESTC Bearing Dataset, selected 800 rpm normal, inner-race, and outer-race
  records under `external/uestc/raw/`.
- D: Ottawa Bearing Dataset v2. The source archive contains 60 records across
  five health conditions, four speed profiles, and three trials. The shared
  three-class experiment selects healthy, inner-race, and outer-race records.
- Ottawa archive: `ottawa/raw/ottawa_bearing_v2.zip` (799,407,431 bytes),
  SHA-256 `4e5538e71692c83e9f5a4338808983f2a9bb00bfdc4a4e4a9627b616f5794eb1`;
  source DOI `10.17632/v43hmbwxpm.2`.
- Canonical A-D manifest/config: `abc/manifest.csv` and
  `abc/dataset_config.json`.

## E: Paderborn University (PU)

- Downloaded and extracted selected archives `K005.rar`, `KI04.rar`, and
  `KA04.rar`; the admitted manifest enumerates 240 MAT records, 80 mapped to
  each class (normal, inner-race, outer-race).
- This is a selected subset, not the complete PU dataset. It does not represent
  all bearings, operating conditions, or fault types.
- The experiment uses 64 kHz records and audited labels from the selected
  bearing metadata. See `external/pu_domain_manifest.json`.
- Partial legacy files under `external/pu/raw/` and
  `external/pu/zenodo-15845309/` are not used in training.

## F: Southeast University (SEU)

- Downloaded `health_30_2.csv`, `inner_30_2.csv`, and `outer_30_2.csv` from the
  authors' `cathysiyu/Mechanical-datasets` repository and verified pinned Git
  blob SHA-1 values.
- Each file contains 1,048,560 numeric data rows and 8 columns. The source
  header declares 4,194,304 rows; this mismatch is recorded in the manifest.
- The experiment uses Channel2 only, described as planetary gearbox x-axis
  vibration, and a 5,120 Hz sampling rate sourced from the study documentation.
  The CSV itself does not self-describe this rate.
- This is one operating-condition group and one channel, not the complete SEU
  bearing subset. See `external/seu_domain_manifest.json`.

## Experiment Admission and Limitations

- Both E/F manifests declare `audited=true` and contain per-record paths,
  labels, and preprocessing metadata. The corresponding downloaded files were
  admitted to the completed three-seed ABCDEF exploratory run.
- Completed run: `../程序/模型与日志/ABCDEF_main_20261201_0241/`. It contains
  `run_config.json`, split manifests, combined and per-seed stage metrics,
  per-seed `training_log.csv` files, and checkpoints. The adjacent stdout log is
  `../程序/模型与日志/ABCDEF_main_20261201_0241_stdout.log`.
- The run uses real signals from six source families but only selected subsets
  for PU and SEU; do not describe it as full-dataset PU/SEU generalization.
- A-C and E-F are split chronologically within source records (70/15/15), so
  windows may be correlated across splits. Ottawa uses trials 1/2/3 for
  train/validation/test. Later studies should use held-out bearings/specimens or
  source recordings for stronger independent generalization claims.
- Result tables and formulas are in `../报告/ABCDEF遗忘实验对比.xlsx`, with
  machine-readable outputs in `../报告/ABCDEF_逐阶段结果.csv` and
  `../报告/ABCDEF_遗忘汇总.json`.
- Download/audit tooling: `程序/download_external_datasets.py` and
  `程序/audit_external_datasets.py`. Protocol and scientific scope:
  `../实验设计/六数据集遗忘映射实验方案.md` and
  `../实验设计/WDCNN复现与GPU审计.md`.

## 2026-12-05 六数据集全量准备复核

此状态覆盖本文件前面的旧选定子集状态；尚无新正式训练结果。

| 数据集 | 当前已核验源记录 | 说明 |
|---|---:|---|
| CWRU | 149 个可解析 / 官方目录 161 个 | 12 个下载源文件损坏或文件名与信号变量不匹配，详情见全量公开发布/cwru/source_audit.json |
| JNU | 12/12 | 固定 Git commit 文件清单均验证 |
| UESTC | 80/80 | 固定 Git commit 文件清单均验证 |
| Ottawa v2 | 60/60 | 本地源清单 60 条 |
| PU | 2,559/2,560 可解析 | 32 个官方 RAR 均已哈希验证；KA08 有 1 个官方 MAT 成员结构损坏，见本机外置 PU 数据目录的 decode_errors.json；训练 manifest 保持 fail-closed |
| SEU bearing | 10/10 | 固定 Git commit 文件清单均验证 |

GPU 于 2026-12-05 复测不可用；没有新的全量训练或正式结果报告。历史 ABCDEF 指标只代表旧选定数据运行。
