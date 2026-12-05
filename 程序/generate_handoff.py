#!/usr/bin/env python3
"""Generate a complete working-tree handoff inventory for this research repo."""
from __future__ import annotations

import json
import mimetypes
import os
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "交接文档_项目状态与全文件说明_20261204.md"
SKIP_DIRS = {".git"}


def run(*args: str) -> str:
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
    return result.stdout.strip()


def human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def md_escape(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def purpose(path: Path, size: int) -> str:
    parts = path.parts
    name = path.name
    suffix = path.suffix.lower()
    text = "/".join(parts)
    if name == OUTPUT.name:
        return "本交接文档：项目状态、复现方式、限制、风险与全文件清单"
    if "模型与日志" in parts:
        if suffix == ".pt": return "训练阶段模型 checkpoint；用于复现实验或继续评估"
        if name == "training_log.csv": return "逐阶段训练日志"
        if name == "stage_metrics.json": return "逐阶段评估指标、混淆矩阵及遗忘计算输入"
        if name == "run_config.json": return "该次运行的模型、数据、优化器、随机种子和设备配置"
        if name == "split_manifests.json": return "训练/验证/测试数据分割及窗口统计"
        if suffix == ".log": return "训练标准输出或控制台日志"
        return "模型运行目录中的审计产物"
    if "数据集" in parts:
        if suffix in {".mat", ".csv"}:
            if "cwru" in parts: return "CWRU 原始/提取振动信号记录"
            if "jnu" in parts: return "JNU 原始振动信号记录"
            if "uestc" in parts: return "UESTC 原始振动信号记录"
            if "ottawa" in parts: return "Ottawa Bearing Dataset v2 原始振动信号记录"
            if "pu" in parts: return "Paderborn University 原始测量记录或提取文件"
            if "seu" in parts: return "SEU 轴承原始 CSV 信号记录"
            return "数据集原始或派生信号文件"
        if suffix in {".zip", ".rar", ".gz"}: return "数据集压缩包/下载缓存；用于数据恢复与再解压"
        if suffix == ".pdf": return "数据集 fact sheet、测量说明或原始文档"
        if name.endswith("manifest.json") or "manifest" in name.lower(): return "数据覆盖、标签、来源、校验和/窗口审计清单"
        if "下载队列" in parts: return "下载队列的临时文件、日志或进程记录"
        if suffix == ".lock": return "下载清单并发写锁；非科研结果"
        if suffix == ".md": return "数据下载状态、完整性和范围说明"
        return "数据目录中的配置或辅助文件"
    if "报告" in parts:
        if suffix in {".docx", ".xlsx", ".csv", ".json"}: return "实验报告、表格或机器可读结果汇总"
        if suffix in {".png", ".jpg", ".jpeg"}: return "论文/报告图表或可视化结果"
        return "报告材料"
    if "实验设计" in parts: return "实验协议、复现审计或数据划分设计"
    if "研究" in parts: return "数据源审计、研究记录或方法说明"
    if "文献" in parts: return "相关文献阅读/引用清单"
    if suffix == ".py": return "Python 实验、数据审计、报告生成或测试脚本"
    if suffix == ".md": return "项目说明或研究文档"
    if suffix == ".pyc": return "Python 字节码缓存；由解释器自动生成"
    if suffix == ".pid": return "历史下载进程 PID 记录"
    return "项目文件"


def collect_files() -> list[tuple[Path, int]]:
    rows = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        try:
            rows.append((path.relative_to(ROOT), path.stat().st_size))
        except OSError:
            continue
    return sorted(rows, key=lambda item: item[0].as_posix())


def load_json(relative: str) -> Any:
    path = ROOT / relative
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def dataset_summary() -> list[str]:
    manifest = load_json("数据集/full_dataset_manifest.json") or {}
    lines = []
    counts = manifest.get("counts", {}) if isinstance(manifest, dict) else {}
    lines.append(f"- 当前本地文件清单：{manifest.get('record_count', '未知')} 个数据文件；三分类映射 {counts.get('mapped_three_class', '未知')} 个；额外类别 {counts.get('unmapped_extra_class', '未知')} 个。")
    lines.append("- 该清单的 scope 是 `local_available_files_only`，不能当作六个远程数据源均已完整下载的证明。")
    datasets = manifest.get("datasets", {}) if isinstance(manifest, dict) else {}
    for name in ("CWRU", "JNU", "UESTC", "Ottawa", "PU", "SEU"):
        item = datasets.get(name, {}) if isinstance(datasets, dict) else {}
        records = item.get("records", []) if isinstance(item, dict) else []
        status = Counter(row.get("record_status", "unknown") for row in records if isinstance(row, dict))
        lines.append(f"- {name}：本地清单 {len(records)} 条；状态计数 `{dict(status)}`。")
    return lines


def run_summary() -> list[str]:
    config = load_json("程序/模型与日志/ABCDEF_main_20261201_0241/run_config.json") or {}
    lines = [
        f"- 历史 ABCDEF 运行目录：`程序/模型与日志/ABCDEF_main_20261201_0241/`。",
        f"- 任务集：`{config.get('task_set', '未读取')}`；种子：`{config.get('seeds', '未读取')}`；每域步数：`{config.get('steps_per_domain', '未读取')}`；设备：`{config.get('requested_device', config.get('device', '未读取'))}`。",
        "- 该运行是此前的真实数据探索/选定覆盖实验，不能写成六个远程数据源的完整数据实验；PU、SEU 尤其不是完整覆盖。",
        "- 新的 full-data runner：`程序/run_full_dataset_sequence.py`；使用前必须重新做标签本体、完整 manifest、按实体划分和数据读取测试。",
    ]
    return lines


def main() -> None:
    files = collect_files()
    total = sum(size for _, size in files)
    suffixes = Counter((path.suffix.lower().lstrip(".") or "[无扩展名]") for path, _ in files)
    top_dirs = Counter(path.parts[0] if path.parts else "[根目录]" for path, _ in files)
    remote = run("git", "remote", "-v") or "（未读取到 remote）"
    branch = run("git", "branch", "--show-current") or "（未知）"
    commit = run("git", "rev-parse", "HEAD") or "（尚无本地新提交或 HEAD 不可读）"
    status = run("git", "status", "--short") or "（工作区无变更，或状态为空）"
    lfs = run("git", "lfs", "ls-files") or "（未读取到 LFS 文件）"
    gpu = run("nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader") or "（nvidia-smi 未返回摘要；请重新检查）"

    lines: list[str] = []
    lines += [
        "# Continual Learning 项目交接文档",
        "",
        f"> 生成时间：2026 年 12 月 4 日（Asia/Shanghai）。本文档由 `程序/generate_handoff.py` 根据当前工作区自动生成，目标是让下一位研究者不依赖聊天记录即可接手。",
        "> ",
        "> **重要范围声明**：本项目当前保存了真实信号、历史训练结果、完整性清单和实验脚本，但六数据集“全量下载 + 全量训练”尚未被证明完成。任何结果引用都必须区分“本地已保存文件”“来源清单”“旧三分类子集实验”。",
        "",
        "## 1. 接手者先看这里",
        "",
        "1. 先读 `研究/完整数据源审计_20261204.md`、`数据集/DATASET_DOWNLOAD_STATUS.md` 和 `实验设计/六数据集遗忘映射实验方案.md`。",
        "2. 不要覆盖 `程序/模型与日志/ABCDEF_main_20261201_0241/`；它是旧的 ABCDEF 探索运行，结果不可冒充 full-data 结果。",
        "3. 运行前检查 GPU、磁盘和数据范围：`nvidia-smi`、`df -h .`、`程序/full_dataset_manifest.py`。",
        "4. 运行测试：`/home/w-ubuntu/python_env/Python-3.12.0/python -m unittest discover -s 程序 -p 'test_*.py'`。若失败，先修复 runner/manifest，不启动长训练。",
        "5. 交接时优先保留每次运行的 `run_config.json`、`split_manifests.json`、`stage_metrics.json`、`training_log.csv`、stdout 和 checkpoint。",
        "",
        "## 2. GitHub 与本地仓库状态",
        "",
        f"- 目标仓库：`{remote.splitlines()[0] if remote else remote}`",
        f"- 当前分支：`{branch}`",
        f"- 当前 HEAD：`{commit}`",
        "- 本文档所在 Git 根目录为工作区内的 `continual_forgetting/`；外层目录不是目标 GitHub 仓库。",
        "- 大文件规则：`.gitattributes` 已为 Ottawa ZIP 设置 Git LFS；本次交接还会尝试将超大数据文件纳入 LFS。GitHub LFS 配额/网络若不足，推送可能需要分批或扩容。",
        "",
        "### 当前工作区状态快照",
        "",
        "```text",
        status[:12000],
        "```",
        "",
        "### 已登记 LFS 文件",
        "",
        "```text",
        lfs,
        "```",
        "",
        "## 3. 研究目标与方法态度",
        "",
        "- 研究问题：在不同工况/数据域顺序下，观察 WDCNN 轴承故障识别的持续学习遗忘、迁移和恢复行为。",
        "- 六阶段顺序：A=CWRU → B=JNU → C=UESTC → D=Ottawa → E=PU → F=SEU。",
        "- 用户最初要求的两组实验意图：一组强调工况不同，一组强调主题相同；当前 ABCDEF 旧运行属于跨数据集、共享三分类主题的探索版本。",
        "- 方法要求：真实公开数据、完整日志、GPU 设备记录、可复现配置、结果与范围诚实对应。",
        "- 科学底线：不能把 ball/rolling-element/combined/gear 等原生类别静默并入 inner/outer，也不能把局部文件覆盖称为完整数据集。",
        "",
        "## 4. 环境与 GPU",
        "",
        "- Python：`/home/w-ubuntu/python_env/Python-3.12.0/python`。",
        "- 已记录环境中的 PyTorch：`2.14.0.dev20260803+cu130`，CUDA 构建版本 13.0。",
        f"- 当前 `nvidia-smi` 摘要：`{gpu}`。",
        "- 先前实验日志曾验证模型、batch 和 tensor 可放在 `cuda:0`；若当前设备句柄异常，应先重启/恢复驱动，再训练。",
        "- RTX 5060 Laptop GPU 显存约 8 GiB；全量窗口若一次性物化会造成内存压力，训练代码必须按域/文件流式或分批处理。",
        "",
        "## 5. 数据集状态与来源",
        "",
        *dataset_summary(),
        "",
        "### 数据集来源（交接时固定记录）",
        "",
        "- CWRU：Case Western Reserve University Bearing Data Center 官方页面。",
        "- JNU：`ClarkGableWang/JNU-Bearing-Dataset`，公开 GitHub；当前直连曾超时，代理/镜像下载需记录 commit、文件 hash 和实际覆盖。",
        "- UESTC：`ChangLiu2024/UESTC-Bearing-Dataset`，公开 GitHub；80 个 MAT、4 类、4 速度，五段文件可能来自连续采集，划分必须按 group 处理。",
        "- Ottawa：Mendeley Data v2，DOI `10.17632/v43hmbwxpm.2`；本地 ZIP SHA-256 已记录为 `4e5538e71692c83e9f5a4338808983f2a9bb00bfdc4a4e4a9627b616f5794eb1`。",
        "- PU/Paderborn：官方 Bearing Data Center；本地当前为 K005/KI04/KA04 三个 RAR，不是完整 32 个 RAR。",
        "- SEU：`cathysiyu/Mechanical-datasets`，固定 commit `9732a2820f4cdf91fa7d1d0cc95442376660f5dd`；轴承与齿轮数据分开，不能混作同一轴承任务。",
        "",
        "### 当前数据审计结论",
        "",
        "- Ottawa 当前已保存 60 条记录及 ZIP，可视为本地完整覆盖（仍需按报告口径核验）。",
        "- CWRU、JNU、UESTC、PU、SEU 当前均不是已证明完整覆盖；尤其 PU 只有 3 个压缩包，SEU 只有 30_2 的 3 个轴承 CSV。",
        "- 现有 `数据集/external/uestc/full_repo/` 是不完整浅层/稀疏 Git 目录，不能当作 UESTC 全量数据。",
        "- `数据集/下载队列/` 中的零字节 tar.gz、pid、log 是失败/中断下载遗留物；交接时保留以便追踪，但不能视为数据。",
        "",
        "## 6. 历史实验与结果",
        "",
        *run_summary(),
        "",
        "### 历史 ABCDEF 运行的典型配置",
        "",
        "- 输入窗口：2048；stride：512；统一目标采样率：12 kHz；逐窗口 z-score。",
        "- 类别：`normal`、`inner_race`、`outer_race`。这只是兼容视图，不覆盖全部原生类别。",
        "- 优化器：Adam；学习率：0.001；每域 100 update steps；batch size 64；seed 2026/2027/2028。",
        "- 指标：Accuracy、Macro-F1、Macro-Recall、Loss、per-class recall、confusion matrix、遗忘/BWT 等。",
        "- 旧运行保存了 3 seed、6 阶段 checkpoint、逐阶段日志和控制台输出。",
        "",
        "## 7. 代码入口与复现命令",
        "",
        "```bash",
        "cd /home/w-ubuntu/桌面/continual\\ learning/continual_forgetting",
        "/home/w-ubuntu/python_env/Python-3.12.0/python 程序/full_dataset_manifest.py",
        "/home/w-ubuntu/python_env/Python-3.12.0/python -m unittest discover -s 程序 -p 'test_*.py'",
        "nvidia-smi",
        "",
        "# 历史/兼容流程（不要覆盖旧输出）",
        "/home/w-ubuntu/python_env/Python-3.12.0/python 程序/run_cross_dataset_sequence.py --help",
        "",
        "# 全数据 runner：先通过 manifest、标签和单域 smoke test，再指定全新输出目录",
        "/home/w-ubuntu/python_env/Python-3.12.0/python 程序/run_full_dataset_sequence.py --help",
        "",
        "# 生成报告（指向具体 run，不要覆盖旧草稿）",
        "/home/w-ubuntu/python_env/Python-3.12.0/python 程序/build_abcdef_full_report.py \\",
        "  --run 程序/模型与日志/<NEW_RUN> \\",
        "  --output 报告/ABCDEF_full_dataset_experiment_report.docx",
        "```",
        "",
        "## 8. 当前已知问题与下一步",
        "",
        "1. GitHub/Scholar 访问不稳定，下载必须使用可恢复、可校验的公开源方案；记录远程 URL、commit、文件大小和 hash。",
        "2. 当前磁盘曾只剩约 18 GiB；完整 PU 解压、全量数据缓存和 checkpoint 可能超出系统盘。",
        "3. 六数据集原生标签本体不一致；建议保留完整原生标签实验与旧三分类兼容分析两条线，不能静默映射。",
        "4. UESTC 五段文件是连续采集切段，PU 同一轴承多工况、Ottawa trial、CWRU/JNU/SEU 文件实体关系都应先定义 group split。",
        "5. 旧报告中的 CUDA/数据范围叙述可能过时；最终报告必须以对应 run 的 config/log 为准。",
        "6. 全量训练前必须做：逐数据源读取测试 → 标签/窗口计数审计 → 单域可学性 → GPU smoke test → 六阶段短跑 → 三 seed 正式实验。",
        "",
        "## 9. 全文件清单（当前工作树，二进制文件以路径、大小和用途登记）",
        "",
        f"共 {len(files)} 个文件，合计 {human(total)}。以下清单不把二进制内容复制进 Markdown，而是登记每个现有文件的位置、大小和接手用途。",
        "",
        "### 顶层目录文件数",
        "",
        "| 目录 | 文件数 |",
        "|---|---:|",
    ]
    lines += [f"| `{md_escape(name)}` | {count} |" for name, count in sorted(top_dirs.items())]
    lines += ["", "### 扩展名统计", "", "| 类型 | 文件数 |", "|---|---:|"]
    lines += [f"| `.{md_escape(ext)}` | {count} |" for ext, count in suffixes.most_common()]
    lines += ["", "### 按目录逐文件登记", ""]
    grouped: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    for path, size in files:
        grouped[path.parts[0] if path.parts else "[根目录]"].append((path, size))
    for group in sorted(grouped):
        lines += [f"#### `{md_escape(group)}`", "", "| 路径 | 大小 | 说明 |", "|---|---:|---|"]
        for path, size in grouped[group]:
            lines.append(f"| `{md_escape(path.as_posix())}` | {human(size)} | {md_escape(purpose(path, size))} |")
        lines.append("")
    lines += [
        "## 10. 交接确认",
        "",
        "- 本文档只描述当前工作树快照；新的训练、下载、报告生成后应重新运行 `程序/generate_handoff.py` 更新。",
        "- 任何上传到 GitHub 的数据文件仍需遵守原始数据源的引用/许可要求；GitHub 可见不等于数据可再分发许可已自动获得。",
        "- 结果引用必须附带 run 目录、配置、seed、数据范围、标签映射和报告版本。",
        "",
        "---",
        "",
        "*自动生成脚本：`程序/generate_handoff.py`。*",
        "",
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes; {len(files)} files documented)")


if __name__ == "__main__":
    main()
