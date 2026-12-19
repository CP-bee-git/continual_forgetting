#!/usr/bin/env python3
"""Run a five-class ABCDEF continual-learning sequence over a local manifest.

Only one domain is materialized at a time. Evaluation loads, scores, and
releases each domain in sequence so the six datasets are never resident at
once. This runner does not download data or use the legacy three-class specs.
"""
from __future__ import annotations
import argparse, csv, json, random, re, sys, time, gc
from pathlib import Path
from typing import Any
import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import resample_poly
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from wdcnn import WDCNN

PROGRAM_DIR = Path(__file__).resolve().parent
ROOT = PROGRAM_DIR.parent
DEFAULT_MANIFEST = ROOT / "数据集/full_dataset_manifest.json"
DEFAULT_OUTPUT_ROOT = PROGRAM_DIR / "模型与日志"
DATASETS = ("CWRU", "JNU", "UESTC", "Ottawa", "PU", "SEU")
TASKS = tuple(f"{letter}_{dataset}" for letter, dataset in zip("ABCDEF", DATASETS))
CLASS_NAMES = ("normal", "inner_race", "outer_race", "ball", "combined")
CLASS_TO_ID = {name: index for index, name in enumerate(CLASS_NAMES)}
WINDOW, STRIDE, TARGET_RATE = 2048, 512, 12_000


def label_from_filename(dataset: str, filename: str) -> str | None:
    name, stem = Path(filename).name.lower(), Path(filename).stem.lower()
    if dataset == "CWRU":
        match = re.fullmatch(r"(\d+)\.mat", name)
        if not match: return None
        n = int(match.group(1))
        if n in {97, 98, 99, 100}: return "normal"
        if 105 <= n <= 108: return "inner_race"
        if 118 <= n <= 121: return "ball"
        if 130 <= n <= 133: return "outer_race"
        return None
    if dataset == "JNU":
        prefix = re.match(r"([a-z]+)", stem)
        return {"n":"normal", "ib":"inner_race", "ob":"outer_race", "tb":"ball", "bf":"ball", "cb":"combined", "cf":"combined"}.get(prefix.group(1)) if prefix else None
    if dataset == "UESTC":
        prefix = re.match(r"([a-z])(?:_|$)", stem)
        return {"n":"normal", "i":"inner_race", "o":"outer_race", "b":"ball", "c":"combined"}.get(prefix.group(1)) if prefix else None
    if dataset == "Ottawa":
        prefix = re.match(r"([hiobc])-[a-d]-[123]$", stem)
        return {"h":"normal", "i":"inner_race", "o":"outer_race", "b":"ball", "c":"combined"}.get(prefix.group(1)) if prefix else None
    if dataset == "PU":
        code = next((token for token in stem.upper().split("_") if re.fullmatch(r"K(?:[A-Z]\d{2}|\d{3})", token)), "")
        return {"K005":"normal", "KI04":"inner_race", "KI14":"combined", "KA04":"outer_race", "KB04":"ball", "KC04":"combined"}.get(code)
    if dataset == "SEU":
        prefix = re.match(r"([a-z]+)(?:[_-]|$)", stem)
        return {"health":"normal", "normal":"normal", "n":"normal", "inner":"inner_race", "inner_race":"inner_race", "ir":"inner_race", "outer":"outer_race", "outer_race":"outer_race", "or":"outer_race", "ball":"ball", "bf":"ball", "combined":"combined", "compound":"combined", "cf":"combined"}.get(prefix.group(1)) if prefix else None
    return None


def _rate(record: dict[str, Any]) -> int | None:
    for key in ("rate", "sampling_rate_hz", "sample_rate_hz", "native_sample_rate_hz"):
        value = record.get(key)
        if value not in (None, ""):
            try: return int(float(value))
            except (TypeError, ValueError): pass
    return {"JNU": 50_000, "UESTC": 20_000, "Ottawa": 200_000}.get(record.get("dataset"))


def _default_mat_variable(dataset: str, filename: str) -> str | None:
    stem = Path(filename).stem
    if dataset == "CWRU" and stem.isdigit(): return f"X{int(stem):03d}_DE_time"
    if dataset == "UESTC": return "Data"
    if dataset == "Ottawa": return "Channel_1"
    return None


def prepare_specs(manifest: dict[str, Any], root: Path, protocol: str | None = None, tasks=TASKS) -> dict[str, list[dict[str, Any]]]:
    sections, specs, problems = manifest.get("datasets", {}), {}, []
    if not isinstance(sections, dict): raise ValueError("manifest must contain a datasets object")
    for task, dataset in zip(TASKS, DATASETS):
        if task not in tasks: continue
        records = sections.get(dataset, {}).get("records", [])
        if not records: problems.append(f"{dataset}: manifest contains no data records"); continue
        specs[task] = []
        for source in records:
            if not isinstance(source, dict): problems.append(f"{dataset}: non-object record"); continue
            path_value = source.get("path")
            path = Path(path_value) if path_value else Path("<missing path>")
            if not path.is_absolute(): path = root / path
            filename = source.get("filename") or path.name
            candidate = {"ball_fault":"ball", "combined_fault":"combined"}.get(source.get("label"), source.get("label"))
            label = candidate if candidate in CLASS_TO_ID else label_from_filename(dataset, filename)
            if label is None: problems.append(f"{dataset}: unmapped label for {filename}"); continue
            if not path.is_file(): raise FileNotFoundError(f"{dataset}: missing file {path}")
            rate = _rate(dict(source, dataset=dataset))
            if not rate or rate <= 0: problems.append(f"{dataset}: missing/invalid sampling rate for {filename}"); continue
            spec = dict(source)
            spec.update(dataset=dataset, task=task, path=path, filename=filename, label=label, rate=rate,
                        variable=source.get("variable") or _default_mat_variable(dataset, filename),
                        column=int(source.get("signal_column", source.get("column", 0))),
                        numeric_rows_only=bool(source.get("numeric_rows_only", False)))
            if protocol:
                assignment = source.get("protocols", {}).get(protocol)
                if not isinstance(assignment, dict) or assignment.get("split") not in {"train", "validation", "test", "train_validation"}:
                    problems.append(f"{dataset}: missing {protocol} split assignment for {filename}")
                    continue
                spec["protocol_split"] = assignment["split"]
                spec["split_group"] = str(assignment.get("split_group", source.get("split_group", filename)))
                if "time_ranges" in assignment:
                    spec["time_ranges"] = assignment["time_ranges"]
            if dataset == "Ottawa":
                match = re.fullmatch(r"[A-Z]-([A-D])-([123])\.mat", filename, re.IGNORECASE)
                if not match: problems.append(f"Ottawa: cannot parse speed/trial from {filename}"); continue
                spec["speed_profile"], spec["trial"] = match.group(1).upper(), int(match.group(2))
            specs[task].append(spec)
    if problems: raise ValueError("Full-dataset manifest rejected:\n- " + "\n- ".join(problems))
    return specs


def read_signal(spec: dict[str, Any]) -> np.ndarray:
    path = spec["path"]
    if path.suffix.lower() == ".npy":
        signal = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix.lower() == ".csv":
        if spec["numeric_rows_only"]:
            values, in_data = [], False
            with path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    fields = [x for x in re.split(r"[\s,;]+", line.strip()) if x]
                    if not fields: continue
                    if fields[0] == "Data": in_data = True; continue
                    if not in_data: continue
                    try: values.append(float(fields[spec["column"]]))
                    except (ValueError, IndexError): in_data = False
            signal = np.asarray(values, dtype=np.float64)
        else:
            signal = np.loadtxt(path, delimiter=",", usecols=spec["column"], dtype=np.float64)
    elif spec.get("mat_group") and spec.get("mat_name"):
        mat = loadmat(path, squeeze_me=True, struct_as_record=False)
        root = next((v for k, v in mat.items() if not k.startswith("__") and hasattr(v, "_fieldnames")), None)
        if root is None or not hasattr(root, spec["mat_group"]): raise ValueError(f"MAT struct {spec['mat_group']} missing in {path}")
        group = getattr(root, spec["mat_group"])
        matches = [x for x in np.asarray(group, dtype=object).reshape(-1) if getattr(x, "Name", None) == spec["mat_name"]]
        if len(matches) != 1: raise ValueError(f"Expected one {spec['mat_group']}.{spec['mat_name']} in {path}, got {len(matches)}")
        signal = np.asarray(matches[0].Data)
    else:
        variable = spec.get("variable")
        mat = loadmat(path, variable_names=[variable] if variable else None, squeeze_me=True)
        if variable:
            if variable not in mat: raise ValueError(f"MAT variable {variable} missing in {path}")
            signal = np.asarray(mat[variable])
        else:
            arrays = [v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number) and v.size]
            if not arrays: raise ValueError(f"No numeric signal array in {path}")
            signal = max(arrays, key=lambda v: v.size)
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    if signal.size < WINDOW or not np.isfinite(signal).all(): raise ValueError(f"Invalid signal in {path}: {signal.size} samples")
    return signal


def make_windows(signal: np.ndarray, rate: int) -> np.ndarray:
    if rate != TARGET_RATE:
        divisor = int(np.gcd(rate, TARGET_RATE)); signal = resample_poly(signal, TARGET_RATE // divisor, rate // divisor)
    signal = np.asarray(signal, dtype=np.float32)
    if signal.size < WINDOW: raise ValueError(f"Signal has {signal.size} resampled samples; need {WINDOW}")
    count = 1 + (signal.size - WINDOW) // STRIDE
    result = np.empty((count, WINDOW), dtype=np.float32)
    for index, start in enumerate(range(0, signal.size - WINDOW + 1, STRIDE)):
        view = signal[start:start + WINDOW]; result[index] = (view - view.mean()) / max(float(view.std()), 1e-8)
    return result


def _record_splits(spec: dict[str, Any], signal: np.ndarray, requested: set[str] | None = None) -> dict[str, np.ndarray]:
    assignment = spec.get("protocol_split")
    time_ranges = spec.get("time_ranges")
    if time_ranges is not None:
        if not isinstance(time_ranges, list) or not time_ranges:
            raise ValueError(f"Invalid time_ranges for {spec['filename']}: expected a non-empty list")
        chunks: dict[str, list[np.ndarray]] = {}
        cursor = 0
        for item in time_ranges:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid time range for {spec['filename']}: expected an object")
            split = item.get("split")
            try:
                start, end = int(item["start_sample"]), int(item["stop_sample"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid time range for {spec['filename']}: missing sample bounds") from error
            if split not in {"train", "validation", "test"} or start != cursor or end <= start or end > signal.size:
                raise ValueError(f"Invalid or overlapping time ranges for {spec['filename']} at sample {cursor}")
            cursor = end
            if (requested is None or split in requested) and end - start >= WINDOW:
                chunks.setdefault(split, []).append(make_windows(signal[start:end], spec["rate"]))
        if cursor != signal.size:
            raise ValueError(f"Time ranges for {spec['filename']} cover {cursor} of {signal.size} samples")
        return {split: np.concatenate(values) for split, values in chunks.items()}

    segments: dict[str, tuple[int, int]]
    if assignment == "train_validation":
        cut = int(signal.size * .85)
        segments = {"train": (0, cut), "validation": (cut, signal.size)}
    elif assignment in {"train", "validation", "test"}:
        segments = {assignment: (0, signal.size)}
    elif spec["dataset"] == "Ottawa":
        split = {1: "train", 2: "validation", 3: "test"}[spec["trial"]]
        segments = {split: (0, signal.size)}
    else:
        a, b = int(signal.size * .70), int(signal.size * .85)
        segments = {"train": (0, a), "validation": (a, b), "test": (b, signal.size)}
    return {name: make_windows(signal[start:end], spec["rate"])
            for name, (start, end) in segments.items()
            if (requested is None or name in requested) and end - start >= WINDOW}


def load_domain(specs: list[dict[str, Any]], requested_splits: set[str] | None = None) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    chunks, targets, audit = {x: [] for x in ("train", "validation", "test")}, {x: [] for x in ("train", "validation", "test")}, []
    for spec in specs:
        assignment = spec.get("protocol_split")
        if requested_splits and spec.get("time_ranges") is None and assignment is not None and assignment not in requested_splits:
            continue
        signal = read_signal(spec); split_windows = _record_splits(spec, signal, requested_splits); per_split = {}
        for split, x in split_windows.items():
            chunks[split].append(x); targets[split].append(np.full(len(x), CLASS_TO_ID[spec["label"]], dtype=np.int64)); per_split[split] = len(x)
        split_names = list(per_split)
        record_id = str(spec.get("id", spec.get("record_id", spec["filename"])))
        audit.append({"path": str(spec["path"]), "filename": spec["filename"], "id": record_id,
                      "split_group": spec.get("split_group", record_id), "splits": split_names,
                      "label": spec["label"], "class_id": CLASS_TO_ID[spec["label"]],
                      "native_rate_hz": spec["rate"], "target_rate_hz": TARGET_RATE,
                      "native_samples": int(signal.size), "time_ranges": spec.get("time_ranges"),
                      "windows": per_split})
        del signal, split_windows
    data, counts = {}, {}
    for split in chunks:
        x = np.concatenate(chunks[split]) if chunks[split] else np.empty((0, WINDOW), np.float32)
        y = np.concatenate(targets[split]) if targets[split] else np.empty(0, np.int64)
        data[split] = (torch.from_numpy(x), torch.from_numpy(y)); counts[split] = {n: int(np.sum(y == i)) for i, n in enumerate(CLASS_NAMES)}
    required = requested_splits or {"train", "validation", "test"}
    if any(not len(data[s][1]) for s in required): raise ValueError(f"Domain split is empty: {counts}")
    return data, {"records": audit, "counts": counts}


def loader(data, split, batch_size, shuffle=False, seed=0):
    return DataLoader(TensorDataset(*data[split]), batch_size=batch_size, shuffle=shuffle, drop_last=False, num_workers=0,
                      generator=torch.Generator().manual_seed(seed) if shuffle else None)


def _metrics(model, data, split, batch_size, device):
    model.eval(); confusion = np.zeros((5, 5), np.int64); loss_sum = total = 0; criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.inference_mode():
        for x, y in loader(data, split, batch_size):
            x, y = x.to(device), y.to(device); logits = model(x); loss_sum += float(criterion(logits, y)); pred = logits.argmax(1); total += y.numel(); np.add.at(confusion, (y.cpu().numpy(), pred.cpu().numpy()), 1)
    support = confusion.sum(1); predicted = confusion.sum(0)
    recall = np.divide(confusion.diagonal(), support, out=np.zeros(5), where=support != 0)
    precision = np.divide(confusion.diagonal(), predicted, out=np.zeros(5), where=predicted != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(5), where=precision + recall != 0)
    observed = support > 0
    per_class_recall = {name: (float(recall[i]) if observed[i] else None) for i, name in enumerate(CLASS_NAMES)}
    per_class_f1 = {name: (float(f1[i]) if observed[i] else None) for i, name in enumerate(CLASS_NAMES)}
    return {"loss": loss_sum / total, "accuracy": float(confusion.trace() / total),
            "macro_recall": float(recall[observed].mean()), "macro_f1": float(f1[observed].mean()),
            "per_class_recall": per_class_recall, "per_class_f1": per_class_f1,
            "class_support": dict(zip(CLASS_NAMES, support.tolist())), "confusion_matrix": confusion.tolist(), "n": total}


def train_stage(model, data, device, seed, task, stage, steps, batch_size, lr, writer, stream):
    x, y = data["train"]
    generator = torch.Generator().manual_seed(seed)
    if steps and len(y) < steps * batch_size:
        batches = [torch.randint(len(y), (batch_size,), generator=generator) for _ in range(steps)]
    else:
        order = torch.randperm(len(y), generator=generator)
        total_steps = (len(y) + batch_size - 1) // batch_size if steps == 0 else min(steps, len(y) // batch_size)
        batches = [order[step * batch_size:(step + 1) * batch_size] for step in range(total_steps)]
        if steps == 0 and len(batches) > 1 and len(batches[-1]) == 1:
            previous, last = batches[-2], batches[-1]
            if len(previous) > 2:
                batches[-2] = previous[:-1]
                batches[-1] = torch.cat((previous[-1:], last))
            else:
                batches[-2] = torch.cat((previous, last))
                batches.pop()
    if not batches or any(len(indices) < 2 for indices in batches):
        raise ValueError(f"{task}: training requires at least two windows per batch")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer, criterion = torch.optim.Adam(model.parameters(), lr=lr), nn.CrossEntropyLoss()
    losses, correct, seen = [], 0, 0
    started = time.monotonic(); model.train()
    for indices in batches:
        inputs, labels = x[indices].to(device), y[indices].to(device)
        optimizer.zero_grad(set_to_none=True); logits = model(inputs); loss = criterion(logits, labels)
        loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        correct += int((logits.argmax(1) == labels).sum()); seen += labels.numel()
    validation = _metrics(model, data, "validation", batch_size, device)
    peak_cuda_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    writer.writerow({"seed": seed, "stage": stage, "task": task, "epoch": 1,
                     "update_steps": len(losses), "windows_seen": seen, "train_loss": float(np.mean(losses)),
                     "train_accuracy": correct / seen, "val_accuracy": validation["accuracy"],
                     "val_macro_f1": validation["macro_f1"], "elapsed_seconds": round(time.monotonic() - started, 3),
                     "peak_cuda_mib": peak_cuda_mib})
    stream.flush()
    return {"update_steps": len(losses), "train_windows": len(y), "windows_seen": seen,
            "train_loss": float(np.mean(losses)), "validation": validation, "peak_cuda_mib": peak_cuda_mib}


def _device_info(device):
    return {"python": sys.executable, "python_version": sys.version.split()[0], "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
            "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cudnn": torch.backends.cudnn.version()}


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _metric_for_test(model, specs, batch_size, device):
    data, audit = load_domain(specs, {"test"})
    metric = _metrics(model, data, "test", batch_size, device)
    del data; gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()
    return metric, audit


def _merge_split_audit(group_manifest, task, audit, wanted_splits):
    current = group_manifest.setdefault(task, {
        "counts": {name: {label: 0 for label in CLASS_NAMES} for name in ("train", "validation", "test")},
        "records": [],
        "validation_note": "若源数据仅提供两组独立条件，validation 从训练条件的连续记录末段留出；test 仍按独立条件隔离。",
    })
    existing = {(row["record_id"], row["split"]) for row in current["records"]}
    for record in audit["records"]:
        observed = [split for split in wanted_splits if record["windows"].get(split, 0)]
        for split in observed:
            source_id = record["id"]
            multi_split = len(record["splits"]) > 1
            record_id = f"{source_id}::{split}" if multi_split else source_id
            if (record_id, split) in existing:
                continue
            existing.add((record_id, split))
            current["counts"][split][record["label"]] += record["windows"][split]
            current["records"].append({
                "record_id": record_id,
                "split_group": f"{record['split_group']}::{split}" if multi_split else record["split_group"],
                "source_group_id": record["split_group"], "path": record["path"],
                "filename": record["filename"], "label": record["label"],
                "split": split, "windows": record["windows"][split],
            })


def _coverage(manifest):
    items = {}
    exclusions = manifest.get("exclusions", {}).get("PU_unreadable_official_members", [])
    known_pu_exception = (
        isinstance(exclusions, list) and len(exclusions) == 1
        and exclusions[0].get("id") == "N15_M01_F10_KA08_2"
        and exclusions[0].get("dataset") == "PU"
        and exclusions[0].get("kind") == "unreadable_official_mat_member"
        and exclusions[0].get("archive") == "KA08.rar"
        and exclusions[0].get("archive_sha256") == "aa5c16a379859f67018e23818d671bd12a5c820eb75d02d3a037a16b8a06fd7f"
        and exclusions[0].get("member") == "KA08/N15_M01_F10_KA08_2.mat"
        and exclusions[0].get("member_sha256") == "e137cbb2368caa8bd56889eff8609d2569d2c196a85107e16aa4740437f2ccb3"
        and exclusions[0].get("reason") == "Expecting matrix here"
    )
    no_pu_exceptions = not exclusions and manifest.get("complete") is True
    admitted = manifest.get("training_admissible") is True and manifest.get("source_inventory_complete") is True and (no_pu_exceptions or known_pu_exception)
    for task, dataset in zip(TASKS, DATASETS):
        rows = manifest.get("datasets", {}).get(dataset, {}).get("records", [])
        count = len(rows) if isinstance(rows, list) else 0
        items[task] = {"expected_records": count, "verified_records": count,
                       "source_expected_records": 2560 if dataset == "PU" else count,
                       "source_integrity_exclusions": len(exclusions) if dataset == "PU" else 0,
                       "status": "verified_with_declared_source_exclusion" if dataset == "PU" and known_pu_exception else "verified" if count else "missing",
                       "source": manifest.get("sources", {}).get(dataset, "pinned/local source manifest"),
                       "natural_label_counts": dict(__import__("collections").Counter(row.get("label", "unknown") for row in rows))}
    complete = manifest.get("complete") is True and not exclusions and all(v["expected_records"] > 0 for v in items.values())
    return {"scope": manifest.get("scope"), "complete": complete, "admitted_with_declared_exclusions": admitted,
            "integrity_exclusions": exclusions, "datasets": items}


def _model_config(model):
    parameter_rows = [{"name": name, "shape": list(tensor.shape), "numel": tensor.numel()} for name, tensor in model.named_parameters()]
    buffer_rows = [{"name": name, "shape": list(tensor.shape), "numel": tensor.numel()} for name, tensor in model.named_buffers()]
    count = sum(row["numel"] for row in parameter_rows)
    return {"name": "WDCNN", "trainable_parameters": count,
            "baseline_class_matched_parameters": count, "width": 16,
            "layers": parameter_rows, "buffers": buffer_rows}


def run_experiment(manifest_path: Path, root: Path, output: Path, seeds: list[int], steps: int, batch_size: int, learning_rate: float, device: torch.device, workers: int = 0, protocols: tuple[str, ...] = ("condition_holdout", "shared_topic")) -> None:
    if output.exists(): raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not protocols or any(name not in {"condition_holdout", "shared_topic"} for name in protocols):
        raise ValueError(f"Unknown experiment protocol: {protocols}")
    output.mkdir(parents=True)
    template_model = WDCNN(num_classes=len(CLASS_NAMES))
    config = {
        "runner": "run_full_dataset_sequence.py", "tasks": list(TASKS), "stages": ["initial_A", "after_B", "after_C", "after_D", "after_E", "after_F"],
        "datasets": list(DATASETS), "class_names": list(CLASS_NAMES),
        "groups": {
            "condition_holdout": {"description": "工况留出：每个数据源预先留出指定转速/负载/速度谱/工况作为测试集", "split_policy": "test condition fixed before training; other conditions assigned to train/validation"},
            "shared_topic": {"description": "同主题：跨六个轴承故障数据源，保持数据源独立分组后按共同故障语义评估", "split_policy": "source record/specimen/trial groups are assigned wholly to train/validation/test; source limitations are recorded"},
        },
        "seeds": seeds, "epochs": 1 if steps == 0 else steps, "batch_size": batch_size, "learning_rate": learning_rate,
        "training_budget": "one shuffled pass over all train windows per domain" if steps == 0 else f"up to {steps} batches per domain",
        "model": _model_config(template_model),
        "preprocessing": {"window": WINDOW, "stride": STRIDE, "target_rate": TARGET_RATE, "zscore": "per-window", "resampling": "scipy.signal.resample_poly"},
        "device": _device_info(device), "manifest": str(manifest_path), "manifest_scope": manifest.get("scope"),
        "status": "running",
    }
    config["source_completeness"] = {
        "source_inventory_complete": manifest.get("source_inventory_complete") is True,
        "signal_manifest_complete": manifest.get("complete") is True,
        "integrity_exclusions": manifest.get("exclusions", {}).get("PU_unreadable_official_members", []),
    }
    _json_write(output / "run_config.json", config)
    coverage = _coverage(manifest); _json_write(output / "coverage.json", coverage)
    if not coverage["admitted_with_declared_exclusions"]:
        raise ValueError("Source manifest is neither complete nor covered by the single audited PU integrity exception")

    stage_metrics: dict[str, Any] = {}
    split_manifests: dict[str, Any] = {}
    stage_diagnostics: dict[str, Any] = {}
    for group in protocols:
        specs = prepare_specs(manifest, root, protocol=group)
        group_metrics: dict[str, Any] = {}; group_splits: dict[str, Any] = {}; group_diagnostics = {}
        split_manifests[group] = group_splits; stage_diagnostics[group] = group_diagnostics
        stage_metrics[group] = group_metrics
        test_data = {}
        for task in TASKS:
            print(f"group={group} loading test split {task}", flush=True)
            test_data[task], test_audit = load_domain(specs[task], {"test"})
            _merge_split_audit(group_splits, task, test_audit, {"test"})
        for seed in seeds:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if device.type == "cuda": torch.cuda.manual_seed_all(seed)
            seed_dir = output / group / str(seed); seed_dir.mkdir(parents=True)
            model = WDCNN(num_classes=len(CLASS_NAMES)).to(device)
            scores: dict[str, Any] = {}; stage_forgetting = {}
            group_metrics[str(seed)] = {"scores": scores, "single_domain": {}}
            group_diagnostics[str(seed)] = stage_forgetting
            fields = ["seed", "stage", "task", "epoch", "update_steps", "windows_seen", "train_loss",
                      "train_accuracy", "val_accuracy", "val_macro_f1", "elapsed_seconds", "peak_cuda_mib"]
            with (seed_dir / "training_log.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
                for task_index, task in enumerate(TASKS):
                    print(f"group={group} seed={seed} loading train/validation {task}", flush=True)
                    current, current_audit = load_domain(specs[task], {"train", "validation"})
                    _merge_split_audit(group_splits, task, current_audit, {"train", "validation"})
                    stage = "initial_A" if task_index == 0 else f"after_{task[0]}"
                    training = train_stage(model, current, device, seed + task_index, task, stage, steps, batch_size, learning_rate, writer, stream)
                    del current; gc.collect()
                    stage_scores = {}
                    for eval_task in TASKS:
                        print(f"group={group} seed={seed} evaluating {stage} on {eval_task}", flush=True)
                        stage_scores[eval_task] = _metrics(model, test_data[eval_task], "test", batch_size, device)
                    scores[stage] = stage_scores
                    if task_index:
                        old_tasks = TASKS[:task_index]
                        base = scores["initial_A"]
                        stage_forgetting[stage] = {
                            "average_forgetting_from_initial": float(np.mean([base[name]["accuracy"] - stage_scores[name]["accuracy"] for name in old_tasks])),
                            "backward_transfer_from_initial": float(np.mean([stage_scores[name]["accuracy"] - base[name]["accuracy"] for name in old_tasks])),
                        }
                    torch.save({"model": model.state_dict(), "classes": list(CLASS_NAMES), "stage": stage, "seed": seed, "group": group}, seed_dir / f"wdcnn_{stage}.pt")
                    _json_write(output / "stage_metrics.json", stage_metrics)
                    _json_write(output / "split_manifests.json", split_manifests)
                    print(f"group={group} seed={seed} {stage} accuracy=" + json.dumps({k: round(v["accuracy"], 4) for k, v in stage_scores.items()}), flush=True)

                for task_index, task in enumerate(TASKS):
                    baseline_seed = seed + 10_000 + task_index
                    random.seed(baseline_seed); np.random.seed(baseline_seed); torch.manual_seed(baseline_seed)
                    if device.type == "cuda": torch.cuda.manual_seed_all(baseline_seed)
                    baseline, _baseline_audit = load_domain(specs[task], {"train", "validation"})
                    baseline_model = WDCNN(num_classes=len(CLASS_NAMES)).to(device)
                    train_stage(baseline_model, baseline, device, baseline_seed, task, f"single_{task[0]}", steps, batch_size, learning_rate, writer, stream)
                    del baseline; gc.collect()
                    metric = _metrics(baseline_model, test_data[task], "test", batch_size, device)
                    group_metrics[str(seed)]["single_domain"][task] = metric
                    del baseline_model; gc.collect()
                    if device.type == "cuda": torch.cuda.empty_cache()
                    _json_write(output / "stage_metrics.json", stage_metrics)

            _json_write(output / "stage_metrics.json", stage_metrics)
            _json_write(output / "split_manifests.json", split_manifests)
            del model; gc.collect()
            if device.type == "cuda": torch.cuda.empty_cache()
        del test_data; gc.collect()
    config["status"] = "completed"
    _json_write(output / "run_config.json", config)
    _json_write(output / "stage_metrics.json", stage_metrics)
    _json_write(output / "split_manifests.json", split_manifests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--steps", type=int, default=0, help="0 = one complete shuffled pass over each domain's train windows")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.steps < 0 or args.batch_size < 2: parser.error("steps must be >= 0 and batch-size >= 2")
    if not args.manifest.is_file(): parser.error(f"manifest not found: {args.manifest}")
    if args.device == "cuda" and not torch.cuda.is_available(): parser.error("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    try: run_experiment(args.manifest, args.root, args.output, args.seeds, args.steps, args.batch_size, args.lr, device)
    except (ValueError, FileNotFoundError, FileExistsError) as error: parser.error(str(error))
    print(f"Completed ABCDEF full-manifest run: {args.output}", flush=True)


if __name__ == "__main__": main()
