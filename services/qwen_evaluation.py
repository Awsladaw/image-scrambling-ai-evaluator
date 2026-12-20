"""用百炼逐张识别数据集测试图，并保存可继续的评估结果。"""

import csv
import hashlib
import json
from pathlib import Path
import random
import time

import torch

import config
from services import qwen_vision, storage
from src.metrics import classification_report
from src.task_control import JobCancelled


MODE = "qwen_dataset_evaluation"
LABELS = ["cat", "dog"]
SEED = 42
TWO_LEVEL_ID = "two-level-both-8"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def datasets():
    catalog = [item for item in storage.catalog()["datasets"] if item["status"] == "ready"]
    root = config.DATA_ROOT / "two_level_comparison" / "batch-20261124-164111-2a40884f" / "both_8"
    info_path = root / "dataset_info.json"
    if info_path.is_file() and (root / "raw" / "test").is_dir():
        catalog.append({
            "id": TWO_LEVEL_ID, "name": "两级置乱（8×8 像素块）", "kind": "scrambled",
            "counts": read_json(info_path)["counts"], "raw_dir": str(root / "raw"),
            "split_manifest": str(root / "split_manifest.json"), "algorithm": "two_level",
        })
    return [item for item in catalog if all(item["counts"].get("test", {}).get(label, 0) for label in LABELS)]


def select(dataset_id, per_class, resume_id):
    dataset = next((item for item in datasets() if item["id"] == dataset_id), None)
    if dataset is None:
        raise ValueError("请选择带猫狗测试集的原图或置乱数据版本")
    record = None
    if resume_id:
        record = storage.experiment(resume_id)
        if (not record or record["parameters"].get("training_mode") != MODE
                or record["status"] not in ("cancelled", "error")
                or record["dataset_id"] != dataset_id or record["parameters"]["per_class"] != per_class):
            raise ValueError("找不到可继续的评估，请核对所选数据集和样本范围")
    return dataset, record


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _sample(job, dataset, per_class):
    test_dir = Path(dataset["raw_dir"]) / "test"
    rng = random.Random(SEED)
    groups = {}
    for label in LABELS:
        files = sorted(path for path in (test_dir / label).iterdir()
                       if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if len(files) != dataset["counts"]["test"][label]:
            raise ValueError("测试图数量与保存的数据集记录不一致，请重新导入对应版本")
        groups[label] = files
    limit = min(per_class, *(len(paths) for paths in groups.values())) if per_class is not None else None
    rows = []
    known = {}
    manifest = dataset.get("split_manifest")
    if manifest and Path(manifest).is_file():
        known = {Path(row["path"]).resolve(): row["sha256"] for row in read_json(Path(manifest))
                 if row.get("split") == "test" and row.get("sha256")}
    for label, paths in groups.items():
        for path in rng.sample(paths, limit) if limit is not None else paths:
            job.check_cancelled()
            digest = _digest(path.read_bytes())
            if path.resolve() in known and known[path.resolve()] != digest:
                raise ValueError("测试图片与数据集清单不一致")
            rows.append({"file": f"{label}/{path.name}", "true_class": label, "sha256": digest})
    rng.shuffle(rows)
    return rows


def _score(rows, predictions):
    invalid = "invalid" in predictions
    classes = [*LABELS, "无效回复"] if invalid else LABELS
    labels = torch.tensor([LABELS.index(row["true_class"]) for row in rows])
    indexes = torch.tensor([2 if prediction == "invalid" else LABELS.index(prediction)
                            for prediction in predictions])
    report = classification_report(torch.nn.functional.one_hot(indexes, len(classes)), labels, classes)
    report["confusion_matrix"] = report["confusion_matrix"][:2]
    report["confusion_matrix_order"] = LABELS
    report["confusion_matrix_prediction_order"] = classes
    report["per_class"] = {label: report["per_class"][label] for label in LABELS}
    for metric in ("precision", "recall", "f1"):
        report["macro_" + metric] = sum(report["per_class"][label][metric] for label in LABELS) / 2
    report["invalid_predictions"] = predictions.count("invalid")
    return report


def finish(record, rows, progress):
    """发布已保存预测的指标与逐图表。"""
    root = storage.experiment_root() / record["id"]
    predictions = progress["predictions"]
    if len(predictions) != len(rows):
        raise ValueError("尚有测试图未评估")
    report = _score(rows, predictions)
    rejected = {item["file"]: item["reason"] for item in progress.get("rejected", [])}
    report["rejected_requests"] = len(rejected)
    parameters = record["parameters"]
    parameters["returned_model"] = progress["returned_model"]
    with (root / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "true_class", "predicted_class", "correct", "request_error"])
        for row, prediction in zip(rows, predictions):
            writer.writerow([row["file"], row["true_class"], prediction, int(row["true_class"] == prediction),
                             rejected.get(row["file"], "")])
    storage.write_json(root / "evaluation_summary.json", {"parameters": parameters, "test_report": report})
    storage.write_json(root / "conditions" / "dataset" / "metrics.json",
                       {"arch": parameters["arch"], "best_test_acc": report["accuracy"], "test_report": report})
    record.update(status="done", error=None, finished_at=time.time(), processed=len(rows), total=len(rows))
    storage.save_experiment(record)
    return {"experiment_id": record["id"]}


def run(job, dataset, per_class, prior, key, model):
    dataset_id, name = dataset["id"], dataset["name"]
    experiment_id = prior["id"] if prior else storage.new_id("experiment")
    root = storage.experiment_root() / experiment_id
    model = prior["parameters"]["model_name"] if prior else model
    parameters = {
        "training_mode": MODE, "arch": model, "model_name": model, "device_name": "阿里云百炼",
        "per_class": per_class, "sampling_seed": SEED, "force_choice": True, "evaluation_split": "test",
        "temperature": 0, "weights_updated": False,
    }
    record = prior or {
        "id": experiment_id, "dataset_id": dataset_id, "dataset_name": name, "created_at": time.time(),
        "algorithm": dataset.get("algorithm", "arnold"), "results_dir": str(root / "conditions"),
        "counts": dataset["counts"], "parameters": parameters,
    }
    manifest = root / "test_manifest.json"
    progress_file = root / "qwen_progress.json"
    progress = read_json(progress_file) if progress_file.is_file() else {"predictions": [], "returned_model": None}
    predictions = progress["predictions"]
    rows = []
    record.update(status="running", error=None, finished_at=None, processed=len(predictions))
    storage.save_experiment(record)
    try:
        job.set_progress(1, "正在核对测试图片")
        rows = _sample(job, dataset, per_class)
        if manifest.is_file() and read_json(manifest) != rows:
            raise ValueError("测试样本与上次记录不一致，无法继续此评估")
        if not manifest.is_file():
            storage.write_json(manifest, rows)
        if len(predictions) > len(rows) or any(label not in (*LABELS, "invalid") for label in predictions):
            raise ValueError("已保存的预测记录与测试样本不一致")
        test_dir = Path(dataset["raw_dir"]) / "test"
        for index in range(len(predictions), len(rows)):
            job.set_progress(3 + 92 * index / len(rows), f"千问正在识别第 {index + 1} / {len(rows)} 张")
            row = rows[index]
            body = (test_dir / row["file"]).read_bytes()
            if _digest(body) != row["sha256"]:
                raise ValueError("评估期间测试图片发生变化")
            image = qwen_vision.prepare_image(body)
            job.check_cancelled()
            try:
                label, version = qwen_vision.classify(image, key, model, force_choice=True)
            except qwen_vision.ImageRejected as exc:
                progress.setdefault("rejected", []).append({"file": row["file"], "reason": str(exc)})
                label, version = "invalid", None
            except qwen_vision.InvalidPrediction:
                label, version = "invalid", None
            if version and progress["returned_model"] not in (None, version):
                raise ValueError("百炼返回的模型版本与本轮此前的预测不同")
            progress["returned_model"] = version or progress["returned_model"]
            predictions.append(label)
            storage.write_json(progress_file, progress)
        job.begin_commit()
        return finish(record, rows, progress)
    except Exception as exc:
        record.update(status="cancelled" if isinstance(exc, JobCancelled) else "error",
                      error=str(exc), finished_at=time.time(), processed=len(predictions), total=len(rows))
        storage.save_experiment(record)
        raise
