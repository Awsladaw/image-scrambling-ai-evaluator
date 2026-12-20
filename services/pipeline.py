"""数据导入、置乱、训练编排；每次执行创建独立版本，完成后发布。"""
import json
import time
from pathlib import Path
import config
from src.data import prepare
from src.scrambling import batch_scramble
from src import train
from services import storage
from src.task_control import JobCancelled, check_cancelled, begin_commit, track_output

from src.scrambling import registry
ALGORITHMS = {key:key for key in registry.SCHEMAS}


def _dataset():
    dataset = storage.active_dataset()
    if not dataset:
        raise ValueError("请先导入完整的数据集")
    return dataset


def _scrambled_variants(dataset=None):
    dataset = dataset or storage.active_dataset()
    if not dataset or not dataset.get("scrambled_dir"):
        return []
    metadata = Path(dataset['scrambled_dir'])/'metadata.json'
    if metadata.is_file():
        saved = json.loads(metadata.read_text(encoding='utf-8'))
        if saved.get('variants'):
            return [(str(v['parameters']['iterations']).zfill(2) if saved['algorithm']=='arnold' else v['key'],Path(v['directory'])) for v in saved['variants']]
    return [(d.name.replace("arnold_", ""), d)
            for d in sorted(Path(dataset["scrambled_dir"]).glob("arnold_*")) if d.is_dir()]


def get_scrambled_labels():
    return [label for label, _ in _scrambled_variants()]


def get_evaluated_labels():
    return [r["label"] for r in get_metrics()["rows"]]


def import_dataset(zip_path, max_per_class=None, job=None, source_name=None, validation_ratio=0.0):
    check_cancelled(job)
    storage.catalog()
    dataset_id = storage.new_id("dataset")
    root = config.DATA_ROOT / "datasets" / dataset_id
    track_output(job, root)
    from services.artifacts import is_dataset_package, import_dataset_package
    if Path(zip_path).is_file() and is_dataset_package(zip_path):
        dataset=import_dataset_package(zip_path,root,dataset_id,job)
        begin_commit(job)
        storage.write_json(root/'dataset.json',dataset)
        storage.publish_dataset(dataset)
        return {'dataset_id':dataset_id,'raw':dataset['raw_dir'],'counts':dataset['counts']}
    raw = prepare.import_dataset(
        zip_path, data_root=root, max_per_class=max_per_class,
        progress_callback=job.set_progress if job else None, validation_ratio=validation_ratio,
        cancel_callback=lambda: check_cancelled(job))
    if not storage.is_ready(raw):
        raise ValueError("导入后训练集或测试集为空；请增加样本量并检查图片是否损坏")
    dataset = {"id": dataset_id, "name": source_name or Path(zip_path).name,
               "created_at": time.time(), "status": "ready", "raw_dir": str(raw),
               "counts": storage.counts(raw), "scrambled_dir": None,
               "scramble_id": None, "active_experiment": None,
               "max_per_class": max_per_class, "image_size": config.IMAGE_SIZE,
               "seed": config.SEED, "split_ratio": config.SPLIT_RATIO, "kind":"original",
               "validation_ratio": validation_ratio}
    import hashlib
    rows=[]
    for path in sorted(Path(raw).rglob('*')):
        check_cancelled(job)
        if path.is_file() and path.suffix.lower() in ('.jpg','.jpeg','.png','.bmp'):
            rel=path.relative_to(raw)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append({'path':str(path),'source':str(path),'split':rel.parts[0],'class':rel.parts[1],
                         'sha256':digest,'origin_sha256':digest})
    dataset['split_manifest']=str(root/'split_manifest.json')
    storage.write_json(root/'split_manifest.json',rows)
    begin_commit(job)
    storage.write_json(root / "dataset.json", dataset)
    storage.publish_dataset(dataset)
    return {"raw": str(raw), "dataset_id": dataset_id, "counts": dataset["counts"]}


def run_scramble(algorithm="arnold", iterations=None, job=None, source_dataset_id=None, parameters=None, parameter_sets=None):
    check_cancelled(job)
    dataset = next((d for d in storage.catalog()['datasets'] if d['id']==source_dataset_id),None) if source_dataset_id else _dataset()
    if not dataset or dataset.get('kind')=='scrambled':
        raise ValueError('请选择原图数据版本，不能对已置乱版本重复生成')
    scramble_id = storage.new_id("scramble")
    out_root = config.DATA_ROOT / "datasets" / dataset["id"] / "scrambles" / scramble_id
    track_output(job, out_root)
    meta = batch_scramble.scramble_dataset(
        raw_dir=dataset["raw_dir"], out_root=out_root,
        iterations=iterations or config.ARNOLD_ITERATIONS, algorithm=algorithm,
        parameters=parameters, parameter_sets=parameter_sets, image_size=dataset.get('image_size',config.IMAGE_SIZE),
        progress_callback=job.set_progress if job else None,
        cancel_callback=lambda: check_cancelled(job))
    import hashlib
    children=[]
    source_manifest = {}
    if dataset.get('split_manifest') and Path(dataset['split_manifest']).is_file():
        source_manifest = {str(Path(row['path'])):row for row in json.loads(Path(dataset['split_manifest']).read_text(encoding='utf-8'))}
    for variant in meta['variants']:
        variant_root = Path(variant['directory'])
        if storage.counts(variant_root) != dataset["counts"]:
            raise RuntimeError("置乱图像数量与原始数据不一致，旧版本仍保留")
        child_id = storage.new_id('dataset')
        child_root = config.DATA_ROOT/'datasets'/child_id
        track_output(job,child_root)
        rows=[]
        for path in sorted(Path(dataset['raw_dir']).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'):
                continue
            check_cancelled(job)
            rel=path.relative_to(dataset['raw_dir'])
            target=(variant_root/rel).with_suffix('.png')
            original=source_manifest.get(str(path),{})
            source_digest=hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append({'path':str(target),'split':rel.parts[0],'class':rel.parts[1],
                         'source':str(path),'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                         'origin_sha256':original.get('origin_sha256',source_digest)})
        child={'id':child_id,'name':f'{dataset["name"]} / {variant["label"]}', 'created_at':time.time(),'status':'ready',
               'kind':'scrambled','source_dataset':dataset['id'],'raw_dir':str(variant_root),'counts':dataset['counts'],
               'image_size':meta['image_size'],'split_manifest':str(child_root/'split_manifest.json'),
               'transform':variant,'algorithm':algorithm,'scrambled_dir':None,'scramble_id':scramble_id,'active_experiment':None}
        storage.write_json(child_root/'split_manifest.json',rows)
        storage.write_json(child_root/'dataset.json',child)
        children.append(child)
    begin_commit(job)
    storage.publish_generated(dataset['id'],children,scrambled_dir=str(out_root),scramble_id=scramble_id,active_experiment=None)
    return {**meta, "scramble_id": scramble_id,'datasets':children}


def run_evaluate(arch=None, epochs=None, batch_size=None, lr=None,
                 optimizer=None, job=None, include_baseline=True, image_size=None, device=None):
    from src.runtime import configure_device, device_metadata
    selected_device = configure_device(device)
    dataset = _dataset()
    arch, epochs = arch or config.ARCH, epochs if epochs is not None else config.EPOCHS
    batch_size, lr = batch_size or config.BATCH_SIZE, lr or config.LEARNING_RATE
    optimizer = optimizer or config.OPTIMIZER
    image_size = image_size or config.IMAGE_SIZE
    units = [("original", Path(dataset["raw_dir"]))] if include_baseline else []
    units += _scrambled_variants(dataset)
    if not units:
        raise ValueError("没有可评估数据，请先执行置乱")
    experiment_id = storage.new_id("experiment")
    root = storage.experiment_root() / experiment_id
    track_output(job, root)
    record = {"id": experiment_id, "dataset_id": dataset["id"],
              "dataset_name": dataset["name"], "counts": dataset["counts"],
              "scramble_id": dataset.get("scramble_id"), "created_at": time.time(),
              "status": "running", "algorithm": "arnold", "results_dir": str(root / "arnold"),
              "parameters": {"arch": arch, "epochs": epochs, "batch_size": batch_size,
                             "lr": lr, "optimizer": optimizer, **device_metadata(selected_device),
                             "image_size": image_size, "seed": config.SEED,
                             "selection_split": "val" if "val" in dataset["counts"] else "test"},
              "variants": [label for label, _ in units]}
    storage.save_experiment(record)
    summary = []
    try:
        for index, (label, data_dir) in enumerate(units):
            check_cancelled(job)
            def cb(percent, message, index=index, label=label):
                if job:
                    job.set_progress((index + percent / 100) / len(units) * 100,
                                     f"[{label}] {message}")
            metrics = train.run(data_dir=data_dir, out_dir=root / "arnold" / label,
                                arch=arch, epochs=epochs, batch_size=batch_size,
                                lr=lr, optimizer=optimizer, image_size=image_size, device=str(selected_device), progress_callback=cb,
                                cancel_callback=lambda: check_cancelled(job))
            summary.append({"label": label, "test_acc": metrics["best_test_acc"]})
        _save_summary(summary, root / "arnold_summary.csv")
        begin_commit(job)
        record.update(status="done", finished_at=time.time())
        storage.save_experiment(record)
        storage.update_dataset(dataset["id"], active_experiment=experiment_id)
    except Exception as exc:
        record.update(status="cancelled" if isinstance(exc, JobCancelled) else "error",
                      error=str(exc), finished_at=time.time())
        storage.save_experiment(record)
        raise
    return {"experiment_id": experiment_id, "summary": summary, "ranking": _ranking(summary)}


def _save_summary(summary, path):
    Path(path).write_text("label,recognition_rate\n" + "".join(
        f"{r['label']},{r['test_acc']:.4f}\n" for r in summary), encoding="utf-8")


def _ranking(summary):
    return sorted((r for r in summary if r["label"] != "original"),
                  key=lambda r: abs(r["test_acc"] - 0.5))


def get_metrics(experiment_id=None):
    dataset = storage.active_dataset()
    experiment_id = experiment_id or (dataset or {}).get("active_experiment")
    experiment = storage.experiment(experiment_id) if experiment_id else None
    if experiment_id and not experiment:
        raise ValueError("实验不存在")
    rows = []
    if experiment:
        for mf in sorted(Path(experiment["results_dir"]).glob("*/metrics.json")):
            m = json.loads(mf.read_text(encoding="utf-8"))
            label = mf.parent.name
            report = m.get('test_report', {})
            per_class = list(report.get('per_class', {}).values())
            def macro(key):
                return report.get('macro_' + key, sum(v[key] for v in per_class) / len(per_class) if per_class else None)
            rows.append({"label": label, "iterations": int(label) if label.isdigit() else None,
                         'display_label':experiment.get('dataset_name') if label=='dataset' else '原图' if label=='original' else label,
                         "test_acc": m.get("best_test_acc"), "arch": m.get("arch"),
                         'precision': macro('precision'), 'recall': macro('recall'), 'f1': macro('f1'),
                         'total': report.get('total'), 'confusion_matrix': report.get('confusion_matrix'),
                         'classes': report.get('confusion_matrix_order'),
                         'prediction_classes': report.get('confusion_matrix_prediction_order'),
                         'invalid_predictions': report.get('invalid_predictions'),
                         'rejected_requests': report.get('rejected_requests')})
    rows.sort(key=lambda r: -1 if r["iterations"] is None else r["iterations"])
    return {"rows": rows, "ranking": _ranking(rows), "baseline": 0.5,
            "algorithm": (experiment or {}).get('algorithm','arnold'), "experiment": experiment}
