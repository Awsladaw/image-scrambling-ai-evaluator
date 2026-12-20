"""API 路由：接收前端请求，转发给 services 层，返回 JSON。

本层只做「参数校验 + 提交后台任务 + 查询结果」，不包含任何算法逻辑。
"""

import json
import sys
from pathlib import Path
from typing import Literal
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Request, Query  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

import config  # noqa: E402
from services import pipeline, storage  # noqa: E402
from services.job_manager import BusyError, job_manager  # noqa: E402
from services import strong_original, frozen_scramble, adaptive_scramble  # noqa: E402
from services import saved_evaluation
from src.task_control import JobCancelled  # noqa: E402
from src.runtime import resolve_device, runtime_info
from services import training, artifacts, inference, qwen_vision, qwen_evaluation
from src.scrambling import registry

router = APIRouter(prefix="/api")


class ScrambleRequest(BaseModel):
    algorithm: Literal["arnold","logistic","lorenz","cellular"] = "arnold"
    iterations: list[int] = Field(default_factory=list, max_length=24)
    device: Literal["auto", "cpu", "cuda"] | None = None
    source_dataset_id: str | None = None
    parameters: dict | None = None
    parameter_sets: list[dict] = Field(default_factory=list,max_length=24)


class PreviewRequest(BaseModel):
    source_dataset_id: str
    algorithm: Literal['arnold','logistic','lorenz','cellular']
    parameters: dict = Field(default_factory=dict)
    sample_class: Literal['cat','dog'] = 'cat'
    sample_index: int = Field(default=0,ge=0,le=100000)


class TrainRequest(BaseModel):
    dataset_ids: list[str] = Field(min_length=1,max_length=24)
    arch: Literal['resnet18','resnet50','vit_b_16'] = 'resnet18'
    epochs: int = Field(default=10,ge=1,le=200)
    batch_size: int = Field(default=16,ge=2,le=128)
    lr: float = Field(default=.001,gt=0,le=1)
    optimizer: Literal['adam','adamw','sgd'] = 'adamw'
    image_size: int = Field(default=224,ge=32,le=512)
    device: Literal['auto','cpu','cuda'] | None = None
    pretrained: bool = False
    weight_decay: float = Field(default=.01,ge=0,le=1)
    early_stopping: int = Field(default=3,ge=0,le=30)
    seed: int = Field(default=42,ge=0,le=2147483647)
    include_original: bool = False
    initial_model_id: str | None = None


class DeviceRequest(BaseModel):
    device: Literal["auto", "cpu", "cuda"] | None = None


class LocalBatchRequest(BaseModel):
    source_dataset_id: str
    epochs: int = Field(default=15,ge=1,le=30)
    batch_size: int = Field(default=16,ge=2,le=64)
    seeds: list[int] = Field(default_factory=lambda:[42],min_length=1,max_length=3)
    resume_batch_id: str | None = None


class EvaluateRequest(BaseModel):
    device: Literal["auto", "cpu", "cuda"] | None = None
    arch: Literal["resnet18", "resnet50"] = "resnet18"
    epochs: int = Field(default=3, ge=1)
    batch_size: int = Field(default=16, ge=1)
    lr: float = Field(default=1e-3, gt=0)
    optimizer: Literal["adam", "sgd"] = "adam"
    image_size: int = Field(default=config.IMAGE_SIZE, ge=32, le=512)


class DatasetSelection(BaseModel):
    dataset_id: str


class SavedEvaluationRequest(BaseModel):
    device: Literal["auto", "cpu", "cuda"] | None = None
    model_id: str
    dataset_id: str
    conditions: Literal['original', 'scrambled', 'both', 'dataset'] = 'both'
    iterations: list[int] = Field(default_factory=list, max_length=23)
    input_source: Literal['lossless', 'saved'] = 'lossless'
    batch_size: int = Field(default=32, ge=1, le=128)
    input_mode: Literal['prepared','original'] = 'prepared'


class QwenEvaluationRequest(BaseModel):
    dataset_id: str
    per_class: int | None = Field(default=10, ge=1)
    resume_experiment_id: str | None = None


class AdaptiveTrainRequest(BaseModel):
    device: Literal["auto", "cpu", "cuda"] | None = None
    iterations: int = Field(default=2, ge=1, le=23)
    epochs: int = Field(default=10, ge=1, le=30)
    batch_size: int = Field(default=32, ge=2, le=128)
    backbone_lr: float = Field(default=3e-4, gt=0, le=.01)
    head_lr: float = Field(default=1e-3, gt=0, le=.1)
    augmentation: bool = False


def reserve(kind, params):
    if kind == "evaluate" and params.get("training_mode") not in ("qwen_vision", qwen_evaluation.MODE):
        try:
            resolve_device(params.get("device"))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return job_manager.reserve(kind, params)
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def submit(kind, params, target):
    return job_manager.start(reserve(kind, params), target)


@router.get("/status")
def status():
    """整体状态：已导入 / 已置乱 / 已评估 的进度。"""
    active = job_manager.active()
    dataset = storage.active_dataset()
    importing = active and active["kind"] == "import"
    changing = active and active["kind"] in ("import", "scramble")
    jobs = job_manager.list()
    return {
        "imported": bool(dataset) and not importing,
        "scrambled": [] if changing else pipeline.get_scrambled_labels(),
        "evaluated": [] if changing else pipeline.get_evaluated_labels(),
        "dataset": dataset,
        "busy": bool(active), "active_job": active,
        "latest_job": jobs[-1] if jobs else None,
        "runtime": runtime_info(),
        "qwen_vision": qwen_vision.settings(),
        "algorithms": list(pipeline.ALGORITHMS.keys()),
        "config": {
            "iterations": config.ARNOLD_ITERATIONS,
            "image_size": config.IMAGE_SIZE,
            "archs": ["resnet18", "resnet50"],
        },
    }


@router.get("/config")
def get_config():
    return {
        "iterations": config.ARNOLD_ITERATIONS,
        "image_size": config.IMAGE_SIZE,
        "archs": ["resnet18", "resnet50"],
        "algorithm_schemas": registry.catalog(),
        "train_archs": ['resnet18','resnet50','vit_b_16'],
        "runtime": runtime_info(),
        "qwen_vision": qwen_vision.settings(),
        "defaults": {
            "epochs": config.EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "lr": config.LEARNING_RATE,
            "optimizer": config.OPTIMIZER,
        },
    }


@router.post("/dataset/import")
async def dataset_import(file: UploadFile = File(...),
                         max_per_class: int = Form(None, ge=3),
                         validation_ratio: float = Form(0.0, ge=0, lt=0.8)):
    """上传 zip（含 Cat/Dog 子目录），后台导入并规范化。"""
    filename = Path(file.filename or "dataset.zip").name
    if not filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="请选择 ZIP 数据集")
    job = reserve("import", {"filename": filename, "max_per_class": max_per_class,
                             "validation_ratio": validation_ratio})
    zip_path = None
    try:
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        zip_path = config.UPLOAD_DIR / (uuid.uuid4().hex[:12] + "_" + filename)
        job.track_output(zip_path)
        job.set_progress(0, "正在接收数据集…")
        with open(zip_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                job.check_cancelled()
                f.write(chunk)
        job_manager.start(job, lambda j: pipeline.import_dataset(
            zip_path, max_per_class=max_per_class, job=j, source_name=filename,
            validation_ratio=validation_ratio))
    except JobCancelled as exc:
        job_manager.finish(job, error=exc)
    except BaseException as exc:
        job_manager.finish(job, error=f"上传失败：{exc}")
        raise
    finally:
        await file.close()
    return {"job_id": job.id}


@router.post("/dataset/upload")
async def dataset_upload(request: Request, filename: str = Query(...),
                         max_per_class: int | None = Query(None, ge=3),
                         validation_ratio: float = Query(0.0, ge=0, lt=0.8)):
    """直接接收 ZIP 流：上传开始即登记任务，允许上传期间停止。"""
    filename = Path(filename).name
    if not filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="请选择 ZIP 数据集")
    job = reserve("import", {"filename": filename, "max_per_class": max_per_class,
                             "validation_ratio": validation_ratio})
    zip_path = config.UPLOAD_DIR / (uuid.uuid4().hex[:12] + "_" + filename)
    try:
        job.track_output(zip_path)
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        job.set_progress(0, "正在接收数据集…")
        received = 0
        with zip_path.open("wb") as output:
            async for chunk in request.stream():
                job.check_cancelled()
                output.write(chunk)
                received += len(chunk)
                job.set_progress(0, f"正在接收数据集：{received / 1024 / 1024:.1f} MB")
        job_manager.start(job, lambda j: pipeline.import_dataset(
            zip_path, max_per_class=max_per_class, job=j, source_name=filename,
            validation_ratio=validation_ratio))
    except BaseException as exc:
        job_manager.finish(job, error=exc if isinstance(exc, JobCancelled) else f"上传中断：{exc}")
        if job.status != "cancelled":
            zip_path.unlink(missing_ok=True)
        if not isinstance(exc, JobCancelled) and job.status != "cancelled":
            raise
    return {"job_id": job.id}


@router.post("/scramble")
def scramble(req: ScrambleRequest):
    """按算法 + 参数梯度执行批量置乱。"""
    iterations = req.iterations or config.ARNOLD_ITERATIONS
    if any(k < 1 or k > 1000 for k in iterations):
        raise HTTPException(status_code=422, detail="迭代次数应在 1 到 1000 之间")
    try:
        for p in req.parameter_sets or ([req.parameters] if req.parameters is not None else [{}]):
            registry.validate(req.algorithm,p)
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc
    job = submit(
        "scramble", req.model_dump(),
        lambda j: pipeline.run_scramble(algorithm=req.algorithm,
                                        iterations=iterations, job=j,source_dataset_id=req.source_dataset_id,
                                        parameters=req.parameters,parameter_sets=req.parameter_sets))
    return {"job_id": job.id}


@router.post('/scramble/preview')
def preview_scramble(req: PreviewRequest):
    try:
        return inference.preview(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc


@router.post('/train')
def train_prepared(req: TrainRequest):
    try:
        training.selections(req.dataset_ids,req.image_size,req.include_original)
        training.resolve_initial(req.initial_model_id,req.arch,req.image_size,req.pretrained)
        if req.arch=='vit_b_16' and (req.image_size%16 or req.pretrained and req.image_size!=224):
            raise ValueError('ViT 尺寸须为 16 的倍数，预训练版本固定为 224')
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc
    params={**req.model_dump(),'training_mode':'prepared_dataset_training'}
    job=submit('evaluate',params,lambda j:training.run(j,**req.model_dump()))
    return {'job_id':job.id}


@router.post('/batches/local')
def start_local_batch(req: LocalBatchRequest):
    from services import batch_training
    try:
        resolve_device('cuda')
        source=next((d for d in storage.catalog()['datasets'] if d['id']==req.source_dataset_id),None)
        if not source or source.get('kind','original')!='original':
            raise ValueError('请选择原始猫狗数据版本')
        if len(set(req.seeds))!=len(req.seeds) or any(s<0 or s>2147483647 for s in req.seeds):
            raise ValueError('随机种子应为互不重复的非负整数')
        if req.resume_batch_id and (Path(req.resume_batch_id).name!=req.resume_batch_id or not req.resume_batch_id.startswith('batch-')):
            raise ValueError('无效批次编号')
    except ValueError as exc:
        raise HTTPException(status_code=422,detail=str(exc)) from exc
    params={**req.model_dump(),'training_mode':'local_batch','device':'cuda','arch':'resnet18'}
    job=submit('evaluate',params,lambda j:batch_training.run(j,**req.model_dump()))
    return {'job_id':job.id}


@router.get('/batches/{batch_id}')
def get_local_batch(batch_id: str):
    if Path(batch_id).name!=batch_id or not batch_id.startswith('batch-'):
        raise HTTPException(status_code=404,detail='批次不存在')
    path=config.RESULTS_DIR/'batches'/batch_id/'state.json'
    if not path.is_file():
        raise HTTPException(status_code=404,detail='批次不存在')
    import json
    return json.loads(path.read_text(encoding='utf-8'))


@router.get('/datasets/{dataset_id}/download')
def download_dataset(dataset_id: str):
    try:
        path=artifacts.dataset_export(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=404,detail=str(exc)) from exc
    return FileResponse(path,filename=f'{dataset_id}.zip',media_type='application/zip',background=BackgroundTask(path.unlink,missing_ok=True))


@router.get('/models/{model_id}/download')
def download_model(model_id: str):
    try:
        path=artifacts.model_export(model_id)
    except ValueError as exc:
        raise HTTPException(status_code=404,detail=str(exc)) from exc
    return FileResponse(path,filename='classifier-model.zip',media_type='application/zip',background=BackgroundTask(path.unlink,missing_ok=True))


@router.post('/models/import')
async def upload_model(request: Request,filename: str=Query(...)):
    if not filename.lower().endswith('.zip'):
        raise HTTPException(status_code=422,detail='请选择模型 ZIP')
    job=reserve('import_model',{'filename':Path(filename).name})
    path=config.UPLOAD_DIR/(uuid.uuid4().hex+'.zip')
    try:
        job.track_output(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        received=0
        with path.open('wb') as stream:
            async for chunk in request.stream():
                job.check_cancelled()
                received+=len(chunk)
                if received>600*1024**2:
                    raise ValueError('模型包不能超过 600MB')
                stream.write(chunk)
                job.set_progress(0,f'接收模型包 {received/1024**2:.1f} MB')
        job_manager.start(job,lambda j:artifacts.import_model(j,path))
    except BaseException as exc:
        job_manager.finish(job,error=exc)
        path.unlink(missing_ok=True)
        if not isinstance(exc,JobCancelled):
            raise HTTPException(status_code=422,detail=str(exc)) from exc
    return {'job_id':job.id}


async def _start_image_prediction(request, job, predict):
    try:
        payload=bytearray()
        async for chunk in request.stream():
            job.check_cancelled()
            payload.extend(chunk)
            if len(payload)>12*1024**2:
                raise ValueError('单张图片不能超过 12MB')
        image_bytes=bytes(payload)
        job_manager.start(job,lambda j:predict(j,image_bytes))
    except BaseException as exc:
        job_manager.finish(job,error=exc)
        if not isinstance(exc,JobCancelled):
            raise HTTPException(status_code=422,detail=str(exc)) from exc
    return {'job_id':job.id}


@router.post('/predict')
async def predict_single(request: Request,model_id: str=Query(...),input_mode: Literal['prepared','original']=Query('prepared'),
                         device: Literal['auto','cpu','cuda']=Query('auto')):
    job=reserve('evaluate',{'training_mode':'single_image_inference','device':device,'model_id':model_id})
    return await _start_image_prediction(
        request, job, lambda j, image: inference.predict(j,model_id,image,input_mode,device))


@router.put('/qwen/credentials')
async def configure_qwen(request: Request):
    if (
        not request.client or request.client.host not in ('127.0.0.1', '::1')
        or request.url.hostname not in ('127.0.0.1', 'localhost', '::1')
        or request.headers.get('origin') not in (None, f'{request.url.scheme}://{request.url.netloc}')
    ):
        raise HTTPException(status_code=403, detail="请在运行项目的电脑上打开本地页面配置密钥")
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'application/json':
        raise HTTPException(status_code=415, detail="请从千问页面提交密钥")
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > 2048:
            raise HTTPException(status_code=413, detail="密钥输入过长")
        payload.extend(chunk)
    try:
        body = json.loads(payload)
        if not isinstance(body, dict) or 'api_key' not in body:
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=422, detail="密钥请求格式无效") from None
    try:
        qwen_vision.set_session_api_key(body['api_key'])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return qwen_vision.settings()


@router.post('/predict/qwen')
async def predict_qwen(request: Request, force_choice: bool = Query(False)):
    key = qwen_vision.api_key()
    if not key:
        raise HTTPException(status_code=503, detail="请先在千问页面接入百炼 API Key")
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type not in ("application/octet-stream", "image/png", "image/jpeg", "image/bmp"):
        raise HTTPException(status_code=415, detail="请上传 PNG、JPEG 或 BMP 图片文件")
    model = qwen_vision.model_name()
    job = reserve('evaluate', {'training_mode': 'qwen_vision', 'model': model, 'force_choice': force_choice})
    return await _start_image_prediction(
        request, job, lambda j, image: qwen_vision.predict(j, image, key, model, force_choice=force_choice))


@router.get('/evaluate/qwen/datasets')
def qwen_datasets():
    return {"datasets": [{field: item[field] for field in ("id", "name", "counts")}
                         | {"kind": item.get("kind", "original")} for item in qwen_evaluation.datasets()]}


@router.post('/evaluate/qwen')
def evaluate_qwen(req: QwenEvaluationRequest, request: Request):
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=415, detail="请从识别与评估页面启动千问批量评估")
    key = qwen_vision.api_key()
    if not key:
        raise HTTPException(status_code=503, detail="请先在千问页面接入百炼 API Key")
    # 在工作区锁内再次解析，避免已完成的评估因两个请求撞在一起而重复提交。
    try:
        qwen_evaluation.select(req.dataset_id, req.per_class, req.resume_experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    model = qwen_vision.model_name()

    def run(job):
        dataset, prior = qwen_evaluation.select(req.dataset_id, req.per_class, req.resume_experiment_id)
        return qwen_evaluation.run(job, dataset, req.per_class, prior, key, model)

    job = submit('evaluate', {'training_mode': qwen_evaluation.MODE, 'dataset_id': req.dataset_id}, run)
    return {'job_id': job.id}


@router.post("/evaluate")
def evaluate(req: EvaluateRequest):
    """AI 评估：训练原始基线 + 各置乱变体，计算识别率。"""
    job = submit(
        "evaluate", req.model_dump(),
        lambda j: pipeline.run_evaluate(arch=req.arch, epochs=req.epochs,
                                        batch_size=req.batch_size, lr=req.lr,
                                        optimizer=req.optimizer, image_size=req.image_size, device=req.device, job=j))
    return {"job_id": job.id}


@router.get("/jobs")
def jobs():
    return job_manager.list()


@router.get('/models')
def saved_models():
    return {'models': saved_evaluation.public_models()}


@router.post('/evaluate/saved')
def evaluate_saved(req: SavedEvaluationRequest):
    if any(k < 1 or k > 23 for k in req.iterations):
        raise HTTPException(status_code=422, detail='Arnold 置乱次数应在 1 到 23 之间')
    try:
        saved_evaluation.resolve_selection(req.model_id, req.dataset_id, req.conditions,
                                           req.iterations, req.input_source)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    params = {**req.model_dump(), 'training_mode': 'saved_model_evaluation'}
    job = submit('evaluate', params, lambda j: saved_evaluation.run(j, **req.model_dump()))
    return {'job_id': job.id}


@router.get('/evaluations/{experiment_id}/download/{kind}')
def download_evaluation(experiment_id: str, kind: Literal['summary', 'predictions']):
    record = storage.experiment(experiment_id)
    if (not record or record['status'] != 'done'
            or record['parameters'].get('training_mode') not in ('saved_model_evaluation', qwen_evaluation.MODE)):
        raise HTTPException(status_code=404, detail='此模型测试结果不存在或尚未完成')
    root = storage.experiment_root().resolve() / record['id']
    name = 'evaluation_summary.json' if kind == 'summary' else 'test_predictions.csv'
    path = (root / name).resolve()
    if not path.is_relative_to(storage.experiment_root().resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail='结果文件不存在')
    return FileResponse(path, filename=f'{experiment_id}_{name}',
                        media_type='application/json' if kind == 'summary' else 'text/csv')


@router.post("/original/train-strong")
def train_strong_original(req: DeviceRequest = DeviceRequest()):
    """完整原图数据上训练预训练特征分类器，调参和测试独立。"""
    job = submit("evaluate", {"arch": "resnet18", "image_size": 224, "batch_size": 64,
                              "training_mode": "transfer_linear_probe", "device": req.device},
                 lambda j: strong_original.run(j, device=req.device))
    return {"job_id": job.id}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = job_manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job.to_dict()


@router.post("/jobs/{job_id}/stop")
def stop_job(job_id: str):
    try:
        return job_manager.request_stop(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="任务不存在") from exc
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/original/evaluate-scrambled")
def evaluate_saved_original(req: ScrambleRequest):
    iterations = sorted(set(req.iterations or config.ARNOLD_ITERATIONS))
    if any(k < 1 or k > 1000 for k in iterations):
        raise HTTPException(status_code=422, detail="迭代次数应在 1 到 1000 之间")
    job = submit("evaluate", {"training_mode": "frozen_model_scramble", "iterations": iterations, "device": req.device},
                 lambda j: frozen_scramble.run(j, iterations, device=req.device))
    return {"job_id": job.id}


@router.get("/metrics")
def metrics(experiment_id: str | None = None):
    """识别率曲线数据 + 安全性排名。"""
    active = job_manager.active()
    if not experiment_id and active and active["kind"] in ("import", "scramble"):
        return {"rows": [], "ranking": [], "baseline": 0.5,
                "algorithm": "arnold", "experiment": None}
    try:
        return pipeline.get_metrics(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/scrambled/train-adaptive")
def train_adaptive_scrambled(req: AdaptiveTrainRequest):
    params = {**req.model_dump(), "training_mode": "adaptive_scramble_finetune",
              "arch": "resnet18", "image_size": 224, "lr": req.backbone_lr}
    job = submit("evaluate", params, lambda j: adaptive_scramble.run(j, **req.model_dump()))
    return {"job_id": job.id}


@router.get("/datasets")
def datasets():
    return storage.catalog()


@router.get("/datasets/{dataset_id}/sample/{index}")
def dataset_sample(dataset_id: str, index: int):
    from itertools import islice

    record = next((item for item in storage.catalog()["datasets"]
                   if item["id"] == dataset_id and item["status"] == "ready"), None)
    if not record or not 0 <= index < 4:
        raise HTTPException(404, "没有样图")
    root = Path(record["raw_dir"]).resolve()
    if not root.is_relative_to(config.DATA_ROOT.resolve()):
        raise HTTPException(404, "数据目录不可用")
    folder = root / "train"
    if not folder.is_dir() or not folder.resolve().is_relative_to(root):
        raise HTTPException(404, "没有训练样图")
    classes = sorted(d for d in folder.iterdir() if d.is_dir() and d.resolve().is_relative_to(root))
    if not classes:
        raise HTTPException(404, "没有训练样图")
    category = classes[index % len(classes)]
    files = (p for p in category.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
             and p.is_file() and p.resolve().is_relative_to(root))
    image = next(islice(files, index // len(classes), None), None)
    if not image:
        raise HTTPException(404, "没有样图")
    return FileResponse(image, headers={"Cache-Control": "private, max-age=3600"})


@router.post("/datasets/select")
def select_dataset(req: DatasetSelection):
    job = submit("select", {"dataset_id": req.dataset_id},
                 lambda j: storage.select_dataset(req.dataset_id))
    return {"job_id": job.id}


@router.get("/experiments")
def experiments():
    return {"experiments": storage.experiments()}
