"""ResNet 二分类训练脚本：从零训练 + 测试集识别率评估。

用法（在项目根目录下执行）：
    python -m src.train --data data/raw --out models/arnold_02 \
        --arch resnet50 --epochs 10 --batch-size 16 --lr 1e-3
"""

import argparse
import json
import random
import sys
import time
import os
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.modeling import build_model, evaluate, get_dataloaders, get_validation_loader  # noqa: E402
from src.runtime import configure_device, TrainingPrecision, cpu_state_dict, device_metadata


def _save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _rng_state():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), state[2], state[3], state[4]],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_rng(state):
    random.setstate(state['python'])
    value = state['numpy']
    np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), value[2], value[3], value[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def run(data_dir, out_dir, arch=None, epochs=None, batch_size=None, lr=None,
        optimizer=None, device=None, image_size=None, num_workers=None,
        progress_callback=None, cancel_callback=None, seed=None, pretrained=False, weight_decay=0., early_stopping=0,
        initial_weights=None,preprocess=None,validation_only=False,checkpoint=False,resume=False):
    """训练并评估，返回 metrics 字典（含 best_test_acc 与历史曲线）。

    progress_callback : callable(percent: float, message: str) | None
    """
    arch = arch or config.ARCH
    epochs = epochs if epochs is not None else config.EPOCHS
    batch_size = batch_size or config.BATCH_SIZE
    lr = lr or config.LEARNING_RATE
    optimizer = optimizer or config.OPTIMIZER
    device = device or config.DEVICE
    image_size = image_size or config.IMAGE_SIZE
    num_workers = num_workers if num_workers is not None else config.NUM_WORKERS
    seed=config.SEED if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    started = time.time()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = configure_device(device)
    precision = TrainingPrecision(device)
    print(f"[train] 数据: {data_dir} | 模型: {arch} | 设备: {device} | "
          f"epochs={epochs} batch={batch_size} lr={lr} opt={optimizer}")

    if validation_only:
        # Candidates never instantiate or enumerate a test dataset.
        from torchvision.datasets import ImageFolder
        from torch.utils.data import DataLoader
        from src.modeling import get_transforms
        folder = ImageFolder(str(Path(data_dir)/'train'), transform=get_transforms(image_size,preprocess)['train'])
        train_loader = DataLoader(folder,batch_size=batch_size,shuffle=True,num_workers=num_workers)
        classes, test_loader = folder.classes, None
    else:
        train_loader, test_loader, classes = get_dataloaders(
            data_dir, image_size, batch_size, num_workers,preprocess=preprocess)
    validation_loader = get_validation_loader(data_dir, image_size, batch_size, num_workers,preprocess=preprocess)
    if validation_only and validation_loader is None:
        raise ValueError('仅验证候选训练必须具有独立验证集')
    selection_loader = validation_loader if validation_loader is not None else test_loader
    selection_split = "val" if validation_loader is not None else "test"
    print(f"[train] 类别: {classes} | 训练批数={len(train_loader)} 测试批数={len(test_loader) if test_loader is not None else '不读取'}")

    if pretrained:
        torch.hub.set_dir(str(config.DATA_ROOT/'cache'/'torch'))
    model = build_model(num_classes=len(classes), arch=arch, image_size=image_size, pretrained=pretrained).to(device)
    if initial_weights:
        model.load_state_dict(torch.load(initial_weights,map_location='cpu',weights_only=True),strict=True)
    criterion = nn.CrossEntropyLoss()
    if optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr,weight_decay=weight_decay)
    elif optimizer=='adamw':
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    elif optimizer == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,weight_decay=weight_decay)
    else:
        raise ValueError(f"未知优化器: {optimizer}")

    history = {"train_acc": [], "train_loss": [], "test_acc": []}
    if validation_loader is not None:
        history["val_acc"] = []
    best_selection_acc, best_epoch = -1.0, None
    stale=0
    completed_epochs=0
    signature={'data':str(Path(data_dir).resolve()),'arch':arch,'epochs':epochs,'batch_size':batch_size,
               'lr':lr,'optimizer':optimizer,'seed':seed,'pretrained':pretrained,'weight_decay':weight_decay,
               'early_stopping':early_stopping,'image_size':image_size,'validation_only':validation_only,
               'preprocess':preprocess,'initial_weights':str(initial_weights) if initial_weights else None,'classes':classes}
    last_checkpoint=out_dir/'last_checkpoint.pth'
    if resume and last_checkpoint.is_file():
        saved=torch.load(last_checkpoint,map_location='cpu',weights_only=True)
        if saved['signature']!=signature:
            raise ValueError('断点参数或数据路径与本次任务不一致，拒绝混用检查点')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        precision.scaler.load_state_dict(saved['scaler'])
        history=saved['history']
        completed_epochs=saved['completed_epochs']
        best_selection_acc,best_epoch,stale=saved['best_selection_acc'],saved['best_epoch'],saved['stale']
        _restore_rng(saved['rng'])
        print(f'[train] 从完成的第 {completed_epochs} 轮恢复',flush=True)

    def save_resume():
        if checkpoint:
            _save_checkpoint(last_checkpoint,{'schema':'epoch-checkpoint-v1','signature':signature,
                'model':cpu_state_dict(model),'optimizer':opt.state_dict(),'scaler':precision.scaler.state_dict(),
                'history':history,'completed_epochs':completed_epochs,'best_selection_acc':best_selection_acc,
                'best_epoch':best_epoch,'stale':stale,'rng':_rng_state()})

    if checkpoint and not last_checkpoint.exists():
        save_resume()
    epoch=completed_epochs

    for epoch in range(completed_epochs+1, epochs + 1):
        if validation_loader is not None and early_stopping and stale>=early_stopping:
            break
        if cancel_callback:
            cancel_callback()
        model.train()
        run_loss = 0.0
        correct = total = 0
        last_update = 0.0
        for batch_index, (x, y) in enumerate(train_loader):
            if cancel_callback:
                cancel_callback()
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with precision.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            if not torch.isfinite(loss).item():
                raise FloatingPointError('训练损失出现非有限值，已停止并保留上一完整轮检查点')
            precision.step(loss, opt)
            run_loss += loss.item() * y.size(0)
            correct += (logits.detach().argmax(1) == y).sum().item()
            total += y.size(0)
            now = time.monotonic()
            if progress_callback and now - last_update >= 1:
                progress_callback((epoch - 1 + (batch_index + 1) / len(train_loader)) / epochs * 100,
                                  f"epoch {epoch}/{epochs} batch {batch_index + 1}/{len(train_loader)}")
                last_update = now

        train_acc = correct / total
        selection_acc = evaluate(model, selection_loader, device, cancel_callback=cancel_callback)
        history["train_acc"].append(round(train_acc, 4))
        history["train_loss"].append(round(run_loss / total, 4))
        history[selection_split + "_acc"].append(round(selection_acc, 4))
        print(f"  epoch {epoch:>2}/{epochs}  train_acc={train_acc:.4f}  {selection_split}_acc={selection_acc:.4f}", flush=True)

        if selection_acc > best_selection_acc:
            best_selection_acc, best_epoch = selection_acc, epoch
            stale=0
            _save_checkpoint(out_dir / "best.pth",cpu_state_dict(model))
        else:
            stale+=1
        (out_dir / "history.json").write_text(json.dumps({"epoch": epoch, "epochs": epochs,
            "history": history, "selection_split": selection_split,
            "best_epoch": best_epoch}, indent=2), encoding="utf-8")
        completed_epochs=epoch
        save_resume()

        if progress_callback:
            progress_callback(epoch * 100.0 / epochs,
                              f"epoch {epoch}/{epochs} train_acc={train_acc:.4f} "
                              f"{selection_split}_acc={selection_acc:.4f}")
        if validation_loader is not None and early_stopping and stale>=early_stopping:
            break

    if validation_only:
        best_test_acc,report=None,None
    elif validation_loader is not None:
        model.load_state_dict(torch.load(out_dir / "best.pth", map_location=device, weights_only=True))
        report = evaluate(model, test_loader, device, cancel_callback=cancel_callback,return_report=True)
        best_test_acc = report['accuracy'] if isinstance(report,dict) else report
        history["test_acc"] = [round(best_test_acc, 4)]
    else:
        best_test_acc = best_selection_acc
        report=None

    if cancel_callback:
        cancel_callback()
    metrics = {
        "arch": arch,
        "data": str(data_dir),
        "classes": classes,
        "epochs": epochs,
        "best_test_acc": best_test_acc,
        "selection_split": selection_split,
        "best_epoch": best_epoch,
        "best_validation_acc": best_selection_acc if validation_loader is not None else None,
        "test_evaluated_once": validation_loader is not None and not validation_only,
        "validation_only":validation_only,"checkpoint_schema":"epoch-checkpoint-v1" if checkpoint else None,
        "seed": seed, "image_size": image_size, "pretrained":pretrained, "weight_decay":weight_decay,
        "early_stopping":early_stopping,"completed_epochs":completed_epochs, "test_report":report if isinstance(report,dict) else {},
        "batch_size": batch_size, "lr": lr, "optimizer": optimizer,
        "elapsed_seconds": time.time() - started,
        **device_metadata(device), "training_precision": precision.name, "evaluation_precision": "float32",
        "history": history,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    result_label = "候选验证识别率" if validation_only else "独立测试识别率" if validation_loader is not None else "最佳测试识别率"
    display=best_selection_acc if validation_only else best_test_acc
    print(f"[train] 完成 | {result_label} = {display:.4f} | 已保存 {out_dir / 'metrics.json'}", flush=True)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ResNet 二分类训练与评估")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default=config.ARCH)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--optimizer", default=config.OPTIMIZER)
    ap.add_argument("--device", default=config.DEVICE)
    ap.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    args = ap.parse_args()
    run(data_dir=args.data, out_dir=args.out, arch=args.arch, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, optimizer=args.optimizer,
        device=args.device, image_size=args.image_size)
