"""模型构建、数据加载与评估 —— 供 train/evaluate 共用。"""

import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_model(num_classes=2, arch="resnet50", image_size=224, pretrained=False):
    """构建分类模型；可选 ImageNet 初始化，读取已保存模型时无需下载。"""
    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
    elif arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    elif arch == 'vit_b_16':
        if image_size%16 or pretrained and image_size!=224:
            raise ValueError('ViT 输入尺寸须为 16 的倍数，ImageNet 预训练版本固定为 224')
        model=models.vit_b_16(image_size=image_size,weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        model.heads.head=nn.Linear(model.heads.head.in_features,num_classes)
        return model
    else:
        raise ValueError(f"不支持的模型架构: {arch}")
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_transforms(image_size,preprocess=None):
    """训练与评估统一使用最小化变换，保证各算法横向可比。"""
    base = [
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((preprocess or {}).get('mean',IMAGENET_MEAN), (preprocess or {}).get('std',IMAGENET_STD)),
    ]
    return {
        "train": transforms.Compose(base),
        "eval": transforms.Compose(base),
    }


def get_dataloaders(data_dir, image_size, batch_size, num_workers=0,preprocess=None):
    """读取 data_dir/{train,test} 两个类目录，返回 loader 与类名。"""
    data_dir = str(data_dir)
    tr = get_transforms(image_size,preprocess)
    train_ds = datasets.ImageFolder(data_dir + "/train", transform=tr["train"])
    test_ds = datasets.ImageFolder(data_dir + "/test", transform=tr["eval"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, test_loader, train_ds.classes


def get_validation_loader(data_dir, image_size, batch_size, num_workers=0,preprocess=None):
    folder = Path(data_dir) / "val"
    if not folder.is_dir():
        return None
    dataset = datasets.ImageFolder(str(folder), transform=get_transforms(image_size,preprocess)["eval"])
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


@torch.no_grad()
def evaluate(model, loader, device, cancel_callback=None, return_report=False):
    """返回模型在 loader 上的分类准确率（识别率）。"""
    model.eval()
    correct = total = 0
    logits,targets=[],[]
    for x, y in loader:
        if cancel_callback:
            cancel_callback()
        x, y = x.to(device), y.to(device)
        output=model(x)
        correct += (output.argmax(1) == y).sum().item()
        if return_report:
            logits.append(output.float().cpu())
            targets.append(y.cpu())
        total += y.size(0)
    if return_report:
        from src.metrics import classification_report
        classes=getattr(getattr(loader,'dataset',None),'classes',['cat','dog'])
        return classification_report(torch.cat(logits),torch.cat(targets),classes)
    return correct / total if total else 0.0
