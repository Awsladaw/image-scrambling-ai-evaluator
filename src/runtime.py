"""统一 CPU/CUDA 选择、训练精度及可移植权重；不修改输入预处理。"""
from contextlib import nullcontext

import torch

import config


def resolve_device(requested=None):
    name = str(requested if requested is not None else config.DEVICE).lower()
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" or (name.startswith("cuda:") and name[5:].isdigit()):
        index = int(name.split(":")[1]) if ":" in name else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError("所选 CUDA GPU 不可用，请使用 GPU 环境启动项目，或选择自动 / CPU")
        return torch.device(f"cuda:{index}")
    raise ValueError("设备应为 auto、cpu、cuda 或 cuda:编号")


def configure_device(requested=None):
    device = resolve_device(requested)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    if device.type == "cuda":
        # 评估保持 FP32，避免 TF32 改变旧模型的数值基线。
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    return device


def model_device(model):
    return next(model.parameters()).device


def cpu_state_dict(model):
    return {name: value.detach().cpu() for name, value in model.state_dict().items()}


def device_metadata(device):
    device = torch.device(device)
    return {"device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda}


def runtime_info():
    available = torch.cuda.is_available()
    info = {"configured_device": config.DEVICE, "cuda_available": available,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if available else [],
            "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda}
    try:
        info.update(device_metadata(resolve_device()))
    except ValueError as exc:
        info.update(device=None, device_name=None, error=str(exc))
    return info


class TrainingPrecision:
    """CUDA FP16 + 梯度缩放；保留专项微调原有的 CPU BF16 路径。"""
    def __init__(self, device, cpu_bf16=False, enabled=True):
        self.device = torch.device(device)
        self.cuda_amp = enabled and self.device.type == "cuda"
        self.cpu_bf16 = enabled and cpu_bf16 and self.device.type == "cpu"
        self.name = "cuda_float16_amp" if self.cuda_amp else "cpu_bfloat16" if self.cpu_bf16 else "float32"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cuda_amp)

    def autocast(self):
        if self.cuda_amp:
            return torch.autocast("cuda", dtype=torch.float16)
        if self.cpu_bf16:
            return torch.autocast("cpu", dtype=torch.bfloat16)
        return nullcontext()

    def step(self, loss, optimizer, parameters=None, clip=None):
        self.scaler.scale(loss).backward()
        if clip is not None:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, clip)
        self.scaler.step(optimizer)
        self.scaler.update()
