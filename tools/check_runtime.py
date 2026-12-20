"""输出项目环境与 CUDA 检测结果；--require-cuda 用于启动前校验。"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runtime import runtime_info, configure_device


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args()
    info = runtime_info()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.require_cuda:
        configure_device('cuda')
