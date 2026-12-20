"""批量置乱：把规范化后的数据集按多组参数梯度复制并置乱。

输入目录结构（由 prepare 生成）：
    data/raw/{train,test}/{cat,dog}/*.jpg

输出目录结构（每个参数梯度一份完整副本）：
    data/scrambled/arnold_02/{train,val,test}/{cat,dog}/*.png
    data/scrambled/arnold_04/...
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from src.scrambling.arnold import period  # noqa: E402
from src.scrambling import registry


def _load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def scramble_dataset(raw_dir=None, out_root=None, iterations=None,
                     algorithm="arnold", image_size=None, progress_callback=None, cancel_callback=None,
                     parameters=None, parameter_sets=None):
    """保留 train/val/test 划分，按每组参数生成无损 PNG 置乱副本。

    progress_callback : callable(percent: float, message: str) | None
    返回 metadata 字典。
    """
    raw_dir = Path(raw_dir) if raw_dir is not None else config.RAW_DIR
    out_root = Path(out_root) if out_root is not None else config.SCRAMBLED_DIR
    image_size = image_size or config.IMAGE_SIZE
    if parameter_sets:
        sets = [registry.validate(algorithm,p) for p in parameter_sets]
    elif algorithm=='arnold' and parameters is None:
        sets = [registry.validate(algorithm,{'iterations':k}) for k in (iterations or config.ARNOLD_ITERATIONS)]
    else:
        sets = [registry.validate(algorithm,parameters)]
    sets = list({json.dumps(p,sort_keys=True):p for p in sets}.values())
    if not 1<=len(sets)<=24:
        raise ValueError('每次应生成 1–24 组参数')
    # 只处理图片；先检查文件名冲突，避免 JPG/PNG 同名转存时覆盖。
    files = []
    splits = ("train", "val", "test") if (raw_dir / "val").is_dir() else ("train", "test")
    for split in splits:
        for cls_dir in sorted((raw_dir/split).iterdir()):
            if not cls_dir.is_dir():
                continue
            stems = set()
            for path in sorted(cls_dir.iterdir()):
                if path.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp'):
                    continue
                if path.stem.casefold() in stems:
                    raise ValueError('源数据存在同名不同扩展图片，无法安全生成 PNG')
                stems.add(path.stem.casefold())
                files.append(path)
    total_work = len(files)*len(sets)
    done = 0
    meta = {'algorithm':algorithm,'image_size':image_size,'source':str(raw_dir),'format':'png',
            'iterations':[p['iterations'] for p in sets] if algorithm=='arnold' else [], 'variants':[]}
    if algorithm=='arnold':
        meta['period']=period(image_size)
    for p in sets:
        if cancel_callback:
            cancel_callback()
        key = registry.variant_key(algorithm,p)
        _,info = registry.permutation(image_size,algorithm,p)
        dst_root = out_root/key
        for path in files:
            if cancel_callback:
                cancel_callback()
            arr = _load_rgb(path)
            if arr.shape[:2]!=(image_size,image_size):
                raise ValueError(f'源图片尺寸不一致：{path}')
            out = registry.transform(arr,algorithm,p)
            target = (dst_root/path.relative_to(raw_dir)).with_suffix('.png')
            target.parent.mkdir(parents=True,exist_ok=True)
            Image.fromarray(out).save(target,format='PNG')
            done += 1
            if progress_callback:
                progress_callback(done*100/max(1,total_work),f'{registry.SCHEMAS[algorithm]["name"]}：{done}/{total_work} 张')
        meta['variants'].append({**info,'key':key,'label':registry.describe(algorithm,p),'directory':str(dst_root)})
    if cancel_callback:
        cancel_callback()
    out_root.mkdir(parents=True,exist_ok=True)
    meta_path = out_root / "metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[batch_scramble] 元信息已写入 {meta_path}")
    return meta


if __name__ == "__main__":
    scramble_dataset()
