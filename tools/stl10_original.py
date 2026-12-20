"""Run with python -m tools.stl10_original using the labeled STL-10 Parquet files."""

import hashlib
from io import BytesIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from torchvision.datasets import STL10

from src.train import run


def prepare(root, destination, seed):
    import pyarrow.parquet as parquet

    rng = random.Random(seed)
    with TemporaryDirectory(dir=root) as temporary:
        folder = Path(temporary) / "images"
        for split, expected, references in (
            ("train", 500, STL10.train_list),
            ("test", 800, STL10.test_list),
        ):
            table = parquet.read_table(root / f"{split}.parquet")
            metadata = json.loads(table.schema.metadata[b"huggingface"])
            names = "airplane bird car cat deer dog horse monkey ship truck".split()
            supplied = metadata["info"]["features"]["label"]["names"]
            if supplied not in (names, [str(index) for index in range(10)]):
                raise ValueError("Unexpected STL-10 class order")
            # The mirror groups rows by class. PNG names retain the original row IDs.
            ids = [int(Path(item["path"]).stem) for item in table["image"].to_pylist()]
            if sorted(ids) != list(range(len(ids))):
                raise ValueError(f"Missing or duplicate STL-10 IDs in {split}")
            table = table.take(np.argsort(ids))
            labels = table["label"].to_pylist()
            if len(labels) != expected * len(names):
                raise ValueError("Unexpected split size")
            validation = set()
            for label, name in enumerate(names):
                indices = [i for i, value in enumerate(labels) if value == label]
                if len(indices) != expected:
                    raise ValueError(f"Unexpected count for {name}")
                if split == "train":
                    validation.update(rng.sample(indices, 100))
            pixels = hashlib.md5()
            for index, label in enumerate(labels):
                subset = "val" if index in validation else split
                path = folder / subset / names[label] / f"{index:05d}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(BytesIO(table["image"][index].as_py()["bytes"])) as image:
                    if image.size != (96, 96) or image.mode != "RGB":
                        raise ValueError(f"Unexpected image at {split}/{index}")
                    pixels.update(np.asarray(image).transpose(2, 1, 0).tobytes())
                    image.save(path, compress_level=0)
            label_hash = hashlib.md5(bytes(label + 1 for label in labels)).hexdigest()
            if pixels.hexdigest() != references[0][1] or label_hash != references[1][1]:
                raise ValueError(f"STL-10 content mismatch: {split}, {pixels.hexdigest()}, {label_hash}")
            print(f"Verified {split}: {len(labels)} images and labels", flush=True)
        folder.rename(destination)


if __name__ == "__main__":
    source = Path("data/stl10-original-seed42")
    if not source.exists():
        prepare(Path("data"), source, 42)
    for architecture in ("resnet18", "resnet50"):
        output = Path("results/stl10-original") / architecture
        if (output / "metrics.json").exists() and (output / "best.pth").exists():
            continue
        run(source, output, arch=architecture, epochs=15, batch_size=32,
            lr=1e-4, optimizer="adamw", weight_decay=0.01, early_stopping=5,
            device="cuda", num_workers=4, image_size=224, pretrained=True,
            seed=42, checkpoint=True, resume=True)
