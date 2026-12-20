"""Reproducible per-image block and within-block pixel permutations."""

import hashlib
import json
from operator import index

import numpy as np


VERSION = "two-level-pcg64-v1"
MODES = ("blocks_only", "pixels_only", "both")


def _generator(seed, image_id, size, block_size, stage):
    material = json.dumps([VERSION, seed, image_id, size, block_size, stage], ensure_ascii=True).encode("ascii")
    entropy = int.from_bytes(hashlib.sha256(material).digest(), "little")
    return np.random.Generator(np.random.PCG64(entropy))


def source_indices(size, block_size, *, seed, image_id, mode="both"):
    """Return original pixel indices in scrambled order, using row-major blocks."""
    size, block_size, seed = map(index, (size, block_size, seed))
    if not 2 <= block_size < size or size % block_size:
        raise ValueError("Block size must divide the image size and leave at least two blocks per side")
    if mode not in MODES:
        raise ValueError(f"Unknown permutation mode: {mode}")
    if seed < 0 or not isinstance(image_id, str) or not image_id:
        raise ValueError("Expected a nonnegative seed and a nonempty per-image identifier")

    side = size // block_size
    block_count = side**2
    block_area = block_size**2
    indices = np.arange(size**2, dtype=np.intp)
    blocks = indices.reshape(side, block_size, side, block_size).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(block_count, block_area)

    if mode != "pixels_only":
        block_order = _generator(seed, image_id, size, block_size, "blocks").permutation(block_count)
    else:
        block_order = np.arange(block_count)
    blocks = blocks[block_order]

    if mode != "blocks_only":
        # Each source block keeps its own local permutation when moved. This pairs the ablations.
        offsets = np.broadcast_to(np.arange(block_area), (block_count, block_area))
        local_order = _generator(seed, image_id, size, block_size, "pixels").permuted(offsets, axis=1)
        blocks = np.take_along_axis(blocks, local_order[block_order], axis=1)
    return blocks.reshape(side, side, block_size, block_size).transpose(0, 2, 1, 3).ravel()


def transform(image, block_size, *, seed, image_id, mode="both", inverse=False):
    """Permute entire pixels in a square grayscale or channel-last image."""
    array = np.asarray(image)
    if array.ndim not in (2, 3) or array.shape[0] != array.shape[1]:
        raise ValueError("Expected a square grayscale or channel-last array")
    size = array.shape[0]
    indices = source_indices(size, block_size, seed=seed, image_id=image_id, mode=mode)
    flat = array.reshape((size**2,) + array.shape[2:])
    if inverse:
        original = np.empty_like(flat)
        original[indices] = flat
        return original.reshape(array.shape)
    return flat[indices].reshape(array.shape)
