"""Sparse crop-to-canvas RLE encoding tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solar_filament.pipeline.rle import crop_rle_counts, decode_mask, encode_crop_mask  # noqa: E402


def test_crop_rle_matches_dense_official_codec():
    rng = np.random.default_rng(13)
    height, width = 97, 83
    for _ in range(25):
        crop = (rng.random((23, 17)) < 0.25).astype(np.uint8)
        x0, y0 = 31, 42
        dense = np.zeros((height, width), dtype=np.uint8)
        dense[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = crop
        sparse_text = encode_crop_mask(crop, x0, y0, height, width)
        assert np.array_equal(decode_mask(sparse_text, height, width), dense)


def test_crop_rle_counts_match_pycocotools():
    rng = np.random.default_rng(17)
    height, width = 97, 83
    crop = (rng.random((23, 17)) < 0.25).astype(np.uint8)
    x0, y0 = 31, 42
    dense = np.zeros((height, width), dtype=np.uint8)
    dense[y0 : y0 + crop.shape[0], x0 : x0 + crop.shape[1]] = crop
    counts = crop_rle_counts(crop, x0, y0, height, width)
    sparse = mask_utils.frPyObjects({"size": [height, width], "counts": counts}, height, width)
    dense_rle = mask_utils.encode(np.asfortranarray(dense))
    assert sparse["counts"] == dense_rle["counts"]
