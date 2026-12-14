"""Compressed-RLE evaluator orientation tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location(
    "eval_private_testset", ROOT / "analysis" / "eval_private_testset.py"
)
eval_private_testset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_private_testset)


def _rect(x: int, y: int, w: int, h: int) -> dict:
    mask = np.zeros((2048, 2048), dtype=np.uint8)
    mask[y : y + h, x : x + w] = 1
    return mask_utils.encode(np.asfortranarray(mask))


def test_compressed_rle_iou_matrix_rows_are_gt():
    gt = [_rect(10, 10, 8, 8)]
    preds = [_rect(10, 10, 8, 8), _rect(100, 100, 8, 8), _rect(200, 200, 8, 8)]
    result = eval_private_testset.evaluate(
        {"img": preds},
        {"img": [("record", gt)]},
    )
    assert result["tp"] == 1
    assert result["fp"] == 2
    assert result["fn"] == 0
    assert result["sq"] == 1.0
