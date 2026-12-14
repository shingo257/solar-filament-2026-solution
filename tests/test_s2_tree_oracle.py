"""Target-convention tests for the S2 component-tree oracle."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

import s2_tree_oracle as oracle  # noqa: E402


def _rect_rle(x0: int, y0: int, x1: int, y1: int, shape=(20, 20)):
    mask = np.zeros(shape, dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask_utils.encode(np.asfortranarray(mask))


def test_score_nodes_zeroes_subthreshold_record_before_averaging():
    node = _rect_rle(0, 0, 10, 10)
    exact = _rect_rle(0, 0, 10, 10)
    partial_low_iou = _rect_rle(8, 0, 18, 10)
    nodes = [{"rle": node, "area": 100}]
    records = [("r1", [exact]), ("r2", [partial_low_iou])]
    target, _gt_best, raw_mean = oracle.score_nodes(records, nodes)
    assert target.shape == (1,)
    assert raw_mean[0] > 0.5
    assert target[0] == 0.5


def test_tree_dp_oracle_respects_tau_for_nested_candidates():
    parent_mask = np.zeros((20, 20), dtype=np.uint8)
    parent_mask[2:12, 2:12] = 1
    child_mask = np.zeros_like(parent_mask)
    child_mask[4:8, 4:8] = 1
    parent = mask_utils.encode(np.asfortranarray(parent_mask))
    child = mask_utils.encode(np.asfortranarray(child_mask))
    nodes = [
        {"index": 0, "parent": -1, "children": [1], "rle": parent, "area": 100},
        {"index": 1, "parent": 0, "children": [], "rle": child, "area": 16},
    ]
    utilities = np.asarray([0.31, 0.29])
    assert oracle.tree_dp_oracle(nodes, utilities, tau=0.25) == [parent]
    assert oracle.tree_dp_oracle(nodes, utilities, tau=0.32) == []
