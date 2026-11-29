"""Evaluate the S2 component-tree candidate pool oracle on held-out folds.

The oracle is a diagnostic ceiling, not a deployable selector.  Each tree node
is scored with the winner's target convention: for every annotator record,
take the candidate's best GT IoU when it is above 0.5 and zero otherwise, then
average over records.  Exact tree-DP then selects the best nested antichain for
``sum(target - tau)``.  Sweeping tau is important because a candidate is still
charged as a potential false positive in every annotator record in official PQ.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_private_testset import load_gt
from solar_filament.metrics.metrics_official import PanopticQuality
from solar_filament.pipeline.component_tree import select_antichain_forest

TRAIN_ANN = Path("G:/\u30de\u30a4\u30c9\u30e9\u30a4\u30d6/solar_filament_v30/competition_data/MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json")
DEFAULT_TREE = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense")
DEFAULT_TAUS = (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


def load_shard(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def score_nodes(records: list[tuple[str, list[dict]]], nodes: list[dict]) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Winner-style target per node, best node IoU per GT, and raw mean best IoU.

    ``mask_utils.iou(node_rles, gt_rles)`` has shape (nodes, GT).  For each
    annotator record the node contribution is its maximum IoU when that value
    is above 0.5, otherwise zero; the node target is the mean over records.
    """
    rles = [row["rle"] for row in nodes]
    if not rles:
        empty = np.zeros(0, dtype=np.float64)
        return empty, [], empty
    per_record_best = []
    gt_best_matrices = []
    for _record_id, gt_rles in records:
        if gt_rles:
            matrix = np.asarray(mask_utils.iou(rles, gt_rles, [0] * len(gt_rles)), dtype=np.float64)
        else:
            matrix = np.zeros((len(rles), 0), dtype=np.float64)
        per_record_best.append(matrix.max(axis=1) if matrix.shape[1] else np.zeros(len(rles)))
        gt_best_matrices.append(matrix.max(axis=0) if matrix.shape[1] else np.zeros(0))
    stacked = np.stack(per_record_best, axis=0) if per_record_best else np.zeros((0, len(rles)))
    raw_mean_best = stacked.mean(axis=0) if stacked.shape[0] else np.zeros(len(rles))
    target = np.where(stacked > 0.5, stacked, 0.0).mean(axis=0) if stacked.shape[0] else np.zeros(len(rles))
    return target.astype(np.float64), gt_best_matrices, raw_mean_best.astype(np.float64)


def greedy_oracle(nodes: list[dict], utilities: np.ndarray, tau: float, min_area: int = 20) -> list[dict]:
    order = sorted(range(len(nodes)), key=lambda i: float(utilities[i]), reverse=True)
    kept = []
    for index in order:
        if utilities[index] <= tau or nodes[index]["area"] < min_area:
            continue
        rle = nodes[index]["rle"]
        if kept:
            overlap = np.asarray(mask_utils.iou([rle], kept, [0] * len(kept)), dtype=np.float64).ravel()
            if np.any(overlap > 0):
                continue
        kept.append(rle)
    return kept


def tree_dp_oracle(nodes: list[dict], utilities: np.ndarray, tau: float) -> list[dict]:
    children = [list(row["children"]) for row in nodes]
    roots = [row["index"] for row in nodes if row["parent"] < 0]
    selected = select_antichain_forest(children, roots, utilities, tau=tau)
    return [nodes[index]["rle"] for index in selected]


def official_score(prediction_map: dict[str, list[dict]], gt: dict[str, list[tuple[str, list[dict]]]]) -> dict:
    meter = PanopticQuality()
    for stem, records in gt.items():
        pred = prediction_map.get(stem, [])
        for _record_id, gt_rles in records:
            if pred and gt_rles:
                matrix = np.asarray(mask_utils.iou(pred, gt_rles, [0] * len(gt_rles)), dtype=np.float64).T
                meter.add_matrix(matrix, len(gt_rles), len(pred))
            else:
                meter.add_matrix(np.zeros((len(gt_rles), len(pred))), len(gt_rles), len(pred))
    return meter.summary()


def evaluate_fold(
    tree_root: Path,
    fold: int,
    gt: dict[str, list[tuple[str, list[dict]]]],
    taus: tuple[float, ...],
) -> dict:
    shards = sorted((tree_root / f"fold{fold}").glob("*.pkl.gz"))
    if not shards:
        raise RuntimeError(f"no tree shards in {tree_root / f'fold{fold}'}")
    payloads = []
    all_utilities = []
    all_raw_mean = []
    positive = 0
    total_nodes = 0
    gt_best_values = []
    per_image_nodes = []
    for path in shards:
        payload = load_shard(path)
        stem = payload["file"]
        nodes = payload["nodes"]
        records = gt.get(stem, [])
        utilities, gt_best_matrices, raw_mean = score_nodes(records, nodes)
        payloads.append((stem, nodes, utilities))
        all_utilities.append(utilities)
        all_raw_mean.append(raw_mean)
        positive += int((utilities > 0).sum())
        total_nodes += len(nodes)
        per_image_nodes.append(len(nodes))
        for values in gt_best_matrices:
            gt_best_values.extend(float(x) for x in values)

    fold_gt = {
        stem: records
        for stem, records in gt.items()
        if (tree_root / f"fold{fold}" / f"{stem}.pkl.gz").exists()
    }
    tree_by_tau = {}
    for tau in taus:
        predictions = {
            stem: tree_dp_oracle(nodes, utilities, tau)
            for stem, nodes, utilities in payloads
        }
        score = official_score(predictions, fold_gt)
        score["prediction_instances"] = sum(len(v) for v in predictions.values())
        tree_by_tau[str(tau)] = score
    best_tau = max(taus, key=lambda tau: tree_by_tau[str(tau)]["pq"])
    best = dict(tree_by_tau[str(best_tau)])
    best["tau"] = float(best_tau)

    greedy_predictions = {
        stem: greedy_oracle(nodes, utilities, tau=0.25)
        for stem, nodes, utilities in payloads
    }
    greedy_score = official_score(greedy_predictions, fold_gt)
    greedy_score["prediction_instances"] = sum(len(v) for v in greedy_predictions.values())
    greedy_score["tau"] = 0.25

    utilities_concat = np.concatenate(all_utilities) if all_utilities else np.zeros(0)
    raw_concat = np.concatenate(all_raw_mean) if all_raw_mean else np.zeros(0)
    gt_best = np.asarray(gt_best_values, dtype=np.float64)
    return {
        "fold": fold,
        "images": len(shards),
        "nodes": total_nodes,
        "nodes_per_image_mean": float(np.mean(per_image_nodes)),
        "positive_nodes": positive,
        "positive_rate": float(positive / max(total_nodes, 1)),
        "utility_mean": float(utilities_concat.mean()) if utilities_concat.size else 0.0,
        "raw_mean_best_utility_mean": float(raw_concat.mean()) if raw_concat.size else 0.0,
        "gt_oracle_hit_rate": float((gt_best > 0.5).mean()) if gt_best.size else 0.0,
        "gt_best_iou_mean": float(gt_best.mean()) if gt_best.size else 0.0,
        "gt_best_bins": {
            "gt0.5": int((gt_best > 0.5).sum()),
            "0.3-0.5": int(((gt_best > 0.3) & (gt_best <= 0.5)).sum()),
            "0.1-0.3": int(((gt_best > 0.1) & (gt_best <= 0.3)).sum()),
            "le0.1": int((gt_best <= 0.1).sum()),
        },
        "tree_dp_oracle_by_tau": tree_by_tau,
        "best_tree_dp_oracle": best,
        "greedy_oracle_tau025": greedy_score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-root", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--annotations", type=Path, default=TRAIN_ANN)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--taus", type=float, nargs="+", default=list(DEFAULT_TAUS))
    parser.add_argument("--out", type=Path, default=Path("analysis/s2_tree_oracle.json"))
    args = parser.parse_args()
    started = time.time()
    gt = load_gt(args.annotations)
    results = {}
    taus = tuple(float(x) for x in args.taus)
    for fold in args.folds:
        result = evaluate_fold(args.tree_root, fold, gt, taus)
        results[f"fold{fold}"] = result
        best = result["best_tree_dp_oracle"]
        fixed = result["tree_dp_oracle_by_tau"].get("0.25", {})
        print(
            f"fold{fold} best tree-DP oracle PQ {best['pq']:.4f} @tau={best['tau']:.2f}; "
            f"tau=0.25 PQ {fixed.get('pq', float('nan')):.4f}; "
            f"nodes {result['nodes']} hit {result['gt_oracle_hit_rate']:.3f}",
            flush=True,
        )
    payload = {"elapsed_sec": time.time() - started, "target": "mean over records of best IoU, zero when <=0.5", "results": results}
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {args.out} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
