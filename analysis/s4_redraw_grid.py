"""Evaluate several full-resolution boundary redraw variants for learned S3 tree selections.

This implements the reference redraw rule: keep the core, redraw a thin boundary
band from the continuous foreground probability map, and blend the original
area with the map-supported area before choosing the strongest band pixels.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_private_testset import load_gt
from s2_tree_oracle import TRAIN_ANN, official_score
from solar_filament.pipeline.component_tree import select_antichain_forest
from solar_filament.pipeline.rle import crop_rle_counts

DEFAULT_TREE = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense")
DEFAULT_ARTIFACT = Path("G:/マイドライブ/solar_filament_v30/artifacts/s1_probmap/extracted/s1_output")
DEFAULT_SCORES = Path("C:/work/solar_counterfactual/s3_scores_shell.pkl")
SHIFT_DY = -0.25
AREA_WEIGHT = 0.5
AREA_CLIP = (0.8, 1.25)
AREA_LEVEL = 0.5


def load_shard(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def shifted(p: np.ndarray, dy=SHIFT_DY, dx=0.0) -> np.ndarray:
    if not dx and not dy:
        return p
    return cv2.warpAffine(
        p,
        np.float32([[1, 0, dx], [0, 1, dy]]),
        (p.shape[1], p.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def redraw(mask: np.ndarray, probability: np.ndarray, radius: int = 2, dy=SHIFT_DY, weight=AREA_WEIGHT) -> np.ndarray:
    """Redraw a 2048x2048 uint8 mask within ``radius`` pixels of its boundary."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return mask
    pad = radius + 8
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, 2048)
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, 2048)
    m = np.ascontiguousarray(mask[y0:y1, x0:x1])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    core = cv2.erode(m, kernel).astype(bool)
    outer = cv2.dilate(m, kernel).astype(bool)
    band = outer & ~core
    p = shifted(np.ascontiguousarray(probability[y0:y1, x0:x1], dtype=np.float32) / 255.0, dy)
    area = float(m.sum())
    area_u = float((((p > AREA_LEVEL) & outer) | core).sum())
    target = int(round(float(np.clip(area_u / max(area, 1.0), *AREA_CLIP)) ** weight * area))
    need = target - int(core.sum())
    new = core.copy()
    values = p[band]
    if need >= len(values):
        new = outer
    elif need > 0:
        new[band] = values >= np.partition(values, len(values) - need)[len(values) - need]
    out = mask.copy()
    out[y0:y1, x0:x1] = new.astype(np.uint8)
    return out


def encode_sparse(mask: np.ndarray) -> dict:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    counts = crop_rle_counts(mask[y0:y1, x0:x1].astype(np.uint8), x0, y0, 2048, 2048)
    return mask_utils.frPyObjects({"size": [2048, 2048], "counts": counts}, 2048, 2048)


def redraw_variant(mask: np.ndarray, probability: np.ndarray, labels: np.ndarray, label_areas: np.ndarray, radius: int, weight: float, area_mode: str, dy=SHIFT_DY) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return mask
    pad = radius + 8
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, 2048)
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, 2048)
    m = np.ascontiguousarray(mask[y0:y1, x0:x1])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    core = cv2.erode(m, kernel).astype(bool)
    outer = cv2.dilate(m, kernel).astype(bool)
    band = outer & ~core
    p = shifted(np.ascontiguousarray(probability[y0:y1, x0:x1], dtype=np.float32) / 255.0, dy)
    area = float(m.sum())
    if area_mode == "component":
        ids, counts = np.unique(labels[y0:y1, x0:x1][m.astype(bool)], return_counts=True)
        keep = ids > 0
        if keep.any():
            component_id = int(ids[keep][np.argmax(counts[keep])])
            area_u = float(label_areas[component_id])
        else:
            area_u = float((((p > AREA_LEVEL) & outer) | core).sum())
    else:
        area_u = float((((p > AREA_LEVEL) & outer) | core).sum())
    target = int(round(float(np.clip(area_u / max(area, 1.0), *AREA_CLIP)) ** weight * area))
    need = target - int(core.sum())
    new = core.copy()
    values = p[band]
    if need >= len(values):
        new = outer
    elif need > 0:
        new[band] = values >= np.partition(values, len(values) - need)[len(values) - need]
    out = mask.copy()
    out[y0:y1, x0:x1] = new.astype(np.uint8)
    return out


def process_image(job):
    fold, shard_path, cache_path, score_rows, tau, _radius = job
    payload = load_shard(Path(shard_path))
    nodes = payload["nodes"]
    stem = payload["file"]
    scores = np.zeros(len(nodes), dtype=np.float64)
    for node_index, score in score_rows:
        scores[int(node_index)] = score
    children = [list(n["children"]) for n in nodes]
    roots = [n["index"] for n in nodes if int(n["parent"]) < 0]
    selected = select_antichain_forest(children, roots, scores, tau=tau)
    entries = sorted(((int(i), float(scores[i])) for i in selected), key=lambda x: -x[1])
    probability = np.load(cache_path)["mean"][0]
    _n, labels, stats, _cent = cv2.connectedComponentsWithStats((probability > 127).astype(np.uint8), connectivity=8)
    label_areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    variants = {
        "band_r2_w05": (2, 0.5, "band"),
        "comp_r2_w05": (2, 0.5, "component"),
        "comp_r4_w05": (4, 0.5, "component"),
        "comp_r4_w10": (4, 1.0, "component"),
        "comp_r6_w05": (6, 0.5, "component"),
    }
    raw = []
    redrawn = {name: [] for name in variants}
    painted = {name: np.zeros((2048, 2048), dtype=bool) for name in variants}
    for node_index, _score in entries:
        mask = mask_utils.decode(nodes[node_index]["rle"]).astype(np.uint8)
        raw.append(encode_sparse(mask))
        for name, (radius, weight, area_mode) in variants.items():
            rm = redraw_variant(mask, probability, labels, label_areas, radius, weight, area_mode)
            clipped = rm.astype(bool) & ~painted[name]
            painted[name] |= clipped
            if clipped.any():
                redrawn[name].append(encode_sparse(clipped.astype(np.uint8)))
    return fold, stem, raw, redrawn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-root", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--tau", type=float, default=0.25)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("analysis/s4_redraw_grid_results.json"))
    args = parser.parse_args()
    started = time.time()
    score_df = pickle.load(open(args.scores, "rb"))
    jobs = []
    for fold in (0, 2):
        fold_scores = score_df[score_df.fold == fold]
        for shard in sorted((args.tree_root / f"fold{fold}").glob("*.pkl.gz")):
            stem = shard.name[:-len(".pkl.gz")]
            part = fold_scores[fold_scores.file == stem]
            rows = list(zip(part.node_index.to_numpy(), part.score.to_numpy()))
            cache = args.artifact_root / "view_cache" / f"fold{fold}" / f"{stem}.npz"
            jobs.append((fold, shard, cache, rows, args.tau, args.radius))
    if args.limit:
        jobs = jobs[: args.limit]
    raw_map = {(0, None): None}
    raw_predictions = {0: {}, 2: {}}
    variant_names = ["band_r2_w05", "comp_r2_w05", "comp_r4_w05", "comp_r4_w10", "comp_r6_w05"]
    redraw_predictions = {name: {0: {}, 2: {}} for name in variant_names}
    if args.workers <= 1:
        iterable = []
        for job in jobs:
            iterable.append(process_image(job))
    else:
        iterable = []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_image, job) for job in jobs]
            for done, future in enumerate(as_completed(futures), 1):
                iterable.append(future.result())
                if done % 50 == 0 or done == len(jobs):
                    print(f"{done}/{len(jobs)} images elapsed={time.time()-started:.1f}s", flush=True)
    for fold, stem, raw, red in iterable:
        raw_predictions[fold][stem] = raw
        for name in variant_names:
            redraw_predictions[name][fold][stem] = red[name]
    gt = load_gt(TRAIN_ANN)
    results = {"tau": args.tau, "variants": variant_names, "folds": {}}
    for fold in (0, 2):
        fold_gt = {stem: gt[stem] for stem in raw_predictions[fold]}
        raw_score = official_score(raw_predictions[fold], fold_gt)
        results["folds"][str(fold)] = {"raw": raw_score, "redraw": {}}
        print(f"fold{fold} raw {raw_score['pq']:.4f}/{raw_score['sq']:.4f}", flush=True)
        for name in variant_names:
            redraw_score = official_score(redraw_predictions[name][fold], fold_gt)
            results["folds"][str(fold)]["redraw"][name] = redraw_score
            print(f"fold{fold} {name} {redraw_score['pq']:.4f}/{redraw_score['sq']:.4f}/{redraw_score['rq']:.4f}", flush=True)
    results["elapsed_sec"] = time.time() - started
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {args.out} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
