"""Extract per-view connected-component stability features for S2 tree nodes.

Unlike mean-probability view statistics, these features ask whether each D4 view
contains a discrete foreground component with the same shape as the candidate.
This is closer to the winner's instance-level cross-view evidence.
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

DEFAULT_TREE = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense")
DEFAULT_ARTIFACT = Path("G:/マイドライブ/solar_filament_v30/artifacts/s1_probmap/extracted/s1_output")
DEFAULT_OUT = Path("C:/work/solar_counterfactual/s3_view_component_features.pkl")


def load_shard(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def aggregate(values: np.ndarray, prefix: str, out: dict) -> None:
    out[f"{prefix}_mean"] = float(values.mean())
    out[f"{prefix}_min"] = float(values.min())
    out[f"{prefix}_max"] = float(values.max())
    out[f"{prefix}_std"] = float(values.std())
    out[f"{prefix}_drop"] = float(values.mean() - values.min())


def process_image(job):
    fold, shard_path, cache_path, channel, threshold, prefix = job
    payload = load_shard(Path(shard_path))
    nodes = payload["nodes"]
    stem = payload["file"]
    views = np.load(cache_path)["views"]
    per_view = []
    for view_index in range(8):
        binary = (views[view_index, channel] > int(round(threshold * 255))).astype(np.uint8)
        _n, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        per_view.append((labels, stats[:, cv2.CC_STAT_AREA].astype(np.float64)))
    rows = []
    for node in nodes:
        mask = mask_utils.decode(node["rle"])
        ys, xs = np.nonzero(mask)
        area = max(float(len(ys)), 1.0)
        iou = np.zeros(8, dtype=np.float64)
        cover_node = np.zeros(8, dtype=np.float64)
        cover_comp = np.zeros(8, dtype=np.float64)
        area_ratio = np.zeros(8, dtype=np.float64)
        both50 = np.zeros(8, dtype=np.float64)
        inside_mean = np.zeros(8, dtype=np.float64)
        inside_support50 = np.zeros(8, dtype=np.float64)
        ring_mean = np.zeros(8, dtype=np.float64)
        ring_diff = np.zeros(8, dtype=np.float64)
        ring_support = np.zeros(8, dtype=np.float64)
        pad = 16
        y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, 2048)
        x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, 2048)
        mask_crop = mask[y0:y1, x0:x1].astype(bool)
        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        ring = cv2.dilate(mask_crop.astype(np.uint8), ring_kernel).astype(bool) & ~mask_crop
        for view_index, (labels, comp_areas) in enumerate(per_view):
            fg_crop = views[view_index, channel, y0:y1, x0:x1].astype(np.float32) / 255.0
            inside_values = fg_crop[mask_crop]
            inside_mean[view_index] = inside_values.mean()
            inside_support50[view_index] = (inside_values > 0.5).mean()
            ring_values = fg_crop[ring]
            if ring_values.size:
                ring_mean[view_index] = ring_values.mean()
                ring_support[view_index] = (ring_values > 0.5).mean()
                ring_diff[view_index] = inside_values.mean() - ring_values.mean()
            ids, counts = np.unique(labels[ys, xs], return_counts=True)
            keep = ids > 0
            if not keep.any():
                continue
            ids = ids[keep]
            counts = counts[keep]
            best = int(np.argmax(counts))
            inter = float(counts[best])
            comp_area = float(comp_areas[int(ids[best])])
            union = max(area + comp_area - inter, 1.0)
            iou[view_index] = inter / union
            cover_node[view_index] = inter / area
            cover_comp[view_index] = inter / max(comp_area, 1.0)
            area_ratio[view_index] = comp_area / area
            both50[view_index] = float(cover_node[view_index] > 0.5 and cover_comp[view_index] > 0.5)
        feats = {
            "fold": int(fold),
            "file": stem,
            "node_index": int(node["index"]),
            f"{prefix}_hits_iou10": float((iou > 0.1).sum()),
            f"{prefix}_hits_iou25": float((iou > 0.25).sum()),
            f"{prefix}_hits_iou50": float((iou > 0.5).sum()),
            f"{prefix}_hits_both50": float(both50.sum()),
        }
        aggregate(inside_mean, f"{prefix}_inside_mean", feats)
        aggregate(inside_support50, f"{prefix}_inside_support50", feats)
        aggregate(iou, f"{prefix}_iou", feats)
        aggregate(cover_node, f"{prefix}_cover_node", feats)
        aggregate(cover_comp, f"{prefix}_cover_comp", feats)
        aggregate(area_ratio, f"{prefix}_area_ratio", feats)
        aggregate(ring_mean, f"{prefix}_ring_mean", feats)
        aggregate(ring_diff, f"{prefix}_ring_diff", feats)
        aggregate(ring_support, f"{prefix}_ring_support", feats)
        rows.append(feats)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-root", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--prefix", default="vc")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    args = parser.parse_args()
    started = time.time()
    jobs = []
    for fold in args.folds:
        for shard in sorted((args.tree_root / f"fold{fold}").glob("*.pkl.gz")):
            stem = shard.name[:-len(".pkl.gz")]
            cache = args.artifact_root / "view_cache" / f"fold{fold}" / f"{stem}.npz"
            jobs.append((fold, shard, cache, args.channel, args.threshold, args.prefix))
    if args.limit:
        jobs = jobs[: args.limit]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_image, job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if done % 25 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} images elapsed={time.time()-started:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(df, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {args.out} rows={len(df)} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
