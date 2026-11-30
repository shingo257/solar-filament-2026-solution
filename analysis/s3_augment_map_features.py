"""Extract reference-style independent U-Net evidence for S2 tree nodes.

This combines the winner-style foreground/spine map blocks with compact
cross-view stability statistics.  It is parameterised by artifact and feature
prefix so independently trained U-Nets can be added without rebuilding the
base dataset.
"""

from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from s3_build_tree_dataset import add_map_features, component_bank, load_shard  # noqa: E402
from s3_augment_view_components import DEFAULT_ARTIFACT, DEFAULT_TREE  # noqa: E402

DEFAULT_OUT = Path("C:/work/solar_counterfactual/s3_independent_map_features.pkl")


def add_cross_view_features(
    feats: dict,
    prefix: str,
    foreground: np.ndarray,
    spine: np.ndarray,
    views: np.ndarray,
    mask_crop: np.ndarray,
    y0: int,
    x0: int,
) -> None:
    """Add compact foreground/spine cross-view stability statistics."""
    ys_local, xs_local = np.nonzero(mask_crop)
    ys = ys_local + int(y0)
    xs = xs_local + int(x0)
    names = (
        "simple_fg_mean",
        "simple_fg_peak",
        "simple_fg_frac50",
        "simple_fg_prob_sum",
        "simple_spine_mean",
        "simple_spine_peak",
        "simple_spine_frac10",
        "view_fg_mean_avg",
        "view_fg_mean_std",
        "view_fg_mean_min",
        "view_fg_mean_max",
        "view_fg_frac50_avg",
        "view_fg_frac50_std",
        "view_fg_frac50_min",
        "view_spine_mean_avg",
        "view_spine_mean_std",
        "view_spine_mean_max",
    )
    if ys.size == 0:
        feats.update({prefix + name: float("nan") for name in names})
        return
    fg_values = foreground[ys, xs]
    spine_values = spine[ys, xs]
    view_fg = views[:, 0][:, ys, xs].astype(np.float32) * np.float32(1.0 / 255.0)
    view_spine = views[:, 1][:, ys, xs].astype(np.float32) * np.float32(1.0 / 255.0)
    per_view_fg_mean = view_fg.mean(axis=1)
    per_view_fg_frac50 = (view_fg >= 0.5).mean(axis=1)
    per_view_spine_mean = view_spine.mean(axis=1)
    values = {
        "simple_fg_mean": float(fg_values.mean()),
        "simple_fg_peak": float(fg_values.max()),
        "simple_fg_frac50": float((fg_values >= 0.5).mean()),
        "simple_fg_prob_sum": float(fg_values.sum()),
        "simple_spine_mean": float(spine_values.mean()),
        "simple_spine_peak": float(spine_values.max()),
        "simple_spine_frac10": float((spine_values >= 0.1).mean()),
        "view_fg_mean_avg": float(per_view_fg_mean.mean()),
        "view_fg_mean_std": float(per_view_fg_mean.std()),
        "view_fg_mean_min": float(per_view_fg_mean.min()),
        "view_fg_mean_max": float(per_view_fg_mean.max()),
        "view_fg_frac50_avg": float(per_view_fg_frac50.mean()),
        "view_fg_frac50_std": float(per_view_fg_frac50.std()),
        "view_fg_frac50_min": float(per_view_fg_frac50.min()),
        "view_spine_mean_avg": float(per_view_spine_mean.mean()),
        "view_spine_mean_std": float(per_view_spine_mean.std()),
        "view_spine_mean_max": float(per_view_spine_mean.max()),
    }
    feats.update({prefix + key: value for key, value in values.items()})


def process_image(job):
    fold, shard_path, cache_path, prefix = job
    payload = load_shard(Path(shard_path))
    nodes = payload["nodes"]
    stem = payload["file"]
    with np.load(cache_path) as cache:
        mean_map = cache["mean"].astype(np.float32) / 255.0
        views = cache["views"]
    fg_banks = component_bank(mean_map[0])
    spine_banks = component_bank(mean_map[1])
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    rows = []
    for node in nodes:
        x, y, bw, bh = [int(v) for v in node["bbox"]]
        full_mask = mask_utils.decode(node["rle"]).astype(bool)
        mask = full_mask[y : y + bh, x : x + bw]
        area = max(float(node["area"]), 1.0)
        margin = 14
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(2048, x + bw + margin), min(2048, y + bh + margin)
        mask_crop = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        sy0, sx0 = y - y0, x - x0
        sy1, sx1 = min(mask_crop.shape[0], sy0 + bh), min(mask_crop.shape[1], sx0 + bw)
        if sy0 < mask_crop.shape[0] and sx0 < mask_crop.shape[1] and sy1 > sy0 and sx1 > sx0:
            mask_crop[sy0:sy1, sx0:sx1] = mask[: sy1 - sy0, : sx1 - sx0]
        if int(mask_crop.sum()) == 0:
            y0, x0, y1, x1 = y, x, y + bh, x + bw
            mask_crop = mask
        ring = cv2.dilate(mask_crop.astype(np.uint8), ring_kernel).astype(bool) & ~mask_crop.astype(bool)
        fg_crop = mean_map[0, y0:y1, x0:x1]
        spine_crop = mean_map[1, y0:y1, x0:x1]
        fg_bank_crop = {key: (labels[y0:y1, x0:x1], areas) for key, (labels, areas) in fg_banks.items()}
        spine_bank_crop = {key: (labels[y0:y1, x0:x1], areas) for key, (labels, areas) in spine_banks.items()}
        feats = {"fold": int(fold), "file": stem, "node_index": int(node["index"])}
        add_map_features(feats, f"{prefix}fgmap", fg_crop, mask_crop.astype(bool), ring, fg_bank_crop, area)
        add_map_features(feats, f"{prefix}spinemap", spine_crop, mask_crop.astype(bool), ring, spine_bank_crop, area)
        del full_mask
        add_cross_view_features(feats, prefix, mean_map[0], mean_map[1], views, mask_crop.astype(bool), y0, x0)
        rows.append(feats)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-root", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prefix", default="ev2_")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    args = parser.parse_args()
    started = time.time()
    jobs = []
    for fold in args.folds:
        for shard in sorted((args.tree_root / f"fold{fold}").glob("*.pkl.gz")):
            stem = shard.name[:-len(".pkl.gz")]
            cache = args.artifact_root / "view_cache" / f"fold{fold}" / f"{stem}.npz"
            jobs.append((fold, shard, cache, args.prefix))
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
