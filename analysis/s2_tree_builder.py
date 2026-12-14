"""S2: build nested component-tree candidates from S1 probability-map caches.

The builder is deliberately CPU-only and embarrassingly parallel by image.  It
uses the repository's v80 multi-threshold component tree (8-connectivity,
small-crop mask storage) and writes one gzip pickle shard per image.  The
oracle/evaluation step streams those shards, so the full candidate pool never
needs to coexist as dense full-image masks.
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

import numpy as np
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from solar_filament.pipeline.component_tree import build_component_tree
from solar_filament.pipeline.rle import crop_rle_counts

IMAGE_SHAPE = (2048, 2048)
S2_LEVELS = tuple(round(0.05 + 0.05 * index, 2) for index in range(18))
DEFAULT_ARTIFACT = Path("G:/\u30de\u30a4\u30c9\u30e9\u30a4\u30d6/solar_filament_v30/artifacts/s1_probmap/extracted/s1_output")
DEFAULT_OUT = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense")
BUILDER_VERSION = "s2-leveltree-v1"


def _subtree_stats(tree) -> tuple[np.ndarray, np.ndarray]:
    """(maximum descendant level index, descendant count) for every node."""
    count = len(tree.nodes)
    max_level = np.asarray([node.level_index for node in tree.nodes], dtype=np.int16)
    descendants = np.zeros(count, dtype=np.int32)
    for index in range(count - 1, -1, -1):
        node = tree.nodes[index]
        for child in node.children:
            max_level[index] = max(max_level[index], max_level[child])
            descendants[index] += 1 + descendants[child]
    return max_level, descendants


def extract_image(args) -> dict:
    """Build and serialise the component-tree candidates for one image."""
    fold, cache_path, out_path, levels, min_area, merge_ratio = args
    cache_path = Path(cache_path)
    out_path = Path(out_path)
    if out_path.exists():
        return {"file": cache_path.stem, "fold": fold, "cached": True, "nodes": -1}
    packed = np.load(cache_path)
    probability = packed["mean"][0].astype(np.float32) / 255.0
    tree = build_component_tree(
        probability,
        levels=levels,
        min_area=min_area,
        merge_ratio=merge_ratio,
    )
    max_level, descendants = _subtree_stats(tree)
    rows = []
    for node in tree.nodes:
        x0, y0, x1, y1 = node.bbox
        prob_patch = probability[y0:y1, x0:x1]
        values = prob_patch[node.mask]
        bbox_w = x1 - x0
        bbox_h = y1 - y0
        ys, xs = np.nonzero(node.mask)
        cx = float((xs.mean() + x0) / IMAGE_SHAPE[1])
        cy = float((ys.mean() + y0) / IMAGE_SHAPE[0])
        counts = crop_rle_counts(node.mask, x0, y0, IMAGE_SHAPE[0], IMAGE_SHAPE[1])
        rle = mask_utils.frPyObjects({"size": list(IMAGE_SHAPE), "counts": counts}, *IMAGE_SHAPE)
        rows.append(
            {
                "index": node.index,
                "level_index": node.level_index,
                "level_frac": float(node.level_index / max(len(levels) - 1, 1)),
                "threshold": float(node.threshold),
                "parent": node.parent,
                "children": list(node.children),
                "area": int(node.area),
                "log_area": float(np.log10(max(node.area, 1))),
                "bbox": [int(x0), int(y0), int(bbox_w), int(bbox_h)],
                "aspect": float(max(bbox_w, bbox_h) / max(1, min(bbox_w, bbox_h))),
                "extent": float(node.area / max(1, bbox_w * bbox_h)),
                "centroid": [cx, cy],
                "cent_r": float(np.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2)),
                "mean_p": float(values.mean()),
                "peak": float(values.max()),
                "mass": float(values.sum()),
                "prominence_upper": float(values.max() - node.threshold),
                "persistence": float((max_level[node.index] - node.level_index) / max(len(levels) - 1, 1)),
                "subtree_max_level": int(max_level[node.index]),
                "descendants": int(descendants[node.index]),
                "n_children": len(node.children),
                "rle": rle,
            }
        )
    payload = {
        "version": BUILDER_VERSION,
        "fold": fold,
        "file": cache_path.stem,
        "cache_sha256": None,
        "levels": list(levels),
        "min_area": min_area,
        "merge_ratio": merge_ratio,
        "nodes": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(out_path)
    return {"file": cache_path.stem, "fold": fold, "cached": False, "nodes": len(rows)}


def load_one(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--levels", type=float, nargs="+", default=list(S2_LEVELS))
    parser.add_argument("--min-area", type=int, default=20)
    parser.add_argument("--merge-ratio", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    jobs = []
    for fold in args.folds:
        cache_dir = args.artifact_root / "view_cache" / f"fold{fold}"
        files = sorted(cache_dir.glob("*.npz"))
        if args.limit:
            files = files[: args.limit]
        for path in files:
            jobs.append((fold, path, args.out / f"fold{fold}" / f"{path.stem}.pkl.gz", tuple(args.levels), args.min_area, args.merge_ratio))
    if not jobs:
        raise RuntimeError("no cache images found")
    started = time.time()
    results = []
    if args.workers <= 1:
        for job in jobs:
            results.append(extract_image(job))
            if len(results) % 25 == 0:
                print(f"built {len(results)}/{len(jobs)} elapsed={time.time()-started:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(extract_image, job): job for job in jobs}
            for future in as_completed(futures):
                results.append(future.result())
                if len(results) % 25 == 0 or len(results) == len(jobs):
                    print(f"built {len(results)}/{len(jobs)} elapsed={time.time()-started:.1f}s", flush=True)
    all_folds = sorted(int(path.name[len("fold"):]) for path in args.out.glob("fold*") if path.is_dir())
    total_images = 0
    total_nodes = 0
    for fold in all_folds:
        for shard in sorted((args.out / f"fold{fold}").glob("*.pkl.gz")):
            total_images += 1
            total_nodes += len(load_one(shard)["nodes"])
    manifest = {
        "version": BUILDER_VERSION,
        "artifact_root": str(args.artifact_root),
        "folds": all_folds,
        "levels": args.levels,
        "min_area": args.min_area,
        "merge_ratio": args.merge_ratio,
        "images": total_images,
        "nodes": total_nodes,
        "cached_images": sum(1 for row in results if row["cached"]),
        "last_run_folds": args.folds,
        "last_run_images": len(results),
        "elapsed_sec": time.time() - started,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
