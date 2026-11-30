"""Build the S3 learned-scoring dataset for S2 component-tree candidates.

Each row is one tree node.  In addition to the intrinsic tree features already
stored in the S2 shards, this script adds three evidence groups:

* D4 view evidence from the S1 foreground/spine probability volumes;
* detector agreement evidence from the honest v140 OOF detector caches;
* local intensity contrast evidence from the preprocessed solar disk image.

The target is the winner scorer convention: for each annotator record take the
best GT IoU only when it is above 0.5, zero otherwise, then average records.
"""

from __future__ import annotations

import argparse
import gzip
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
from s2_tree_oracle import TRAIN_ANN, score_nodes

V30 = Path("G:/マイドライブ/solar_filament_v30")
PREP = V30 / "preprocessed_v30_q96"
DET_BASE = V30 / "artifacts/v140_final_insurance/oof_caches"
DEFAULT_TREE = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense")
DEFAULT_ARTIFACT = V30 / "artifacts/s1_probmap/extracted/s1_output"
DEFAULT_OUT = Path("C:/work/solar_counterfactual/s3_tree_dataset.pkl")
DETS = ("prod", "yolo26", "sptal")

CACHE_NAMES = {
    ("prod", 0): "prod_f0_hflip_ab8810916e34.pkl",
    ("prod", 1): "prod_f1_hflip_44ba9381a575.pkl",
    ("prod", 2): "prod_f2_hflip_40ec31fd2c6a.pkl",
    ("yolo26", 0): "yolo26_f0_hflip_81981abf9b36.pkl",
    ("yolo26", 2): "yolo26_f2_hflip_0c8bb71f6ab4.pkl",
    ("sptal", 0): "sptal_best_f0_hflip_cce140bf6842.pkl",
    ("sptal", 2): "sptal_best_f2_hflip_d79a163925fa.pkl",
}


def load_shard(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def load_detector_cache(path: Path) -> dict:
    return {row[0]: row for row in pickle.load(open(path, "rb"))}


def detector_caches(fold: int) -> dict[str, dict]:
    """Load honest detector caches when they exist; otherwise use empty evidence.

    The v140 detector bank currently has honest OOF caches only for folds 0 and
    2.  Fold 1 rows must still be buildable for three-fold U-Net cross-fit, but
    detector-evidence models should either drop ``det_*`` features or treat the
    fold-1 zeroes as a missing-evidence control rather than as honest detections.
    """
    out = {}
    for det in DETS:
        name = CACHE_NAMES.get((det, fold))
        out[det] = load_detector_cache(DET_BASE / name) if name else {}
    return out


def ring_stats(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int, mask: np.ndarray, ring_width: int = 12):
    crop_h, crop_w = mask.shape
    m = mask.astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_width + 1, 2 * ring_width + 1))
    dil = cv2.dilate(m, kernel).astype(bool)
    ero = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool) if int(m.sum()) > 40 else mask
    ring = dil & ~m.astype(bool)
    inner = ero if int(ero.sum()) >= 10 else mask
    mi = float(gray[inner].mean())
    mr = float(gray[ring].mean()) if int(ring.sum()) >= 10 else mi
    return mi, mr


def tree_depths(nodes: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    depth = np.zeros(len(nodes), dtype=np.int16)
    siblings = np.zeros(len(nodes), dtype=np.int16)
    for row in nodes:
        parent = int(row["parent"])
        if parent >= 0:
            depth[row["index"]] = depth[parent] + 1
            siblings[row["index"]] = len(nodes[parent]["children"]) - 1
    return depth, siblings


def _feature_from_views(values: np.ndarray, prefix: str, out: dict) -> None:
    out[f"{prefix}_mean"] = float(values.mean())
    out[f"{prefix}_min"] = float(values.min())
    out[f"{prefix}_max"] = float(values.max())
    out[f"{prefix}_std"] = float(values.std())


def disk_stats(gray: np.ndarray) -> tuple[float, float]:
    """Mean/std inside the solar disk, following the reference scorer."""
    h, w = gray.shape
    yy, xx = np.ogrid[:h, :w]
    disk = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 < 900**2
    values = gray[disk].astype(np.float32)
    return float(values.mean()), float(values.std()) + 1e-6


def component_bank(probability: np.ndarray) -> dict:
    """Connected-component label/area banks at the reference 0.5/0.25 levels."""
    out = {}
    for key, threshold in (("50", 0.5), ("25", 0.25)):
        _n, labels, stats, _centroids = cv2.connectedComponentsWithStats(
            (probability > threshold).astype(np.uint8), connectivity=8
        )
        out[key] = (labels, stats[:, cv2.CC_STAT_AREA].astype(np.float32))
    return out


def add_map_features(feats: dict, prefix: str, prob_crop: np.ndarray, mask: np.ndarray, ring: np.ndarray, banks: dict, area: float) -> None:
    """Reference-style evidence of a probability map inside/around one candidate."""
    values = prob_crop[mask]
    if values.size:
        feats[f"{prefix}_pb_mean"] = float(values.mean())
        feats[f"{prefix}_pb_std"] = float(values.std())
        feats[f"{prefix}_pb_p10"] = float(np.percentile(values, 10))
        feats[f"{prefix}_pb_frac50"] = float((values > 0.5).mean())
        feats[f"{prefix}_pb_frac25"] = float((values > 0.25).mean())
    ring_values = prob_crop[ring]
    feats[f"{prefix}_ring_mean"] = float(ring_values.mean()) if ring_values.size else 0.0
    feats[f"{prefix}_ring_max"] = float(ring_values.max()) if ring_values.size else 0.0
    for key in ("50", "25"):
        labels, areas = banks[key]
        ids, counts = np.unique(labels[mask], return_counts=True)
        keep = ids > 0
        total = float(areas[ids[keep]].sum()) if np.any(keep) else 0.0
        feats[f"{prefix}_comp{key}_ratio"] = float(total / area) if total else 0.0
        if key == "50":
            feats[f"{prefix}_comp{key}_n"] = float(np.sum(keep))
        feats[f"{prefix}_comp{key}_cover"] = float(counts[keep].sum() / total) if total else 0.0


def extract_image(job) -> list[dict]:
    (fold, tree_path, cache_path, det_payload, gray_path, records) = job
    payload = load_shard(Path(tree_path))
    nodes = payload["nodes"]
    stem = payload["file"]
    if not nodes:
        return []
    packed = np.load(cache_path)
    views = packed["views"]
    mean_map = packed["mean"].astype(np.float32) / 255.0
    gray = cv2.imdecode(np.fromfile(gray_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"cannot read {gray_path}")
    grayf = gray.astype(np.float32)
    image_std = float(grayf.std()) + 1e-6
    disk_mean, disk_std = disk_stats(grayf)
    fg_banks = component_bank(mean_map[0])
    spine_banks = component_bank(mean_map[1])
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    node_rles = [row["rle"] for row in nodes]
    target, _gt_best, raw_mean_target = score_nodes(records, nodes)

    det_rows = []
    for det_index, det in enumerate(DETS):
        row = det_payload[det].get(stem) or det_payload[det].get(stem + ".jpeg")
        if row is None:
            continue
        for prop_index in range(len(row[1])):
            det_rows.append((det_index, float(row[1][prop_index]), row[4][prop_index]))
    det_rles = [r[2] for r in det_rows]
    if det_rles:
        det_iou = np.asarray(mask_utils.iou(node_rles, det_rles, [0] * len(det_rles)), dtype=np.float32)
        det_area = np.asarray([mask_utils.area(r) for r in det_rles], dtype=np.float32)
    else:
        det_iou = np.zeros((len(nodes), 0), dtype=np.float32)
        det_area = np.zeros(0, dtype=np.float32)
    det_conf = np.asarray([r[1] for r in det_rows], dtype=np.float32)
    det_family = np.asarray([r[0] for r in det_rows], dtype=np.int16)
    node_area = np.asarray([r["area"] for r in nodes], dtype=np.float32)

    depth, siblings = tree_depths(nodes)
    n_roots = sum(1 for r in nodes if int(r["parent"]) < 0)
    mean_p_arr = np.asarray([r["mean_p"] for r in nodes], dtype=np.float32)
    mass_arr = np.asarray([r["mass"] for r in nodes], dtype=np.float32)
    mean_order = np.argsort(-mean_p_arr)
    mean_rank = np.empty(len(nodes), dtype=np.float32)
    mean_rank[mean_order] = np.arange(len(nodes), dtype=np.float32) / max(len(nodes) - 1, 1)
    area_order = np.argsort(-node_area)
    area_rank = np.empty(len(nodes), dtype=np.float32)
    area_rank[area_order] = np.arange(len(nodes), dtype=np.float32) / max(len(nodes) - 1, 1)
    n_strong = float((mean_p_arr > 0.5).sum())
    rows = []
    for index, node in enumerate(nodes):
        x, y, bw, bh = [int(v) for v in node["bbox"]]
        full_mask = mask_utils.decode(node["rle"]).astype(bool)
        mask = full_mask[y : y + bh, x : x + bw]
        del full_mask
        area = max(float(node["area"]), 1.0)

        fg_mean_views = np.zeros(8, dtype=np.float32)
        fg_support_views = np.zeros(8, dtype=np.float32)
        spine_mean_views = np.zeros(8, dtype=np.float32)
        spine_support_views = np.zeros(8, dtype=np.float32)
        for view_index in range(8):
            fg_vals = views[view_index, 0, y : y + bh, x : x + bw].astype(np.float32)[mask] / 255.0
            sp_vals = views[view_index, 1, y : y + bh, x : x + bw].astype(np.float32)[mask] / 255.0
            fg_mean_views[view_index] = fg_vals.mean()
            fg_support_views[view_index] = (fg_vals > 0.5).mean()
            spine_mean_views[view_index] = sp_vals.mean()
            spine_support_views[view_index] = (sp_vals > 0.5).mean()

        margin = 14
        xx0, yy0 = max(0, x - margin), max(0, y - margin)
        xx1, yy1 = min(gray.shape[1], x + bw + margin), min(gray.shape[0], y + bh + margin)
        gray_crop = grayf[yy0:yy1, xx0:xx1]
        mask_crop = np.zeros_like(gray_crop, dtype=bool)
        sy0, sx0 = y - yy0, x - xx0
        sy1, sx1 = min(gray_crop.shape[0], sy0 + bh), min(gray_crop.shape[1], sx0 + bw)
        if sy0 < gray_crop.shape[0] and sx0 < gray_crop.shape[1] and sy1 > sy0 and sx1 > sx0:
            mask_crop[sy0:sy1, sx0:sx1] = mask[: sy1 - sy0, : sx1 - sx0]
        if int(mask_crop.sum()) == 0:
            yy0, xx0, yy1, xx1 = y, x, y + bh, x + bw
            mask_crop = mask
            gray_crop = grayf[yy0:yy1, xx0:xx1]
        int_inside, int_ring = ring_stats(gray_crop, x, y, x + bw, y + bh, mask_crop.astype(bool))

        ys, xs = np.nonzero(mask_crop)
        if len(ys) > 2:
            eig = np.sort(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64))))[::-1]
        else:
            eig = np.asarray([1.0, 1.0])
        major = float(4.0 * np.sqrt(max(eig[0], 1e-6)))
        minor = float(4.0 * np.sqrt(max(eig[1], 1e-6)))
        ring = cv2.dilate(mask_crop.astype(np.uint8), ring_kernel).astype(bool) & ~mask_crop.astype(bool)
        fg_crop = mean_map[0, yy0:yy1, xx0:xx1]
        spine_crop = mean_map[1, yy0:yy1, xx0:xx1]
        fg_bank_crop = {key: (labels[yy0:yy1, xx0:xx1], areas) for key, (labels, areas) in fg_banks.items()}
        spine_bank_crop = {key: (labels[yy0:yy1, xx0:xx1], areas) for key, (labels, areas) in spine_banks.items()}

        ious = det_iou[index] if det_iou.shape[1] else np.zeros(0, dtype=np.float32)
        if ious.size:
            inter = ious * (node_area[index] + det_area) / (1.0 + ious)
            cover_node = inter / node_area[index]
            cover_det = inter / np.maximum(det_area, 1.0)
        else:
            cover_node = np.zeros(0, dtype=np.float32)
            cover_det = np.zeros(0, dtype=np.float32)

        feats = {
            "fold": int(fold), "file": stem, "node_index": int(node["index"]),
            "target": float(target[index]), "raw_mean_target": float(raw_mean_target[index]),
            "level_index": int(node["level_index"]), "level_frac": float(node["level_frac"]),
            "threshold": float(node["threshold"]), "area": float(node["area"]),
            "log_area": float(node["log_area"]), "bbox_x": float(x), "bbox_y": float(y),
            "bbox_w": float(bw), "bbox_h": float(bh), "aspect": float(node["aspect"]),
            "extent": float(node["extent"]), "centroid_x": float(node["centroid"][0]),
            "centroid_y": float(node["centroid"][1]), "cent_r": float(node["cent_r"]),
            "mean_p": float(node["mean_p"]), "peak": float(node["peak"]),
            "mass": float(node["mass"]), "mass_density": float(node["mass"] / area),
            "prominence_upper": float(node["prominence_upper"]),
            "persistence": float(node["persistence"]),
            "subtree_max_level": float(node["subtree_max_level"]),
            "descendants": float(node["descendants"]), "n_children": float(node["n_children"]),
            "depth": float(depth[index]), "n_siblings": float(siblings[index]),
            "is_leaf": float(len(node["children"]) == 0),
            "is_root": float(int(node["parent"]) < 0),
            "image_nodes": float(len(nodes)), "image_roots": float(n_roots),
            "image_mean_fg": float(mean_map[0].mean()),
            "int_inside": int_inside, "int_ring": int_ring,
            "int_diff": int_ring - int_inside,
            "int_contrast": (int_ring - int_inside) / image_std,
        }
        parent_index = int(node["parent"])
        child_indices = [int(c) for c in node["children"]]
        parent_area_ratio = float(area / max(node_area[parent_index], 1.0)) if parent_index >= 0 else 1.0
        parent_mean_drop = float(mean_p_arr[parent_index] - node["mean_p"]) if parent_index >= 0 else 0.0
        child_area_ratio = float(max((node_area[c] for c in child_indices), default=0.0) / area)
        child_mean_gain = float(max((mean_p_arr[c] for c in child_indices), default=0.0) - node["mean_p"])
        feats.update(
            {
                "shape_major": major,
                "shape_minor": minor,
                "shape_elong": float(major / max(minor, 1e-3)),
                "shape_major_norm": float(major / np.sqrt(area)),
                "shape_minor_norm": float(minor / np.sqrt(area)),
                "mean_rank": float(mean_rank[index]),
                "area_rank": float(area_rank[index]),
                "image_n_strong": n_strong,
                "parent_area_ratio": parent_area_ratio,
                "parent_mean_drop": parent_mean_drop,
                "child_area_ratio": child_area_ratio,
                "child_mean_gain": child_mean_gain,
                "int_inside_norm": float((int_inside - disk_mean) / disk_std),
                "int_ring_norm": float((int_ring - disk_mean) / disk_std),
                "ring_contrast_norm": float((int_ring - int_inside) / disk_std),
            }
        )
        add_map_features(feats, "fgmap", fg_crop, mask_crop.astype(bool), ring, fg_bank_crop, area)
        add_map_features(feats, "spinemap", spine_crop, mask_crop.astype(bool), ring, spine_bank_crop, area)
        _feature_from_views(fg_mean_views, "view_fg_mean", feats)
        _feature_from_views(fg_support_views, "view_fg_support", feats)
        _feature_from_views(spine_mean_views, "view_spine_mean", feats)
        _feature_from_views(spine_support_views, "view_spine_support", feats)
        feats["view_fg_mean_cv"] = float(fg_mean_views.std() / (fg_mean_views.mean() + 1e-6))
        feats["view_spine_mean_cv"] = float(spine_mean_views.std() / (spine_mean_views.mean() + 1e-6))
        feats["view_fg_mean_drop"] = float(fg_mean_views.mean() - fg_mean_views.min())
        feats["view_spine_fg_ratio"] = float(spine_mean_views.mean() / (fg_mean_views.mean() + 1e-6))

        family_hits25 = family_hits45 = 0
        for det_index, det in enumerate(DETS):
            sel = det_family == det_index
            prefix = f"det_{det}"
            if np.any(sel):
                di, cn, cd, cf = ious[sel], cover_node[sel], cover_det[sel], det_conf[sel]
                best = int(np.argmax(di))
                feats[f"{prefix}_max_iou"] = float(di[best])
                feats[f"{prefix}_max_cover_node"] = float(cn.max())
                feats[f"{prefix}_max_cover_det"] = float(cd.max())
                feats[f"{prefix}_conf_at_max_iou"] = float(cf[best])
                feats[f"{prefix}_max_conf_x_cover"] = float((cf * cn).max())
                feats[f"{prefix}_max_iou_x_conf"] = float((di * cf).max())
                feats[f"{prefix}_best_conf_iou50"] = float(np.where(di > 0.5, cf, 0.0).max())
                feats[f"{prefix}_hits_iou25"] = float((di > 0.25).sum())
                feats[f"{prefix}_hits_iou30"] = float((di > 0.3).sum())
                feats[f"{prefix}_hits_iou45"] = float((di > 0.45).sum())
                family_hits25 += int(di.max() > 0.25)
                family_hits45 += int(di.max() > 0.45)
            else:
                for suffix in ("max_iou", "max_cover_node", "max_cover_det", "conf_at_max_iou", "max_conf_x_cover", "max_iou_x_conf", "best_conf_iou50", "hits_iou25", "hits_iou30", "hits_iou45"):
                    feats[f"{prefix}_{suffix}"] = 0.0
        feats["det_family_hits_iou25"] = float(family_hits25)
        feats["det_family_hits_iou45"] = float(family_hits45)
        feats["det_any_max_iou"] = float(ious.max()) if ious.size else 0.0
        feats["det_any_max_cover_node"] = float(cover_node.max()) if cover_node.size else 0.0
        feats["det_any_hits_iou25"] = float((ious > 0.25).sum()) if ious.size else 0.0
        rows.append(feats)
    return rows


def make_jobs(folds, tree_root: Path, artifact_root: Path, gt, limit: int):
    jobs = []
    for fold in folds:
        caches = detector_caches(fold)
        shards = sorted((tree_root / f"fold{fold}").glob("*.pkl.gz"))
        if limit:
            shards = shards[:limit]
        for shard in shards:
            stem = shard.name[:-len(".pkl.gz")]
            cache = artifact_root / "view_cache" / f"fold{fold}" / f"{stem}.npz"
            gray = PREP / f"{stem}.jpeg"
            jobs.append((fold, shard, cache, caches, gray, gt.get(stem, [])))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-root", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="per-fold image limit for smoke tests")
    args = parser.parse_args()
    started = time.time()
    gt = load_gt(TRAIN_ANN)
    jobs = make_jobs(args.folds, args.tree_root, args.artifact_root, gt, args.limit)
    print(f"building S3 rows for {len(jobs)} images", flush=True)
    all_rows = []
    if args.workers <= 1:
        for i, job in enumerate(jobs, 1):
            all_rows.extend(extract_image(job))
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} images rows={len(all_rows)} elapsed={time.time()-started:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(extract_image, job): job for job in jobs}
            for done, future in enumerate(as_completed(futures), 1):
                all_rows.extend(future.result())
                if done % 10 == 0 or done == len(jobs):
                    print(f"{done}/{len(jobs)} images rows={len(all_rows)} elapsed={time.time()-started:.1f}s", flush=True)
    payload = {
        "rows": all_rows,
        "config": {
            "tree_root": str(args.tree_root),
            "artifact_root": str(args.artifact_root),
            "folds": args.folds,
            "target": "mean over annotator records of best IoU, zero when <=0.5",
        },
        "elapsed_sec": time.time() - started,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {args.out} rows={len(all_rows)} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
