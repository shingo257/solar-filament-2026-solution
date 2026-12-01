"""Patch the complete honest fold-1 detector bank into the 3-fold tree dataset.

Unlike the prod-only diagnostic patch, this writes every detector-family feature
and the cross-family aggregate as real evidence.  The intended input is the
original det-NaN 3-fold dataset, not the prod-only patched dataset.
"""

import argparse
import gzip
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

TREE = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense")
DET_BASE = Path("G:/マイドライブ/solar_filament_v30/artifacts/v140_final_insurance/oof_caches")
IN = Path("C:/work/solar_counterfactual/s3_tree_dataset_v2_3fold_detnan.pkl")
OUT = Path("C:/work/solar_counterfactual/s3_tree_dataset_v2_3fold_fullbank.pkl")
DETS = ("prod", "yolo26", "sptal")
SUFFIXES = (
    "max_iou", "max_cover_node", "max_cover_det", "conf_at_max_iou",
    "max_conf_x_cover", "max_iou_x_conf", "best_conf_iou50",
    "hits_iou25", "hits_iou30", "hits_iou45",
)


def load_shard(path):
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def cache_lookup(cache, stem):
    return cache.get(stem) or cache.get(stem + ".jpeg")


def patch_image(job):
    shard_path, det_caches, rows = job
    payload = load_shard(shard_path)
    nodes = payload["nodes"]
    stem = payload["file"]
    node_rles = [n["rle"] for n in nodes]
    det_rows = []
    for det_index, det in enumerate(DETS):
        row = cache_lookup(det_caches[det], stem)
        if row is None:
            raise RuntimeError(f"missing {det} cache row for {stem}")
        for prop_index in range(len(row[1])):
            det_rows.append((det_index, float(row[1][prop_index]), row[4][prop_index]))
    det_rles = [r[2] for r in det_rows]
    if det_rles:
        iou_mat = np.asarray(mask_utils.iou(node_rles, det_rles, [0] * len(det_rles)), dtype=np.float32)
        det_area = np.asarray([mask_utils.area(r) for r in det_rles], dtype=np.float32)
    else:
        iou_mat = np.zeros((len(nodes), 0), dtype=np.float32)
        det_area = np.zeros(0, dtype=np.float32)
    det_conf = np.asarray([r[1] for r in det_rows], dtype=np.float32)
    det_family = np.asarray([r[0] for r in det_rows], dtype=np.int16)
    node_area = np.asarray([n["area"] for n in nodes], dtype=np.float32)
    by_node = {int(r["node_index"]): r for r in rows}

    for index, node in enumerate(nodes):
        row = by_node[int(node["index"])]
        ious = iou_mat[index] if iou_mat.shape[1] else np.zeros(0, dtype=np.float32)
        if ious.size:
            inter = ious * (node_area[index] + det_area) / (1.0 + ious)
            cover_node = inter / node_area[index]
            cover_det = inter / np.maximum(det_area, 1.0)
        else:
            cover_node = np.zeros(0, dtype=np.float32)
            cover_det = np.zeros(0, dtype=np.float32)

        family_hits25 = family_hits45 = 0
        for det_index, det in enumerate(DETS):
            sel = det_family == det_index
            prefix = f"det_{det}"
            if np.any(sel):
                di, cn, cd, cf = ious[sel], cover_node[sel], cover_det[sel], det_conf[sel]
                best = int(np.argmax(di))
                vals = {
                    "max_iou": float(di[best]),
                    "max_cover_node": float(cn.max()),
                    "max_cover_det": float(cd.max()),
                    "conf_at_max_iou": float(cf[best]),
                    "max_conf_x_cover": float((cf * cn).max()),
                    "max_iou_x_conf": float((di * cf).max()),
                    "best_conf_iou50": float(np.where(di > 0.5, cf, 0.0).max()),
                    "hits_iou25": float((di > 0.25).sum()),
                    "hits_iou30": float((di > 0.3).sum()),
                    "hits_iou45": float((di > 0.45).sum()),
                }
                family_hits25 += int(di.max() > 0.25)
                family_hits45 += int(di.max() > 0.45)
            else:
                vals = {suffix: 0.0 for suffix in SUFFIXES}
            for suffix in SUFFIXES:
                row[f"{prefix}_{suffix}"] = vals[suffix]
        row["det_family_hits_iou25"] = float(family_hits25)
        row["det_family_hits_iou45"] = float(family_hits45)
        row["det_any_max_iou"] = float(ious.max()) if ious.size else 0.0
        row["det_any_max_cover_node"] = float(cover_node.max()) if cover_node.size else 0.0
        row["det_any_hits_iou25"] = float((ious > 0.25).sum()) if ious.size else 0.0
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=IN)
    ap.add_argument("--tree", type=Path, default=TREE / "fold1")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--prod-cache", type=Path, default=DET_BASE / "prod_f1_hflip_44ba9381a575.pkl")
    ap.add_argument("--yolo26-cache", type=Path, required=True)
    ap.add_argument("--sptal-cache", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    started = time.time()
    payload = pickle.load(open(args.input, "rb"))
    det_caches = {
        "prod": {r[0]: r for r in pickle.load(open(args.prod_cache, "rb"))},
        "yolo26": {r[0]: r for r in pickle.load(open(args.yolo26_cache, "rb"))},
        "sptal": {r[0]: r for r in pickle.load(open(args.sptal_cache, "rb"))},
    }
    rows = payload["rows"]
    grouped = defaultdict(list)
    for row in rows:
        if int(row["fold"]) == int(args.fold):
            grouped[row["file"]].append(row)
    jobs = []
    for shard in sorted(args.tree.glob("*.pkl.gz")):
        stem = shard.name[:-len(".pkl.gz")]
        if stem not in grouped:
            print(f"skipping tree shard without scorer rows: {stem}", flush=True)
            continue
        jobs.append((shard, det_caches, grouped[stem]))

    patched = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(patch_image, job) for job in jobs]
        for index, fut in enumerate(as_completed(futures), 1):
            for patched_row in fut.result():
                patched[(patched_row["file"], int(patched_row["node_index"]))] = patched_row
            if index % 25 == 0 or index == len(futures):
                print(f"{index}/{len(futures)} images patched rows={len(patched)}", flush=True)
    for row in rows:
        if int(row["fold"]) == int(args.fold):
            row.update(patched[(row["file"], int(row["node_index"]))])
    payload["config"]["fold1_full_detector_bank"] = {
        "prod_cache": str(args.prod_cache),
        "yolo26_cache": str(args.yolo26_cache),
        "sptal_cache": str(args.sptal_cache),
        "patched_rows": len(patched),
        "note": "detector-family and aggregate evidence is real for all three families",
    }
    with open(args.output, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {args.output} rows={len(rows)} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
