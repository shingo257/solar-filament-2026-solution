"""Patch honest fold-1 prod detector evidence into the 3-fold det-NaN dataset."""

import argparse, gzip, math, pickle, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

TREE = Path("C:/work/solar_counterfactual/s2_probmap_tree_dense/fold1")
CACHE = Path("G:/マイドライブ/solar_filament_v30/artifacts/v140_final_insurance/oof_caches/prod_f1_hflip_44ba9381a575.pkl")
IN = Path("C:/work/solar_counterfactual/s3_tree_dataset_v2_3fold_detnan.pkl")
OUT = Path("C:/work/solar_counterfactual/s3_tree_dataset_v2_3fold_prodf1_detnan.pkl")
SUFFIXES = ("max_iou", "max_cover_node", "max_cover_det", "conf_at_max_iou", "max_conf_x_cover", "max_iou_x_conf", "best_conf_iou50", "hits_iou25", "hits_iou30", "hits_iou45")
AGGREGATES = ("det_family_hits_iou25", "det_family_hits_iou45", "det_any_max_iou", "det_any_max_cover_node", "det_any_hits_iou25")


def load_shard(path):
    with gzip.open(path, "rb") as fh:
        return pickle.load(fh)


def patch_image(job):
    shard_path, det_row, rows = job
    payload = load_shard(shard_path)
    nodes = payload["nodes"]
    node_rles = [n["rle"] for n in nodes]
    det_rles = list(det_row[4])
    iou_mat = np.asarray(mask_utils.iou(node_rles, det_rles, [0] * len(det_rles)), dtype=np.float32) if det_rles else np.zeros((len(nodes), 0), np.float32)
    det_area = np.asarray([mask_utils.area(r) for r in det_rles], dtype=np.float32)
    det_conf = np.asarray(det_row[1], dtype=np.float32)
    node_area = np.asarray([n["area"] for n in nodes], dtype=np.float32)
    by_node = {int(r["node_index"]): r for r in rows}
    for index, node in enumerate(nodes):
        row = by_node[int(node["index"])]
        ious = iou_mat[index]
        if ious.size:
            inter = ious * (node_area[index] + det_area) / (1.0 + ious)
            cover_node = inter / node_area[index]
            cover_det = inter / np.maximum(det_area, 1.0)
            best = int(np.argmax(ious))
            vals = {
                "max_iou": float(ious[best]), "max_cover_node": float(cover_node.max()),
                "max_cover_det": float(cover_det.max()), "conf_at_max_iou": float(det_conf[best]),
                "max_conf_x_cover": float((det_conf * cover_node).max()),
                "max_iou_x_conf": float((ious * det_conf).max()),
                "best_conf_iou50": float(np.where(ious > 0.5, det_conf, 0.0).max()),
                "hits_iou25": float((ious > 0.25).sum()), "hits_iou30": float((ious > 0.3).sum()),
                "hits_iou45": float((ious > 0.45).sum()),
            }
        else:
            vals = {k: 0.0 for k in SUFFIXES}
        for suffix in SUFFIXES:
            row[f"det_prod_{suffix}"] = vals[suffix]
        for key in AGGREGATES:
            row[key] = math.nan
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=IN)
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    started = time.time()
    payload = pickle.load(open(args.input, "rb"))
    det_cache = {r[0]: r for r in pickle.load(open(args.cache, "rb"))}
    rows = payload["rows"]
    grouped = defaultdict(list)
    for row in rows:
        if int(row["fold"]) == 1:
            grouped[row["file"]].append(row)
    jobs = []
    for shard in sorted(TREE.glob("*.pkl.gz")):
        stem = shard.name[:-len(".pkl.gz")]
        det_row = det_cache.get(stem) or det_cache.get(stem + ".jpeg")
        if det_row is None or stem not in grouped:
            raise RuntimeError(f"missing cache or rows for {stem}")
        jobs.append((shard, det_row, grouped[stem]))
    patched = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(patch_image, j) for j in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            for prow in fut.result():
                patched[(prow["file"], int(prow["node_index"]))] = prow
            if i % 25 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} images patched rows={len(patched)}", flush=True)
    for row in rows:
        if int(row["fold"]) == 1:
            row.update(patched[(row["file"], int(row["node_index"]))])
    done = len(patched)
    payload["config"]["fold1_prod_patch"] = {"cache": str(args.cache), "patched_rows": done, "note": "prod evidence real; yolo26/sptal and incomplete cross-family aggregates remain NaN"}
    with open(args.output, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"wrote {args.output} rows={len(rows)} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
