"""Stage-3: isolate the selection mechanism — exact MWIS (Guillaume-style) vs greedy,
on the same stage-1 learned scores. Reuses stage-1 dataset; LightGBM retrained cross-fit."""
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from pycocotools import mask as mask_utils
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

V30 = Path(r"G:/マイドライブ/solar_filament_v30")
OUT = Path(r"C:/work/solar_counterfactual")

coco = json.load(open(V30 / "competition_data/MAGFiLO_1.0_Kaggle_2026/train/MAGFiLO_1.0_Annotations_kaggle2026_train.json"))
images = {im["id"]: im for im in coco["images"]}
file_to_ids = {}
for iid, im in images.items():
    file_to_ids.setdefault(Path(im["file_name"]).stem, []).append(iid)
annotations = {}
for a in coco["annotations"]:
    annotations.setdefault(a["image_id"], []).append(a)


def to_rle(ann, h, w):
    seg = ann["segmentation"]
    if isinstance(seg, list):
        return mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
    if isinstance(seg.get("counts"), list):
        return mask_utils.frPyObjects(seg, h, w)
    rle = dict(seg)
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode()
    return rle


gt_rles = {}
for iid, im in images.items():
    gt_rles[iid] = [to_rle(a, int(im["height"]), int(im["width"])) for a in annotations.get(iid, []) if not a.get("iscrowd", 0)]

rows = pickle.load(open(OUT / "selection_dataset.pkl", "rb"))
print(f"clusters: {len(rows)}", flush=True)

FEATURES = ["area", "aspect", "bbox_h", "bbox_w", "cent_r", "conf_prod", "conf_sptal", "conf_yolo26",
            "extent", "int_contrast", "int_diff", "int_inside", "int_ring", "log_area", "mask_stability",
            "max_conf", "mean_conf", "min_conf_present", "n_clusters_image", "n_det_above_026", "n_members", "rank_in_image"]
df = pd.DataFrame([f for f, _r in rows])
params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8, colsample_bytree=0.8, random_state=3407)
df["score"] = 0.0
for test_fold, train_fold in ((2, 0), (0, 2)):
    tr = df[df.fold == train_fold]
    te = df[df.fold == test_fold]
    m = lgb.LGBMRegressor(**params).fit(tr[FEATURES], tr.target)
    df.loc[te.index, "score"] = m.predict(te[FEATURES])
for i, (f, _r) in enumerate(rows):
    f["score"] = float(df.iloc[i]["score"])

by_file = defaultdict(list)
for f, rle in rows:
    by_file[f["file"].replace(".jpeg","")].append((f, rle))


def official(pred_map):
    si = tp = fp = fn_ = 0.0
    for fn, pred in pred_map.items():
        for iid in file_to_ids.get(fn, []):
            tr = gt_rles[iid]
            if not tr:
                fp += len(pred)
                continue
            if not pred:
                fn_ += len(tr)
                continue
            mat = np.asarray(mask_utils.iou(pred, tr, [0] * len(tr)), np.float64).T
            hits = mat > 0.5
            si += float(mat[hits].sum())
            tp += int(hits.sum())
            fp += int((hits.sum(0) == 0).sum())
            fn_ += int((hits.sum(1) == 0).sum())
    tp, fp, fn_ = int(round(tp)), int(round(fp)), int(round(fn_))
    den = tp + 0.5 * fp + 0.5 * fn_
    return dict(pq=si / den, sq=si / max(tp, 1), rq=tp / den, tp=tp, fp=fp, fn=fn_)


def conflicts(items, theta):
    """Pairs whose overlap fraction (intersection / smaller area) exceeds theta."""
    rles = [r for _f, r in items]
    n = len(rles)
    pairs = []
    if n < 2:
        return pairs
    iou = np.asarray(mask_utils.iou(rles, rles, [0] * n), np.float64)
    ar = np.asarray(mask_utils.area(rles), np.float64)
    for a in range(n):
        for b in range(a + 1, n):
            if iou[a, b] <= 0:
                continue
            inter = iou[a, b] / (1.0 / 1.0)  # iou value itself
            # overlap fraction vs smaller mask
            ia = inter * (ar[a] + ar[b]) / (1 + inter) if inter < 1 else min(ar[a], ar[b])
            ov = ia / max(min(ar[a], ar[b]), 1)
            if ov > theta:
                pairs.append((a, b))
    return pairs


def mwis_select(items, key, tau, theta=0.5):
    sel = [(i, f[key]) for i, (f, _r) in enumerate(items) if f[key] > tau]
    if not sel:
        return []
    idxs = [i for i, _s in sel]
    w = np.array([_s - tau for _i, _s in sel])
    pos_of = {g: k for k, g in enumerate(idxs)}
    pairs = conflicts(items, theta)
    edges = [(pos_of[a], pos_of[b]) for a, b in pairs if a in pos_of and b in pos_of]
    keep_local = list(range(len(idxs)))
    if edges:
        ea = np.array([e[0] for e in edges])
        eb = np.array([e[1] for e in edges])
        G = coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(len(idxs), len(idxs)))
        ncc, lab = connected_components(G, directed=False)
        keep_local = []
        for cc in range(ncc):
            nodes = np.flatnonzero(lab == cc)
            if len(nodes) == 1:
                keep_local.append(int(nodes[0]))
                continue
            ln = -np.ones(len(idxs), np.int64)
            ln[nodes] = np.arange(len(nodes))
            em = (ln[ea] >= 0) & (ln[eb] >= 0)
            la, lb = ln[ea[em]], ln[eb[em]]
            nw = w[nodes]
            A = coo_matrix((np.ones(2 * len(la)), (np.repeat(np.arange(len(la)), 2), np.stack([la, lb], 1).ravel())), shape=(len(la), len(nodes)))
            r = milp(c=-nw, constraints=LinearConstraint(A, -np.inf, 1), integrality=np.ones(len(nodes)), bounds=Bounds(0, 1))
            if r.status != 0:
                raise RuntimeError("milp failed")
            keep_local.extend([int(nodes[i]) for i in np.flatnonzero(r.x > 0.5)])
    return [items[idxs[k]][1] for k in sorted(set(keep_local))]


def greedy_select(items, key, tau, theta=0.5):
    sel = sorted([(f[key], rle) for f, rle in items if f[key] > tau], key=lambda x: -x[0])
    kept = []
    for sc, rle in sel:
        clash = False
        for kr in kept:
            if mask_utils.area(mask_utils.merge([kr, rle], intersect=True)) > 0:
                clash = True
                break
        if not clash:
            kept.append(rle)
    return kept


def build(fold, key, tau, selector, theta=0.5):
    out = {}
    for stem, items in by_file.items():
        if items[0][0]["fold"] != fold:
            continue
        out[stem] = selector(items, key, tau, theta)
    return out


print("evaluating...", flush=True)
for test_fold, train_fold in ((2, 0), (0, 2)):
    best = (0.25, -1.0)
    for t in np.arange(0.15, 0.50, 0.05):
        m = official(build(train_fold, "score", float(t), mwis_select))
        if m["pq"] > best[1]:
            best = (float(t), m["pq"])
    tau = best[0]
    mm = official(build(test_fold, "score", tau, mwis_select))
    mg = official(build(test_fold, "score", tau, greedy_select))
    print(f"[fold{test_fold}] MWIS tau={tau:.2f}: PQ {mm['pq']:.4f} TP {mm['tp']} FP {mm['fp']} (train {best[1]:.4f}) | greedy same tau: PQ {mg['pq']:.4f}", flush=True)
    # also compare at the greedy-optimal tau
    bestg = (0.25, -1.0)
    for t in np.arange(0.15, 0.50, 0.05):
        m = official(build(train_fold, "score", float(t), greedy_select))
        if m["pq"] > bestg[1]:
            bestg = (float(t), m["pq"])
    mg2 = official(build(test_fold, "score", bestg[0], greedy_select))
    mm2 = official(build(test_fold, "score", bestg[0], mwis_select))
    print(f"[fold{test_fold}] greedy-optimal tau={bestg[0]:.2f}: greedy PQ {mg2['pq']:.4f} | MWIS same tau: PQ {mm2['pq']:.4f} (train greedy {bestg[1]:.4f})", flush=True)
print("done", flush=True)
